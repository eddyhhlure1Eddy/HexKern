#ifndef HF_TE_TURBO_V5P2_H
#define HF_TE_TURBO_V5P2_H
#ifndef TE_V81_RUNNER_V5_H
#  define TE_V81_RUNNER_V5_H
#endif
#ifndef TE_V81_RUNNER_H
#  define TE_V81_RUNNER_H
#endif

#include "hf_engine_abi_ext.h"
#include "hf_safetensors.h"
#include "hf_hetero_dispatch.h"
#include "hf_reconcile.h"

#ifndef HF_OP_TE_RES_RMSNORM_F32
#  define HF_OP_TE_RES_RMSNORM_F32 24u
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#  include <arm_neon.h>
#endif

#if !defined(_WIN32)
#  include <fcntl.h>
#  include <pthread.h>
#  include <sched.h>
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace hf {

namespace te_math {

inline bool te_affinity_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char *ev = std::getenv("HF_TE_CPU_AFFINITY");
        if (ev && ev[0] != '\0') {
            cached = (std::atoi(ev) != 0) ? 1 : 0;
        } else {
            cached = 1;
        }
    }
    return cached == 1;
}

struct CpuCoreTopology {
    uint32_t              total_cpus = 1u;
    std::vector<uint32_t> prime_cpus;
    std::vector<uint32_t> perf_cpus;
    std::vector<uint32_t> sorted_desc;
    bool                  detected_hetero = false;

    static const CpuCoreTopology &detect() {
        static const CpuCoreTopology topo = build_topology();
        return topo;
    }

private:
    static CpuCoreTopology build_topology() {
        CpuCoreTopology t{};
        const unsigned hw = std::thread::hardware_concurrency();
        t.total_cpus = std::max<uint32_t>(1u, hw > 0u ? hw : 4u);

        struct CpuFreq {
            uint32_t cpu;
            uint64_t khz;
        };
        std::vector<CpuFreq> list;
        list.reserve(t.total_cpus);
        uint64_t max_khz = 0u;
        uint64_t min_khz = ~0ULL;

        for (uint32_t c = 0u; c < t.total_cpus; ++c) {
            uint64_t khz = 0u;
#if defined(__linux__) || defined(__ANDROID__)
            char path[128];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", c);
            std::ifstream f(path);
            if (f) f >> khz;
#endif
            list.push_back(CpuFreq{c, khz});
            if (khz > max_khz) max_khz = khz;
            if (khz > 0u && khz < min_khz) min_khz = khz;
        }

        if (max_khz > 0u && min_khz < max_khz) {
            t.detected_hetero = true;
            std::sort(list.begin(), list.end(), [](const CpuFreq &a, const CpuFreq &b) {
                if (a.khz != b.khz) return a.khz > b.khz;
                return a.cpu > b.cpu;
            });
            const uint64_t prime_thr = (max_khz * 95ULL) / 100ULL;
            for (const auto &cf : list) {
                t.sorted_desc.push_back(cf.cpu);
                if (cf.khz >= prime_thr) t.prime_cpus.push_back(cf.cpu);
                else                     t.perf_cpus.push_back(cf.cpu);
            }
        } else {
            for (uint32_t i = 0u; i < t.total_cpus; ++i) {
                const uint32_t c = t.total_cpus - 1u - i;
                t.sorted_desc.push_back(c);
            }
            const uint32_t n_prime = std::min<uint32_t>(2u, t.total_cpus);
            for (uint32_t i = 0u; i < n_prime; ++i) t.prime_cpus.push_back(t.sorted_desc[i]);
            for (uint32_t i = n_prime; i < t.total_cpus; ++i) t.perf_cpus.push_back(t.sorted_desc[i]);
        }

        if (t.prime_cpus.empty()) t.prime_cpus.push_back(0u);
        if (t.perf_cpus.empty())  t.perf_cpus = t.prime_cpus;
        return t;
    }
};

inline bool pin_current_thread_to_cpu(uint32_t cpu_id) {
#if defined(__linux__) || defined(__ANDROID__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    if (cpu_id >= static_cast<uint32_t>(CPU_SETSIZE)) return false;
    CPU_SET(cpu_id, &cpuset);
    return ::sched_setaffinity(0, sizeof(cpuset), &cpuset) == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

inline bool pin_current_thread_to_set(const std::vector<uint32_t> &cpus) {
#if defined(__linux__) || defined(__ANDROID__)
    if (cpus.empty()) return false;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    bool any = false;
    for (uint32_t c : cpus) {
        if (c < static_cast<uint32_t>(CPU_SETSIZE)) {
            CPU_SET(c, &cpuset);
            any = true;
        }
    }
    if (!any) return false;
    return ::sched_setaffinity(0, sizeof(cpuset), &cpuset) == 0;
#else
    (void)cpus;
    return false;
#endif
}

class ScopedCallerAffinityGuard {
public:
    ScopedCallerAffinityGuard(bool enable, uint32_t target_cpu) {
#if defined(__linux__) || defined(__ANDROID__)
        if (enable && te_affinity_enabled()) {
            CPU_ZERO(&saved_);
            if (::sched_getaffinity(0, sizeof(saved_), &saved_) == 0) {
                has_saved_ = true;
                pinned_ = pin_current_thread_to_cpu(target_cpu);
            }
        }
#else
        (void)enable;
        (void)target_cpu;
#endif
    }

    ~ScopedCallerAffinityGuard() {
#if defined(__linux__) || defined(__ANDROID__)
        if (has_saved_ && pinned_) {
            (void)::sched_setaffinity(0, sizeof(saved_), &saved_);
        }
#endif
    }

    bool active() const { return pinned_; }

    ScopedCallerAffinityGuard(const ScopedCallerAffinityGuard &) = delete;
    ScopedCallerAffinityGuard &operator=(const ScopedCallerAffinityGuard &) = delete;

private:
#if defined(__linux__) || defined(__ANDROID__)
    cpu_set_t saved_{};
    bool      has_saved_ = false;
#endif
    bool      pinned_    = false;
};

inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

class TeCpuPool {
public:
    static constexpr uint32_t kMaxThreads   = 8u;
    static constexpr uint32_t kBurstSpinCap = 262144u;

    static TeCpuPool &instance() {
        static TeCpuPool pool;
        return pool;
    }

    uint32_t num_threads() const      { return num_threads_; }
    uint32_t prime_cpu0() const       { return caller_cpu_; }
    uint32_t caller_cpu() const       { return caller_cpu_; }
    bool     affinity_applied() const { return affinity_applied_; }

    void begin_burst() {
        std::lock_guard<std::mutex> lk(mu_);
        if (burst_depth_++ == 0u) {
            in_burst_.store(true, std::memory_order_release);
        }
    }

    void end_burst() {
        std::lock_guard<std::mutex> lk(mu_);
        if (burst_depth_ > 0u && --burst_depth_ == 0u) {
            in_burst_.store(false, std::memory_order_release);
        }
    }

    template <typename Fn>
    void parallel_run_fast(uint32_t ntasks, Fn &&fn) {
        const uint32_t eff = std::min<uint32_t>(ntasks, num_threads_);
        if (eff <= 1u || workers_.empty()) {
            fn(0u, 1u);
            return;
        }
        using FnDecay = typename std::decay<Fn>::type;
        struct Trampoline {
            static void invoke(void *ctx, uint32_t tid, uint32_t n) {
                (*static_cast<FnDecay *>(ctx))(tid, n);
            }
        };
        dispatch_raw(eff, &Trampoline::invoke, static_cast<void *>(&fn));
    }

    void parallel_run(uint32_t ntasks, const std::function<void(uint32_t, uint32_t)> &fn) {
        parallel_run_fast(ntasks, [&](uint32_t tid, uint32_t eff) { fn(tid, eff); });
    }

    void pin_caller_to_prime0() const {
        if (enable_affinity_ && te_affinity_enabled()) {
#if defined(__linux__) || defined(__ANDROID__)
            cpu_set_t cur{};
            CPU_ZERO(&cur);
            if (::sched_getaffinity(0, sizeof(cur), &cur) == 0) {
                saved_caller_mask_() = cur;
                has_saved_caller_mask_() = true;
            }
#endif
            (void)pin_current_thread_to_cpu(caller_cpu_);
        }
    }

    void restore_caller_affinity() const {
#if defined(__linux__) || defined(__ANDROID__)
        if (has_saved_caller_mask_()) {
            (void)::sched_setaffinity(0, sizeof(cpu_set_t), &saved_caller_mask_());
            has_saved_caller_mask_() = false;
        }
#endif
    }

    ScopedCallerAffinityGuard make_caller_affinity_guard(bool enable = true) const {
        return ScopedCallerAffinityGuard(enable && enable_affinity_, caller_cpu_);
    }

private:
#if defined(__linux__) || defined(__ANDROID__)
    static cpu_set_t &saved_caller_mask_() {
        thread_local cpu_set_t m{};
        return m;
    }
    static bool &has_saved_caller_mask_() {
        thread_local bool h = false;
        return h;
    }
#endif
    using RawFn = void (*)(void *, uint32_t, uint32_t);

    struct alignas(64) WorkerSlot {
        RawFn                 fn     = nullptr;
        void                 *ctx    = nullptr;
        uint32_t              ntasks = 0u;
        std::atomic<uint64_t> gen{0u};
    };

    void dispatch_raw(uint32_t eff, RawFn raw_fn, void *raw_ctx) {
        std::lock_guard<std::mutex> call_lk(call_mu_);
        const bool hot = in_burst_.load(std::memory_order_acquire);
        remaining_.store(eff - 1u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (uint32_t tid = 1u; tid < eff; ++tid) {
                auto &sl = slots_[tid];
                sl.fn     = raw_fn;
                sl.ctx    = raw_ctx;
                sl.ntasks = eff;
                sl.gen.fetch_add(1u, std::memory_order_release);
            }
        }
        cv_go_.notify_all();

        raw_fn(raw_ctx, 0u, eff);

        for (int sp = 0; sp < (hot ? 65536 : 256); ++sp) {
            if (remaining_.load(std::memory_order_acquire) == 0u) return;
            cpu_relax();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0u; });
    }

    TeCpuPool() {
        const auto &topo = CpuCoreTopology::detect();
        std::vector<uint32_t> comp_cpus;

        uint32_t req_thr = std::min<uint32_t>(topo.total_cpus, kMaxThreads);
        if (const char *et = std::getenv("HF_TE_CPU_THREADS")) {
            if (et[0] != '\0') {
                const int parsed = std::atoi(et);
                if (parsed >= 1) {
                    req_thr = std::clamp<uint32_t>(static_cast<uint32_t>(parsed), 1u, kMaxThreads);
                }
            }
        }
        if (topo.detected_hetero && !topo.sorted_desc.empty()) {

            const uint32_t caller_c = topo.sorted_desc[0];
            comp_cpus.push_back(caller_c);
            for (uint32_t c : topo.perf_cpus) {
                if (comp_cpus.size() >= req_thr) break;
                if (c != caller_c) comp_cpus.push_back(c);
            }
            for (uint32_t c : topo.sorted_desc) {
                if (comp_cpus.size() >= req_thr) break;
                if (std::find(comp_cpus.begin(), comp_cpus.end(), c) == comp_cpus.end()) {
                    comp_cpus.push_back(c);
                }
            }
        } else {
            for (uint32_t i = 0u; i < req_thr; ++i) {
                const uint32_t c = (topo.total_cpus > i) ? (topo.total_cpus - 1u - i) : i;
                comp_cpus.push_back(c);
            }
        }

        num_threads_     = std::clamp<uint32_t>(static_cast<uint32_t>(comp_cpus.size()), 1u, kMaxThreads);
        caller_cpu_      = comp_cpus.empty() ? 0u : comp_cpus[0];
        enable_affinity_ = topo.detected_hetero && te_affinity_enabled();

        workers_.reserve(num_threads_ > 1u ? (num_threads_ - 1u) : 0u);
        for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
            const uint32_t pin_cpu = comp_cpus[tid];
            workers_.emplace_back([this, tid, pin_cpu]() { worker_loop(tid, pin_cpu); });
        }
        affinity_applied_ = enable_affinity_;
    }

    ~TeCpuPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            in_burst_.store(false, std::memory_order_release);
        }
        cv_go_.notify_all();
        for (auto &w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void worker_loop(uint32_t tid, uint32_t pin_cpu) {
        if (enable_affinity_) {
            (void)pin_current_thread_to_cpu(pin_cpu);
        }
        auto &sl = slots_[tid];
        uint64_t my_gen = 0u;
        uint32_t spin_cnt = 0u;
        for (;;) {
            const uint64_t g = sl.gen.load(std::memory_order_acquire);
            if (g != my_gen) {
                my_gen = g;
                spin_cnt = 0u;
                RawFn fn  = sl.fn;
                void *ctx = sl.ctx;
                const uint32_t nt = sl.ntasks;
                if (fn) {
                    fn(ctx, tid, nt);
                }
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                    }
                    cv_done_.notify_one();
                }
                continue;
            }
            if (stop_.load(std::memory_order_acquire)) return;
            if (in_burst_.load(std::memory_order_acquire) && spin_cnt < kBurstSpinCap) {
                ++spin_cnt;
                cpu_relax();
                continue;
            }
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&]() {
                    return stop_.load(std::memory_order_acquire) ||
                           sl.gen.load(std::memory_order_acquire) != my_gen;
                });
            }
            spin_cnt = 0u;
            if (stop_.load(std::memory_order_acquire) && sl.gen.load(std::memory_order_acquire) == my_gen) {
                return;
            }
        }
    }

    uint32_t                 num_threads_      = 1u;
    uint32_t                 caller_cpu_       = 0u;
    bool                     enable_affinity_  = false;
    bool                     affinity_applied_ = false;
    WorkerSlot               slots_[kMaxThreads]{};
    std::vector<std::thread> workers_;
    std::mutex               call_mu_;
    std::mutex               mu_;
    std::condition_variable  cv_go_;
    std::condition_variable  cv_done_;
    uint32_t                 burst_depth_ = 0u;
    std::atomic<uint32_t>    remaining_{0u};
    std::atomic<bool>        in_burst_{false};
    std::atomic<bool>        stop_{false};
};

class TeSpinGuard {
public:
    TeSpinGuard()  { TeCpuPool::instance().begin_burst(); }
    ~TeSpinGuard() { TeCpuPool::instance().end_burst(); }
    TeSpinGuard(const TeSpinGuard &) = delete;
    TeSpinGuard &operator=(const TeSpinGuard &) = delete;
};

inline void memcpy_streaming_nt(void *dst_v, const void *src_v, size_t nbytes) {
    uint8_t       *dst = static_cast<uint8_t *>(dst_v);
    const uint8_t *src = static_cast<const uint8_t *>(src_v);
#if defined(__aarch64__)
    if (nbytes >= 256u) {
        const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 15u;
        if (mis != 0u) {
            const size_t head = 16u - mis;
            std::memcpy(dst, src, head);
            dst    += head;
            src    += head;
            nbytes -= head;
        }
        size_t n64 = nbytes & ~static_cast<size_t>(63u);
        for (size_t i = 0u; i < n64; i += 64u) {
            const uint8_t *s = src + i;
            uint8_t       *d = dst + i;
            asm volatile(
                "prfm pldl1strm, [%[src], #512]\n\t"
                "ldp q0, q1, [%[src], #0]\n\t"
                "ldp q2, q3, [%[src], #32]\n\t"
                "stnp q0, q1, [%[dst], #0]\n\t"
                "stnp q2, q3, [%[dst], #32]\n\t"
                :
                : [src] "r"(s), [dst] "r"(d)
                : "v0", "v1", "v2", "v3", "memory"
            );
        }
        dst    += n64;
        src    += n64;
        nbytes -= n64;
    }
#endif
    if (nbytes > 0u) std::memcpy(dst, src, nbytes);
}

inline void dsb_sy_barrier() {
#if defined(__aarch64__)
    asm volatile("dsb sy" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

inline void clean_dcache_range_cvac(const void *ptr, size_t nbytes) {
#if defined(__aarch64__)
    if (!ptr || nbytes == 0u) return;
    uint64_t ctr = 0u;
    asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
    const size_t line = static_cast<size_t>(4u) << ((ctr >> 16) & 0xFu);
    const size_t step = (line >= 16u && line <= 256u) ? line : 64u;
    uintptr_t p   = reinterpret_cast<uintptr_t>(ptr) & ~(step - 1u);
    uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + nbytes;
    for (; p < end; p += step) {
        asm volatile("dc cvac, %0" :: "r"(p) : "memory");
    }
#else
    (void)ptr;
    (void)nbytes;
#endif
}

class TeStagePool {
public:
    explicit TeStagePool(uint32_t req_threads = 2u) {
        const auto &topo = CpuCoreTopology::detect();
        std::vector<uint32_t> stage_cpus;
        if (topo.detected_hetero && !topo.prime_cpus.empty()) {
            for (uint32_t c : topo.prime_cpus) {
                stage_cpus.push_back(c);
                if (stage_cpus.size() >= req_threads) break;
            }
            for (uint32_t c : topo.perf_cpus) {
                if (stage_cpus.size() >= req_threads) break;
                if (c <= 3u && topo.perf_cpus.size() >= 6u) continue;
                stage_cpus.push_back(c);
            }
        } else {
            const uint32_t n = std::min<uint32_t>(req_threads, std::max<uint32_t>(1u, topo.total_cpus));
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t c = (topo.total_cpus > i) ? (topo.total_cpus - 1u - i) : i;
                stage_cpus.push_back(c);
            }
        }
        num_threads_ = std::max<uint32_t>(1u, static_cast<uint32_t>(stage_cpus.size()));
        enable_aff_  = topo.detected_hetero && te_affinity_enabled();
        workers_.reserve(num_threads_ > 1u ? (num_threads_ - 1u) : 0u);
        for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
            const uint32_t cpu = stage_cpus[tid];
            workers_.emplace_back([this, tid, cpu]() { worker_loop(tid, cpu); });
        }
        caller_cpu_ = stage_cpus.empty() ? 0u : stage_cpus[0];
    }

    ~TeStagePool() {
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

    uint32_t num_threads() const { return num_threads_; }

    void pin_caller() const {
        if (enable_aff_) {
#if defined(__linux__) || defined(__ANDROID__)
            cpu_set_t cur{};
            CPU_ZERO(&cur);
            if (::sched_getaffinity(0, sizeof(cur), &cur) == 0) {
                saved_stage_mask_() = cur;
                has_saved_stage_mask_() = true;
            }
#endif
            (void)pin_current_thread_to_cpu(caller_cpu_);
        }
    }

    void restore_caller_affinity() const {
#if defined(__linux__) || defined(__ANDROID__)
        if (has_saved_stage_mask_()) {
            (void)::sched_setaffinity(0, sizeof(cpu_set_t), &saved_stage_mask_());
            has_saved_stage_mask_() = false;
        }
#endif
    }

    ScopedCallerAffinityGuard make_caller_pin_guard() const {
        return ScopedCallerAffinityGuard(enable_aff_, caller_cpu_);
    }

    void copy_parallel_nt(void *dst, const void *src, size_t nbytes) {
        if (nbytes < (256u * 1024u) || num_threads_ <= 1u || workers_.empty()) {
            memcpy_streaming_nt(dst, src, nbytes);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu_);
        cur_dst_   = static_cast<uint8_t *>(dst);
        cur_src_   = static_cast<const uint8_t *>(src);
        cur_bytes_ = nbytes;
        remaining_.store(num_threads_ - 1u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++gen_;
        }
        cv_go_.notify_all();

        run_slice(0u);

        for (int sp = 0; sp < 256; ++sp) {
            if (remaining_.load(std::memory_order_acquire) == 0u) return;
            cpu_relax();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0u; });
    }

private:
#if defined(__linux__) || defined(__ANDROID__)
    static cpu_set_t &saved_stage_mask_() {
        thread_local cpu_set_t m{};
        return m;
    }
    static bool &has_saved_stage_mask_() {
        thread_local bool h = false;
        return h;
    }
#endif
    void run_slice(uint32_t tid) const {
        const size_t n64 = cur_bytes_ / 64u;
        const size_t b0  = ((n64 * tid) / num_threads_) * 64u;
        const size_t b1  = (tid + 1u == num_threads_) ? cur_bytes_ : (((n64 * (tid + 1u)) / num_threads_) * 64u);
        if (b1 > b0) {
            memcpy_streaming_nt(cur_dst_ + b0, cur_src_ + b0, b1 - b0);
        }
    }

    void worker_loop(uint32_t tid, uint32_t pin_cpu) {
        if (enable_aff_) (void)pin_current_thread_to_cpu(pin_cpu);
        uint64_t my_gen = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_go_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
            }
            run_slice(tid);
            if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                }
                cv_done_.notify_one();
            }
        }
    }

    uint32_t                 num_threads_ = 1u;
    uint32_t                 caller_cpu_  = 0u;
    bool                     enable_aff_  = false;
    std::vector<std::thread> workers_;
    std::mutex               call_mu_;
    std::mutex               mu_;
    std::condition_variable  cv_go_;
    std::condition_variable  cv_done_;
    uint8_t                 *cur_dst_   = nullptr;
    const uint8_t           *cur_src_   = nullptr;
    size_t                   cur_bytes_ = 0u;
    std::atomic<uint32_t>    remaining_{0u};
    uint64_t                 gen_  = 0u;
    bool                     stop_ = false;
};

inline float fast_expf_scalar(float x) {
    if (x < -88.0f) return 0.0f;
    if (x >  88.0f) x = 88.0f;
    const float log2e = 1.44269504088896341f;
    const float kf    = std::floor(x * log2e + 0.5f);
    const int32_t k   = static_cast<int32_t>(kf);
    const float r = (x - kf * 0.693359375f) + kf * 2.12194440e-4f;
    float p = 1.38888889e-3f;
    p = p * r + 8.33333333e-3f;
    p = p * r + 4.16666667e-2f;
    p = p * r + 1.66666667e-1f;
    p = p * r + 5.00000000e-1f;
    p = p * r + 1.00000000e+0f;
    p = p * r + 1.00000000e+0f;
    const uint32_t pow2_bits = static_cast<uint32_t>(k + 127) << 23;
    float pow2_f = 0.0f;
    std::memcpy(&pow2_f, &pow2_bits, 4u);
    return p * pow2_f;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
inline float32x4_t fast_expf_neon_v4(float32x4_t x) {
    const float32x4_t v_min   = vdupq_n_f32(-87.33654475f);
    const float32x4_t v_max   = vdupq_n_f32(88.37626266f);
    const float32x4_t v_log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t v_ln2hi = vdupq_n_f32(0.693359375f);
    const float32x4_t v_ln2lo = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t v_one   = vdupq_n_f32(1.0f);

    x = vminq_f32(vmaxq_f32(x, v_min), v_max);
    const float32x4_t kf = vrndnq_f32(vmulq_f32(x, v_log2e));
    const int32x4_t   k  = vcvtq_s32_f32(kf);

    float32x4_t r = vfmsq_f32(x, kf, v_ln2hi);
    r = vfmsq_f32(r, kf, v_ln2lo);

    float32x4_t p = vdupq_n_f32(1.38888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.66666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.00000000e-1f), p, r);
    p = vfmaq_f32(v_one, p, r);
    p = vfmaq_f32(v_one, p, r);

    const int32x4_t pow2_bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2_bits));
}
#endif

inline void convert_bf16_row_to_f32(const uint16_t *src, float *dst, uint32_t H) {
    uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; j + 8u <= H; j += 8u) {
        const uint16x8_t v16 = vld1q_u16(src + j);
        const uint32x4_t lo  = vshlq_n_u32(vmovl_u16(vget_low_u16(v16)), 16);
        const uint32x4_t hi  = vshlq_n_u32(vmovl_u16(vget_high_u16(v16)), 16);
        vst1q_f32(dst + j + 0u, vreinterpretq_f32_u32(lo));
        vst1q_f32(dst + j + 4u, vreinterpretq_f32_u32(hi));
    }
#endif
    for (; j < H; ++j) dst[j] = bf16_to_f32(src[j]);
}

inline void convert_f16_row_to_f32(const uint16_t *src, float *dst, uint32_t H) {
    uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; j + 8u <= H; j += 8u) {
        const float16x8_t vh = vld1q_f16(reinterpret_cast<const __fp16 *>(src + j));
        vst1q_f32(dst + j + 0u, vcvt_f32_f16(vget_low_f16(vh)));
        vst1q_f32(dst + j + 4u, vcvt_f32_f16(vget_high_f16(vh)));
    }
#endif
    for (; j < H; ++j) dst[j] = f16_to_f32(src[j]);
}

inline void convert_f32_row_to_f16(const float *src, uint16_t *dst, uint32_t H) {
    uint32_t j = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; j + 8u <= H; j += 8u) {
        const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + j + 0u));
        const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + j + 4u));
        vst1q_f16(reinterpret_cast<__fp16 *>(dst + j), vcombine_f16(lo, hi));
    }
#endif
    for (; j < H; ++j) dst[j] = f32_to_f16(src[j]);
}

inline void rms_norm_row_neon_f32(const float *src, const float *w, float *dst,
                                  uint32_t D, float eps) {
    float ss = 0.0f;
    uint32_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f);
    float32x4_t a3 = vdupq_n_f32(0.0f);
    for (; i + 16u <= D; i += 16u) {
        const float32x4_t x0 = vld1q_f32(src + i +  0u);
        const float32x4_t x1 = vld1q_f32(src + i +  4u);
        const float32x4_t x2 = vld1q_f32(src + i +  8u);
        const float32x4_t x3 = vld1q_f32(src + i + 12u);
        a0 = vfmaq_f32(a0, x0, x0);
        a1 = vfmaq_f32(a1, x1, x1);
        a2 = vfmaq_f32(a2, x2, x2);
        a3 = vfmaq_f32(a3, x3, x3);
    }
    ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4u <= D; i += 4u) {
        s0 += src[i + 0u] * src[i + 0u];
        s1 += src[i + 1u] * src[i + 1u];
        s2 += src[i + 2u] * src[i + 2u];
        s3 += src[i + 3u] * src[i + 3u];
    }
    ss = (s0 + s1) + (s2 + s3);
#endif
    for (; i < D; ++i) ss += src[i] * src[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
    i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (; i + 16u <= D; i += 16u) {
        vst1q_f32(dst + i +  0u, vmulq_f32(vmulq_f32(vld1q_f32(src + i +  0u), vinv), vld1q_f32(w + i +  0u)));
        vst1q_f32(dst + i +  4u, vmulq_f32(vmulq_f32(vld1q_f32(src + i +  4u), vinv), vld1q_f32(w + i +  4u)));
        vst1q_f32(dst + i +  8u, vmulq_f32(vmulq_f32(vld1q_f32(src + i +  8u), vinv), vld1q_f32(w + i +  8u)));
        vst1q_f32(dst + i + 12u, vmulq_f32(vmulq_f32(vld1q_f32(src + i + 12u), vinv), vld1q_f32(w + i + 12u)));
    }
#endif
    for (; i < D; ++i) dst[i] = (src[i] * inv) * w[i];
}

inline void rms_norm_vec_inplace_fast(float *v, const float *w, uint32_t D, float eps) {
    rms_norm_row_neon_f32(v, w, v, D, eps);
}

inline void rms_norm_rows_to_dma_f32(const float *in, const float *w, float *dma_out,
                                     uint32_t S, uint32_t M_exec, uint32_t D, float eps) {
    if (S < 16u) {
        for (uint32_t s = 0u; s < S; ++s) {
            rms_norm_row_neon_f32(in + static_cast<size_t>(s) * D, w,
                                  dma_out + static_cast<size_t>(s) * D, D, eps);
        }
    } else {
        const uint32_t nth = std::min<uint32_t>(TeCpuPool::instance().num_threads(), std::max<uint32_t>(1u, S / 4u));
        TeCpuPool::instance().parallel_run_fast(nth, [&](uint32_t tid, uint32_t eff) {
            const uint32_t s0 = (S * tid) / eff;
            const uint32_t s1 = (S * (tid + 1u)) / eff;
            for (uint32_t s = s0; s < s1; ++s) {
                rms_norm_row_neon_f32(in + static_cast<size_t>(s) * D, w,
                                      dma_out + static_cast<size_t>(s) * D, D, eps);
            }
        });
    }
    if (M_exec > S) {
        std::memset(dma_out + static_cast<size_t>(S) * D, 0,
                    static_cast<size_t>(M_exec - S) * D * sizeof(float));
    }
}

inline void rms_norm_rows_fast(const float *in, const float *w, float *out,
                               uint32_t S, uint32_t D, float eps) {
    rms_norm_rows_to_dma_f32(in, w, out, S, S, D, eps);
}

inline void fused_residual_rmsnorm_to_dma_f32(float *x, const float *delta_dma,
                                              const float *ln_w, float *dma_norm_out,
                                              uint32_t S, uint32_t M_exec, uint32_t D, float eps) {
    auto do_range = [&](uint32_t s0, uint32_t s1) {
        for (uint32_t s = s0; s < s1; ++s) {
            float       *xr   = x            + static_cast<size_t>(s) * D;
            const float *dr   = delta_dma    + static_cast<size_t>(s) * D;
            float       *orow = dma_norm_out + static_cast<size_t>(s) * D;
            float ss = 0.0f;
            uint32_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t a0 = vdupq_n_f32(0.0f);
            float32x4_t a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f);
            float32x4_t a3 = vdupq_n_f32(0.0f);
            for (; i + 16u <= D; i += 16u) {
                const float32x4_t x0 = vaddq_f32(vld1q_f32(xr + i +  0u), vld1q_f32(dr + i +  0u));
                const float32x4_t x1 = vaddq_f32(vld1q_f32(xr + i +  4u), vld1q_f32(dr + i +  4u));
                const float32x4_t x2 = vaddq_f32(vld1q_f32(xr + i +  8u), vld1q_f32(dr + i +  8u));
                const float32x4_t x3 = vaddq_f32(vld1q_f32(xr + i + 12u), vld1q_f32(dr + i + 12u));
                vst1q_f32(xr + i +  0u, x0);
                vst1q_f32(xr + i +  4u, x1);
                vst1q_f32(xr + i +  8u, x2);
                vst1q_f32(xr + i + 12u, x3);
                a0 = vfmaq_f32(a0, x0, x0);
                a1 = vfmaq_f32(a1, x1, x1);
                a2 = vfmaq_f32(a2, x2, x2);
                a3 = vfmaq_f32(a3, x3, x3);
            }
            ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
            float s0a = 0.0f, s1a = 0.0f, s2a = 0.0f, s3a = 0.0f;
            for (; i + 4u <= D; i += 4u) {
                const float v0 = xr[i + 0u] + dr[i + 0u];
                const float v1 = xr[i + 1u] + dr[i + 1u];
                const float v2 = xr[i + 2u] + dr[i + 2u];
                const float v3 = xr[i + 3u] + dr[i + 3u];
                xr[i + 0u] = v0; xr[i + 1u] = v1; xr[i + 2u] = v2; xr[i + 3u] = v3;
                s0a += v0 * v0; s1a += v1 * v1; s2a += v2 * v2; s3a += v3 * v3;
            }
            ss = (s0a + s1a) + (s2a + s3a);
#endif
            for (; i < D; ++i) {
                const float v = xr[i] + dr[i];
                xr[i] = v;
                ss += v * v;
            }
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
            i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            const float32x4_t vinv = vdupq_n_f32(inv);
            for (; i + 16u <= D; i += 16u) {
                vst1q_f32(orow + i +  0u, vmulq_f32(vmulq_f32(vld1q_f32(xr + i +  0u), vinv), vld1q_f32(ln_w + i +  0u)));
                vst1q_f32(orow + i +  4u, vmulq_f32(vmulq_f32(vld1q_f32(xr + i +  4u), vinv), vld1q_f32(ln_w + i +  4u)));
                vst1q_f32(orow + i +  8u, vmulq_f32(vmulq_f32(vld1q_f32(xr + i +  8u), vinv), vld1q_f32(ln_w + i +  8u)));
                vst1q_f32(orow + i + 12u, vmulq_f32(vmulq_f32(vld1q_f32(xr + i + 12u), vinv), vld1q_f32(ln_w + i + 12u)));
            }
#endif
            for (; i < D; ++i) orow[i] = (xr[i] * inv) * ln_w[i];
        }
    };

    if (S < 16u) {
        do_range(0u, S);
    } else {
        const uint32_t nth = std::min<uint32_t>(TeCpuPool::instance().num_threads(), std::max<uint32_t>(1u, S / 4u));
        TeCpuPool::instance().parallel_run_fast(nth, [&](uint32_t tid, uint32_t eff) {
            do_range((S * tid) / eff, (S * (tid + 1u)) / eff);
        });
    }
    if (M_exec > S) {
        std::memset(dma_norm_out + static_cast<size_t>(S) * D, 0,
                    static_cast<size_t>(M_exec - S) * D * sizeof(float));
    }
}

inline void residual_add_fast(float *x, const float *delta, size_t n) {
    size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 16u <= n; i += 16u) {
        vst1q_f32(x + i +  0u, vaddq_f32(vld1q_f32(x + i +  0u), vld1q_f32(delta + i +  0u)));
        vst1q_f32(x + i +  4u, vaddq_f32(vld1q_f32(x + i +  4u), vld1q_f32(delta + i +  4u)));
        vst1q_f32(x + i +  8u, vaddq_f32(vld1q_f32(x + i +  8u), vld1q_f32(delta + i +  8u)));
        vst1q_f32(x + i + 12u, vaddq_f32(vld1q_f32(x + i + 12u), vld1q_f32(delta + i + 12u)));
    }
#endif
    for (; i < n; ++i) x[i] += delta[i];
}

inline void apply_rope_vec_inplace_fast(float *v, const float *cs, const float *sn, uint32_t half) {
    uint32_t d = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; d + 4u <= half; d += 4u) {
        const float32x4_t x0 = vld1q_f32(v + d);
        const float32x4_t x1 = vld1q_f32(v + d + half);
        const float32x4_t c  = vld1q_f32(cs + d);
        const float32x4_t s  = vld1q_f32(sn + d);
        vst1q_f32(v + d,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
        vst1q_f32(v + d + half, vfmaq_f32(vmulq_f32(x1, c), x0, s));
    }
#endif
    for (; d < half; ++d) {
        const float x0 = v[d];
        const float x1 = v[d + half];
        v[d]        = x0 * cs[d] - x1 * sn[d];
        v[d + half] = x1 * cs[d] + x0 * sn[d];
    }
}

inline void swiglu_mt_fast(const float *gate, const float *up, float *out, size_t n) {
    const uint32_t nth = (n >= 16384u) ? TeCpuPool::instance().num_threads() : 1u;
    TeCpuPool::instance().parallel_run_fast(nth, [&](uint32_t tid, uint32_t eff) {
        const size_t i0 = (n * tid) / eff;
        const size_t i1 = (n * (tid + 1u)) / eff;
        size_t i = i0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        for (; i + 4u <= i1; i += 4u) {
            const float32x4_t g   = vld1q_f32(gate + i);
            const float32x4_t u   = vld1q_f32(up   + i);
            const float32x4_t emg = fast_expf_neon_v4(vnegq_f32(g));
            const float32x4_t den = vaddq_f32(v_one, emg);
            const float32x4_t sil = vdivq_f32(g, den);
            vst1q_f32(out + i, vmulq_f32(sil, u));
        }
#endif
        for (; i < i1; ++i) {
            const float g = gate[i];
            out[i] = (g / (1.0f + fast_expf_scalar(-g))) * up[i];
        }
    });
}

inline void fused_rmsnorm_rope_copy_vec(const float *src, const float *norm_w,
                                        const float *cs, const float *sn,
                                        float *dst, uint32_t HD, float eps) {
    const uint32_t half = HD >> 1;
    float ss = 0.0f;
    uint32_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (; i + 16u <= HD; i += 16u) {
        const float32x4_t x0 = vld1q_f32(src + i +  0u);
        const float32x4_t x1 = vld1q_f32(src + i +  4u);
        const float32x4_t x2 = vld1q_f32(src + i +  8u);
        const float32x4_t x3 = vld1q_f32(src + i + 12u);
        a0 = vfmaq_f32(a0, x0, x0);
        a1 = vfmaq_f32(a1, x1, x1);
        a2 = vfmaq_f32(a2, x2, x2);
        a3 = vfmaq_f32(a3, x3, x3);
    }
    ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4u <= HD; i += 4u) {
        s0 += src[i + 0u] * src[i + 0u];
        s1 += src[i + 1u] * src[i + 1u];
        s2 += src[i + 2u] * src[i + 2u];
        s3 += src[i + 3u] * src[i + 3u];
    }
    ss = (s0 + s1) + (s2 + s3);
#endif
    for (; i < HD; ++i) ss += src[i] * src[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(HD) + eps);

    uint32_t d = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (; d + 4u <= half; d += 4u) {
        const float32x4_t x0 = vmulq_f32(vmulq_f32(vld1q_f32(src + d),        vinv), vld1q_f32(norm_w + d));
        const float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(src + d + half), vinv), vld1q_f32(norm_w + d + half));
        const float32x4_t c  = vld1q_f32(cs + d);
        const float32x4_t s  = vld1q_f32(sn + d);
        vst1q_f32(dst + d,        vfmsq_f32(vmulq_f32(x0, c), x1, s));
        vst1q_f32(dst + d + half, vfmaq_f32(vmulq_f32(x1, c), x0, s));
    }
#endif
    for (; d < half; ++d) {
        const float x0 = (src[d] * inv) * norm_w[d];
        const float x1 = (src[d + half] * inv) * norm_w[d + half];
        dst[d]        = x0 * cs[d] - x1 * sn[d];
        dst[d + half] = x1 * cs[d] + x0 * sn[d];
    }
}

#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
inline void fused_rmsnorm_rope_copy_vec_f16(const float *src, const float *norm_w,
                                            const float *cs, const float *sn,
                                            float16_t *dst, uint32_t HD, float eps) {
    const uint32_t half = HD >> 1;
    float ss = 0.0f;
    uint32_t i = 0u;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (; i + 16u <= HD; i += 16u) {
        const float32x4_t x0 = vld1q_f32(src + i +  0u);
        const float32x4_t x1 = vld1q_f32(src + i +  4u);
        const float32x4_t x2 = vld1q_f32(src + i +  8u);
        const float32x4_t x3 = vld1q_f32(src + i + 12u);
        a0 = vfmaq_f32(a0, x0, x0);
        a1 = vfmaq_f32(a1, x1, x1);
        a2 = vfmaq_f32(a2, x2, x2);
        a3 = vfmaq_f32(a3, x3, x3);
    }
    ss = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    for (; i < HD; ++i) ss += src[i] * src[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(HD) + eps);

    uint32_t d = 0u;
    const float32x4_t vinv = vdupq_n_f32(inv);
    for (; d + 8u <= half; d += 8u) {
        const float32x4_t x0a = vmulq_f32(vmulq_f32(vld1q_f32(src + d + 0u),        vinv), vld1q_f32(norm_w + d + 0u));
        const float32x4_t x0b = vmulq_f32(vmulq_f32(vld1q_f32(src + d + 4u),        vinv), vld1q_f32(norm_w + d + 4u));
        const float32x4_t x1a = vmulq_f32(vmulq_f32(vld1q_f32(src + d + half + 0u), vinv), vld1q_f32(norm_w + d + half + 0u));
        const float32x4_t x1b = vmulq_f32(vmulq_f32(vld1q_f32(src + d + half + 4u), vinv), vld1q_f32(norm_w + d + half + 4u));
        const float32x4_t ca  = vld1q_f32(cs + d + 0u);
        const float32x4_t cb  = vld1q_f32(cs + d + 4u);
        const float32x4_t sa  = vld1q_f32(sn + d + 0u);
        const float32x4_t sb  = vld1q_f32(sn + d + 4u);
        const float32x4_t r0a = vfmsq_f32(vmulq_f32(x0a, ca), x1a, sa);
        const float32x4_t r0b = vfmsq_f32(vmulq_f32(x0b, cb), x1b, sb);
        const float32x4_t r1a = vfmaq_f32(vmulq_f32(x1a, ca), x0a, sa);
        const float32x4_t r1b = vfmaq_f32(vmulq_f32(x1b, cb), x0b, sb);
        vst1q_f16(dst + d,        vcombine_f16(vcvt_f16_f32(r0a), vcvt_f16_f32(r0b)));
        vst1q_f16(dst + d + half, vcombine_f16(vcvt_f16_f32(r1a), vcvt_f16_f32(r1b)));
    }
    for (; d < half; ++d) {
        const float x0 = (src[d] * inv) * norm_w[d];
        const float x1 = (src[d + half] * inv) * norm_w[d + half];
        dst[d]        = static_cast<float16_t>(x0 * cs[d] - x1 * sn[d]);
        dst[d + half] = static_cast<float16_t>(x1 * cs[d] + x0 * sn[d]);
    }
}

inline void convert_f32_to_f16_vec(const float *src, float16_t *dst, uint32_t n) {
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i + 0u));
        const float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4u));
        vst1q_f16(dst + i, vcombine_f16(lo, hi));
    }
    for (; i < n; ++i) dst[i] = static_cast<float16_t>(src[i]);
}

inline void run_gqa_group_blocked_f16(const float16_t *q_grp, const float16_t *k_grp, const float16_t *v_grp,
                                      float *attn_out, uint32_t S, uint32_t NH, uint32_t HD,
                                      uint32_t h_base, uint32_t gqa, float inv_sqrt_d,
                                      float *ext_scores_scratch = nullptr) {
    alignas(64) float stack_scores[4][256];
    const bool use_stack = (S <= 256u);
    const float32x4_t vscale = vdupq_n_f32(inv_sqrt_d);

    auto finish4_scores = [&](float32x4_t c0, float32x4_t c1, float32x4_t c2, float32x4_t c3,
                              float *sc_dst, float &smax_ref) {
        const float32x4_t p01 = vpaddq_f32(c0, c1);
        const float32x4_t p23 = vpaddq_f32(c2, c3);
        const float32x4_t s4  = vmulq_f32(vpaddq_f32(p01, p23), vscale);
        vst1q_f32(sc_dst, s4);
        const float m4 = vmaxvq_f32(s4);
        if (m4 > smax_ref) smax_ref = m4;
    };

    uint32_t g0 = 0u;
    for (; g0 + 4u <= gqa; g0 += 4u) {
        float *sc0 = use_stack ? stack_scores[0] : (ext_scores_scratch + static_cast<size_t>(0u) * S);
        float *sc1 = use_stack ? stack_scores[1] : (ext_scores_scratch + static_cast<size_t>(1u) * S);
        float *sc2 = use_stack ? stack_scores[2] : (ext_scores_scratch + static_cast<size_t>(2u) * S);
        float *sc3 = use_stack ? stack_scores[3] : (ext_scores_scratch + static_cast<size_t>(3u) * S);

        const float16_t *qh0 = q_grp + static_cast<size_t>(g0 + 0u) * S * HD;
        const float16_t *qh1 = q_grp + static_cast<size_t>(g0 + 1u) * S * HD;
        const float16_t *qh2 = q_grp + static_cast<size_t>(g0 + 2u) * S * HD;
        const float16_t *qh3 = q_grp + static_cast<size_t>(g0 + 3u) * S * HD;

        for (uint32_t sq = 0u; sq < S; ++sq) {
            const float16_t *qv0 = qh0 + static_cast<size_t>(sq) * HD;
            const float16_t *qv1 = qh1 + static_cast<size_t>(sq) * HD;
            const float16_t *qv2 = qh2 + static_cast<size_t>(sq) * HD;
            const float16_t *qv3 = qh3 + static_cast<size_t>(sq) * HD;

            float smax0 = -1e30f, smax1 = -1e30f, smax2 = -1e30f, smax3 = -1e30f;
            const uint32_t len = sq + 1u;
            uint32_t sk = 0u;

            for (; sk + 4u <= len; sk += 4u) {
                const float16_t *kv0 = k_grp + static_cast<size_t>(sk + 0u) * HD;
                const float16_t *kv1 = k_grp + static_cast<size_t>(sk + 1u) * HD;
                const float16_t *kv2 = k_grp + static_cast<size_t>(sk + 2u) * HD;
                const float16_t *kv3 = k_grp + static_cast<size_t>(sk + 3u) * HD;

                float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f), a02 = vdupq_n_f32(0.0f), a03 = vdupq_n_f32(0.0f);
                float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f), a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f);
                float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f), a22 = vdupq_n_f32(0.0f), a23 = vdupq_n_f32(0.0f);
                float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f), a32 = vdupq_n_f32(0.0f), a33 = vdupq_n_f32(0.0f);

                uint32_t d = 0u;
                for (; d + 8u <= HD; d += 8u) {
                    const float16x8_t k0 = vld1q_f16(kv0 + d);
                    const float16x8_t k1 = vld1q_f16(kv1 + d);
                    const float16x8_t k2 = vld1q_f16(kv2 + d);
                    const float16x8_t k3 = vld1q_f16(kv3 + d);

                    const float16x8_t q0 = vld1q_f16(qv0 + d);
                    a00 = vfmlalq_low_f16(a00, q0, k0); a00 = vfmlalq_high_f16(a00, q0, k0);
                    a01 = vfmlalq_low_f16(a01, q0, k1); a01 = vfmlalq_high_f16(a01, q0, k1);
                    a02 = vfmlalq_low_f16(a02, q0, k2); a02 = vfmlalq_high_f16(a02, q0, k2);
                    a03 = vfmlalq_low_f16(a03, q0, k3); a03 = vfmlalq_high_f16(a03, q0, k3);

                    const float16x8_t q1 = vld1q_f16(qv1 + d);
                    a10 = vfmlalq_low_f16(a10, q1, k0); a10 = vfmlalq_high_f16(a10, q1, k0);
                    a11 = vfmlalq_low_f16(a11, q1, k1); a11 = vfmlalq_high_f16(a11, q1, k1);
                    a12 = vfmlalq_low_f16(a12, q1, k2); a12 = vfmlalq_high_f16(a12, q1, k2);
                    a13 = vfmlalq_low_f16(a13, q1, k3); a13 = vfmlalq_high_f16(a13, q1, k3);

                    const float16x8_t q2 = vld1q_f16(qv2 + d);
                    a20 = vfmlalq_low_f16(a20, q2, k0); a20 = vfmlalq_high_f16(a20, q2, k0);
                    a21 = vfmlalq_low_f16(a21, q2, k1); a21 = vfmlalq_high_f16(a21, q2, k1);
                    a22 = vfmlalq_low_f16(a22, q2, k2); a22 = vfmlalq_high_f16(a22, q2, k2);
                    a23 = vfmlalq_low_f16(a23, q2, k3); a23 = vfmlalq_high_f16(a23, q2, k3);

                    const float16x8_t q3 = vld1q_f16(qv3 + d);
                    a30 = vfmlalq_low_f16(a30, q3, k0); a30 = vfmlalq_high_f16(a30, q3, k0);
                    a31 = vfmlalq_low_f16(a31, q3, k1); a31 = vfmlalq_high_f16(a31, q3, k1);
                    a32 = vfmlalq_low_f16(a32, q3, k2); a32 = vfmlalq_high_f16(a32, q3, k2);
                    a33 = vfmlalq_low_f16(a33, q3, k3); a33 = vfmlalq_high_f16(a33, q3, k3);
                }

                if (d == HD) {
                    finish4_scores(a00, a01, a02, a03, sc0 + sk, smax0);
                    finish4_scores(a10, a11, a12, a13, sc1 + sk, smax1);
                    finish4_scores(a20, a21, a22, a23, sc2 + sk, smax2);
                    finish4_scores(a30, a31, a32, a33, sc3 + sk, smax3);
                } else {
                    float t0[4] = {vaddvq_f32(a00), vaddvq_f32(a01), vaddvq_f32(a02), vaddvq_f32(a03)};
                    float t1[4] = {vaddvq_f32(a10), vaddvq_f32(a11), vaddvq_f32(a12), vaddvq_f32(a13)};
                    float t2[4] = {vaddvq_f32(a20), vaddvq_f32(a21), vaddvq_f32(a22), vaddvq_f32(a23)};
                    float t3[4] = {vaddvq_f32(a30), vaddvq_f32(a31), vaddvq_f32(a32), vaddvq_f32(a33)};
                    for (; d < HD; ++d) {
                        const float fq0 = static_cast<float>(qv0[d]), fq1 = static_cast<float>(qv1[d]);
                        const float fq2 = static_cast<float>(qv2[d]), fq3 = static_cast<float>(qv3[d]);
                        const float fk[4] = {
                            static_cast<float>(kv0[d]), static_cast<float>(kv1[d]),
                            static_cast<float>(kv2[d]), static_cast<float>(kv3[d])
                        };
                        for (int j = 0; j < 4; ++j) {
                            t0[j] += fq0 * fk[j]; t1[j] += fq1 * fk[j];
                            t2[j] += fq2 * fk[j]; t3[j] += fq3 * fk[j];
                        }
                    }
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const float s0 = t0[j] * inv_sqrt_d; sc0[sk + j] = s0; if (s0 > smax0) smax0 = s0;
                        const float s1 = t1[j] * inv_sqrt_d; sc1[sk + j] = s1; if (s1 > smax1) smax1 = s1;
                        const float s2 = t2[j] * inv_sqrt_d; sc2[sk + j] = s2; if (s2 > smax2) smax2 = s2;
                        const float s3 = t3[j] * inv_sqrt_d; sc3[sk + j] = s3; if (s3 > smax3) smax3 = s3;
                    }
                }
            }

            for (; sk < len; ++sk) {
                const float16_t *kv = k_grp + static_cast<size_t>(sk) * HD;
                float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
                uint32_t d = 0u;
                for (; d + 8u <= HD; d += 8u) {
                    const float16x8_t kv8 = vld1q_f16(kv + d);
                    const float16x8_t q0  = vld1q_f16(qv0 + d);
                    const float16x8_t q1  = vld1q_f16(qv1 + d);
                    const float16x8_t q2  = vld1q_f16(qv2 + d);
                    const float16x8_t q3  = vld1q_f16(qv3 + d);
                    acc0 = vfmlalq_low_f16(acc0, q0, kv8); acc0 = vfmlalq_high_f16(acc0, q0, kv8);
                    acc1 = vfmlalq_low_f16(acc1, q1, kv8); acc1 = vfmlalq_high_f16(acc1, q1, kv8);
                    acc2 = vfmlalq_low_f16(acc2, q2, kv8); acc2 = vfmlalq_high_f16(acc2, q2, kv8);
                    acc3 = vfmlalq_low_f16(acc3, q3, kv8); acc3 = vfmlalq_high_f16(acc3, q3, kv8);
                }
                const float32x4_t p01 = vpaddq_f32(acc0, acc1);
                const float32x4_t p23 = vpaddq_f32(acc2, acc3);
                const float32x4_t d4  = vpaddq_f32(p01, p23);
                float d0 = vgetq_lane_f32(d4, 0), d1 = vgetq_lane_f32(d4, 1);
                float d2 = vgetq_lane_f32(d4, 2), d3 = vgetq_lane_f32(d4, 3);
                for (; d < HD; ++d) {
                    const float fk = static_cast<float>(kv[d]);
                    d0 += static_cast<float>(qv0[d]) * fk;
                    d1 += static_cast<float>(qv1[d]) * fk;
                    d2 += static_cast<float>(qv2[d]) * fk;
                    d3 += static_cast<float>(qv3[d]) * fk;
                }
                d0 *= inv_sqrt_d; d1 *= inv_sqrt_d; d2 *= inv_sqrt_d; d3 *= inv_sqrt_d;
                sc0[sk] = d0; if (d0 > smax0) smax0 = d0;
                sc1[sk] = d1; if (d1 > smax1) smax1 = d1;
                sc2[sk] = d2; if (d2 > smax2) smax2 = d2;
                sc3[sk] = d3; if (d3 > smax3) smax3 = d3;
            }

            auto softmax_inplace = [&](float *sc, float smax) {
                const float32x4_t vmax = vdupq_n_f32(smax);
                float32x4_t vsum = vdupq_n_f32(0.0f);
                uint32_t j = 0u;
                for (; j + 4u <= len; j += 4u) {
                    const float32x4_t e = fast_expf_neon_v4(vsubq_f32(vld1q_f32(sc + j), vmax));
                    vst1q_f32(sc + j, e);
                    vsum = vaddq_f32(vsum, e);
                }
                float sum = vaddvq_f32(vsum);
                for (; j < len; ++j) {
                    const float e = fast_expf_scalar(sc[j] - smax);
                    sc[j] = e;
                    sum += e;
                }
                const float inv_s = 1.0f / std::max(sum, 1e-30f);
                const float32x4_t vinv = vdupq_n_f32(inv_s);
                j = 0u;
                for (; j + 4u <= len; j += 4u) {
                    vst1q_f32(sc + j, vmulq_f32(vld1q_f32(sc + j), vinv));
                }
                for (; j < len; ++j) sc[j] *= inv_s;
            };
            softmax_inplace(sc0, smax0);
            softmax_inplace(sc1, smax1);
            softmax_inplace(sc2, smax2);
            softmax_inplace(sc3, smax3);

            float *ov0 = attn_out + (static_cast<size_t>(sq) * NH + h_base + g0 + 0u) * HD;
            float *ov1 = attn_out + (static_cast<size_t>(sq) * NH + h_base + g0 + 1u) * HD;
            float *ov2 = attn_out + (static_cast<size_t>(sq) * NH + h_base + g0 + 2u) * HD;
            float *ov3 = attn_out + (static_cast<size_t>(sq) * NH + h_base + g0 + 3u) * HD;

            uint32_t d = 0u;
            for (; d + 16u <= HD; d += 16u) {
                float32x4_t o0_0 = vdupq_n_f32(0.0f), o0_1 = vdupq_n_f32(0.0f), o0_2 = vdupq_n_f32(0.0f), o0_3 = vdupq_n_f32(0.0f);
                float32x4_t o1_0 = vdupq_n_f32(0.0f), o1_1 = vdupq_n_f32(0.0f), o1_2 = vdupq_n_f32(0.0f), o1_3 = vdupq_n_f32(0.0f);
                float32x4_t o2_0 = vdupq_n_f32(0.0f), o2_1 = vdupq_n_f32(0.0f), o2_2 = vdupq_n_f32(0.0f), o2_3 = vdupq_n_f32(0.0f);
                float32x4_t o3_0 = vdupq_n_f32(0.0f), o3_1 = vdupq_n_f32(0.0f), o3_2 = vdupq_n_f32(0.0f), o3_3 = vdupq_n_f32(0.0f);
                for (uint32_t j = 0u; j < len; ++j) {
                    const float16_t *vv = v_grp + static_cast<size_t>(j) * HD + d;
                    const float16x8_t va = vld1q_f16(vv + 0u);
                    const float16x8_t vb = vld1q_f16(vv + 8u);
                    const float16x8_t p0 = vdupq_n_f16(static_cast<float16_t>(sc0[j]));
                    const float16x8_t p1 = vdupq_n_f16(static_cast<float16_t>(sc1[j]));
                    const float16x8_t p2 = vdupq_n_f16(static_cast<float16_t>(sc2[j]));
                    const float16x8_t p3 = vdupq_n_f16(static_cast<float16_t>(sc3[j]));
                    o0_0 = vfmlalq_low_f16(o0_0, va, p0); o0_1 = vfmlalq_high_f16(o0_1, va, p0);
                    o0_2 = vfmlalq_low_f16(o0_2, vb, p0); o0_3 = vfmlalq_high_f16(o0_3, vb, p0);
                    o1_0 = vfmlalq_low_f16(o1_0, va, p1); o1_1 = vfmlalq_high_f16(o1_1, va, p1);
                    o1_2 = vfmlalq_low_f16(o1_2, vb, p1); o1_3 = vfmlalq_high_f16(o1_3, vb, p1);
                    o2_0 = vfmlalq_low_f16(o2_0, va, p2); o2_1 = vfmlalq_high_f16(o2_1, va, p2);
                    o2_2 = vfmlalq_low_f16(o2_2, vb, p2); o2_3 = vfmlalq_high_f16(o2_3, vb, p2);
                    o3_0 = vfmlalq_low_f16(o3_0, va, p3); o3_1 = vfmlalq_high_f16(o3_1, va, p3);
                    o3_2 = vfmlalq_low_f16(o3_2, vb, p3); o3_3 = vfmlalq_high_f16(o3_3, vb, p3);
                }
                vst1q_f32(ov0 + d +  0u, o0_0); vst1q_f32(ov0 + d +  4u, o0_1);
                vst1q_f32(ov0 + d +  8u, o0_2); vst1q_f32(ov0 + d + 12u, o0_3);
                vst1q_f32(ov1 + d +  0u, o1_0); vst1q_f32(ov1 + d +  4u, o1_1);
                vst1q_f32(ov1 + d +  8u, o1_2); vst1q_f32(ov1 + d + 12u, o1_3);
                vst1q_f32(ov2 + d +  0u, o2_0); vst1q_f32(ov2 + d +  4u, o2_1);
                vst1q_f32(ov2 + d +  8u, o2_2); vst1q_f32(ov2 + d + 12u, o2_3);
                vst1q_f32(ov3 + d +  0u, o3_0); vst1q_f32(ov3 + d +  4u, o3_1);
                vst1q_f32(ov3 + d +  8u, o3_2); vst1q_f32(ov3 + d + 12u, o3_3);
            }
            for (; d < HD; ++d) {
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                for (uint32_t j = 0u; j < len; ++j) {
                    const float fv = static_cast<float>(v_grp[static_cast<size_t>(j) * HD + d]);
                    r0 += sc0[j] * fv; r1 += sc1[j] * fv; r2 += sc2[j] * fv; r3 += sc3[j] * fv;
                }
                ov0[d] = r0; ov1[d] = r1; ov2[d] = r2; ov3[d] = r3;
            }
        }
    }

    for (uint32_t g = g0; g < gqa; ++g) {
        float *sc = use_stack ? stack_scores[0] : ext_scores_scratch;
        const float16_t *qh = q_grp + static_cast<size_t>(g) * S * HD;
        for (uint32_t sq = 0u; sq < S; ++sq) {
            const float16_t *qv = qh + static_cast<size_t>(sq) * HD;
            float smax = -1e30f;
            const uint32_t len = sq + 1u;
            for (uint32_t j = 0u; j < len; ++j) {
                const float16_t *kv = k_grp + static_cast<size_t>(j) * HD;
                float32x4_t acc = vdupq_n_f32(0.0f);
                uint32_t d = 0u;
                for (; d + 8u <= HD; d += 8u) {
                    const float16x8_t q8 = vld1q_f16(qv + d);
                    const float16x8_t k8 = vld1q_f16(kv + d);
                    acc = vfmlalq_low_f16(acc, q8, k8);
                    acc = vfmlalq_high_f16(acc, q8, k8);
                }
                float dot = vaddvq_f32(acc);
                for (; d < HD; ++d) dot += static_cast<float>(qv[d]) * static_cast<float>(kv[d]);
                dot *= inv_sqrt_d;
                sc[j] = dot;
                if (dot > smax) smax = dot;
            }
            float sum = 0.0f;
            for (uint32_t j = 0u; j < len; ++j) {
                const float e = fast_expf_scalar(sc[j] - smax);
                sc[j] = e;
                sum += e;
            }
            const float inv_s = 1.0f / std::max(sum, 1e-30f);
            for (uint32_t j = 0u; j < len; ++j) sc[j] *= inv_s;
            float *ov = attn_out + (static_cast<size_t>(sq) * NH + h_base + g) * HD;
            std::memset(ov, 0, static_cast<size_t>(HD) * sizeof(float));
            for (uint32_t j = 0u; j < len; ++j) {
                const float p = sc[j];
                const float16_t *vv = v_grp + static_cast<size_t>(j) * HD;
                for (uint32_t d = 0u; d < HD; ++d) ov[d] += p * static_cast<float>(vv[d]);
            }
        }
    }
}
#endif

inline void run_gqa_group_blocked_f32(const float *q_grp, const float *k_grp, const float *v_grp,
                                      float *attn_out, uint32_t S, uint32_t NH, uint32_t HD,
                                      uint32_t h_base, uint32_t gqa, float inv_sqrt_d,
                                      float *ext_scores_scratch = nullptr) {
    alignas(64) float stack_scores[4][256];
    const bool use_stack = (S <= 256u);

    uint32_t g0 = 0u;
    for (; g0 + 4u <= gqa; g0 += 4u) {
        float *sc0 = use_stack ? stack_scores[0] : (ext_scores_scratch + static_cast<size_t>(0u) * S);
        float *sc1 = use_stack ? stack_scores[1] : (ext_scores_scratch + static_cast<size_t>(1u) * S);
        float *sc2 = use_stack ? stack_scores[2] : (ext_scores_scratch + static_cast<size_t>(2u) * S);
        float *sc3 = use_stack ? stack_scores[3] : (ext_scores_scratch + static_cast<size_t>(3u) * S);

        const float *qh0 = q_grp + static_cast<size_t>(g0 + 0u) * S * HD;
        const float *qh1 = q_grp + static_cast<size_t>(g0 + 1u) * S * HD;
        const float *qh2 = q_grp + static_cast<size_t>(g0 + 2u) * S * HD;
        const float *qh3 = q_grp + static_cast<size_t>(g0 + 3u) * S * HD;

        for (uint32_t sq = 0u; sq < S; ++sq) {
            const float *qv0 = qh0 + static_cast<size_t>(sq) * HD;
            const float *qv1 = qh1 + static_cast<size_t>(sq) * HD;
            const float *qv2 = qh2 + static_cast<size_t>(sq) * HD;
            const float *qv3 = qh3 + static_cast<size_t>(sq) * HD;

            float smax0 = -1e30f, smax1 = -1e30f, smax2 = -1e30f, smax3 = -1e30f;

            for (uint32_t sk = 0u; sk <= sq; ++sk) {
                const float *kv = k_grp + static_cast<size_t>(sk) * HD;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint32_t d = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                float32x4_t acc0a = vdupq_n_f32(0.0f), acc0b = vdupq_n_f32(0.0f);
                float32x4_t acc1a = vdupq_n_f32(0.0f), acc1b = vdupq_n_f32(0.0f);
                float32x4_t acc2a = vdupq_n_f32(0.0f), acc2b = vdupq_n_f32(0.0f);
                float32x4_t acc3a = vdupq_n_f32(0.0f), acc3b = vdupq_n_f32(0.0f);
                for (; d + 8u <= HD; d += 8u) {
                    const float32x4_t ka = vld1q_f32(kv + d + 0u);
                    const float32x4_t kb = vld1q_f32(kv + d + 4u);
                    acc0a = vfmaq_f32(acc0a, vld1q_f32(qv0 + d + 0u), ka);
                    acc0b = vfmaq_f32(acc0b, vld1q_f32(qv0 + d + 4u), kb);
                    acc1a = vfmaq_f32(acc1a, vld1q_f32(qv1 + d + 0u), ka);
                    acc1b = vfmaq_f32(acc1b, vld1q_f32(qv1 + d + 4u), kb);
                    acc2a = vfmaq_f32(acc2a, vld1q_f32(qv2 + d + 0u), ka);
                    acc2b = vfmaq_f32(acc2b, vld1q_f32(qv2 + d + 4u), kb);
                    acc3a = vfmaq_f32(acc3a, vld1q_f32(qv3 + d + 0u), ka);
                    acc3b = vfmaq_f32(acc3b, vld1q_f32(qv3 + d + 4u), kb);
                }
                const float32x4_t p01 = vpaddq_f32(vaddq_f32(acc0a, acc0b), vaddq_f32(acc1a, acc1b));
                const float32x4_t p23 = vpaddq_f32(vaddq_f32(acc2a, acc2b), vaddq_f32(acc3a, acc3b));
                const float32x4_t d4  = vpaddq_f32(p01, p23);
                d0 = vgetq_lane_f32(d4, 0);
                d1 = vgetq_lane_f32(d4, 1);
                d2 = vgetq_lane_f32(d4, 2);
                d3 = vgetq_lane_f32(d4, 3);
#endif
                for (; d < HD; ++d) {
                    const float k = kv[d];
                    d0 += qv0[d] * k; d1 += qv1[d] * k; d2 += qv2[d] * k; d3 += qv3[d] * k;
                }
                d0 *= inv_sqrt_d; d1 *= inv_sqrt_d; d2 *= inv_sqrt_d; d3 *= inv_sqrt_d;
                sc0[sk] = d0; if (d0 > smax0) smax0 = d0;
                sc1[sk] = d1; if (d1 > smax1) smax1 = d1;
                sc2[sk] = d2; if (d2 > smax2) smax2 = d2;
                sc3[sk] = d3; if (d3 > smax3) smax3 = d3;
            }

            const uint32_t len = sq + 1u;
            auto softmax_inplace = [&](float *sc, float smax) {
                float sum = 0.0f;
                uint32_t sk = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float32x4_t vmax = vdupq_n_f32(smax);
                float32x4_t vsum = vdupq_n_f32(0.0f);
                for (; sk + 4u <= len; sk += 4u) {
                    const float32x4_t e = fast_expf_neon_v4(vsubq_f32(vld1q_f32(sc + sk), vmax));
                    vst1q_f32(sc + sk, e);
                    vsum = vaddq_f32(vsum, e);
                }
                sum = vaddvq_f32(vsum);
#endif
                for (; sk < len; ++sk) {
                    const float e = fast_expf_scalar(sc[sk] - smax);
                    sc[sk] = e;
                    sum += e;
                }
                const float inv_s = 1.0f / std::max(sum, 1e-30f);
                sk = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float32x4_t vinv = vdupq_n_f32(inv_s);
                for (; sk + 4u <= len; sk += 4u) {
                    vst1q_f32(sc + sk, vmulq_f32(vld1q_f32(sc + sk), vinv));
                }
#endif
                for (; sk < len; ++sk) sc[sk] *= inv_s;
            };
            softmax_inplace(sc0, smax0);
            softmax_inplace(sc1, smax1);
            softmax_inplace(sc2, smax2);
            softmax_inplace(sc3, smax3);

            float *ov0 = attn_out + (static_cast<size_t>(sq) * NH + h_base + g0 + 0u) * HD;
            float *ov1 = attn_out + (static_cast<size_t>(sq) * NH + h_base + g0 + 1u) * HD;
            float *ov2 = attn_out + (static_cast<size_t>(sq) * NH + h_base + g0 + 2u) * HD;
            float *ov3 = attn_out + (static_cast<size_t>(sq) * NH + h_base + g0 + 3u) * HD;

            uint32_t d = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
            for (; d + 8u <= HD; d += 8u) {
                float32x4_t o0a = vdupq_n_f32(0.0f), o0b = vdupq_n_f32(0.0f);
                float32x4_t o1a = vdupq_n_f32(0.0f), o1b = vdupq_n_f32(0.0f);
                float32x4_t o2a = vdupq_n_f32(0.0f), o2b = vdupq_n_f32(0.0f);
                float32x4_t o3a = vdupq_n_f32(0.0f), o3b = vdupq_n_f32(0.0f);
                for (uint32_t sk = 0u; sk < len; ++sk) {
                    const float *vv = v_grp + static_cast<size_t>(sk) * HD + d;
                    const float32x4_t va = vld1q_f32(vv + 0u);
                    const float32x4_t vb = vld1q_f32(vv + 4u);
                    const float32x4_t p0 = vdupq_n_f32(sc0[sk]);
                    const float32x4_t p1 = vdupq_n_f32(sc1[sk]);
                    const float32x4_t p2 = vdupq_n_f32(sc2[sk]);
                    const float32x4_t p3 = vdupq_n_f32(sc3[sk]);
                    o0a = vfmaq_f32(o0a, p0, va); o0b = vfmaq_f32(o0b, p0, vb);
                    o1a = vfmaq_f32(o1a, p1, va); o1b = vfmaq_f32(o1b, p1, vb);
                    o2a = vfmaq_f32(o2a, p2, va); o2b = vfmaq_f32(o2b, p2, vb);
                    o3a = vfmaq_f32(o3a, p3, va); o3b = vfmaq_f32(o3b, p3, vb);
                }
                vst1q_f32(ov0 + d + 0u, o0a); vst1q_f32(ov0 + d + 4u, o0b);
                vst1q_f32(ov1 + d + 0u, o1a); vst1q_f32(ov1 + d + 4u, o1b);
                vst1q_f32(ov2 + d + 0u, o2a); vst1q_f32(ov2 + d + 4u, o2b);
                vst1q_f32(ov3 + d + 0u, o3a); vst1q_f32(ov3 + d + 4u, o3b);
            }
#endif
            for (; d < HD; ++d) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t sk = 0u; sk < len; ++sk) {
                    const float v = v_grp[static_cast<size_t>(sk) * HD + d];
                    a0 += sc0[sk] * v; a1 += sc1[sk] * v; a2 += sc2[sk] * v; a3 += sc3[sk] * v;
                }
                ov0[d] = a0; ov1[d] = a1; ov2[d] = a2; ov3[d] = a3;
            }
        }
    }

    for (uint32_t g = g0; g < gqa; ++g) {
        float *sc = use_stack ? stack_scores[0] : ext_scores_scratch;
        const float *qh = q_grp + static_cast<size_t>(g) * S * HD;
        for (uint32_t sq = 0u; sq < S; ++sq) {
            const float *qv = qh + static_cast<size_t>(sq) * HD;
            float smax = -1e30f;
            for (uint32_t sk = 0u; sk <= sq; ++sk) {
                const float *kv = k_grp + static_cast<size_t>(sk) * HD;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < HD; ++d) dot += qv[d] * kv[d];
                dot *= inv_sqrt_d;
                sc[sk] = dot;
                if (dot > smax) smax = dot;
            }
            const uint32_t len = sq + 1u;
            float sum = 0.0f;
            for (uint32_t sk = 0u; sk < len; ++sk) {
                const float e = fast_expf_scalar(sc[sk] - smax);
                sc[sk] = e;
                sum += e;
            }
            const float inv_s = 1.0f / std::max(sum, 1e-30f);
            for (uint32_t sk = 0u; sk < len; ++sk) sc[sk] *= inv_s;
            float *ov = attn_out + (static_cast<size_t>(sq) * NH + h_base + g) * HD;
            std::memset(ov, 0, static_cast<size_t>(HD) * sizeof(float));
            for (uint32_t sk = 0u; sk < len; ++sk) {
                const float p = sc[sk];
                const float *vv = v_grp + static_cast<size_t>(sk) * HD;
                for (uint32_t d = 0u; d < HD; ++d) ov[d] += p * vv[d];
            }
        }
    }
}

inline void te_fused_qknorm_rope_gqa_to_dma_f32(
    const float *q_dma, const float *k_dma, const float *v_dma,
    const float *q_norm_w, const float *k_norm_w,
    const float *rope_cos, const float *rope_sin,
    float *q_hm_scratch, float *k_hm_scratch, float *v_hm_scratch,
    float *ext_scores_pool,
    float *attn_dma_out,
    uint32_t S, uint32_t M_exec, uint32_t NH, uint32_t NKV, uint32_t HD, float eps
) {
    const uint32_t GQA = NH / NKV;
    const uint32_t half_hd = HD >> 1;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));
    const uint32_t nth = std::min<uint32_t>(TeCpuPool::instance().num_threads(), std::max<uint32_t>(1u, NKV));

    TeCpuPool::instance().parallel_run_fast(nth, [&](uint32_t tid, uint32_t eff) {
        const uint32_t kv0 = (NKV * tid) / eff;
        const uint32_t kv1 = (NKV * (tid + 1u)) / eff;
        float *my_ext_sc = ext_scores_pool ? (ext_scores_pool + static_cast<size_t>(tid) * 4u * S) : nullptr;

        for (uint32_t kvh = kv0; kvh < kv1; ++kvh) {
            const uint32_t h_base = kvh * GQA;
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && defined(__ARM_FEATURE_FP16_FML)
            float16_t *k_grp_h = reinterpret_cast<float16_t *>(k_hm_scratch + static_cast<size_t>(kvh) * S * HD);
            float16_t *v_grp_h = reinterpret_cast<float16_t *>(v_hm_scratch + static_cast<size_t>(kvh) * S * HD);
            float16_t *q_grp_h = reinterpret_cast<float16_t *>(q_hm_scratch + static_cast<size_t>(h_base) * S * HD);

            for (uint32_t s = 0u; s < S; ++s) {
                const float *cs = rope_cos + static_cast<size_t>(s) * half_hd;
                const float *sn = rope_sin + static_cast<size_t>(s) * half_hd;
                const float *k_src = k_dma + (static_cast<size_t>(s) * NKV + kvh) * HD;
                const float *v_src = v_dma + (static_cast<size_t>(s) * NKV + kvh) * HD;
                fused_rmsnorm_rope_copy_vec_f16(k_src, k_norm_w, cs, sn,
                                                k_grp_h + static_cast<size_t>(s) * HD, HD, eps);
                convert_f32_to_f16_vec(v_src, v_grp_h + static_cast<size_t>(s) * HD, HD);
                for (uint32_t g = 0u; g < GQA; ++g) {
                    const float *q_src = q_dma + (static_cast<size_t>(s) * NH + h_base + g) * HD;
                    float16_t   *q_dst = q_grp_h + (static_cast<size_t>(g) * S + s) * HD;
                    fused_rmsnorm_rope_copy_vec_f16(q_src, q_norm_w, cs, sn, q_dst, HD, eps);
                }
            }

            run_gqa_group_blocked_f16(q_grp_h, k_grp_h, v_grp_h, attn_dma_out,
                                      S, NH, HD, h_base, GQA, inv_sqrt_d, my_ext_sc);
#else
            float *k_grp = k_hm_scratch + static_cast<size_t>(kvh) * S * HD;
            float *v_grp = v_hm_scratch + static_cast<size_t>(kvh) * S * HD;
            float *q_grp = q_hm_scratch + static_cast<size_t>(h_base) * S * HD;

            for (uint32_t s = 0u; s < S; ++s) {
                const float *cs = rope_cos + static_cast<size_t>(s) * half_hd;
                const float *sn = rope_sin + static_cast<size_t>(s) * half_hd;
                const float *k_src = k_dma + (static_cast<size_t>(s) * NKV + kvh) * HD;
                const float *v_src = v_dma + (static_cast<size_t>(s) * NKV + kvh) * HD;
                fused_rmsnorm_rope_copy_vec(k_src, k_norm_w, cs, sn,
                                            k_grp + static_cast<size_t>(s) * HD, HD, eps);
                std::memcpy(v_grp + static_cast<size_t>(s) * HD, v_src, static_cast<size_t>(HD) * sizeof(float));
                for (uint32_t g = 0u; g < GQA; ++g) {
                    const float *q_src = q_dma + (static_cast<size_t>(s) * NH + h_base + g) * HD;
                    float       *q_dst = q_grp + (static_cast<size_t>(g) * S + s) * HD;
                    fused_rmsnorm_rope_copy_vec(q_src, q_norm_w, cs, sn, q_dst, HD, eps);
                }
            }

            run_gqa_group_blocked_f32(q_grp, k_grp, v_grp, attn_dma_out,
                                      S, NH, HD, h_base, GQA, inv_sqrt_d, my_ext_sc);
#endif
        }
    });

    if (M_exec > S) {
        std::memset(attn_dma_out + static_cast<size_t>(S) * NH * HD, 0,
                    static_cast<size_t>(M_exec - S) * NH * HD * sizeof(float));
    }
}

class TePromptLruCache {
public:
    explicit TePromptLruCache(size_t max_entries = 64u)
        : max_entries_(std::max<size_t>(1u, max_entries)) {}

    bool lookup(const std::string &key, std::vector<float> &hidden_out, uint32_t *seq_len_out = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) {
            ++misses_;
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        hidden_out = it->second->hidden;
        if (seq_len_out) *seq_len_out = it->second->seq_len;
        ++hits_;
        return true;
    }

    bool contains(const std::string &key) const {
        std::lock_guard<std::mutex> lk(mu_);
        return map_.find(key) != map_.end();
    }

    void insert(const std::string &key, uint32_t seq_len, const std::vector<float> &hidden) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            it->second->seq_len = seq_len;
            it->second->hidden  = hidden;
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        while (lru_.size() >= max_entries_) {
            map_.erase(lru_.back().key);
            lru_.pop_back();
        }
        lru_.push_front(Entry{key, seq_len, hidden});
        map_[key] = lru_.begin();
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        map_.clear();
        lru_.clear();
    }

    uint64_t hits() const     { std::lock_guard<std::mutex> lk(mu_); return hits_; }
    uint64_t misses() const   { std::lock_guard<std::mutex> lk(mu_); return misses_; }
    size_t   size() const     { std::lock_guard<std::mutex> lk(mu_); return lru_.size(); }
    size_t   capacity() const { return max_entries_; }

private:
    struct Entry {
        std::string        key;
        uint32_t           seq_len = 0u;
        std::vector<float> hidden;
    };
    size_t                                                      max_entries_;
    mutable std::mutex                                          mu_;
    std::list<Entry>                                            lru_;
    std::unordered_map<std::string, std::list<Entry>::iterator> map_;
    uint64_t                                                    hits_   = 0u;
    uint64_t                                                    misses_ = 0u;
};

class RamLayerBuffer {
public:
    RamLayerBuffer() = default;
    ~RamLayerBuffer() { release(); }

    RamLayerBuffer(const RamLayerBuffer &) = delete;
    RamLayerBuffer &operator=(const RamLayerBuffer &) = delete;

    RamLayerBuffer(RamLayerBuffer &&o) noexcept
        : ptr_(o.ptr_), size_(o.size_), mmap_backed_(o.mmap_backed_) {
        o.ptr_ = nullptr;
        o.size_ = 0u;
        o.mmap_backed_ = false;
    }

    RamLayerBuffer &operator=(RamLayerBuffer &&o) noexcept {
        if (this != &o) {
            release();
            ptr_ = o.ptr_;
            size_ = o.size_;
            mmap_backed_ = o.mmap_backed_;
            o.ptr_ = nullptr;
            o.size_ = 0u;
            o.mmap_backed_ = false;
        }
        return *this;
    }

    bool alloc(size_t bytes) {
        release();
        if (bytes == 0u) return false;
#if !defined(_WIN32)
        const long pg = ::sysconf(_SC_PAGESIZE);
        const size_t pgsz = (pg > 0) ? static_cast<size_t>(pg) : 4096u;
        const size_t sz   = (bytes + pgsz - 1u) & ~(pgsz - 1u);
        void *p = ::mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            ptr_         = static_cast<uint8_t *>(p);
            size_        = sz;
            mmap_backed_ = true;
            return true;
        }
#endif
        ptr_ = new (std::nothrow) uint8_t[bytes];
        if (!ptr_) return false;
        size_        = bytes;
        mmap_backed_ = false;
        return true;
    }

    void release() {
        if (!ptr_) return;
#if !defined(_WIN32)
        if (mmap_backed_) {
            (void)::munmap(ptr_, size_);
        } else {
            delete[] ptr_;
        }
#else
        delete[] ptr_;
#endif
        ptr_         = nullptr;
        size_        = 0u;
        mmap_backed_ = false;
    }

    uint8_t *ptr() const   { return ptr_; }
    size_t   size() const  { return size_; }
    bool     valid() const { return ptr_ != nullptr && size_ > 0u; }

private:
    uint8_t *ptr_         = nullptr;
    size_t   size_        = 0u;
    bool     mmap_backed_ = false;
};

}

struct TeVaBudgetConfig {
    static constexpr double kCdspHardLimitMib = 3082.24;
    static constexpr double kV81SafeTargetMib = 2560.00;

    double   dit_weights_mib       = 1324.32;
    double   dit_workspace_mib     = 537.50;
    double   fastrpc_overhead_mib  = 32.00;
    double   va_ceiling_mib        = kV81SafeTargetMib;
    double   safety_margin_mib     = 64.00;
    uint32_t max_pin_layers        = 4u;
    uint32_t num_stream_slots      = 2u;
};

struct TeVaBudgetReport {
    double   dit_weights_mib       = 0.0;
    double   dit_workspace_mib     = 0.0;
    double   fastrpc_overhead_mib  = 0.0;
    double   non_te_base_mib       = 0.0;
    double   layer_arena_mib       = 0.0;
    uint32_t pinned_layers         = 0u;
    uint32_t stream_slots          = 2u;
    double   te_pinned_mib         = 0.0;
    double   te_stream_mib         = 0.0;
    double   te_act_pool_mib       = 0.0;
    double   te_total_mib          = 0.0;
    double   total_v81_va_mib      = 0.0;
    double   total_v81_va_gib      = 0.0;
    double   headroom_to_2p5g_mib  = 0.0;
    double   headroom_to_3p01g_mib = 0.0;
    bool     within_2p5g_target    = false;
    bool     within_3p01g_hard     = false;
};

inline TeVaBudgetReport plan_v81_te_va_budget(const TeVaBudgetConfig &vcfg,
                                              uint32_t total_te_layers,
                                              double layer_arena_mib,
                                              double act_and_meta_mib) {
    TeVaBudgetReport r{};
    r.dit_weights_mib      = vcfg.dit_weights_mib;
    r.dit_workspace_mib    = vcfg.dit_workspace_mib;
    r.fastrpc_overhead_mib = vcfg.fastrpc_overhead_mib;
    r.non_te_base_mib      = vcfg.dit_weights_mib + vcfg.dit_workspace_mib + vcfg.fastrpc_overhead_mib;
    r.layer_arena_mib      = layer_arena_mib;
    r.stream_slots         = std::max<uint32_t>(2u, vcfg.num_stream_slots);
    r.te_act_pool_mib      = act_and_meta_mib;
    r.te_stream_mib        = static_cast<double>(r.stream_slots) * layer_arena_mib;

    const double usable_ceiling = std::max(0.0, vcfg.va_ceiling_mib - vcfg.safety_margin_mib);
    const double avail_for_pin  = usable_ceiling - (r.non_te_base_mib + r.te_stream_mib + r.te_act_pool_mib);
    uint32_t pin = 0u;
    if (layer_arena_mib > 0.0 && avail_for_pin >= layer_arena_mib) {
        pin = static_cast<uint32_t>(avail_for_pin / layer_arena_mib);
    }
    if (pin > vcfg.max_pin_layers) pin = vcfg.max_pin_layers;
    if (pin > total_te_layers)     pin = total_te_layers;
    if (pin == total_te_layers && total_te_layers > 0u) {
        r.stream_slots  = 0u;
        r.te_stream_mib = 0.0;
    }

    r.pinned_layers         = pin;
    r.te_pinned_mib         = static_cast<double>(pin) * layer_arena_mib;
    r.te_total_mib          = r.te_pinned_mib + r.te_stream_mib + r.te_act_pool_mib;
    r.total_v81_va_mib      = r.non_te_base_mib + r.te_total_mib;
    r.total_v81_va_gib      = r.total_v81_va_mib / 1024.0;
    r.headroom_to_2p5g_mib  = TeVaBudgetConfig::kV81SafeTargetMib - r.total_v81_va_mib;
    r.headroom_to_3p01g_mib = TeVaBudgetConfig::kCdspHardLimitMib - r.total_v81_va_mib;
    r.within_2p5g_target    = (r.total_v81_va_mib < TeVaBudgetConfig::kV81SafeTargetMib);
    r.within_3p01g_hard     = (r.total_v81_va_mib < TeVaBudgetConfig::kCdspHardLimitMib);
    return r;
}

struct TeV81Config {
    uint32_t        num_hidden_layers   = 39u;
    uint32_t        packed_layers       = 38u;
    uint32_t        vocab_size          = 151936u;
    uint32_t        hidden_size         = 2560u;
    uint32_t        intermediate_size   = 9728u;
    uint32_t        num_attention_heads = 32u;
    uint32_t        num_key_value_heads = 8u;
    uint32_t        head_dim            = 128u;
    float           rms_norm_eps        = 1e-6f;
    float           rope_theta          = 1000000.0f;
    int32_t         output_layer_idx    = -2;
    bool            layer_norm_hidden   = false;
    hf_policy_fmt_t linear_policy       = HF_POLICY_KH32_I8PC_FOLD;
    std::string     te_format_name      = "KH32_I8";
    bool            is_raw_bf16_or_f32  = false;

    uint32_t q_dim() const  { return num_attention_heads * head_dim; }
    uint32_t kv_dim() const { return num_key_value_heads * head_dim; }

    uint32_t target_layer_index() const {
        if (output_layer_idx < 0) {
            int32_t idx = static_cast<int32_t>(num_hidden_layers) + output_layer_idx;
            if (idx < 0) idx = 0;
            return static_cast<uint32_t>(idx);
        }
        return std::min(static_cast<uint32_t>(output_layer_idx),
                        num_hidden_layers > 0u ? (num_hidden_layers - 1u) : 0u);
    }
};

struct TeV81RunOptions {
    uint32_t pad_m_align                    = 1u;
    bool     exact_seq_m_exec               = true;
    bool     dual_act_w8a8x2                = false;
    bool     enable_swapacc                 = true;
    bool     cpu_swiglu                     = false;
    bool     fused_mlp_op23                 = true;
    bool     async_prefetch                 = true;
    bool     use_cache                      = true;
    bool     pin_prime_core                 = true;
    uint32_t willneed_ahead                 = 6u;
    bool     op23_overrides_legacy_cpu_swiglu = true;
};

struct TeV81EncodeStats {
    uint32_t seq_len              = 0u;
    uint32_t m_padded             = 0u;
    uint32_t layers_executed      = 0u;
    uint32_t pinned_layers_used   = 0u;
    uint32_t last_route_taken     = 0u;
    uint32_t arch_used            = 0u;
    bool     resident_mode        = false;
    bool     fused_mlp_active     = false;
    bool     cache_hit            = false;
    bool     b_static_stream_on   = false;
    bool     te_core_isolated     = false;
    uint32_t madv_dontneed_cnt    = 0u;
    uint64_t total_npu_ops        = 0u;
    uint64_t total_weight_bytes   = 0u;
    double   total_ms             = 0.0;
    double   bpe_ms               = 0.0;
    double   embed_ms             = 0.0;
    double   npu_gemm_dsp_ms      = 0.0;
    double   npu_gemm_wall_ms     = 0.0;
    double   npu_swiglu_dsp_ms    = 0.0;
    double   dsp_ms               = 0.0;
    double   rpc_overhead_ms      = 0.0;
    double   cpu_attn_norm_ms     = 0.0;
    double   cpu_attn_ms          = 0.0;
    double   stage_wait_ms        = 0.0;
    double   ufs_stage_ms         = 0.0;
    double   ram_stage_ms         = 0.0;
    uint32_t layers_cache_hit     = 0u;
    uint32_t layers_ram_cache_hit = 0u;
    uint32_t layers_os_cache_hit  = 0u;
    uint32_t layers_ufs_cold      = 0u;
    uint32_t ram_cache_layers_tot = 0u;
    double   ram_cache_mib        = 0.0;
    double   mem_avail_before_mib = 0.0;
    double   mem_avail_after_mib  = 0.0;
    uint32_t act_realloc_cnt      = 0u;
    double   dsp_mhz_mean         = 0.0;
    double   dsp_mhz_min          = 0.0;
    double   hmx_mhz_mean         = 0.0;
    double   hmx_mhz_min          = 0.0;
    uint32_t gemm_calls           = 0u;
    uint32_t rpc_calls            = 0u;
};

class V81TextEncoder {
public:
    static constexpr size_t kNumLinears          = 7u;
    static constexpr double kDefaultTeRamFloorMib = 1100.0;

    V81TextEncoder() = default;
    ~V81TextEncoder() { unload(); }

    double configured_ram_floor_mib() const { return static_cast<double>(ram_floor_kb_) / 1024.0; }

    V81TextEncoder(const V81TextEncoder &) = delete;
    V81TextEncoder &operator=(const V81TextEncoder &) = delete;

    bool load(HfHeteroBackend &backend,
              const std::string &safetensors_path,
              bool try_resident = false,
              int32_t override_output_layer_idx = -999,
              std::string *err_out = nullptr,
              const TeVaBudgetConfig *va_cfg_override = nullptr) {
        unload();
        backend_ = &backend;

        if (!st_.open(safetensors_path, err_out)) return false;
        if (!parse_config(override_output_layer_idx, err_out)) return false;

        const uint32_t target_idx = cfg_.target_layer_index();
        if (target_idx >= cfg_.packed_layers) {
            if (err_out) *err_out = "Target layer exceeds packed_layers in safetensors";
            return false;
        }

        embed_info_ = st_.find("model.embed_tokens.weight");
        if (!embed_info_ || embed_info_->shape.size() != 2u) {
            if (err_out) *err_out = "Missing model.embed_tokens.weight";
            return false;
        }

#if !defined(_WIN32)
        if (!st_.path().empty()) {
            read_fd_ = ::open(st_.path().c_str(), O_RDONLY);
        }
#endif

        const uint32_t n_layers = target_idx + 1u;
        const uint64_t data_base_file_off = 8ULL + st_.header_len();
        layers_.resize(n_layers);
        size_t max_layer_bytes = 0u;
        size_t sum_layer_bytes = 0u;
        size_t meta_cursor     = 0u;

        static const char *kLinNames[kNumLinears] = {
            ".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.o_proj",
            ".mlp.gate_proj", ".mlp.up_proj", ".mlp.down_proj",
        };
        const uint32_t out_dims[kNumLinears] = {
            cfg_.q_dim(), cfg_.kv_dim(), cfg_.kv_dim(), cfg_.hidden_size,
            cfg_.intermediate_size, cfg_.intermediate_size, cfg_.hidden_size
        };
        const uint32_t in_dims[kNumLinears] = {
            cfg_.hidden_size, cfg_.hidden_size, cfg_.hidden_size, cfg_.q_dim(),
            cfg_.hidden_size, cfg_.hidden_size, cfg_.intermediate_size
        };

        for (uint32_t i = 0u; i < n_layers; ++i) {
            const std::string p = "model.layers." + std::to_string(i);
            auto &L = layers_[i];
            if (!st_.read_tensor_f32(p + ".input_layernorm.weight", L.input_ln) ||
                !st_.read_tensor_f32(p + ".post_attention_layernorm.weight", L.post_attn_ln) ||
                !st_.read_tensor_f32(p + ".self_attn.q_norm.weight", L.q_norm) ||
                !st_.read_tensor_f32(p + ".self_attn.k_norm.weight", L.k_norm)) {
                if (err_out) *err_out = "Missing norm tensors in layer " + std::to_string(i);
                return false;
            }
            const size_t ln_bytes = static_cast<size_t>(cfg_.hidden_size) * sizeof(float);
            L.input_ln_off     = meta_cursor;
            meta_cursor        = align_up(meta_cursor + ln_bytes, 256u);
            L.post_attn_ln_off = meta_cursor;
            meta_cursor        = align_up(meta_cursor + ln_bytes, 256u);
            size_t cursor = 0u;
            uint64_t fmin = ~0ULL;
            uint64_t fmax = 0ULL;
            uint64_t fsum = 0ULL;
            for (size_t j = 0u; j < kNumLinears; ++j) {
                const std::string stem = p + kLinNames[j];
                auto &m = L.lin[j];
                m.out_f = out_dims[j];
                m.in_f  = in_dims[j];
                m.w     = st_.find(stem + ".weight");
                if (!m.w) {
                    if (err_out) *err_out = "Missing weight tensor: " + stem + ".weight";
                    return false;
                }
                m.scale = st_.find(stem + ".hf_scale");
                m.wsum  = st_.find(stem + ".hf_wsum");
                m.lut   = st_.find(stem + ".hf_lut");

                m.file_off   = data_base_file_off + m.w->begin_off;
                m.file_bytes = static_cast<size_t>(m.w->nbytes());
                if (m.file_off < fmin) fmin = m.file_off;
                if (m.file_off + m.file_bytes > fmax) fmax = m.file_off + m.file_bytes;
                fsum += static_cast<uint64_t>(m.file_bytes);

                m.w_off = cursor;
                m.w_bytes = cfg_.is_raw_bf16_or_f32
                                ? static_cast<size_t>(m.w->numel()) * sizeof(float)
                                : static_cast<size_t>(m.w->nbytes());
                cursor = align_up(cursor + m.w_bytes, 4096u);

                if (m.scale) {
                    m.scale_off   = meta_cursor;
                    m.scale_bytes = static_cast<size_t>(m.scale->nbytes());
                    meta_cursor   = align_up(meta_cursor + m.scale_bytes, 256u);
                }
                if (m.wsum) {
                    m.wsum_off   = meta_cursor;
                    m.wsum_bytes = static_cast<size_t>(m.wsum->nbytes());
                    meta_cursor  = align_up(meta_cursor + m.wsum_bytes, 256u);
                }
                if (m.lut) {
                    m.lut_off   = meta_cursor;
                    m.lut_bytes = static_cast<size_t>(m.lut->nbytes());
                    meta_cursor = align_up(meta_cursor + std::max<size_t>(m.lut_bytes, 256u), 256u);
                }
                L.sorted_lin_order[j] = static_cast<uint8_t>(j);
            }
            std::sort(L.sorted_lin_order.begin(), L.sorted_lin_order.end(), [&](uint8_t a, uint8_t b) {
                return L.lin[a].file_off < L.lin[b].file_off;
            });
            L.file_span_begin    = (fmin <= fmax) ? fmin : 0ULL;
            L.file_span_bytes    = (fmin <= fmax) ? (fmax - fmin) : 0ULL;
            L.file_span_compact  = (L.file_span_bytes >= fsum) && ((L.file_span_bytes - fsum) <= (2ULL * 1024ULL * 1024ULL));
            L.arena_bytes = cursor;
            if (cursor > max_layer_bytes) max_layer_bytes = cursor;
            sum_layer_bytes += cursor;
        }

        if (cfg_.layer_norm_hidden && st_.has("model.norm.weight")) {
            st_.read_tensor_f32("model.norm.weight", final_norm_);
        }

        max_layer_arena_bytes_    = max_layer_bytes;
        total_linear_arena_bytes_ = sum_layer_bytes;

        if (meta_cursor > 0u) {
            const size_t meta_alloc = align_up(meta_cursor, 4096u);
            if (!meta_arena_.alloc(*backend_, meta_alloc)) {
                if (err_out) *err_out = "Failed allocating permanent TE metadata DMA arena";
                unload();
                return false;
            }
            uint8_t *mbase = static_cast<uint8_t *>(meta_arena_.ptr());
            const size_t ln_bytes = static_cast<size_t>(cfg_.hidden_size) * sizeof(float);
            for (uint32_t i = 0u; i < n_layers; ++i) {
                std::memcpy(mbase + layers_[i].input_ln_off,     layers_[i].input_ln.data(),     ln_bytes);
                std::memcpy(mbase + layers_[i].post_attn_ln_off, layers_[i].post_attn_ln.data(), ln_bytes);
                for (size_t j = 0u; j < kNumLinears; ++j) {
                    const auto &m = layers_[i].lin[j];
                    if (m.scale) std::memcpy(mbase + m.scale_off, m.scale->data_ptr, m.scale_bytes);
                    if (m.wsum)  std::memcpy(mbase + m.wsum_off,  m.wsum->data_ptr,  m.wsum_bytes);
                    if (m.lut) {
                        std::memset(mbase + m.lut_off, 0, 256u);
                        std::memcpy(mbase + m.lut_off, m.lut->data_ptr, m.lut_bytes);
                    }
                }
            }
            meta_arena_.sync_to_device();
        }

        if (!ensure_act_buffers(40u)) {
            if (err_out) *err_out = "Failed pre-allocating persistent TE activation DMA buffers";
            unload();
            return false;
        }
        const size_t act_and_meta_bytes =
            meta_arena_.size() + act_x_.size() + act_x_res_.size() + act_q_.size() + act_k_.size() +
            act_v_.size() + act_attn_o_.size() + act_o_.size() + act_mlp_mid_.size();
        const double act_and_meta_mib = static_cast<double>(act_and_meta_bytes) / 1048576.0;
        const double layer_mib        = static_cast<double>(max_layer_arena_bytes_) / 1048576.0;

        TeVaBudgetConfig vcfg = va_cfg_override ? *va_cfg_override : TeVaBudgetConfig{};
        if (try_resident && !va_cfg_override) {
            vcfg.dit_weights_mib   = 0.0;
            vcfg.dit_workspace_mib = 0.0;
            vcfg.max_pin_layers    = n_layers;
        }
        if (const char *ep = std::getenv("HF_TE_PIN_LAYERS")) {
            if (ep[0] != '\0' && std::strcmp(ep, "auto") != 0 && std::strcmp(ep, "AUTO") != 0) {
                const int parsed = std::atoi(ep);
                if (parsed >= 0) {
                    vcfg.max_pin_layers = static_cast<uint32_t>(parsed);
                }
            }
        }
        if (const char *ec = std::getenv("HF_TE_VA_CAP_MIB")) {
            if (ec[0] != '\0') {
                const double parsed = std::atof(ec);
                if (parsed >= 2048.0 && parsed <= TeVaBudgetConfig::kCdspHardLimitMib) {
                    vcfg.va_ceiling_mib = parsed;
                }
            }
        }
        va_report_ = plan_v81_te_va_budget(vcfg, n_layers, layer_mib, act_and_meta_mib);

        staged_layer_[0] = UINT32_MAX;
        staged_layer_[1] = UINT32_MAX;

        pinned_slots_.clear();
        pinned_primed_ = false;
        is_resident_   = false;
        if (va_report_.pinned_layers > 0u) {
            pinned_slots_.resize(va_report_.pinned_layers);
            uint32_t ok_cnt = 0u;
            for (uint32_t i = 0u; i < va_report_.pinned_layers; ++i) {
                if (!pinned_slots_[i].alloc(*backend_, layers_[i].arena_bytes) ||
                    !copy_layer_subset_mmap(i, pinned_slots_[i], 0u, kNumLinears)) {
                    break;
                }
                pinned_slots_[i].sync_to_device();

                advise_layer_range(i, MADV_DONTNEED);
                fadvise_layer_dontneed(i);
                ++ok_cnt;
            }
            if (ok_cnt < va_report_.pinned_layers) {
                pinned_slots_.resize(ok_cnt);
            }
            va_report_.pinned_layers = static_cast<uint32_t>(pinned_slots_.size());
            va_report_.te_pinned_mib = static_cast<double>(va_report_.pinned_layers) * layer_mib;
            is_resident_ = (pinned_slots_.size() == n_layers);
        }

        ram_layers_.clear();
        ram_layer_ready_.clear();
        ram_cache_bytes_.store(0u, std::memory_order_relaxed);
        ram_cache_count_.store(0u, std::memory_order_relaxed);
        configure_ram_cache_policy(n_layers);

        if (!is_resident_) {
            bool want_uncached_slots = true;
            if (const char *eu = std::getenv("HF_TE_SLOT_UNCACHED")) {
                if (eu[0] != '\0') want_uncached_slots = (std::atoi(eu) != 0);
            }
            if (!stream_slots_[0].alloc(*backend_, max_layer_arena_bytes_, want_uncached_slots) ||
                !stream_slots_[1].alloc(*backend_, max_layer_arena_bytes_, want_uncached_slots)) {
                if (err_out) *err_out = "Failed allocating 2-slot streaming DMA-BUF layer arenas";
                unload();
                return false;
            }
            use_mt_dc_cvac_ = (!stream_slots_[0].is_uncached() || !stream_slots_[1].is_uncached()) &&
                              is_env_enabled("HF_TE_MT_DC_CVAC");

            for (int s = 0; s < 2; ++s) {
                uint8_t *sp = static_cast<uint8_t *>(stream_slots_[s].ptr());
                const size_t ssz = stream_slots_[s].size();
                for (size_t off = 0u; off < ssz; off += 4096u) sp[off] = 0u;
                stream_slots_[s].sync_to_device();
            }
            ram_layers_.resize(n_layers);
            ram_layer_ready_.reserve(n_layers);
            for (uint32_t i = 0u; i < n_layers; ++i) {
                ram_layer_ready_.push_back(std::make_unique<std::atomic<bool>>(false));
            }

            warm_common_embeddings();
            fadvise_embed_dontneed();

            start_prefetch_worker();

            const uint32_t first_stream = static_cast<uint32_t>(pinned_slots_.size());
            if (first_stream < n_layers) {
                fadvise_layer_willneed(first_stream);
                const uint32_t sidx = first_stream & 1u;
                LayerStageDiag diag{};
                if (stage_layer_into_slot(first_stream, sidx, &diag)) {
                    staged_layer_[sidx] = first_stream;
                }
            }

            if (ram_cache_enabled_ && ram_cache_max_layers_ > 0u) {
                start_ram_warmer(first_stream);
                bool sync_warm = true;
                if (const char *es = std::getenv("HF_TE_RAM_WARMUP_SYNC")) {
                    if (es[0] != '\0') sync_warm = (std::atoi(es) != 0);
                }
                if (is_env_enabled("HF_TE_FULL_RAM_16GB")) sync_warm = true;
                if (sync_warm) {
                    (void)wait_ram_warmup_done(60000u);
                }
            }
        } else {
            warm_common_embeddings();
            fadvise_embed_dontneed();
            va_report_.stream_slots  = 0u;
            va_report_.te_stream_mib = 0.0;
        }

        va_report_.te_total_mib          = va_report_.te_pinned_mib + va_report_.te_stream_mib + va_report_.te_act_pool_mib;
        va_report_.total_v81_va_mib      = va_report_.non_te_base_mib + va_report_.te_total_mib;
        va_report_.total_v81_va_gib      = va_report_.total_v81_va_mib / 1024.0;
        va_report_.headroom_to_2p5g_mib  = TeVaBudgetConfig::kV81SafeTargetMib - va_report_.total_v81_va_mib;
        va_report_.headroom_to_3p01g_mib = TeVaBudgetConfig::kCdspHardLimitMib - va_report_.total_v81_va_mib;
        va_report_.within_2p5g_target    = (va_report_.total_v81_va_mib < TeVaBudgetConfig::kV81SafeTargetMib);
        va_report_.within_3p01g_hard     = (va_report_.total_v81_va_mib < TeVaBudgetConfig::kCdspHardLimitMib);

        ensure_scratch_arena(64u);
        ensure_rope_table(128u);

        loaded_ = true;
        return true;
    }

    void unload() {
        stop_ram_warmer();
        if (bg_restage_in_flight_.exchange(false, std::memory_order_acq_rel)) {
            (void)wait_prefetch();
        }
        stop_prefetch_worker();
        prompt_cache_.clear();
        embed_hot_buf_.clear();
        embed_special_buf_.clear();
        embed_hot_ready_ = false;

        if (backend_) {
            const uint64_t mva = meta_arena_.dsp_va();
            for (size_t i = 0u; i < layers_.size(); ++i) {
                if (mva) {
                    backend_->invalidate_warmed_va(mva + layers_[i].input_ln_off);
                    backend_->invalidate_warmed_va(mva + layers_[i].post_attn_ln_off);
                    for (size_t j = 0u; j < kNumLinears; ++j) {
                        const auto &m = layers_[i].lin[j];
                        if (m.scale) backend_->invalidate_warmed_va(mva + m.scale_off);
                        if (m.wsum)  backend_->invalidate_warmed_va(mva + m.wsum_off);
                        if (m.lut)   backend_->invalidate_warmed_va(mva + m.lut_off);
                    }
                }
                if (i < pinned_slots_.size()) {
                    const uint64_t pva = pinned_slots_[i].dsp_va();
                    if (pva) {
                        for (size_t j = 0u; j < kNumLinears; ++j) {
                            backend_->invalidate_warmed_va(pva + layers_[i].lin[j].w_off);
                        }
                    }
                }
            }
            for (int s = 0; s < 2; ++s) {
                const uint64_t sva = stream_slots_[s].dsp_va();
                if (!sva || layers_.empty()) continue;
                for (size_t i = 0u; i < layers_.size(); ++i) {
                    for (size_t j = 0u; j < kNumLinears; ++j) {
                        backend_->invalidate_warmed_va(sva + layers_[i].lin[j].w_off);
                    }
                }
            }
        }

        for (auto &rb : ram_layers_) rb.release();
        ram_layers_.clear();
        ram_layer_ready_.clear();
        ram_cache_bytes_.store(0u, std::memory_order_relaxed);
        ram_cache_count_.store(0u, std::memory_order_relaxed);

        act_x_.release();
        act_x_res_.release();
        act_q_.release();
        act_k_.release();
        act_v_.release();
        act_attn_o_.release();
        act_o_.release();
        act_mlp_mid_.release();
        act_mlp_g_.release();
        act_mlp_u_.release();
        act_cap_m_    = 0u;
        act_fb_cap_m_ = 0u;
        meta_arena_.release();
        stream_slots_[0].release();
        stream_slots_[1].release();
        staged_layer_[0] = UINT32_MAX;
        staged_layer_[1] = UINT32_MAX;
        pinned_slots_.clear();
        layers_.clear();
        final_norm_.clear();
        rope_cos_.clear();
        rope_sin_.clear();
        rope_cap_s_    = 0u;
        scratch_cap_s_ = 0u;
        x_buf_.clear();
        q_hm_.clear();
        k_hm_.clear();
        v_hm_.clear();
        ext_scores_.clear();
        ops_qkv_.clear();
        ops_post5_.clear();
        ops_mlp2_.clear();
        ops_mlp4_.clear();
        per_op_stats_.clear();
#if !defined(_WIN32)
        if (read_fd_ >= 0) {
            ::close(read_fd_);
            read_fd_ = -1;
        }
#endif
        st_.close();
        embed_info_    = nullptr;
        backend_       = nullptr;
        loaded_        = false;
        is_resident_   = false;
        pinned_primed_ = false;
        use_mt_dc_cvac_= false;
    }

    const TeV81Config      &config() const                   { return cfg_; }
    const TeVaBudgetReport &va_budget_report() const         { return va_report_; }
    bool                    is_loaded() const                { return loaded_; }
    bool                    is_resident() const              { return is_resident_; }
    uint32_t                pinned_layer_count() const       { return static_cast<uint32_t>(pinned_slots_.size()); }
    uint32_t                ram_cache_layer_count() const    { return ram_cache_count_.load(std::memory_order_acquire); }
    size_t                  ram_cache_bytes() const          { return ram_cache_bytes_.load(std::memory_order_acquire); }
    size_t                  max_layer_arena_bytes() const    { return max_layer_arena_bytes_; }
    size_t                  total_linear_arena_bytes() const { return total_linear_arena_bytes_; }
    bool                    stream_slots_uncached() const    { return stream_slots_[0].is_uncached() && stream_slots_[1].is_uncached(); }
    uint32_t                stage_thread_count() const       { return 1u + n_pf_helpers_; }
    uint64_t                cache_hits() const               { return prompt_cache_.hits(); }
    uint64_t                cache_misses() const             { return prompt_cache_.misses(); }
    void                    clear_cache() const              { prompt_cache_.clear(); }

    bool wait_ram_warmup_done(uint32_t timeout_ms = 0u) const {
        std::unique_lock<std::mutex> lk(warm_mu_);
        auto pred = [&]() {
            return warm_initial_done_.load(std::memory_order_acquire) ||
                   warm_finished_.load(std::memory_order_acquire);
        };
        if (timeout_ms == 0u) {
            warm_cv_done_.wait(lk, pred);
            return true;
        }
        return warm_cv_done_.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred);
    }

    bool lookup_cached(const std::vector<int32_t> &token_ids,
                       const TeV81RunOptions &opt,
                       std::vector<float> &hidden_out,
                       uint32_t *seq_len_out = nullptr) const {
        if (!opt.use_cache) return false;
        return prompt_cache_.lookup(make_cache_key(token_ids, opt), hidden_out, seq_len_out);
    }

    bool encode_batch_dedup(const std::vector<std::vector<int32_t>> &batch_token_ids,
                            std::vector<std::vector<float>> &batch_hidden_out,
                            const TeV81RunOptions &opt = TeV81RunOptions{},
                            std::vector<TeV81EncodeStats> *per_item_stats = nullptr,
                            uint32_t *unique_encoded_out = nullptr,
                            std::string *err_out = nullptr) const {
        const size_t n = batch_token_ids.size();
        batch_hidden_out.assign(n, {});
        if (per_item_stats) per_item_stats->assign(n, TeV81EncodeStats{});
        uint32_t unique_cnt = 0u;
        std::unordered_map<std::string, size_t> first_idx_by_key;
        first_idx_by_key.reserve(n * 2u + 4u);

        for (size_t i = 0u; i < n; ++i) {
            const std::string k = make_cache_key(batch_token_ids[i], opt);
            auto it = first_idx_by_key.find(k);
            if (it != first_idx_by_key.end()) {
                batch_hidden_out[i] = batch_hidden_out[it->second];
                if (per_item_stats) {
                    TeV81EncodeStats st{};
                    st.seq_len            = static_cast<uint32_t>(batch_token_ids[i].size());
                    st.pinned_layers_used = static_cast<uint32_t>(pinned_slots_.size());
                    st.resident_mode      = is_resident_;
                    st.cache_hit          = true;
                    st.te_core_isolated   = te_math::TeCpuPool::instance().affinity_applied();
                    st.ram_cache_layers_tot = ram_cache_count_.load(std::memory_order_acquire);
                    st.ram_cache_mib      = static_cast<double>(ram_cache_bytes_.load(std::memory_order_acquire)) / 1048576.0;
                    st.total_ms           = 0.0;
                    (*per_item_stats)[i]  = st;
                }
                continue;
            }
            TeV81EncodeStats st{};
            if (!encode(batch_token_ids[i], batch_hidden_out[i], opt, &st, err_out)) {
                return false;
            }
            first_idx_by_key.emplace(k, i);
            if (!st.cache_hit) ++unique_cnt;
            if (per_item_stats) (*per_item_stats)[i] = st;
        }
        if (unique_encoded_out) *unique_encoded_out = unique_cnt;
        return true;
    }

    bool encode(const std::vector<int32_t> &token_ids,
                std::vector<float> &hidden_out,
                const TeV81RunOptions &opt = TeV81RunOptions{},
                TeV81EncodeStats *stats_out = nullptr,
                std::string *err_out = nullptr) const {
        if (!loaded_ || !backend_ || token_ids.empty()) {
            if (err_out) *err_out = "Encoder not loaded or empty token_ids";
            return false;
        }

        std::string ckey;
        if (opt.use_cache) {
            ckey = make_cache_key(token_ids, opt);
            uint32_t cached_seq = 0u;
            if (prompt_cache_.lookup(ckey, hidden_out, &cached_seq)) {
                if (stats_out) {
                    *stats_out = TeV81EncodeStats{};
                    stats_out->seq_len              = cached_seq;
                    stats_out->pinned_layers_used   = static_cast<uint32_t>(pinned_slots_.size());
                    stats_out->resident_mode        = is_resident_;
                    stats_out->cache_hit            = true;
                    stats_out->te_core_isolated     = te_math::TeCpuPool::instance().affinity_applied();
                    stats_out->ram_cache_layers_tot = ram_cache_count_.load(std::memory_order_acquire);
                    stats_out->ram_cache_mib        = static_cast<double>(ram_cache_bytes_.load(std::memory_order_acquire)) / 1048576.0;
                    stats_out->total_ms             = 0.0;
                }
                return true;
            }
        }

        const auto t_start = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> exec_lk(encode_mu_);

        WarmPauseGuard warm_pause_guard(*this);

        const double mem_before_mib = static_cast<double>(read_mem_available_kb()) / 1024.0;
        trim_ram_cache_under_pressure_locked();

        te_math::ScopedCallerAffinityGuard caller_aff_guard(
            opt.pin_prime_core && te_math::CpuCoreTopology::detect().detected_hetero,
            te_math::TeCpuPool::instance().caller_cpu());
        te_math::TeSpinGuard spin_guard;
        PfBurstGuard pf_burst_guard(*this);

        const uint32_t S = static_cast<uint32_t>(token_ids.size());

        hf_policy_fmt_t active_policy = cfg_.linear_policy;

        const bool eff_dual_act = resolve_eff_dual_act(opt);
        if (eff_dual_act && active_policy == HF_POLICY_KH32_I8PC_FOLD) {
            active_policy = HF_POLICY_KH32_W8A8X2;
        }
        auto resolve_lin_policy = [&](const LinearMeta &lm) -> hf_policy_fmt_t {
            if (cfg_.te_format_name == "HYBRID_VLUT4_I8") {
                if (lm.lut) return HF_POLICY_VLUT4_2L_G16;
                return eff_dual_act ? HF_POLICY_KH32_W8A8X2 : HF_POLICY_KH32_I8PC_FOLD;
            }
            return active_policy;
        };
        const bool is_dma_bypass_fmt =
            (active_policy == HF_POLICY_KH32_W8A8X2) ||
            (active_policy == HF_POLICY_KH32_I8PC_FOLD) ||
            (active_policy == HF_POLICY_KH32_Q4X2_PC) ||
            (active_policy == HF_POLICY_HMX_INT4_2X) ||
            (active_policy == HF_POLICY_VLUT4_2L_G16) ||
            (active_policy == HF_POLICY_VLUT4_SINGLE) ||
            (active_policy == HF_POLICY_MULSCALE_M8_G32) ||
            (cfg_.te_format_name == "HYBRID_VLUT4_I8");

        const uint32_t align  = (opt.pad_m_align == 64u || opt.pad_m_align == 32u) ? opt.pad_m_align : 1u;
        const uint32_t M_exec = (opt.exact_seq_m_exec && !cfg_.is_raw_bf16_or_f32 && is_dma_bypass_fmt)
                                    ? S
                                    : static_cast<uint32_t>(align_up(S, align));

        bool did_act_realloc = false;
        if (!ensure_act_buffers(M_exec, &did_act_realloc)) {
            if (err_out) *err_out = "Failed resizing tight persistent activation DMA buffers";
            return false;
        }
        ensure_scratch_arena(S);
        ensure_rope_table(S);

        const uint32_t H     = cfg_.hidden_size;
        const uint32_t QD    = cfg_.q_dim();
        const uint32_t INTER = cfg_.intermediate_size;
        const uint32_t NH    = cfg_.num_attention_heads;
        const uint32_t NKV   = cfg_.num_key_value_heads;
        const uint32_t HD    = cfg_.head_dim;

        const auto te0 = std::chrono::steady_clock::now();
        lookup_embeddings_neon(token_ids, x_buf_.data());
        const double embed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - te0).count();

        TeV81EncodeStats agg{};
        agg.seq_len              = S;
        agg.m_padded             = M_exec;
        agg.pinned_layers_used   = static_cast<uint32_t>(pinned_slots_.size());
        agg.resident_mode        = is_resident_;
        agg.cache_hit            = false;
        agg.te_core_isolated     = te_math::TeCpuPool::instance().affinity_applied();
        agg.embed_ms             = embed_ms;
        agg.mem_avail_before_mib = mem_before_mib;
        agg.act_realloc_cnt      = did_act_realloc ? 1u : 0u;
        agg.dsp_mhz_min          = 1e9;
        agg.hmx_mhz_min          = 1e9;
        double sum_dsp_mhz       = 0.0;
        double sum_hmx_mhz       = 0.0;

        const bool env_disable_op23 = is_env_enabled("HF_TE_DISABLE_OP23");
        const bool allow_fused_op23 = opt.fused_mlp_op23 && !env_disable_op23 &&
                                      (opt.op23_overrides_legacy_cpu_swiglu || !opt.cpu_swiglu);
        const bool use_fused_mlp    = allow_fused_op23 &&
                                      !cfg_.is_raw_bf16_or_f32 &&
                                      (active_policy != HF_POLICY_FP32_EXACT) &&
                                      (active_policy != HF_POLICY_SAFE_FP16);
        const bool env_disable_op24 = is_env_enabled("HF_TE_DISABLE_OP24");
        const bool use_dsp_res_norm = use_fused_mlp && !env_disable_op24 &&
                                      (backend_->mode() == BackendMode::FASTRPC_CDSP) &&
                                      meta_arena_.valid() && act_x_res_.valid();
        agg.fused_mlp_active = use_fused_mlp;

        if (!use_fused_mlp && !ensure_fallback_mlp_buffers(M_exec)) {
            if (err_out) *err_out = "Failed allocating fallback MLP activation DMA buffers";
            return false;
        }

        const bool dma_b_bypass_safe =
            (backend_->mode() == BackendMode::FASTRPC_CDSP) &&
            (!cfg_.is_raw_bf16_or_f32) &&
            is_dma_bypass_fmt &&
            (backend_->profile().n_dma_workers > 0u);
        agg.b_static_stream_on = dma_b_bypass_safe;

        const uint32_t n_layers = static_cast<uint32_t>(layers_.size());
        const uint32_t n_pinned = static_cast<uint32_t>(pinned_slots_.size());
        const uint64_t meta_va  = meta_arena_.dsp_va();

        if (!is_resident_) {
            uint32_t kicked = 0u;
            const uint32_t kick_lim = std::max<uint32_t>(4u, opt.willneed_ahead);
            for (uint32_t lk_i = n_pinned; lk_i < n_layers && kicked < kick_lim; ++lk_i) {
                if (is_layer_in_ram_cache(lk_i)) continue;
                if (!probe_layer_os_resident(lk_i)) {
                    fadvise_layer_willneed(lk_i);
                    ++kicked;
                }
            }
        }

        auto build_gemm_desc = [&](const HfDmaBuffer &slot, const LinearMeta &lm,
                                   uint64_t va_a, uint64_t va_c,
                                   bool a_on_dsp, bool c_on_dsp, bool b_static) -> hf_op_desc_t {
            const size_t exec_in_bytes  = static_cast<size_t>(M_exec) * lm.in_f * sizeof(float);
            const size_t exec_out_bytes = static_cast<size_t>(M_exec) * lm.out_f * sizeof(float);
            hf_op_desc_t d{};
            d.m      = M_exec;
            d.n      = lm.out_f;
            d.k      = lm.in_f;
            d.iters  = 1u;
            d.va_a   = va_a;
            d.size_a = static_cast<uint32_t>(exec_in_bytes);
            d.va_b   = slot.dsp_va() + lm.w_off;
            d.size_b = static_cast<uint32_t>(lm.w_bytes);
            d.va_c   = va_c;
            d.size_c = static_cast<uint32_t>(exec_out_bytes);
            d.flags  = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 | HF_FLAG_USE_DMA_B;
            if (a_on_dsp) d.flags |= HF_FLAG_EXT_A_ON_DSP;
            if (c_on_dsp) d.flags |= HF_FLAG_EXT_C_ON_DSP;
            if (b_static) d.flags |= HF_FLAG_B_STATIC;
            if (lm.scale) { d.va_scale = meta_va + lm.scale_off; d.size_scale = static_cast<uint32_t>(lm.scale_bytes); }
            if (lm.wsum)  { d.va_wsum  = meta_va + lm.wsum_off;  d.size_wsum  = static_cast<uint32_t>(lm.wsum_bytes); }
            if (lm.lut)   { d.va_lut   = meta_va + lm.lut_off;   d.size_lut   = static_cast<uint32_t>(lm.lut_bytes); }
            const hf_policy_fmt_t lin_pol = resolve_lin_policy(lm);
            backend_->stamp_desc(d, lin_pol);
            if (!d.va_fold) d.flags &= ~HF_FLAG_HAS_FOLD;
            if (!opt.enable_swapacc) d.flags &= ~HF_FLAG_USE_SWAPACC;
            if (lin_pol == HF_POLICY_SAFE_FP16) {
                const float inv_s = 1.0f / 128.0f, out_s = 128.0f;
                std::memcpy(&d.param[0], &inv_s, 4u);
                std::memcpy(&d.param[1], &out_s, 4u);
            }
            return d;
        };

        auto build_f23_desc = [&](const HfDmaBuffer &slot, const LayerMeta &L,
                                  uint64_t va_a, uint64_t va_c,
                                  bool b_static, bool a_on_dsp = false) -> hf_op_desc_t {
            const auto &lg = L.lin[4];
            const auto &lu = L.lin[5];
            const size_t exec_in_bytes  = static_cast<size_t>(M_exec) * lg.in_f * sizeof(float);
            const size_t exec_out_bytes = static_cast<size_t>(M_exec) * INTER * sizeof(float);
            hf_op_desc_t d{};
            d.op_id  = HF_OP_FFN_GATE_UP_FUSED;
            d.m      = M_exec;
            d.n      = INTER;
            d.h_mid  = INTER;
            d.k      = H;
            d.iters  = 1u;
            d.va_a   = va_a;
            d.size_a = static_cast<uint32_t>(exec_in_bytes);
            d.va_b   = slot.dsp_va() + lg.w_off;
            d.size_b = static_cast<uint32_t>(lg.w_bytes);
            d.va_b3  = slot.dsp_va() + lu.w_off;
            d.size_b3= static_cast<uint32_t>(lu.w_bytes);
            d.va_c   = va_c;
            d.size_c = static_cast<uint32_t>(exec_out_bytes);
            d.flags  = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32 | HF_FLAG_USE_DMA_B |
                       HF_FLAG_EXT_F23_SHARED_ACT | HF_FLAG_EXT_C_ON_DSP;
            if (a_on_dsp) d.flags |= HF_FLAG_EXT_A_ON_DSP;
            if (b_static) d.flags |= HF_FLAG_B_STATIC;
            if (lg.scale) { d.va_scale  = meta_va + lg.scale_off; d.size_scale  = static_cast<uint32_t>(lg.scale_bytes); }
            if (lg.wsum)  { d.va_wsum   = meta_va + lg.wsum_off;  d.size_wsum   = static_cast<uint32_t>(lg.wsum_bytes); }
            if (lu.scale) { d.va_scale3 = meta_va + lu.scale_off; d.size_scale3 = static_cast<uint32_t>(lu.scale_bytes); }
            if (lu.wsum)  { d.va_b2     = meta_va + lu.wsum_off;  d.size_b2     = static_cast<uint32_t>(lu.wsum_bytes); }
            if (lg.lut)   { d.va_lut    = meta_va + lg.lut_off;   d.size_lut    = static_cast<uint32_t>(lg.lut_bytes); }
            if (lu.lut)   { d.va_scale2 = meta_va + lu.lut_off;   d.size_scale2 = static_cast<uint32_t>(lu.lut_bytes); }
            backend_->stamp_desc(d, resolve_lin_policy(lg));
            d.op_id = HF_OP_FFN_GATE_UP_FUSED;
            if (!d.va_fold) d.flags &= ~HF_FLAG_HAS_FOLD;
            if (!opt.enable_swapacc) d.flags &= ~HF_FLAG_USE_SWAPACC;
            return d;
        };

        auto build_res_rmsnorm_desc = [&](uint64_t va_x_res, uint64_t va_delta,
                                          uint64_t va_ln_w, uint64_t va_norm_out,
                                          bool a_on_dsp, bool c_on_dsp) -> hf_op_desc_t {
            const uint32_t res_bytes = static_cast<uint32_t>(static_cast<size_t>(S) * H * sizeof(float));
            hf_op_desc_t d{};
            d.magic       = HF_ABI_MAGIC;
            d.abi_version = HF_ABI_VERSION;
            d.op_id       = HF_OP_TE_RES_RMSNORM_F32;
            d.m           = S;
            d.h_mid       = M_exec;
            d.n           = H;
            d.iters       = 1u;
            d.va_a        = va_x_res;
            d.size_a      = res_bytes;
            d.va_b        = va_delta;
            d.size_b      = res_bytes;
            d.va_scale    = va_ln_w;
            d.size_scale  = (va_ln_w != 0u) ? static_cast<uint32_t>(static_cast<size_t>(H) * sizeof(float)) : 0u;
            d.va_c        = va_norm_out;
            d.size_c      = (va_norm_out != 0u) ? static_cast<uint32_t>(static_cast<size_t>(M_exec) * H * sizeof(float)) : 0u;
            d.flags       = 0u;
            if (a_on_dsp) d.flags |= HF_FLAG_EXT_A_ON_DSP;
            if (c_on_dsp) d.flags |= HF_FLAG_EXT_C_ON_DSP;
            std::memcpy(&d.param[0], &cfg_.rms_norm_eps, 4u);
            return d;
        };

        auto record_op_stats = [&](const hf_op_stats_t &op_st, size_t w_bytes) {
            agg.npu_gemm_dsp_ms    += static_cast<double>(op_st.us_elapsed) / 1000.0;
            agg.total_npu_ops      += op_st.ops_done;
            agg.total_weight_bytes += w_bytes;
            agg.last_route_taken    = op_st.route_taken;
            agg.arch_used           = op_st.arch_used;
            if (op_st.dsp_mhz_x10 > 0u) {
                const double dm = static_cast<double>(op_st.dsp_mhz_x10) / 10.0;
                sum_dsp_mhz += dm;
                if (dm < agg.dsp_mhz_min) agg.dsp_mhz_min = dm;
            }
            if (op_st.hmx_mhz_x10 > 0u) {
                const double hm = static_cast<double>(op_st.hmx_mhz_x10) / 10.0;
                sum_hmx_mhz += hm;
                if (hm < agg.hmx_mhz_min) agg.hmx_mhz_min = hm;
            }
            ++agg.gemm_calls;
        };

        auto record_stage_diag = [&](const LayerStageDiag &sd) {
            if (sd.source == StageSource::RAM_CACHE) {
                ++agg.layers_ram_cache_hit;
                ++agg.layers_cache_hit;
                agg.ram_stage_ms += sd.stage_ms;
            } else if (sd.source == StageSource::OS_PAGE_CACHE) {
                ++agg.layers_os_cache_hit;
                ++agg.layers_cache_hit;
                agg.ram_stage_ms += sd.stage_ms;
            } else if (sd.source == StageSource::UFS_PREAD) {
                ++agg.layers_ufs_cold;
                agg.ufs_stage_ms += sd.stage_ms;
            } else if (sd.source == StageSource::ALREADY_STAGED) {
                ++agg.layers_cache_hit;
            }
        };

        if (bg_restage_in_flight_.exchange(false, std::memory_order_acq_rel)) {
            (void)wait_prefetch();
        }

        bool pf_in_flight = false;
        uint32_t pf_target_li = 0u;
        madv_dontneed_counter_.store(0u, std::memory_order_relaxed);
        if (!is_resident_) {
            if (n_pinned == 0u) {
                if (staged_layer_[0] != 0u) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    LayerStageDiag sd{};
                    if (!stage_layer_into_slot(0u, 0u, &sd)) {
                        if (err_out) *err_out = "Failed staging layer 0";
                        return false;
                    }
                    staged_layer_[0] = 0u;
                    record_stage_diag(sd);
                    agg.stage_wait_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ts0).count();
                } else {
                    LayerStageDiag sd{};
                    sd.source = StageSource::ALREADY_STAGED;
                    record_stage_diag(sd);
                }
            } else if (n_pinned < n_layers && opt.async_prefetch) {
                const uint32_t sidx = n_pinned & 1u;
                if (staged_layer_[sidx] != n_pinned) {
                    dispatch_prefetch(n_pinned, sidx, opt.willneed_ahead);
                    pf_in_flight = true;
                    pf_target_li = n_pinned;
                }
            }
        }

        float *act_x_f32      = static_cast<float *>(act_x_.ptr());
        float *act_attn_o_f32 = static_cast<float *>(act_attn_o_.ptr());

        {
            const auto tc0 = std::chrono::steady_clock::now();
            te_math::rms_norm_rows_to_dma_f32(x_buf_.data(), layers_[0].input_ln.data(),
                                              act_x_f32, S, M_exec, H, cfg_.rms_norm_eps);
            if (use_dsp_res_norm) {
                float *res_f32 = static_cast<float *>(act_x_res_.ptr());
                std::memcpy(res_f32, x_buf_.data(), static_cast<size_t>(S) * H * sizeof(float));
                if (M_exec > S) {
                    std::memset(res_f32 + static_cast<size_t>(S) * H, 0,
                                static_cast<size_t>(M_exec - S) * H * sizeof(float));
                }
                act_x_res_.sync_to_device();
                act_x_.sync_to_device();
            }
            agg.cpu_attn_norm_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tc0).count();
        }

        for (uint32_t li = 0u; li < n_layers; ++li) {
            const auto &L = layers_[li];
            const bool layer_is_pinned = (li < n_pinned);

            if (layer_is_pinned) {
                ++agg.layers_cache_hit;
            } else {
                const uint32_t cur_sidx = li & 1u;
                if (pf_in_flight && pf_target_li == li) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    LayerStageDiag sd{};
                    const bool ok = wait_prefetch(&sd);
                    pf_in_flight = false;
                    agg.stage_wait_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ts0).count();
                    if (!ok) {
                        if (err_out) *err_out = "Async layer prefetch failed";
                        return false;
                    }
                    record_stage_diag(sd);
                } else if (staged_layer_[cur_sidx] != li) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    LayerStageDiag sd{};
                    if (!stage_layer_into_slot(li, cur_sidx, &sd)) {
                        if (err_out) *err_out = "Sync layer stage failed";
                        return false;
                    }
                    staged_layer_[cur_sidx] = li;
                    record_stage_diag(sd);
                    agg.stage_wait_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ts0).count();
                } else if (li > 0u) {
                    LayerStageDiag sd{};
                    sd.source = StageSource::ALREADY_STAGED;
                    record_stage_diag(sd);
                }

                if (opt.async_prefetch && (li + 1u) < n_layers) {
                    const uint32_t nxt_sidx = (li + 1u) & 1u;
                    if (staged_layer_[nxt_sidx] != (li + 1u)) {
                        dispatch_prefetch(li + 1u, nxt_sidx, opt.willneed_ahead);
                        pf_in_flight = true;
                        pf_target_li = li + 1u;
                    }
                }
            }

            const HfDmaBuffer &cur_slot = layer_is_pinned ? pinned_slots_[li] : stream_slots_[li & 1u];
            const bool use_b_static     = layer_is_pinned || dma_b_bypass_safe;

            {
                const auto tw0 = std::chrono::steady_clock::now();
                if (!use_dsp_res_norm) {
                    act_x_.sync_to_device();
                }
                const bool q_a_on_dsp = use_dsp_res_norm && (li > 0u);
                ops_qkv_[0] = build_gemm_desc(cur_slot, L.lin[0], act_x_.dsp_va(), act_q_.dsp_va(), q_a_on_dsp, false, use_b_static);
                ops_qkv_[1] = build_gemm_desc(cur_slot, L.lin[1], act_x_.dsp_va(), act_k_.dsp_va(), true,       false, use_b_static);
                ops_qkv_[2] = build_gemm_desc(cur_slot, L.lin[2], act_x_.dsp_va(), act_v_.dsp_va(), true,       false, use_b_static);
                hf_op_stats_t b_agg{};
                const int rc = backend_->exec_batch_detailed(ops_qkv_, per_op_stats_, &b_agg);
                if (rc != 0 || b_agg.rc != 0) {
                    if (pf_in_flight) (void)wait_prefetch();
                    if (err_out) *err_out = "TE v5.5 batched QKV exec failed";
                    return false;
                }
                ++agg.rpc_calls;
                act_q_.sync_from_device();
                act_k_.sync_from_device();
                act_v_.sync_from_device();
                const double qkv_wall_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw0).count();
                agg.npu_gemm_wall_ms += qkv_wall_ms;
                for (size_t j = 0u; j < 3u; ++j) record_op_stats(per_op_stats_[j], L.lin[j].w_bytes);
            }

            {
                const auto tc0 = std::chrono::steady_clock::now();
                te_math::te_fused_qknorm_rope_gqa_to_dma_f32(
                    static_cast<const float *>(act_q_.ptr()),
                    static_cast<const float *>(act_k_.ptr()),
                    static_cast<const float *>(act_v_.ptr()),
                    L.q_norm.data(), L.k_norm.data(),
                    rope_cos_.data(), rope_sin_.data(),
                    q_hm_.data(), k_hm_.data(), v_hm_.data(),
                    (S > 256u) ? ext_scores_.data() : nullptr,
                    act_attn_o_f32,
                    S, M_exec, NH, NKV, HD, cfg_.rms_norm_eps);
                agg.cpu_attn_norm_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tc0).count();
            }

            if (use_dsp_res_norm) {

                const auto tw0 = std::chrono::steady_clock::now();
                act_attn_o_.sync_to_device();
                const bool is_last_layer = ((li + 1u) >= n_layers);
                ops_post5_[0] = build_gemm_desc(
                    cur_slot, L.lin[3], act_attn_o_.dsp_va(), act_o_.dsp_va(),
                    false, true, use_b_static);
                ops_post5_[1] = build_res_rmsnorm_desc(
                    act_x_res_.dsp_va(), act_o_.dsp_va(),
                    meta_va + L.post_attn_ln_off, act_x_.dsp_va(),
                    (li > 0u), true);
                ops_post5_[2] = build_f23_desc(
                    cur_slot, L, act_x_.dsp_va(), act_mlp_mid_.dsp_va(),
                    use_b_static, true);
                ops_post5_[3] = build_gemm_desc(
                    cur_slot, L.lin[6], act_mlp_mid_.dsp_va(), act_o_.dsp_va(),
                    true, true, use_b_static);
                if (!is_last_layer) {
                    ops_post5_[4] = build_res_rmsnorm_desc(
                        act_x_res_.dsp_va(), act_o_.dsp_va(),
                        meta_va + layers_[li + 1u].input_ln_off, act_x_.dsp_va(),
                        true, true);
                } else {
                    ops_post5_[4] = build_res_rmsnorm_desc(
                        act_x_res_.dsp_va(), act_o_.dsp_va(),
                        0u, 0u,
                        true, false);
                }

                hf_op_stats_t b_agg{};
                const int rc = backend_->exec_batch_detailed(ops_post5_, per_op_stats_, &b_agg);
                if (rc != 0 || b_agg.rc != 0) {
                    if (pf_in_flight) (void)wait_prefetch();
                    if (err_out) *err_out = "TE v5.5 5-op merged post-attn+MLP+OP24 exec failed";
                    return false;
                }
                ++agg.rpc_calls;
                if (is_last_layer) {
                    act_x_res_.sync_from_device();
                    std::memcpy(x_buf_.data(), act_x_res_.ptr(), static_cast<size_t>(S) * H * sizeof(float));
                }
                const double post_wall_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw0).count();
                agg.npu_gemm_wall_ms += post_wall_ms;
                record_op_stats(per_op_stats_[0], L.lin[3].w_bytes);
                record_op_stats(per_op_stats_[1], 0u);
                record_op_stats(per_op_stats_[2], L.lin[4].w_bytes + L.lin[5].w_bytes);
                record_op_stats(per_op_stats_[3], L.lin[6].w_bytes);
                record_op_stats(per_op_stats_[4], 0u);
            } else {

            {
                const auto tw0 = std::chrono::steady_clock::now();
                act_attn_o_.sync_to_device();
                const hf_op_desc_t d_o = build_gemm_desc(
                    cur_slot, L.lin[3], act_attn_o_.dsp_va(), act_o_.dsp_va(), false, false, use_b_static);
                hf_op_stats_t op_st{};
                const int rc = backend_->exec(d_o, op_st);
                if (rc != 0 || op_st.rc != 0) {
                    if (pf_in_flight) (void)wait_prefetch();
                    if (err_out) *err_out = "TE v5.5 O-proj exec failed";
                    return false;
                }
                ++agg.rpc_calls;
                act_o_.sync_from_device();
                agg.npu_gemm_wall_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw0).count();
                record_op_stats(op_st, L.lin[3].w_bytes);
            }

            {
                const auto tc0 = std::chrono::steady_clock::now();
                te_math::fused_residual_rmsnorm_to_dma_f32(
                    x_buf_.data(), static_cast<const float *>(act_o_.ptr()),
                    L.post_attn_ln.data(), act_x_f32,
                    S, M_exec, H, cfg_.rms_norm_eps);
                agg.cpu_attn_norm_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tc0).count();
            }

            const float *down_dma_ptr = static_cast<const float *>(act_o_.ptr());
            if (use_fused_mlp) {
                const auto tw0 = std::chrono::steady_clock::now();
                act_x_.sync_to_device();
                ops_mlp2_[0] = build_f23_desc(cur_slot, L, act_x_.dsp_va(), act_mlp_mid_.dsp_va(), use_b_static);
                ops_mlp2_[1] = build_gemm_desc(cur_slot, L.lin[6], act_mlp_mid_.dsp_va(), act_o_.dsp_va(),
                                               true, false, use_b_static);
                hf_op_stats_t b_agg{};
                const int rc = backend_->exec_batch_detailed(ops_mlp2_, per_op_stats_, &b_agg);
                if (rc != 0 || b_agg.rc != 0) {
                    if (pf_in_flight) (void)wait_prefetch();
                    if (err_out) *err_out = "TE v5.5 fused OP23+Down MLP exec failed";
                    return false;
                }
                ++agg.rpc_calls;
                act_o_.sync_from_device();
                agg.npu_gemm_wall_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw0).count();
                record_op_stats(per_op_stats_[0], L.lin[4].w_bytes + L.lin[5].w_bytes);
                record_op_stats(per_op_stats_[1], L.lin[6].w_bytes);
            } else if (!opt.cpu_swiglu) {
                const auto tw0 = std::chrono::steady_clock::now();
                act_x_.sync_to_device();
                const size_t exec_inter = static_cast<size_t>(M_exec) * INTER * sizeof(float);
                ops_mlp4_[0] = build_gemm_desc(cur_slot, L.lin[4], act_x_.dsp_va(), act_mlp_g_.dsp_va(), false, true, use_b_static);
                ops_mlp4_[1] = build_gemm_desc(cur_slot, L.lin[5], act_x_.dsp_va(), act_mlp_u_.dsp_va(), true,  true, use_b_static);

                hf_op_desc_t sw{};
                sw.magic       = HF_ABI_MAGIC;
                sw.abi_version = HF_ABI_VERSION;
                sw.op_id       = HF_OP_SWIGLU_F32;
                sw.flags       = HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
                sw.m           = M_exec;
                sw.n           = INTER;
                sw.h_mid       = INTER;
                sw.iters       = 1u;
                sw.va_a        = act_mlp_g_.dsp_va(); sw.size_a = static_cast<uint32_t>(exec_inter);
                sw.va_b        = act_mlp_u_.dsp_va(); sw.size_b = static_cast<uint32_t>(exec_inter);
                sw.va_c        = act_mlp_mid_.dsp_va(); sw.size_c = static_cast<uint32_t>(exec_inter);
                ops_mlp4_[2]   = sw;
                ops_mlp4_[3]   = build_gemm_desc(cur_slot, L.lin[6], act_mlp_mid_.dsp_va(), act_o_.dsp_va(), true, false, use_b_static);

                hf_op_stats_t b_agg{};
                const int rc = backend_->exec_batch_detailed(ops_mlp4_, per_op_stats_, &b_agg);
                if (rc != 0 || b_agg.rc != 0) {
                    if (pf_in_flight) (void)wait_prefetch();
                    if (err_out) *err_out = "TE v5.5 fallback 4-op MLP exec failed";
                    return false;
                }
                ++agg.rpc_calls;
                act_o_.sync_from_device();
                const double mlp_wall_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw0).count();
                const double sw_dsp_ms = static_cast<double>(per_op_stats_[2].us_elapsed) / 1000.0;
                agg.npu_swiglu_dsp_ms += sw_dsp_ms;
                agg.total_npu_ops     += per_op_stats_[2].ops_done;
                agg.npu_gemm_wall_ms  += std::max(0.0, mlp_wall_ms - sw_dsp_ms);
                record_op_stats(per_op_stats_[0], L.lin[4].w_bytes);
                record_op_stats(per_op_stats_[1], L.lin[5].w_bytes);
                record_op_stats(per_op_stats_[3], L.lin[6].w_bytes);
            } else {
                const auto tw0 = std::chrono::steady_clock::now();
                act_x_.sync_to_device();
                ops_mlp2_[0] = build_gemm_desc(cur_slot, L.lin[4], act_x_.dsp_va(), act_mlp_g_.dsp_va(), false, false, use_b_static);
                ops_mlp2_[1] = build_gemm_desc(cur_slot, L.lin[5], act_x_.dsp_va(), act_mlp_u_.dsp_va(), true,  false, use_b_static);
                hf_op_stats_t b_agg{};
                const int rc = backend_->exec_batch_detailed(ops_mlp2_, per_op_stats_, &b_agg);
                if (rc != 0 || b_agg.rc != 0) {
                    if (pf_in_flight) (void)wait_prefetch();
                    if (err_out) *err_out = "TE v5.5 fallback Gate+Up exec failed";
                    return false;
                }
                ++agg.rpc_calls;
                act_mlp_g_.sync_from_device();
                act_mlp_u_.sync_from_device();
                agg.npu_gemm_wall_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw0).count();
                record_op_stats(per_op_stats_[0], L.lin[4].w_bytes);
                record_op_stats(per_op_stats_[1], L.lin[5].w_bytes);

                const auto tc0 = std::chrono::steady_clock::now();
                float *mid_ptr = static_cast<float *>(act_mlp_mid_.ptr());
                te_math::swiglu_mt_fast(static_cast<const float *>(act_mlp_g_.ptr()),
                                        static_cast<const float *>(act_mlp_u_.ptr()),
                                        mid_ptr, static_cast<size_t>(S) * INTER);
                if (M_exec > S) {
                    std::memset(mid_ptr + static_cast<size_t>(S) * INTER, 0,
                                static_cast<size_t>(M_exec - S) * INTER * sizeof(float));
                }
                agg.cpu_attn_norm_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tc0).count();

                const auto tw1 = std::chrono::steady_clock::now();
                act_mlp_mid_.sync_to_device();
                const hf_op_desc_t d_dn = build_gemm_desc(
                    cur_slot, L.lin[6], act_mlp_mid_.dsp_va(), act_o_.dsp_va(), false, false, use_b_static);
                hf_op_stats_t dn_st{};
                const int rc2 = backend_->exec(d_dn, dn_st);
                if (rc2 != 0 || dn_st.rc != 0) {
                    if (pf_in_flight) (void)wait_prefetch();
                    if (err_out) *err_out = "TE v5.5 fallback Down-proj exec failed";
                    return false;
                }
                ++agg.rpc_calls;
                act_o_.sync_from_device();
                agg.npu_gemm_wall_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tw1).count();
                record_op_stats(dn_st, L.lin[6].w_bytes);
            }

            {
                const auto tc0 = std::chrono::steady_clock::now();
                if ((li + 1u) < n_layers) {
                    te_math::fused_residual_rmsnorm_to_dma_f32(
                        x_buf_.data(), down_dma_ptr,
                        layers_[li + 1u].input_ln.data(), act_x_f32,
                        S, M_exec, H, cfg_.rms_norm_eps);
                } else {
                    te_math::residual_add_fast(x_buf_.data(), down_dma_ptr, static_cast<size_t>(S) * H);
                }
                agg.cpu_attn_norm_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tc0).count();
            }
            }

            ++agg.layers_executed;
        }

        if (pf_in_flight) (void)wait_prefetch();
        if (!pinned_slots_.empty()) pinned_primed_ = true;

        if (!is_resident_ && opt.async_prefetch && n_pinned < n_layers &&
            staged_layer_[n_pinned & 1u] != n_pinned && is_layer_in_ram_cache(n_pinned)) {
            dispatch_prefetch(n_pinned, n_pinned & 1u, 0u);
            bg_restage_in_flight_.store(true, std::memory_order_release);
        }

        if (cfg_.layer_norm_hidden && !final_norm_.empty()) {
            const auto tc0 = std::chrono::steady_clock::now();
            te_math::rms_norm_rows_fast(x_buf_.data(), final_norm_.data(), x_buf_.data(),
                                        S, H, cfg_.rms_norm_eps);
            agg.cpu_attn_norm_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tc0).count();
        }

        const size_t out_el = static_cast<size_t>(S) * H;
        hidden_out.assign(x_buf_.data(), x_buf_.data() + out_el);
        if (opt.use_cache && !ckey.empty()) {
            prompt_cache_.insert(ckey, S, hidden_out);
        }

        agg.madv_dontneed_cnt    = madv_dontneed_counter_.load(std::memory_order_relaxed);
        agg.dsp_ms               = agg.npu_gemm_dsp_ms + agg.npu_swiglu_dsp_ms;
        agg.rpc_overhead_ms      = std::max(0.0, agg.npu_gemm_wall_ms - agg.npu_gemm_dsp_ms);
        agg.cpu_attn_ms          = agg.cpu_attn_norm_ms;
        agg.ram_cache_layers_tot = ram_cache_count_.load(std::memory_order_acquire);
        agg.ram_cache_mib        = static_cast<double>(ram_cache_bytes_.load(std::memory_order_acquire)) / 1048576.0;
        agg.mem_avail_after_mib  = static_cast<double>(read_mem_available_kb()) / 1024.0;
        agg.total_ms             = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        if (agg.gemm_calls > 0u) {
            agg.dsp_mhz_mean = sum_dsp_mhz / static_cast<double>(agg.gemm_calls);
            agg.hmx_mhz_mean = sum_hmx_mhz / static_cast<double>(agg.gemm_calls);
        }
        if (agg.dsp_mhz_min > 1e8) agg.dsp_mhz_min = 0.0;
        if (agg.hmx_mhz_min > 1e8) agg.hmx_mhz_min = 0.0;
        if (stats_out) *stats_out = agg;

        if (!is_env_enabled("HF_TE_QUIET")) {
            std::fprintf(stderr,
                "[TE-V81-V5P5] seq=%u M=%u total=%.2fms (embed=%.2f ufs_stage=%.2f ram_stage=%.2f stage_wait=%.2f "
                "dsp=%.2f rpc_ovh=%.2f cpu_attn=%.2f) layers=%u hit=%u(pin=%u ram=%u os=%u ufs=%u) "
                "ram_cache=%u(%.1fMiB) mem=%.0f->%.0fMiB op23=%d op24=%d bstat=%d uncached=%d st_thr=%u cpu_thr=%u rpcs=%u act_realloc=%u\n",
                agg.seq_len, agg.m_padded, agg.total_ms, agg.embed_ms, agg.ufs_stage_ms, agg.ram_stage_ms,
                agg.stage_wait_ms, agg.dsp_ms, agg.rpc_overhead_ms, agg.cpu_attn_ms,
                agg.layers_executed, agg.layers_cache_hit, agg.pinned_layers_used,
                agg.layers_ram_cache_hit, agg.layers_os_cache_hit, agg.layers_ufs_cold,
                agg.ram_cache_layers_tot, agg.ram_cache_mib, agg.mem_avail_before_mib, agg.mem_avail_after_mib,
                agg.fused_mlp_active ? 1 : 0, use_dsp_res_norm ? 1 : 0, agg.b_static_stream_on ? 1 : 0,
                stream_slots_uncached() ? 1 : 0, stage_thread_count(), te_math::TeCpuPool::instance().num_threads(),
                agg.rpc_calls, agg.act_realloc_cnt);
            std::fflush(stderr);
        }
        (void)QD;
        return true;
    }

private:
    enum class StageSource : uint8_t {
        NONE           = 0u,
        ALREADY_STAGED = 1u,
        RAM_CACHE      = 2u,
        OS_PAGE_CACHE  = 3u,
        UFS_PREAD      = 4u,
    };

    struct LayerStageDiag {
        StageSource source   = StageSource::NONE;
        double      stage_ms = 0.0;
    };

    struct LinearMeta {
        uint32_t            out_f       = 0u;
        uint32_t            in_f        = 0u;
        const StTensorInfo *w           = nullptr;
        const StTensorInfo *scale       = nullptr;
        const StTensorInfo *wsum        = nullptr;
        const StTensorInfo *lut         = nullptr;
        uint64_t            file_off    = 0u;
        size_t              file_bytes  = 0u;
        size_t              w_off       = 0u;
        size_t              w_bytes     = 0u;
        size_t              scale_off   = 0u;
        size_t              scale_bytes = 0u;
        size_t              wsum_off    = 0u;
        size_t              wsum_bytes  = 0u;
        size_t              lut_off     = 0u;
        size_t              lut_bytes   = 0u;
    };

    struct LayerMeta {
        std::vector<float>             input_ln;
        std::vector<float>             post_attn_ln;
        std::vector<float>             q_norm;
        std::vector<float>             k_norm;
        size_t                         input_ln_off      = 0u;
        size_t                         post_attn_ln_off  = 0u;
        LinearMeta                     lin[kNumLinears];
        std::array<uint8_t, kNumLinears> sorted_lin_order{};
        uint64_t                       file_span_begin   = 0u;
        uint64_t                       file_span_bytes   = 0u;
        bool                           file_span_compact = false;
        size_t                         arena_bytes       = 0u;
    };

    struct PfBurstGuard {
        const V81TextEncoder &enc;
        explicit PfBurstGuard(const V81TextEncoder &e) : enc(e) {
            enc.pf_in_burst_.store(true, std::memory_order_release);
        }
        ~PfBurstGuard() {
            enc.pf_in_burst_.store(false, std::memory_order_release);
        }
        PfBurstGuard(const PfBurstGuard &) = delete;
        PfBurstGuard &operator=(const PfBurstGuard &) = delete;
    };

    struct WarmPauseGuard {
        const V81TextEncoder &enc;
        explicit WarmPauseGuard(const V81TextEncoder &e) : enc(e) { enc.pause_ram_warmer(); }
        ~WarmPauseGuard() { enc.resume_ram_warmer(); }
        WarmPauseGuard(const WarmPauseGuard &) = delete;
        WarmPauseGuard &operator=(const WarmPauseGuard &) = delete;
    };

    struct PfHelperReq {
        uint32_t       li        = 0u;
        uint32_t       slot_idx  = 0u;
        bool           is_ram    = false;
        const uint8_t *ram_src   = nullptr;
        size_t         ram_off   = 0u;
        size_t         ram_bytes = 0u;
    };

    static size_t align_up(size_t v, size_t a) {
        return (a <= 1u) ? v : ((v + (a - 1u)) & ~(a - 1u));
    }

    static bool is_env_enabled(const char *name) {
        const char *ev = std::getenv(name);
        return (ev != nullptr && ev[0] != '\0' && std::atoi(ev) != 0);
    }

    static void read_meminfo_kb(unsigned long &total_kb, unsigned long &avail_kb) {
        total_kb = 0ul;
        avail_kb = 0ul;
#if !defined(_WIN32)
        std::FILE *fp = std::fopen("/proc/meminfo", "r");
        if (!fp) return;
        char line[128];
        bool got_t = false, got_a = false;
        unsigned long free_kb = 0ul, buf_kb = 0ul, cache_kb = 0ul;
        while (std::fgets(line, sizeof(line), fp)) {
            if (!got_t && std::sscanf(line, "MemTotal: %lu kB", &total_kb) == 1) got_t = true;
            else if (!got_a && std::sscanf(line, "MemAvailable: %lu kB", &avail_kb) == 1) got_a = true;
            else if (std::sscanf(line, "MemFree: %lu kB", &free_kb) == 1) {}
            else if (std::sscanf(line, "Buffers: %lu kB", &buf_kb) == 1) {}
            else if (std::sscanf(line, "Cached: %lu kB", &cache_kb) == 1) {}
            if (got_t && got_a) break;
        }
        std::fclose(fp);
        if (!got_a) {
            avail_kb = free_kb + buf_kb + cache_kb;
        }
#else
        total_kb = 16777216ul;
        avail_kb = 8388608ul;
#endif
    }

    static unsigned long read_mem_available_kb() {
        unsigned long t = 0ul, a = 0ul;
        read_meminfo_kb(t, a);
        return a;
    }

    void configure_ram_cache_policy(uint32_t n_layers) {
        ram_cache_enabled_    = true;
        ram_cache_max_layers_ = n_layers;

        unsigned long tot_kb = 0ul, avail_kb = 0ul;
        read_meminfo_kb(tot_kb, avail_kb);
        const double tot_gib = static_cast<double>(tot_kb) / 1048576.0;

        double floor_mib = kDefaultTeRamFloorMib;
        (void)tot_gib;
        if (const char *ef = std::getenv("HF_TE_RAM_FLOOR_MIB")) {
            if (ef[0] != '\0') floor_mib = std::max(384.0, std::atof(ef));
        }
        ram_floor_kb_      = static_cast<unsigned long>(floor_mib * 1024.0);
        ram_trim_floor_kb_ = static_cast<unsigned long>(std::max(384.0, floor_mib - 256.0) * 1024.0);

        if (const char *en = std::getenv("HF_TE_RAM_CACHE_ENABLE")) {
            if (en[0] != '\0' && std::atoi(en) == 0) ram_cache_enabled_ = false;
        }
        if (const char *el = std::getenv("HF_TE_RAM_CACHE_LAYERS")) {
            if (el[0] != '\0' && std::strcmp(el, "auto") != 0 && std::strcmp(el, "AUTO") != 0) {
                const int parsed = std::atoi(el);
                if (parsed <= 0) {
                    ram_cache_enabled_    = false;
                    ram_cache_max_layers_ = 0u;
                } else {
                    ram_cache_max_layers_ = std::min<uint32_t>(n_layers, static_cast<uint32_t>(parsed));
                }
            }
        }
#if !defined(_WIN32)
        if (read_fd_ < 0 && st_.path().empty()) {

            ram_cache_enabled_ = false;
        }
#endif
    }

    bool is_layer_in_ram_cache(uint32_t li) const {
        return (li < ram_layer_ready_.size()) &&
               ram_layer_ready_[li] &&
               ram_layer_ready_[li]->load(std::memory_order_acquire) &&
               (li < ram_layers_.size()) &&
               ram_layers_[li].valid();
    }

    bool pread_exact(int fd, void *dst_v, size_t nbytes, uint64_t file_off, bool check_warm_abort) const {
#if !defined(_WIN32)
        uint8_t *dst = static_cast<uint8_t *>(dst_v);
        size_t done = 0u;
        static constexpr size_t kChunkMax = 4u * 1024u * 1024u;
        while (done < nbytes) {
            if (check_warm_abort &&
                (warm_stop_.load(std::memory_order_acquire) ||
                 warm_pause_req_.load(std::memory_order_acquire) ||
                 dit_busy_.load(std::memory_order_acquire))) {
                return false;
            }
            const size_t want = std::min(kChunkMax, nbytes - done);
            const ssize_t r = ::pread(fd, dst + done, want, static_cast<off_t>(file_off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
#else
        (void)fd; (void)dst_v; (void)nbytes; (void)file_off; (void)check_warm_abort;
        return false;
#endif
    }

    void fadvise_layer_willneed(uint32_t li) const {
#if !defined(_WIN32) && defined(POSIX_FADV_WILLNEED)
        if (read_fd_ < 0 || li >= layers_.size()) return;
        const auto &L = layers_[li];
        if (L.file_span_compact && L.file_span_bytes > 0u) {
            (void)::posix_fadvise(read_fd_, static_cast<off_t>(L.file_span_begin),
                                  static_cast<off_t>(L.file_span_bytes), POSIX_FADV_WILLNEED);
            return;
        }
        for (size_t k = 0u; k < kNumLinears; ++k) {
            const auto &m = L.lin[L.sorted_lin_order[k]];
            if (m.file_bytes > 0u) {
                (void)::posix_fadvise(read_fd_, static_cast<off_t>(m.file_off),
                                      static_cast<off_t>(m.file_bytes), POSIX_FADV_WILLNEED);
            }
        }
#else
        (void)li;
#endif
    }

    void fadvise_layer_dontneed(uint32_t li) const {
#if !defined(_WIN32) && defined(POSIX_FADV_DONTNEED)
        if (read_fd_ < 0 || li >= layers_.size()) return;
        const auto &L = layers_[li];
        if (L.file_span_compact && L.file_span_bytes > 0u) {
            (void)::posix_fadvise(read_fd_, static_cast<off_t>(L.file_span_begin),
                                  static_cast<off_t>(L.file_span_bytes), POSIX_FADV_DONTNEED);
            return;
        }
        for (size_t k = 0u; k < kNumLinears; ++k) {
            const auto &m = L.lin[L.sorted_lin_order[k]];
            if (m.file_bytes > 0u) {
                (void)::posix_fadvise(read_fd_, static_cast<off_t>(m.file_off),
                                      static_cast<off_t>(m.file_bytes), POSIX_FADV_DONTNEED);
            }
        }
#else
        (void)li;
#endif
    }

    bool probe_layer_os_resident(uint32_t li) const {
#if !defined(_WIN32)
        if (read_fd_ < 0) return true;
        if (li >= layers_.size()) return false;
        const long pg = ::sysconf(_SC_PAGESIZE);
        if (pg <= 0) return false;
        const size_t pgsz = static_cast<size_t>(pg);
        const auto &L = layers_[li];
        size_t total_pages    = 0u;
        size_t resident_pages = 0u;
        thread_local std::vector<unsigned char> vec;
        for (size_t j = 0u; j < kNumLinears; ++j) {
            const auto &m = L.lin[j];
            if (!m.w || !m.w->data_ptr || m.w->nbytes() == 0u) continue;
            const uintptr_t addr    = reinterpret_cast<uintptr_t>(m.w->data_ptr);
            const uintptr_t aligned = addr & ~(pgsz - 1u);
            const size_t    len     = static_cast<size_t>(m.w->nbytes()) + (addr - aligned);
            const size_t    npages  = (len + pgsz - 1u) / pgsz;
            if (npages == 0u) continue;
            if (vec.size() < npages) vec.resize(npages);
            if (::mincore(reinterpret_cast<void *>(aligned), len, vec.data()) != 0) {
                return false;
            }
            total_pages += npages;
            for (size_t p = 0u; p < npages; ++p) {
                resident_pages += static_cast<size_t>(vec[p] & 1u);
            }
        }
        return (total_pages > 0u) && (resident_pages * 100u >= total_pages * 95u);
#else
        (void)li;
        return true;
#endif
    }

    bool read_layer_pread_into(uint32_t li, uint8_t *dst_base, bool check_warm_abort, bool drop_os_cache_after) const {
#if !defined(_WIN32)
        if (read_fd_ < 0 || li >= layers_.size() || !dst_base) return false;
        const auto &L = layers_[li];
        std::vector<uint8_t> raw_tmp;
        for (size_t k = 0u; k < kNumLinears; ++k) {
            const size_t j = static_cast<size_t>(L.sorted_lin_order[k]);
            const auto &m = L.lin[j];
            if (!m.w) return false;
            if (cfg_.is_raw_bf16_or_f32) {
                float *dst = reinterpret_cast<float *>(dst_base + m.w_off);
                const uint64_t n = m.w->numel();
                if (m.w->dtype == StDtype::F32) {
                    if (!pread_exact(read_fd_, dst, static_cast<size_t>(n) * 4u, m.file_off, check_warm_abort)) return false;
                } else if (m.w->dtype == StDtype::BF16 || m.w->dtype == StDtype::F16) {
                    if (raw_tmp.size() < m.file_bytes) raw_tmp.resize(m.file_bytes);
                    if (!pread_exact(read_fd_, raw_tmp.data(), m.file_bytes, m.file_off, check_warm_abort)) return false;
                    if (m.w->dtype == StDtype::BF16) {
                        te_math::convert_bf16_row_to_f32(
                            reinterpret_cast<const uint16_t *>(raw_tmp.data()), dst, static_cast<uint32_t>(n));
                    } else {
                        te_math::convert_f16_row_to_f32(
                            reinterpret_cast<const uint16_t *>(raw_tmp.data()), dst, static_cast<uint32_t>(n));
                    }
                } else {
                    return false;
                }
            } else {
                if (!pread_exact(read_fd_, dst_base + m.w_off, m.w_bytes, m.file_off, check_warm_abort)) return false;
            }
        }
        if (drop_os_cache_after) {
            fadvise_layer_dontneed(li);
            advise_layer_range(li, MADV_DONTNEED);
        }
        return true;
#else
        (void)li; (void)dst_base; (void)check_warm_abort; (void)drop_os_cache_after;
        return false;
#endif
    }

    void fadvise_embed_dontneed() const {
#if !defined(_WIN32)
        if (!embed_info_ || embed_info_->nbytes() == 0u) return;
#if defined(POSIX_FADV_DONTNEED)
        if (read_fd_ >= 0) {
            const uint64_t emb_off = 8ULL + st_.header_len() + embed_info_->begin_off;
            (void)::posix_fadvise(read_fd_, static_cast<off_t>(emb_off),
                                  static_cast<off_t>(embed_info_->nbytes()), POSIX_FADV_DONTNEED);
        }
#endif
        if (embed_info_->data_ptr) {
            const long pg = ::sysconf(_SC_PAGESIZE);
            if (pg > 0) {
                const size_t pgsz = static_cast<size_t>(pg);
                const uintptr_t addr = reinterpret_cast<uintptr_t>(embed_info_->data_ptr);
                const uintptr_t aligned = addr & ~(pgsz - 1u);
                const size_t len = static_cast<size_t>(embed_info_->nbytes()) + (addr - aligned);
                (void)::madvise(reinterpret_cast<void *>(aligned), len, MADV_DONTNEED);
            }
        }
#endif
    }

    void reclaim_redundant_os_page_cache(uint32_t first_stream) const {
        fadvise_embed_dontneed();
        const uint32_t n_layers = static_cast<uint32_t>(layers_.size());
        for (uint32_t k = 0u; k < n_layers; ++k) {
            if (k < first_stream || is_layer_in_ram_cache(k)) {
                fadvise_layer_dontneed(k);
                advise_layer_range(k, MADV_DONTNEED);
            }
        }
    }

    void start_ram_warmer(uint32_t first_stream) {
        stop_ram_warmer();
        warm_stop_.store(false, std::memory_order_release);
        warm_pause_req_.store(false, std::memory_order_release);
        warm_active_step_.store(false, std::memory_order_release);
        warm_initial_done_.store(false, std::memory_order_release);
        warm_finished_.store(false, std::memory_order_release);

        ram_warm_thr_ = std::thread([this, first_stream]() {
            const uint32_t n_layers = static_cast<uint32_t>(layers_.size());
            const uint32_t target_max = std::min<uint32_t>(
                ram_cache_max_layers_,
                (first_stream < n_layers) ? (n_layers - first_stream) : 0u);
            auto signal_initial_done = [&]() {
                if (!warm_initial_done_.exchange(true, std::memory_order_acq_rel)) {
                    {
                        std::lock_guard<std::mutex> lk(warm_mu_);
                    }
                    warm_cv_done_.notify_all();
                }
            };

            uint32_t init_budget_retries = 0u;
            while (!warm_stop_.load(std::memory_order_acquire)) {

                uint32_t cached_now = ram_cache_count_.load(std::memory_order_acquire);
                uint32_t li = n_layers;
                if (cached_now < target_max) {
                    for (uint32_t k = first_stream; k < n_layers; ++k) {
                        if (!is_layer_in_ram_cache(k)) {
                            li = k;
                            break;
                        }
                    }
                }
                if (li >= n_layers) {

                    signal_initial_done();
                    std::unique_lock<std::mutex> lk(warm_mu_);
                    warm_cv_resume_.wait_for(lk, std::chrono::milliseconds(2000), [&]() {
                        return warm_stop_.load(std::memory_order_acquire) ||
                               (!warm_pause_req_.load(std::memory_order_acquire) &&
                                !dit_busy_.load(std::memory_order_acquire) &&
                                ram_cache_count_.load(std::memory_order_acquire) < target_max);
                    });
                    continue;
                }

                {
                    std::unique_lock<std::mutex> lk(warm_mu_);
                    warm_cv_resume_.wait(lk, [&]() {
                        return warm_stop_.load(std::memory_order_acquire) ||
                               (!warm_pause_req_.load(std::memory_order_acquire) &&
                                !dit_busy_.load(std::memory_order_acquire));
                    });
                    if (warm_stop_.load(std::memory_order_acquire)) break;
                    warm_active_step_.store(true, std::memory_order_release);
                }

                const unsigned long need_kb = static_cast<unsigned long>((layers_[li].arena_bytes + 1023u) / 1024u);
                const bool in_self_heal = warm_initial_done_.load(std::memory_order_acquire);
                const unsigned long hyst_kb = in_self_heal ? 65536ul : 0ul;
                unsigned long avail_kb = read_mem_available_kb();
                if (avail_kb <= (ram_floor_kb_ + need_kb + hyst_kb)) {
                    reclaim_redundant_os_page_cache(first_stream);
                    avail_kb = read_mem_available_kb();
                }
                const bool ok_budget = (avail_kb > (ram_floor_kb_ + need_kb + hyst_kb));
                bool alloc_failed = false;

                if (ok_budget) {
                    init_budget_retries = 0u;

                    if (li + 1u < n_layers && !is_layer_in_ram_cache(li + 1u)) fadvise_layer_willneed(li + 1u);

                    te_math::RamLayerBuffer buf;
                    if (!buf.alloc(layers_[li].arena_bytes)) {
                        alloc_failed = true;
                    } else {
                        bool filled = false;
#if !defined(_WIN32)
                        if (read_fd_ >= 0) {
                            filled = read_layer_pread_into(li, buf.ptr(), true,
                                                           true);
                        }
#endif
                        if (!filled && !warm_stop_.load(std::memory_order_acquire) &&
                            !warm_pause_req_.load(std::memory_order_acquire) &&
                            !dit_busy_.load(std::memory_order_acquire)) {
                            filled = copy_layer_subset_mmap_raw(li, buf.ptr(), 0u, kNumLinears);
                            if (filled) {
                                advise_layer_range(li, MADV_DONTNEED);
                                fadvise_layer_dontneed(li);
                            }
                        }
                        if (filled && !warm_stop_.load(std::memory_order_acquire)) {
#if !defined(_WIN32)
                            (void)::madvise(buf.ptr(), buf.size(), MADV_WILLNEED);
#endif
                            ram_layers_[li] = std::move(buf);
                            ram_layer_ready_[li]->store(true, std::memory_order_release);
                            ram_cache_bytes_.fetch_add(ram_layers_[li].size(), std::memory_order_relaxed);
                            ram_cache_count_.fetch_add(1u, std::memory_order_release);
                        }
                    }
                }

                {
                    std::lock_guard<std::mutex> lk(warm_mu_);
                    warm_active_step_.store(false, std::memory_order_release);
                }
                warm_cv_paused_.notify_all();

                if (!ok_budget || alloc_failed) {

                    if (!warm_initial_done_.load(std::memory_order_acquire) && !alloc_failed && init_budget_retries < 3u) {
                        ++init_budget_retries;
                        std::unique_lock<std::mutex> lk(warm_mu_);
                        warm_cv_resume_.wait_for(lk, std::chrono::milliseconds(40), [&]() {
                            return warm_stop_.load(std::memory_order_acquire);
                        });
                        continue;
                    }
                    signal_initial_done();
                    std::unique_lock<std::mutex> lk(warm_mu_);
                    warm_cv_resume_.wait_for(lk, std::chrono::milliseconds(1500), [&]() {
                        return warm_stop_.load(std::memory_order_acquire);
                    });
                }
            }
            {
                std::lock_guard<std::mutex> lk(warm_mu_);
                warm_active_step_.store(false, std::memory_order_release);
                warm_initial_done_.store(true, std::memory_order_release);
                warm_finished_.store(true, std::memory_order_release);
            }
            warm_cv_paused_.notify_all();
            warm_cv_done_.notify_all();
        });
    }

    void stop_ram_warmer() {
        {
            std::lock_guard<std::mutex> lk(warm_mu_);
            warm_stop_.store(true, std::memory_order_release);
            warm_pause_req_.store(false, std::memory_order_release);
        }
        warm_cv_resume_.notify_all();
        warm_cv_paused_.notify_all();
        if (ram_warm_thr_.joinable()) ram_warm_thr_.join();
        {
            std::lock_guard<std::mutex> lk(warm_mu_);
            warm_active_step_.store(false, std::memory_order_release);
            warm_initial_done_.store(true, std::memory_order_release);
            warm_finished_.store(true, std::memory_order_release);
        }
        warm_cv_done_.notify_all();
    }

public:
    void set_dit_busy(bool busy) const {
        {
            std::lock_guard<std::mutex> lk(warm_mu_);
            dit_busy_.store(busy, std::memory_order_release);
        }
        if (busy) {
            if (ram_warm_thr_.joinable()) {
                std::unique_lock<std::mutex> lk(warm_mu_);
                warm_cv_paused_.wait(lk, [&]() {
                    return !warm_active_step_.load(std::memory_order_acquire) ||
                           warm_finished_.load(std::memory_order_acquire);
                });
            }
        } else {
            warm_cv_resume_.notify_all();
        }
    }

private:
    void pause_ram_warmer() const {
        if (!ram_warm_thr_.joinable()) return;
        std::unique_lock<std::mutex> lk(warm_mu_);
        warm_pause_req_.store(true, std::memory_order_release);
        warm_cv_paused_.wait(lk, [&]() {
            return !warm_active_step_.load(std::memory_order_acquire) ||
                   warm_finished_.load(std::memory_order_acquire);
        });
    }

    void resume_ram_warmer() const {
        if (!ram_warm_thr_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(warm_mu_);
            warm_pause_req_.store(false, std::memory_order_release);
        }
        warm_cv_resume_.notify_all();
    }

    void trim_ram_cache_under_pressure_locked() const {
        if (ram_cache_count_.load(std::memory_order_relaxed) == 0u) return;
        unsigned long avail_kb = read_mem_available_kb();
        if (avail_kb == 0ul || avail_kb >= ram_trim_floor_kb_) return;
        for (size_t idx = ram_layers_.size(); idx > 0u; --idx) {
            const uint32_t li = static_cast<uint32_t>(idx - 1u);
            if (!is_layer_in_ram_cache(li)) continue;
            const size_t freed_b = ram_layers_[li].size();
            ram_layer_ready_[li]->store(false, std::memory_order_release);
            ram_layers_[li].release();
            ram_cache_bytes_.fetch_sub(freed_b, std::memory_order_relaxed);
            ram_cache_count_.fetch_sub(1u, std::memory_order_release);
            avail_kb += static_cast<unsigned long>(freed_b / 1024u);
            if (avail_kb >= ram_floor_kb_) break;
        }
    }

    static bool resolve_eff_dual_act(const TeV81RunOptions &opt) {
        bool eff_dual_act = false;
        if (const char *eam = std::getenv("HF_TE_ACT_MODE")) {
            if (std::strcmp(eam, "dual") == 0 || std::strcmp(eam, "w8a8x2") == 0 || std::strcmp(eam, "1") == 0) {
                eff_dual_act = true;
            } else if (std::strcmp(eam, "single") == 0 || std::strcmp(eam, "u8") == 0 || std::strcmp(eam, "0") == 0) {
                eff_dual_act = false;
            }
        } else if (!opt.dual_act_w8a8x2) {
            eff_dual_act = false;
        }
        return eff_dual_act;
    }

    static std::string make_cache_key(const std::vector<int32_t> &ids, const TeV81RunOptions &opt) {
        std::string k;
        k.reserve(ids.size() * 6u + 32u);
        k += resolve_eff_dual_act(opt) ? "D1|" : "D0|";
        const bool eff_f23 = opt.fused_mlp_op23 && (opt.op23_overrides_legacy_cpu_swiglu || !opt.cpu_swiglu);
        k += eff_f23 ? "F1|" : (opt.cpu_swiglu ? "C1|" : "S1|");
        k += opt.exact_seq_m_exec ? "E1|" : ("P" + std::to_string(opt.pad_m_align) + "|");
        for (int32_t id : ids) {
            k += std::to_string(id);
            k.push_back(',');
        }
        return k;
    }

    void ensure_scratch_arena(uint32_t S) const {
        if (scratch_cap_s_ >= S) return;
        const uint32_t cap = std::max<uint32_t>(S, 64u);
        x_buf_.resize(static_cast<size_t>(cap) * cfg_.hidden_size);
        q_hm_.resize(static_cast<size_t>(cfg_.num_attention_heads) * cap * cfg_.head_dim);
        k_hm_.resize(static_cast<size_t>(cfg_.num_key_value_heads) * cap * cfg_.head_dim);
        v_hm_.resize(static_cast<size_t>(cfg_.num_key_value_heads) * cap * cfg_.head_dim);
        if (cap > 256u) {
            ext_scores_.resize(static_cast<size_t>(te_math::TeCpuPool::kMaxThreads) * 4u * cap);
        }
        ops_qkv_.resize(3u);
        ops_post5_.resize(5u);
        ops_mlp2_.resize(2u);
        ops_mlp4_.resize(4u);
        per_op_stats_.resize(5u);
        scratch_cap_s_ = cap;
    }

    void ensure_rope_table(uint32_t S) const {
        if (rope_cap_s_ >= S) return;
        const uint32_t cap = std::max<uint32_t>(S, 128u);
        const uint32_t half_hd = cfg_.head_dim / 2u;
        rope_cos_.resize(static_cast<size_t>(cap) * half_hd);
        rope_sin_.resize(static_cast<size_t>(cap) * half_hd);
        for (uint32_t d = 0u; d < half_hd; ++d) {
            const double inv_freq = 1.0 / std::pow(static_cast<double>(cfg_.rope_theta),
                                                   static_cast<double>(2u * d) / static_cast<double>(cfg_.head_dim));
            for (uint32_t pos = 0u; pos < cap; ++pos) {
                const double ang = static_cast<double>(pos) * inv_freq;
                rope_cos_[static_cast<size_t>(pos) * half_hd + d] = static_cast<float>(std::cos(ang));
                rope_sin_[static_cast<size_t>(pos) * half_hd + d] = static_cast<float>(std::sin(ang));
            }
        }
        rope_cap_s_ = cap;
    }

    bool ensure_act_buffers(uint32_t m_exec, bool *did_realloc_out = nullptr) const {
        if (did_realloc_out) *did_realloc_out = false;
        const uint32_t m_bucket = (m_exec <= 40u)
                                      ? 40u
                                      : static_cast<uint32_t>(align_up(m_exec, 16u));
        const uint32_t shrink_lim = std::max<uint32_t>(64u, m_bucket * 2u);
        if (act_cap_m_ >= m_bucket && act_cap_m_ <= shrink_lim &&
            act_x_.valid() && act_x_res_.valid() && act_q_.valid() && act_k_.valid() &&
            act_v_.valid() && act_attn_o_.valid() && act_o_.valid() && act_mlp_mid_.valid()) {
            return true;
        }
        const size_t x_b   = align_up(static_cast<size_t>(m_bucket) * cfg_.hidden_size       * sizeof(float), 4096u);
        const size_t q_b   = align_up(static_cast<size_t>(m_bucket) * cfg_.q_dim()           * sizeof(float), 4096u);
        const size_t kv_b  = align_up(static_cast<size_t>(m_bucket) * cfg_.kv_dim()          * sizeof(float), 4096u);
        const size_t int_b = align_up(static_cast<size_t>(m_bucket) * cfg_.intermediate_size * sizeof(float), 4096u);

        act_x_.release(); act_x_res_.release(); act_q_.release(); act_k_.release(); act_v_.release();
        act_attn_o_.release(); act_o_.release(); act_mlp_mid_.release();

        if (!act_x_.alloc(*backend_, x_b) || !act_x_res_.alloc(*backend_, x_b) ||
            !act_q_.alloc(*backend_, q_b) ||
            !act_k_.alloc(*backend_, kv_b) || !act_v_.alloc(*backend_, kv_b) ||
            !act_attn_o_.alloc(*backend_, q_b) || !act_o_.alloc(*backend_, x_b) ||
            !act_mlp_mid_.alloc(*backend_, int_b)) {
            act_cap_m_ = 0u;
            return false;
        }
        std::memset(act_x_.ptr(), 0, x_b);
        std::memset(act_x_res_.ptr(), 0, x_b);
        std::memset(act_q_.ptr(), 0, q_b);
        std::memset(act_k_.ptr(), 0, kv_b);
        std::memset(act_v_.ptr(), 0, kv_b);
        std::memset(act_attn_o_.ptr(), 0, q_b);
        std::memset(act_o_.ptr(), 0, x_b);
        std::memset(act_mlp_mid_.ptr(), 0, int_b);
        act_cap_m_ = m_bucket;
        if (did_realloc_out) *did_realloc_out = true;
        return true;
    }

    bool ensure_fallback_mlp_buffers(uint32_t m_exec) const {
        const uint32_t m_bucket = (m_exec <= 40u)
                                      ? 40u
                                      : static_cast<uint32_t>(align_up(m_exec, 16u));
        const uint32_t shrink_lim = std::max<uint32_t>(64u, m_bucket * 2u);
        if (act_fb_cap_m_ >= m_bucket && act_fb_cap_m_ <= shrink_lim &&
            act_mlp_g_.valid() && act_mlp_u_.valid()) return true;
        const size_t int_b = align_up(static_cast<size_t>(m_bucket) * cfg_.intermediate_size * sizeof(float), 4096u);
        act_mlp_g_.release();
        act_mlp_u_.release();
        if (!act_mlp_g_.alloc(*backend_, int_b) || !act_mlp_u_.alloc(*backend_, int_b)) {
            act_fb_cap_m_ = 0u;
            return false;
        }
        std::memset(act_mlp_g_.ptr(), 0, int_b);
        std::memset(act_mlp_u_.ptr(), 0, int_b);
        act_fb_cap_m_ = m_bucket;
        return true;
    }

    void advise_layer_range(uint32_t li, int advice) const {
#if !defined(_WIN32)
        if (li >= layers_.size()) return;
        const long pg = ::sysconf(_SC_PAGESIZE);
        if (pg <= 0) return;
        const size_t pgsz = static_cast<size_t>(pg);
        const auto &L = layers_[li];
        for (size_t j = 0u; j < kNumLinears; ++j) {
            const auto &m = L.lin[j];
            if (!m.w || !m.w->data_ptr || m.w->nbytes() == 0u) continue;
            const uintptr_t addr    = reinterpret_cast<uintptr_t>(m.w->data_ptr);
            const uintptr_t aligned = addr & ~(pgsz - 1u);
            const size_t    len     = static_cast<size_t>(m.w->nbytes()) + (addr - aligned);
            ::madvise(reinterpret_cast<void *>(aligned), len, advice);
        }
#else
        (void)li; (void)advice;
#endif
    }

    void start_prefetch_worker() {
        stop_prefetch_worker();
        const auto &topo = te_math::CpuCoreTopology::detect();
        const bool aff   = topo.detected_hetero && te_math::te_affinity_enabled();

        uint32_t req_stage_thr = 4u;
        if (const char *est = std::getenv("HF_TE_STAGE_THREADS")) {
            if (est[0] != '\0') {
                const int parsed = std::atoi(est);
                if (parsed >= 1) req_stage_thr = static_cast<uint32_t>(parsed);
            }
        }
        const uint32_t max_stage_thr = std::min<uint32_t>(1u + kMaxPfHelpers, std::max<uint32_t>(1u, topo.total_cpus));
        req_stage_thr = std::clamp<uint32_t>(req_stage_thr, 1u, max_stage_thr);

        std::vector<uint32_t> stage_cpus;
        const uint32_t caller_excl = te_math::TeCpuPool::instance().caller_cpu();
        if (topo.detected_hetero) {

            for (uint32_t c : topo.prime_cpus) {
                if (c == caller_excl) continue;
                stage_cpus.push_back(c);
                if (stage_cpus.size() >= req_stage_thr) break;
            }
            for (auto it = topo.perf_cpus.rbegin(); it != topo.perf_cpus.rend(); ++it) {
                if (stage_cpus.size() >= req_stage_thr) break;
                const uint32_t c = *it;
                if (c == caller_excl) continue;
                if (std::find(stage_cpus.begin(), stage_cpus.end(), c) == stage_cpus.end()) {
                    stage_cpus.push_back(c);
                }
            }
        }
        while (stage_cpus.size() < req_stage_thr) {
            const uint32_t idx = static_cast<uint32_t>(stage_cpus.size());
            const uint32_t c   = (topo.total_cpus > idx) ? (topo.total_cpus - 1u - idx) : 0u;
            stage_cpus.push_back(c);
        }
        const uint32_t cpu_pf0 = stage_cpus[0];
        const uint32_t n_help  = (req_stage_thr > 1u) ? (req_stage_thr - 1u) : 0u;

        pf_stop_.store(false, std::memory_order_release);
        pf_busy_ = false;
        pf_ok_   = true;
        bg_restage_in_flight_.store(false, std::memory_order_release);
        pf_h_stop_.store(false, std::memory_order_release);
        pf_h_gen_.store(0u, std::memory_order_release);
        pf_h_rem_.store(0u, std::memory_order_release);
        pf_h_ok_.store(true, std::memory_order_release);
        n_pf_helpers_ = std::min<uint32_t>(n_help, kMaxPfHelpers);

        pf_helpers_.clear();
        pf_helpers_.reserve(n_pf_helpers_);
        for (uint32_t hid = 0u; hid < n_pf_helpers_; ++hid) {
            const uint32_t pin_cpu = stage_cpus[1u + hid];
            pf_helpers_.emplace_back([this, aff, pin_cpu, hid]() {
                if (aff) (void)te_math::pin_current_thread_to_cpu(pin_cpu);
                uint64_t my_gen = 0u;
                uint32_t spin_cnt = 0u;
                static constexpr uint32_t kHelperSpinCap = 131072u;
                for (;;) {
                    const uint64_t g = pf_h_gen_.load(std::memory_order_acquire);
                    if (g != my_gen) {
                        my_gen = g;
                        spin_cnt = 0u;
                        const PfHelperReq req = pf_h_req_;
                        const uint32_t nt  = 1u + n_pf_helpers_;
                        const uint32_t tid = 1u + hid;
                        bool ok = false;
                        if (req.is_ram) {
                            if (req.ram_src && stream_slots_[req.slot_idx].valid() &&
                                req.ram_bytes <= stream_slots_[req.slot_idx].size()) {
                                const size_t tot = req.ram_bytes;
                                const size_t b0  = align_up((tot * tid) / nt, 64u);
                                const size_t b1  = (tid + 1u == nt) ? tot : align_up((tot * (tid + 1u)) / nt, 64u);
                                if (b1 > b0) {
                                    uint8_t *dst = static_cast<uint8_t *>(stream_slots_[req.slot_idx].ptr());
                                    te_math::memcpy_streaming_nt(dst + b0, req.ram_src + b0, b1 - b0);
                                    if (use_mt_dc_cvac_ && !stream_slots_[req.slot_idx].is_uncached()) {
                                        te_math::clean_dcache_range_cvac(dst + b0, b1 - b0);
                                    }
                                }
                                ok = true;
                            }
                        } else {

                            if (nt == 4u) {
                                const size_t j0 = 3u + tid;
                                ok = copy_layer_subset_mmap(req.li, stream_slots_[req.slot_idx], j0, j0 + 1u);
                            } else if (nt >= kNumLinears) {
                                ok = (tid < kNumLinears)
                                         ? copy_layer_subset_mmap(req.li, stream_slots_[req.slot_idx], tid, tid + 1u)
                                         : true;
                            } else {
                                const size_t j0 = (kNumLinears * tid) / nt;
                                const size_t j1 = (kNumLinears * (tid + 1u)) / nt;
                                ok = (j1 > j0) ? copy_layer_subset_mmap(req.li, stream_slots_[req.slot_idx], j0, j1) : true;
                            }
                        }
                        if (!ok) pf_h_ok_.store(false, std::memory_order_release);
                        if (pf_h_rem_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                            {
                                std::lock_guard<std::mutex> lk(pf_h_mu_);
                            }
                            pf_h_cv_done_.notify_one();
                        }
                        continue;
                    }
                    if (pf_h_stop_.load(std::memory_order_acquire)) return;
                    if (pf_in_burst_.load(std::memory_order_acquire) && spin_cnt < kHelperSpinCap) {
                        ++spin_cnt;
                        te_math::cpu_relax();
                        continue;
                    }
                    {
                        std::unique_lock<std::mutex> lk(pf_h_mu_);
                        pf_h_cv_go_.wait(lk, [&]() {
                            return pf_h_stop_.load(std::memory_order_acquire) ||
                                   pf_h_gen_.load(std::memory_order_acquire) != my_gen;
                        });
                    }
                    spin_cnt = 0u;
                    if (pf_h_stop_.load(std::memory_order_acquire) &&
                        pf_h_gen_.load(std::memory_order_acquire) == my_gen) {
                        return;
                    }
                }
            });
        }

        pf_thr_ = std::thread([this, aff, cpu_pf0]() {
            if (aff) (void)te_math::pin_current_thread_to_cpu(cpu_pf0);
            for (;;) {
                uint32_t li = 0u, slot_idx = 0u, lookahead = 6u;
                {
                    std::unique_lock<std::mutex> lk(pf_mu_);
                    pf_cv_go_.wait(lk, [&]() { return pf_stop_.load(std::memory_order_acquire) || pf_busy_; });
                    if (pf_stop_.load(std::memory_order_acquire) && !pf_busy_) return;
                    li        = pf_li_;
                    slot_idx  = pf_slot_;
                    lookahead = pf_lookahead_;
                }
                if (lookahead > 0u) {
                    const uint32_t la_end = std::min<uint32_t>(static_cast<uint32_t>(layers_.size()),
                                                               li + std::max<uint32_t>(2u, lookahead) + 1u);
                    for (uint32_t k = li + 1u; k < la_end; ++k) {
                        if (is_layer_in_ram_cache(k)) continue;
                        if (!probe_layer_os_resident(k)) {
                            fadvise_layer_willneed(k);
                        }
                    }
                }
                LayerStageDiag sd{};
                const bool ok = stage_layer_into_slot(li, slot_idx, &sd);
                if (ok) staged_layer_[slot_idx] = li;
                {
                    std::lock_guard<std::mutex> lk(pf_mu_);
                    pf_ok_   = ok;
                    pf_diag_ = sd;
                    pf_busy_ = false;
                }
                pf_cv_done_.notify_one();
            }
        });
    }

    void stop_prefetch_worker() {
        pf_in_burst_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_stop_.store(true, std::memory_order_release);
        }
        pf_cv_go_.notify_all();
        if (pf_thr_.joinable()) pf_thr_.join();
        pf_busy_ = false;

        {
            std::lock_guard<std::mutex> lk(pf_h_mu_);
            pf_h_stop_.store(true, std::memory_order_release);
        }
        pf_h_cv_go_.notify_all();
        for (auto &t : pf_helpers_) {
            if (t.joinable()) t.join();
        }
        pf_helpers_.clear();
        n_pf_helpers_ = 0u;
    }

    void dispatch_prefetch(uint32_t li, uint32_t slot_idx, uint32_t lookahead) const {
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_li_        = li;
            pf_slot_      = slot_idx;
            pf_lookahead_ = lookahead;
            pf_ok_        = false;
            pf_diag_      = LayerStageDiag{};
            pf_busy_      = true;
        }
        pf_cv_go_.notify_one();
    }

    bool wait_prefetch(LayerStageDiag *diag_out = nullptr) const {
        std::unique_lock<std::mutex> lk(pf_mu_);
        pf_cv_done_.wait(lk, [&]() { return !pf_busy_; });
        if (diag_out) *diag_out = pf_diag_;
        return pf_ok_;
    }

    bool copy_layer_subset_mmap_raw(uint32_t li, uint8_t *base, size_t j0, size_t j1) const {
        if (li >= layers_.size() || !base) return false;
        const auto &L = layers_[li];
        for (size_t j = j0; j < j1; ++j) {
            const auto &m = L.lin[j];
            if (cfg_.is_raw_bf16_or_f32) {
                float *dst = reinterpret_cast<float *>(base + m.w_off);
                const uint64_t n = m.w->numel();
                if (m.w->dtype == StDtype::F32) {
                    te_math::memcpy_streaming_nt(dst, m.w->data_ptr, static_cast<size_t>(n) * 4u);
                } else if (m.w->dtype == StDtype::BF16) {
                    te_math::convert_bf16_row_to_f32(
                        reinterpret_cast<const uint16_t *>(m.w->data_ptr), dst, static_cast<uint32_t>(n));
                } else if (m.w->dtype == StDtype::F16) {
                    te_math::convert_f16_row_to_f32(
                        reinterpret_cast<const uint16_t *>(m.w->data_ptr), dst, static_cast<uint32_t>(n));
                } else {
                    return false;
                }
            } else {
                te_math::memcpy_streaming_nt(base + m.w_off, m.w->data_ptr, m.w_bytes);
            }
        }
        return true;
    }

    bool copy_layer_subset_mmap(uint32_t li, HfDmaBuffer &slot, size_t j0, size_t j1) const {
        if (!slot.valid()) return false;
        return copy_layer_subset_mmap_raw(li, static_cast<uint8_t *>(slot.ptr()), j0, j1);
    }

    bool dispatch_helper_and_wait(const PfHelperReq &req, const std::function<bool()> &prime0_work) const {
        if (pf_helpers_.empty() || n_pf_helpers_ == 0u) {
            return prime0_work();
        }
        pf_h_rem_.store(n_pf_helpers_, std::memory_order_release);
        pf_h_ok_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(pf_h_mu_);
            pf_h_req_ = req;
            pf_h_gen_.fetch_add(1u, std::memory_order_release);
        }
        pf_h_cv_go_.notify_all();

        const bool ok0 = prime0_work();

        for (int sp = 0; sp < 65536; ++sp) {
            if (pf_h_rem_.load(std::memory_order_acquire) == 0u) break;
            te_math::cpu_relax();
        }
        if (pf_h_rem_.load(std::memory_order_acquire) > 0u) {
            std::unique_lock<std::mutex> lk(pf_h_mu_);
            pf_h_cv_done_.wait(lk, [&]() {
                return pf_h_rem_.load(std::memory_order_acquire) == 0u;
            });
        }
        const bool ok1 = pf_h_ok_.load(std::memory_order_acquire);
        return ok0 && ok1;
    }

    bool stage_layer_into_slot(uint32_t li, uint32_t slot_idx, LayerStageDiag *diag_out) const {
        if (li >= layers_.size() || !stream_slots_[slot_idx].valid()) return false;
        const auto ts0 = std::chrono::steady_clock::now();
        bool ok = false;
        StageSource src = StageSource::NONE;

        bool mt_cleaned = false;
        if (is_layer_in_ram_cache(li)) {
            src = StageSource::RAM_CACHE;
            const uint8_t *ram_src = ram_layers_[li].ptr();
            const size_t tot       = layers_[li].arena_bytes;
            uint8_t *dst           = static_cast<uint8_t *>(stream_slots_[slot_idx].ptr());
            if (!pf_helpers_.empty() && tot >= (512u * 1024u)) {
                const uint32_t nt = 1u + n_pf_helpers_;
                const size_t b1   = align_up(tot / nt, 64u);
                PfHelperReq req{};
                req.li        = li;
                req.slot_idx  = slot_idx;
                req.is_ram    = true;
                req.ram_src   = ram_src;
                req.ram_off   = 0u;
                req.ram_bytes = tot;
                ok = dispatch_helper_and_wait(req, [&]() {
                    te_math::memcpy_streaming_nt(dst, ram_src, b1);
                    if (use_mt_dc_cvac_ && !stream_slots_[slot_idx].is_uncached()) {
                        te_math::clean_dcache_range_cvac(dst, b1);
                    }
                    return true;
                });
                if (ok && use_mt_dc_cvac_ && !stream_slots_[slot_idx].is_uncached()) {
                    mt_cleaned = true;
                }
            } else {
                te_math::memcpy_streaming_nt(dst, ram_src, tot);
                if (use_mt_dc_cvac_ && !stream_slots_[slot_idx].is_uncached()) {
                    te_math::clean_dcache_range_cvac(dst, tot);
                    mt_cleaned = true;
                }
                ok = true;
            }
        } else if (probe_layer_os_resident(li)) {
            src = StageSource::OS_PAGE_CACHE;
            if (!pf_helpers_.empty()) {
                const uint32_t nt = 1u + n_pf_helpers_;
                const size_t j1   = (nt == 4u) ? 4u : ((nt >= kNumLinears) ? 1u : (kNumLinears / nt));
                PfHelperReq req{};
                req.li       = li;
                req.slot_idx = slot_idx;
                req.is_ram   = false;
                ok = dispatch_helper_and_wait(req, [&]() {
                    return copy_layer_subset_mmap(li, stream_slots_[slot_idx], 0u, j1);
                });
            } else {
                ok = copy_layer_subset_mmap(li, stream_slots_[slot_idx], 0u, kNumLinears);
            }
        } else {
            src = StageSource::UFS_PREAD;
#if !defined(_WIN32)
            if (read_fd_ >= 0) {
                ok = read_layer_pread_into(li, static_cast<uint8_t *>(stream_slots_[slot_idx].ptr()),
                                           false, false);
            }
#endif
            if (!ok) {

                ok = copy_layer_subset_mmap(li, stream_slots_[slot_idx], 0u, kNumLinears);
            }
        }

        if (!ok) return false;
        if (mt_cleaned) {
            te_math::dsb_sy_barrier();
        } else {

            stream_slots_[slot_idx].sync_to_device();
        }
        if (src != StageSource::RAM_CACHE && should_release_mmap_after_stage(li)) {
            advise_layer_range(li, MADV_DONTNEED);
            fadvise_layer_dontneed(li);
            madv_dontneed_counter_.fetch_add(1u, std::memory_order_relaxed);
        }
        if (diag_out) {
            diag_out->source   = src;
            diag_out->stage_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ts0).count();
        }
        return true;
    }

    bool should_release_mmap_after_stage(uint32_t li) const {
#if !defined(_WIN32)
        if (li < pinned_slots_.size()) return true;
        static int env_mode = -2;
        if (env_mode == -2) {
            const char *ev = std::getenv("HF_TE_MADV_DONTNEED");
            if (ev && ev[0] != '\0') env_mode = (std::atoi(ev) != 0) ? 1 : 0;
            else env_mode = 0;
        }
        return env_mode == 1;
#else
        (void)li;
        return false;
#endif
    }

    bool parse_config(int32_t override_output_layer_idx, std::string *err_out) {
        cfg_ = TeV81Config{};
        const StTensorInfo *emb = st_.find("model.embed_tokens.weight");
        const StTensorInfo *ln0 = st_.find("model.layers.0.input_layernorm.weight");
        const StTensorInfo *qn0 = st_.find("model.layers.0.self_attn.q_norm.weight");
        if (!emb || emb->shape.size() != 2u || !ln0 || !qn0) {
            if (err_out) *err_out = "Safetensors does not match TextEnc schema";
            return false;
        }
        cfg_.vocab_size  = static_cast<uint32_t>(emb->shape[0]);
        cfg_.hidden_size = static_cast<uint32_t>(emb->shape[1]);
        cfg_.head_dim    = static_cast<uint32_t>(qn0->shape[0]);

        uint32_t max_lid = 0u;
        bool any_layer = false;
        for (const auto &kv : st_.tensors()) {
            const std::string &k = kv.first;
            if (k.rfind("model.layers.", 0) == 0u) {
                const size_t dot = k.find('.', 13u);
                if (dot != std::string::npos) {
                    const uint32_t lid = static_cast<uint32_t>(
                        std::strtoul(k.substr(13u, dot - 13u).c_str(), nullptr, 10));
                    if (!any_layer || lid > max_lid) { max_lid = lid; any_layer = true; }
                }
            }
        }
        cfg_.packed_layers     = any_layer ? (max_lid + 1u) : 0u;
        cfg_.num_hidden_layers = cfg_.packed_layers;

        const std::string pkg_kind = st_.meta_or("hf_package_kind");
        if (pkg_kind == "text_enc_native_te") {
            cfg_.is_raw_bf16_or_f32  = false;
            cfg_.num_hidden_layers   = static_cast<uint32_t>(std::strtoul(st_.meta_or("num_hidden_layers", std::to_string(cfg_.packed_layers)).c_str(), nullptr, 10));
            cfg_.intermediate_size   = static_cast<uint32_t>(std::strtoul(st_.meta_or("intermediate_size", "9728").c_str(), nullptr, 10));
            cfg_.num_attention_heads = static_cast<uint32_t>(std::strtoul(st_.meta_or("num_attention_heads", "32").c_str(), nullptr, 10));
            cfg_.num_key_value_heads = static_cast<uint32_t>(std::strtoul(st_.meta_or("num_key_value_heads", "8").c_str(), nullptr, 10));
            cfg_.rms_norm_eps        = std::strtof(st_.meta_or("rms_norm_eps", "1e-6").c_str(), nullptr);
            cfg_.rope_theta          = std::strtof(st_.meta_or("rope_theta", "1000000.0").c_str(), nullptr);
            cfg_.output_layer_idx    = std::atoi(st_.meta_or("output_layer_idx", "-2").c_str());
            cfg_.layer_norm_hidden   = (st_.meta_or("layer_norm_hidden_state", "0") == "1");
            cfg_.te_format_name      = st_.meta_or("hf_te_format", "KH32_I8");
            if (cfg_.te_format_name == "KH32_I8")              cfg_.linear_policy = HF_POLICY_KH32_I8PC_FOLD;
            else if (cfg_.te_format_name == "HYBRID_VLUT4_I8") cfg_.linear_policy = HF_POLICY_VLUT4_2L_G16;
            else                                               cfg_.linear_policy = parse_policy_name(cfg_.te_format_name);
        } else {
            cfg_.is_raw_bf16_or_f32 = true;
            cfg_.te_format_name     = "RAW_NATIVE";
            cfg_.linear_policy      = HF_POLICY_FP32_EXACT;
            const StTensorInfo *qp  = st_.find("model.layers.0.self_attn.q_proj.weight");
            const StTensorInfo *kp  = st_.find("model.layers.0.self_attn.k_proj.weight");
            const StTensorInfo *gp  = st_.find("model.layers.0.mlp.gate_proj.weight");
            if (!qp || !kp || !gp || qp->shape.size() != 2u || kp->shape.size() != 2u || gp->shape.size() != 2u) {
                if (err_out) *err_out = "Missing raw layer 0 projections";
                return false;
            }
            cfg_.num_attention_heads = static_cast<uint32_t>(qp->shape[0]) / cfg_.head_dim;
            cfg_.num_key_value_heads = static_cast<uint32_t>(kp->shape[0]) / cfg_.head_dim;
            cfg_.intermediate_size   = static_cast<uint32_t>(gp->shape[0]);
            cfg_.output_layer_idx    = -2;
            cfg_.layer_norm_hidden   = false;
        }
        if (override_output_layer_idx != -999) cfg_.output_layer_idx = override_output_layer_idx;
        return true;
    }

    static constexpr uint32_t kHotEmbedCount  = 4096u;
    static constexpr uint32_t kSpecEmbedBase  = 151640u;
    static constexpr uint32_t kSpecEmbedCount = 32u;

    void warm_common_embeddings() {
        embed_hot_buf_.clear();
        embed_special_buf_.clear();
        embed_hot_ready_ = false;
        if (!embed_info_ || !embed_info_->data_ptr) return;
        const size_t esz = (embed_info_->dtype == StDtype::BF16 || embed_info_->dtype == StDtype::F16) ? 2u : 4u;
        const size_t row_bytes = static_cast<size_t>(cfg_.hidden_size) * esz;
        const uint32_t n_hot = std::min<uint32_t>(kHotEmbedCount, cfg_.vocab_size);
        if (n_hot == 0u) return;

        const uint64_t emb_file_base = 8ULL + st_.header_len() + embed_info_->begin_off;
        embed_hot_buf_.resize(static_cast<size_t>(n_hot) * row_bytes);
#if !defined(_WIN32)
        bool ok_hot = (read_fd_ >= 0) &&
                      pread_exact(read_fd_, embed_hot_buf_.data(), embed_hot_buf_.size(), emb_file_base, false);
        if (ok_hot && read_fd_ >= 0) {
#if defined(POSIX_FADV_DONTNEED)
            (void)::posix_fadvise(read_fd_, static_cast<off_t>(emb_file_base),
                                  static_cast<off_t>(embed_hot_buf_.size()), POSIX_FADV_DONTNEED);
#endif
        } else
#endif
        {
            std::memcpy(embed_hot_buf_.data(), embed_info_->data_ptr, embed_hot_buf_.size());
        }

        if (cfg_.vocab_size > kSpecEmbedBase) {
            const uint32_t n_sp = std::min<uint32_t>(kSpecEmbedCount, cfg_.vocab_size - kSpecEmbedBase);
            embed_special_buf_.resize(static_cast<size_t>(n_sp) * row_bytes);
            const uint64_t sp_off = emb_file_base + static_cast<uint64_t>(kSpecEmbedBase) * row_bytes;
#if !defined(_WIN32)
            if (read_fd_ < 0 || !pread_exact(read_fd_, embed_special_buf_.data(), embed_special_buf_.size(), sp_off, false))
#endif
            {
                std::memcpy(embed_special_buf_.data(),
                            embed_info_->data_ptr + static_cast<size_t>(kSpecEmbedBase) * row_bytes,
                            embed_special_buf_.size());
            }
        }
        embed_hot_ready_ = true;
    }

    void convert_embed_row(const uint8_t *raw, float *dst) const {
        const uint32_t H = cfg_.hidden_size;
        if (embed_info_->dtype == StDtype::BF16) {
            te_math::convert_bf16_row_to_f32(reinterpret_cast<const uint16_t *>(raw), dst, H);
        } else if (embed_info_->dtype == StDtype::F16) {
            te_math::convert_f16_row_to_f32(reinterpret_cast<const uint16_t *>(raw), dst, H);
        } else {
            std::memcpy(dst, raw, static_cast<size_t>(H) * sizeof(float));
        }
    }

    void lookup_embeddings_neon(const std::vector<int32_t> &ids, float *out) const {
        const uint32_t H = cfg_.hidden_size;
        const size_t esz = (embed_info_->dtype == StDtype::BF16 || embed_info_->dtype == StDtype::F16) ? 2u : 4u;
        const size_t row_bytes = static_cast<size_t>(H) * esz;
        const uint64_t emb_file_base = 8ULL + st_.header_len() + embed_info_->begin_off;

        auto fetch_one = [&](size_t s) {
            const uint32_t tid = (ids[s] >= 0 && static_cast<uint32_t>(ids[s]) < cfg_.vocab_size)
                                     ? static_cast<uint32_t>(ids[s]) : 0u;
            float *dst = out + s * H;
            if (embed_hot_ready_) {
                if (tid < kHotEmbedCount && static_cast<size_t>(tid + 1u) * row_bytes <= embed_hot_buf_.size()) {
                    convert_embed_row(embed_hot_buf_.data() + static_cast<size_t>(tid) * row_bytes, dst);
                    return;
                }
                if (tid >= kSpecEmbedBase && tid < kSpecEmbedBase + kSpecEmbedCount) {
                    const size_t idx = static_cast<size_t>(tid - kSpecEmbedBase);
                    if ((idx + 1u) * row_bytes <= embed_special_buf_.size()) {
                        convert_embed_row(embed_special_buf_.data() + idx * row_bytes, dst);
                        return;
                    }
                }
            }
#if !defined(_WIN32)
            if (read_fd_ >= 0) {
                thread_local std::vector<uint8_t> row_tmp;
                if (row_tmp.size() < row_bytes) row_tmp.resize(row_bytes);
                if (pread_exact(read_fd_, row_tmp.data(), row_bytes,
                                emb_file_base + static_cast<uint64_t>(tid) * row_bytes, false)) {
                    convert_embed_row(row_tmp.data(), dst);
                    return;
                }
            }
#endif
            convert_embed_row(embed_info_->data_ptr + static_cast<size_t>(tid) * row_bytes, dst);
        };

        const size_t n = ids.size();
        if (n >= 4u) {
            const uint32_t nth = std::min<uint32_t>(te_math::TeCpuPool::instance().num_threads(),
                                                    static_cast<uint32_t>(n));
            te_math::TeCpuPool::instance().parallel_run_fast(nth, [&](uint32_t tid, uint32_t eff) {
                const size_t s0 = (n * tid) / eff;
                const size_t s1 = (n * (tid + 1u)) / eff;
                for (size_t s = s0; s < s1; ++s) fetch_one(s);
            });
        } else {
            for (size_t s = 0u; s < n; ++s) fetch_one(s);
        }
        (void)emb_file_base;
    }

    HfHeteroBackend                                    *backend_                  = nullptr;
    SafetensorsFile                                     st_;
#if !defined(_WIN32)
    int                                                 read_fd_                  = -1;
#endif
    const StTensorInfo                                 *embed_info_               = nullptr;
    TeV81Config                                         cfg_{};
    TeVaBudgetReport                                    va_report_{};
    mutable std::atomic<uint32_t>                       madv_dontneed_counter_{0u};
    std::vector<LayerMeta>                              layers_;
    std::vector<float>                                  final_norm_;
    mutable HfDmaBuffer                                 meta_arena_;
    mutable HfDmaBuffer                                 stream_slots_[2];
    mutable uint32_t                                    staged_layer_[2]          = {UINT32_MAX, UINT32_MAX};
    mutable std::vector<HfDmaBuffer>                    pinned_slots_;
    mutable HfDmaBuffer                                 act_x_, act_x_res_, act_q_, act_k_, act_v_, act_attn_o_, act_o_, act_mlp_mid_;
    mutable HfDmaBuffer                                 act_mlp_g_, act_mlp_u_;
    mutable uint32_t                                    act_cap_m_                = 0u;
    mutable uint32_t                                    act_fb_cap_m_             = 0u;
    size_t                                              max_layer_arena_bytes_    = 0u;
    size_t                                              total_linear_arena_bytes_ = 0u;
    bool                                                loaded_                   = false;
    bool                                                is_resident_              = false;
    mutable bool                                        pinned_primed_            = false;
    mutable std::mutex                                  encode_mu_;
    mutable te_math::TePromptLruCache                   prompt_cache_{64u};

    bool                                                ram_cache_enabled_        = true;
    uint32_t                                            ram_cache_max_layers_     = 0u;
    unsigned long                                       ram_floor_kb_             = 1126400ul;
    unsigned long                                       ram_trim_floor_kb_        = 864256ul;
    mutable std::vector<te_math::RamLayerBuffer>        ram_layers_;
    mutable std::vector<std::unique_ptr<std::atomic<bool>>> ram_layer_ready_;
    mutable std::atomic<size_t>                         ram_cache_bytes_{0u};
    mutable std::atomic<uint32_t>                       ram_cache_count_{0u};
    mutable std::mutex                                  warm_mu_;
    mutable std::condition_variable                     warm_cv_resume_;
    mutable std::condition_variable                     warm_cv_paused_;
    mutable std::condition_variable                     warm_cv_done_;
    mutable std::atomic<bool>                           warm_stop_{false};
    mutable std::atomic<bool>                           warm_pause_req_{false};
    mutable std::atomic<bool>                           dit_busy_{false};
    mutable std::atomic<bool>                           warm_active_step_{false};
    mutable std::atomic<bool>                           warm_initial_done_{true};
    mutable std::atomic<bool>                           warm_finished_{true};
    bool                                                use_mt_dc_cvac_           = false;
    std::thread                                         ram_warm_thr_;

    mutable uint32_t                                    scratch_cap_s_            = 0u;
    mutable uint32_t                                    rope_cap_s_               = 0u;
    mutable std::vector<float>                          rope_cos_;
    mutable std::vector<float>                          rope_sin_;
    mutable std::vector<float>                          x_buf_;
    mutable std::vector<float>                          q_hm_;
    mutable std::vector<float>                          k_hm_;
    mutable std::vector<float>                          v_hm_;
    mutable std::vector<float>                          ext_scores_;
    mutable std::vector<hf_op_desc_t>                   ops_qkv_;
    mutable std::vector<hf_op_desc_t>                   ops_post5_;
    mutable std::vector<hf_op_desc_t>                   ops_mlp2_;
    mutable std::vector<hf_op_desc_t>                   ops_mlp4_;
    mutable std::vector<hf_op_stats_t>                  per_op_stats_;

    static constexpr uint32_t                           kMaxPfHelpers = 7u;
    mutable std::atomic<bool>                           bg_restage_in_flight_{false};
    mutable std::atomic<bool>                           pf_in_burst_{false};
    mutable std::mutex                                  pf_mu_;
    mutable std::condition_variable                     pf_cv_go_;
    mutable std::condition_variable                     pf_cv_done_;
    mutable uint32_t                                    pf_li_        = 0u;
    mutable uint32_t                                    pf_slot_      = 0u;
    mutable uint32_t                                    pf_lookahead_ = 6u;
    mutable bool                                        pf_busy_      = false;
    mutable bool                                        pf_ok_        = true;
    mutable LayerStageDiag                              pf_diag_{};
    std::atomic<bool>                                   pf_stop_{false};
    std::thread                                         pf_thr_;

    mutable std::mutex                                  pf_h_mu_;
    mutable std::condition_variable                     pf_h_cv_go_;
    mutable std::condition_variable                     pf_h_cv_done_;
    mutable PfHelperReq                                 pf_h_req_{};
    mutable std::atomic<uint64_t>                       pf_h_gen_{0u};
    mutable std::atomic<uint32_t>                       pf_h_rem_{0u};
    mutable std::atomic<bool>                           pf_h_ok_{true};
    std::atomic<bool>                                   pf_h_stop_{false};
    uint32_t                                            n_pf_helpers_ = 0u;
    std::vector<std::thread>                            pf_helpers_;

    std::vector<uint8_t>                                embed_hot_buf_;
    std::vector<uint8_t>                                embed_special_buf_;
    bool                                                embed_hot_ready_ = false;
};

using V81TextEncoderTurbo = V81TextEncoder;

class AsyncTePrefetchQueue {
public:
    struct PrefetchResult {
        uint32_t           batch_id         = 0u;
        uint32_t           seq_len          = 0u;
        bool               ok               = false;
        bool               cache_hit        = false;
        bool               coalesced_dedup  = false;
        double             encode_ms        = 0.0;
        double             exposed_wait_ms  = 0.0;
        double             overlap_saved_ms = 0.0;
        std::vector<float> cond_raw;
        TeV81EncodeStats   stats{};
        std::string        error;
    };

    using EncodeCallback = std::function<bool(const std::vector<int32_t> &,
                                              const TeV81RunOptions &,
                                              std::vector<float> &,
                                              TeV81EncodeStats *,
                                              std::string *)>;

    AsyncTePrefetchQueue() = default;
    ~AsyncTePrefetchQueue() { stop(); }

    AsyncTePrefetchQueue(const AsyncTePrefetchQueue &) = delete;
    AsyncTePrefetchQueue &operator=(const AsyncTePrefetchQueue &) = delete;

    void start(const V81TextEncoder &encoder) {
        stop();
        encoder_ = &encoder;
        start_custom_internal([&encoder](const std::vector<int32_t> &ids,
                                         const TeV81RunOptions &opt,
                                         std::vector<float> &out,
                                         TeV81EncodeStats *st,
                                         std::string *err) {
            return encoder.encode(ids, out, opt, st, err);
        });
    }

    void start_custom(EncodeCallback cb) {
        stop();
        encoder_ = nullptr;
        start_custom_internal(std::move(cb));
    }

    bool submit(uint32_t batch_id, std::vector<int32_t> token_ids,
                const TeV81RunOptions &opt = TeV81RunOptions{}) {
        if (stop_flag_.load(std::memory_order_acquire) || abort_flag_.load(std::memory_order_acquire)) {
            return false;
        }

        if (encoder_ && opt.use_cache) {
            std::vector<float> cached_hidden;
            uint32_t cached_seq = 0u;
            if (encoder_->lookup_cached(token_ids, opt, cached_hidden, &cached_seq)) {
                PrefetchResult res{};
                res.batch_id         = batch_id;
                res.seq_len          = cached_seq;
                res.ok               = true;
                res.cache_hit        = true;
                res.encode_ms        = 0.0;
                res.exposed_wait_ms  = 0.0;
                res.overlap_saved_ms = 0.0;
                res.cond_raw         = std::move(cached_hidden);
                res.stats.seq_len    = cached_seq;
                res.stats.cache_hit  = true;
                res.stats.total_ms   = 0.0;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    done_[batch_id] = std::move(res);
                }
                cv_done_.notify_all();
                return true;
            }
        }

        const std::string dkey = make_dedup_key(token_ids, opt);
        bool need_notify = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_flag_.load(std::memory_order_acquire) || abort_flag_.load(std::memory_order_acquire)) {
                return false;
            }

            if (opt.use_cache) {
                auto it = inflight_waiters_.find(dkey);
                if (it != inflight_waiters_.end()) {
                    it->second.push_back(batch_id);
                    ++dedup_saved_count_;
                    return true;
                }
                inflight_waiters_[dkey] = {};
            }
            pending_.push_back(Task{batch_id, dkey, std::move(token_ids), opt});
            need_notify = true;
        }
        if (need_notify) cv_in_.notify_one();
        return true;
    }

    bool submit_multi_batch(uint32_t base_batch_id,
                            const std::vector<std::vector<int32_t>> &batch_token_ids,
                            const TeV81RunOptions &opt = TeV81RunOptions{}) {
        for (size_t i = 0u; i < batch_token_ids.size(); ++i) {
            if (!submit(base_batch_id + static_cast<uint32_t>(i), batch_token_ids[i], opt)) {
                return false;
            }
        }
        return true;
    }

    bool is_ready(uint32_t batch_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        return done_.find(batch_id) != done_.end();
    }

    bool take_result(uint32_t batch_id, PrefetchResult &out) {
        const auto tw0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mu_);
        const bool already_done = (done_.find(batch_id) != done_.end());
        if (!already_done) {
            cv_done_.wait(lk, [&]() {
                return abort_flag_.load(std::memory_order_acquire) ||
                       done_.find(batch_id) != done_.end();
            });
        }
        auto it = done_.find(batch_id);
        if (it == done_.end()) return false;
        out = std::move(it->second);
        done_.erase(it);
        out.exposed_wait_ms = already_done ? 0.0 :
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
        out.overlap_saved_ms = (out.cache_hit || out.coalesced_dedup)
                                   ? 0.0
                                   : std::max(0.0, out.encode_ms - out.exposed_wait_ms);
        total_overlap_saved_ms_ += out.overlap_saved_ms;
        total_exposed_wait_ms_  += out.exposed_wait_ms;
        ++completed_count_;
        return out.ok;
    }

    double   total_overlap_saved_ms() const { std::lock_guard<std::mutex> lk(mu_); return total_overlap_saved_ms_; }
    double   total_exposed_wait_ms() const  { std::lock_guard<std::mutex> lk(mu_); return total_exposed_wait_ms_; }
    uint64_t completed_count() const        { std::lock_guard<std::mutex> lk(mu_); return completed_count_; }
    uint64_t dedup_saved_count() const      { std::lock_guard<std::mutex> lk(mu_); return dedup_saved_count_; }

    void reset_metrics() {
        std::lock_guard<std::mutex> lk(mu_);
        total_overlap_saved_ms_ = 0.0;
        total_exposed_wait_ms_  = 0.0;
        completed_count_        = 0u;
        dedup_saved_count_      = 0u;
    }

    void abort() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            abort_flag_.store(true, std::memory_order_release);
            pending_.clear();
            inflight_waiters_.clear();
        }
        cv_in_.notify_all();
        cv_done_.notify_all();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_flag_.store(true, std::memory_order_release);
            abort_flag_.store(true, std::memory_order_release);
            pending_.clear();
            inflight_waiters_.clear();
        }
        cv_in_.notify_all();
        cv_done_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mu_);
        pending_.clear();
        inflight_waiters_.clear();
        done_.clear();
        encoder_ = nullptr;
    }

private:
    struct Task {
        uint32_t             batch_id = 0u;
        std::string          dedup_key;
        std::vector<int32_t> token_ids;
        TeV81RunOptions      opt{};
    };

    static std::string make_dedup_key(const std::vector<int32_t> &ids, const TeV81RunOptions &opt) {
        std::string k;
        k.reserve(ids.size() * 6u + 24u);
        k += opt.dual_act_w8a8x2 ? "D1|" : "D0|";
        k += opt.fused_mlp_op23 ? "F1|" : "F0|";
        k += opt.exact_seq_m_exec ? "E1|" : ("P" + std::to_string(opt.pad_m_align) + "|");
        for (int32_t id : ids) {
            k += std::to_string(id);
            k.push_back(',');
        }
        return k;
    }

    void start_custom_internal(EncodeCallback cb) {
        cb_ = std::move(cb);
        total_overlap_saved_ms_ = 0.0;
        total_exposed_wait_ms_  = 0.0;
        completed_count_        = 0u;
        dedup_saved_count_      = 0u;
        stop_flag_.store(false, std::memory_order_release);
        abort_flag_.store(false, std::memory_order_release);
        worker_ = std::thread([this]() { worker_loop(); });
    }

    void worker_loop() {
        for (;;) {
            Task t{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_in_.wait(lk, [&]() {
                    return stop_flag_.load(std::memory_order_acquire) || !pending_.empty();
                });
                if (stop_flag_.load(std::memory_order_acquire)) return;
                if (pending_.empty()) continue;
                t = std::move(pending_.front());
                pending_.pop_front();
            }
            if (abort_flag_.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(mu_);
                inflight_waiters_.erase(t.dedup_key);
                continue;
            }

            PrefetchResult res{};
            res.batch_id = t.batch_id;
            res.seq_len  = static_cast<uint32_t>(t.token_ids.size());
            const auto t0 = std::chrono::steady_clock::now();
            if (cb_) {
                res.ok = cb_(t.token_ids, t.opt, res.cond_raw, &res.stats, &res.error);
            } else {
                res.ok = false;
                res.error = "No TE encode callback bound";
            }
            res.cache_hit = res.stats.cache_hit;
            res.encode_ms = res.cache_hit ? 0.0 :
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            {
                std::lock_guard<std::mutex> lk(mu_);
                std::vector<uint32_t> waiters;
                auto wit = inflight_waiters_.find(t.dedup_key);
                if (wit != inflight_waiters_.end()) {
                    waiters = std::move(wit->second);
                    inflight_waiters_.erase(wit);
                }
                for (uint32_t w_bid : waiters) {
                    PrefetchResult dup{};
                    dup.batch_id         = w_bid;
                    dup.seq_len          = res.seq_len;
                    dup.ok               = res.ok;
                    dup.cache_hit        = true;
                    dup.coalesced_dedup  = true;
                    dup.encode_ms        = 0.0;
                    dup.exposed_wait_ms  = 0.0;
                    dup.overlap_saved_ms = 0.0;
                    dup.cond_raw         = res.cond_raw;
                    dup.stats            = res.stats;
                    dup.stats.cache_hit  = true;
                    dup.stats.total_ms   = 0.0;
                    dup.error            = res.error;
                    done_[w_bid] = std::move(dup);
                }
                done_[t.batch_id] = std::move(res);
            }
            cv_done_.notify_all();
        }
    }

    const V81TextEncoder                       *encoder_ = nullptr;
    EncodeCallback                                   cb_;
    mutable std::mutex                               mu_;
    std::condition_variable                          cv_in_;
    std::condition_variable                          cv_done_;
    std::deque<Task>                                 pending_;
    std::unordered_map<std::string, std::vector<uint32_t>> inflight_waiters_;
    std::unordered_map<uint32_t, PrefetchResult>     done_;
    double                                           total_overlap_saved_ms_ = 0.0;
    double                                           total_exposed_wait_ms_  = 0.0;
    uint64_t                                         completed_count_        = 0u;
    uint64_t                                         dedup_saved_count_      = 0u;
    std::atomic<bool>                                stop_flag_{false};
    std::atomic<bool>                                abort_flag_{false};
    std::thread                                      worker_;
};

}

#endif
