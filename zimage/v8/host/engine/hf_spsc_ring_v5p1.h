#ifndef HF_SPSC_RING_V5P1_H
#define HF_SPSC_RING_V5P1_H

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#  include <sys/mman.h>
#endif

namespace hf {

inline size_t next_pow2_min4(size_t n) {
    size_t p = 4u;
    while (p < n && p < (size_t(1) << 20)) p <<= 1;
    return p;
}

template <typename T>
class LockFreeSpscRing {
public:
    explicit LockFreeSpscRing(size_t min_capacity = 4u, int spin_iters = 64)
        : cap_(next_pow2_min4(min_capacity)),
          mask_(cap_ - 1u),
          spin_iters_(spin_iters),
          slots_(cap_) {}

    LockFreeSpscRing(const LockFreeSpscRing &) = delete;
    LockFreeSpscRing &operator=(const LockFreeSpscRing &) = delete;

    size_t capacity() const { return cap_; }

    size_t approx_size() const {
        const size_t h = head_.load(std::memory_order_acquire);
        const size_t t = tail_.load(std::memory_order_acquire);
        return h - t;
    }

    T *try_acquire_write_slot() {
        if (aborted_.load(std::memory_order_relaxed) || closed_.load(std::memory_order_relaxed)) {
            return nullptr;
        }
        const size_t h = head_.load(std::memory_order_relaxed);
        const size_t t = tail_.load(std::memory_order_acquire);
        if (h - t >= cap_) return nullptr;
        return &slots_[h & mask_];
    }

    void commit_write_slot() {
        const size_t h = head_.load(std::memory_order_relaxed);
        head_.store(h + 1u, std::memory_order_seq_cst);
        if (consumer_waiting_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(wait_mu_);
            cv_not_empty_.notify_one();
        }
    }

    T *try_acquire_read_slot() {
        if (aborted_.load(std::memory_order_relaxed)) return nullptr;
        const size_t t = tail_.load(std::memory_order_relaxed);
        const size_t h = head_.load(std::memory_order_acquire);
        if (h == t) return nullptr;
        return &slots_[t & mask_];
    }

    void commit_read_slot() {
        const size_t t = tail_.load(std::memory_order_relaxed);
        tail_.store(t + 1u, std::memory_order_seq_cst);
        if (producer_waiting_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(wait_mu_);
            cv_not_full_.notify_one();
        }
    }

    bool try_push(T &item) {
        if (aborted_.load(std::memory_order_relaxed) || closed_.load(std::memory_order_relaxed)) {
            return false;
        }
        const size_t h = head_.load(std::memory_order_relaxed);
        const size_t t = tail_.load(std::memory_order_acquire);
        if (h - t >= cap_) return false;
        slots_[h & mask_] = std::move(item);
        head_.store(h + 1u, std::memory_order_seq_cst);
        if (consumer_waiting_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(wait_mu_);
            cv_not_empty_.notify_one();
        }
        return true;
    }

    bool push(T item, uint64_t *blocked_us_out = nullptr) {
        if (try_push(item)) return true;

        const auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < spin_iters_; ++s) {
            if (aborted_.load(std::memory_order_acquire) || closed_.load(std::memory_order_acquire)) {
                return false;
            }
            if (try_push(item)) {
                const uint64_t us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                wait_push_us_.fetch_add(us, std::memory_order_relaxed);
                if (blocked_us_out) *blocked_us_out += us;
                return true;
            }
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }

        for (;;) {
            if (try_push(item)) {
                const uint64_t us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                wait_push_us_.fetch_add(us, std::memory_order_relaxed);
                if (blocked_us_out) *blocked_us_out += us;
                return true;
            }
            if (aborted_.load(std::memory_order_acquire) || closed_.load(std::memory_order_acquire)) {
                return false;
            }
            std::unique_lock<std::mutex> lk(wait_mu_);
            producer_waiting_.store(true, std::memory_order_seq_cst);
            const size_t h = head_.load(std::memory_order_relaxed);
            const size_t t = tail_.load(std::memory_order_seq_cst);
            if (h - t >= cap_ && !aborted_.load(std::memory_order_seq_cst) &&
                !closed_.load(std::memory_order_seq_cst)) {
                cv_not_full_.wait(lk, [&]() {
                    return aborted_.load(std::memory_order_acquire) ||
                           closed_.load(std::memory_order_acquire) ||
                           (head_.load(std::memory_order_relaxed) - tail_.load(std::memory_order_acquire) < cap_);
                });
            }
            producer_waiting_.store(false, std::memory_order_seq_cst);
        }
    }

    bool try_pop(T &out) {
        if (aborted_.load(std::memory_order_relaxed)) return false;
        const size_t t = tail_.load(std::memory_order_relaxed);
        const size_t h = head_.load(std::memory_order_acquire);
        if (h == t) return false;
        out = std::move(slots_[t & mask_]);
        tail_.store(t + 1u, std::memory_order_seq_cst);
        if (producer_waiting_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(wait_mu_);
            cv_not_full_.notify_one();
        }
        return true;
    }

    bool pop(T &out, uint64_t *blocked_us_out = nullptr) {
        if (try_pop(out)) return true;

        const auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < spin_iters_; ++s) {
            if (aborted_.load(std::memory_order_acquire)) return false;
            if (try_pop(out)) {
                const uint64_t us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                wait_pop_us_.fetch_add(us, std::memory_order_relaxed);
                if (blocked_us_out) *blocked_us_out += us;
                return true;
            }
            if (closed_.load(std::memory_order_acquire) &&
                head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_relaxed)) {
                return false;
            }
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }

        for (;;) {
            if (try_pop(out)) {
                const uint64_t us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                wait_pop_us_.fetch_add(us, std::memory_order_relaxed);
                if (blocked_us_out) *blocked_us_out += us;
                return true;
            }
            if (aborted_.load(std::memory_order_acquire)) return false;
            if (closed_.load(std::memory_order_acquire) &&
                head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_relaxed)) {
                return false;
            }
            std::unique_lock<std::mutex> lk(wait_mu_);
            consumer_waiting_.store(true, std::memory_order_seq_cst);
            const size_t t = tail_.load(std::memory_order_relaxed);
            const size_t h = head_.load(std::memory_order_seq_cst);
            if (h == t && !aborted_.load(std::memory_order_seq_cst) &&
                !closed_.load(std::memory_order_seq_cst)) {
                cv_not_empty_.wait(lk, [&]() {
                    return aborted_.load(std::memory_order_acquire) ||
                           closed_.load(std::memory_order_acquire) ||
                           (head_.load(std::memory_order_acquire) != tail_.load(std::memory_order_relaxed));
                });
            }
            consumer_waiting_.store(false, std::memory_order_seq_cst);
        }
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(wait_mu_);
            closed_.store(true, std::memory_order_seq_cst);
        }
        cv_not_empty_.notify_all();
        cv_not_full_.notify_all();
    }

    void abort() {
        {
            std::lock_guard<std::mutex> lk(wait_mu_);
            aborted_.store(true, std::memory_order_seq_cst);
        }
        cv_not_empty_.notify_all();
        cv_not_full_.notify_all();
    }

    bool is_closed() const { return closed_.load(std::memory_order_acquire); }
    bool is_aborted() const { return aborted_.load(std::memory_order_acquire); }

    uint64_t wait_push_us() const { return wait_push_us_.load(std::memory_order_relaxed); }
    uint64_t wait_pop_us()  const { return wait_pop_us_.load(std::memory_order_relaxed); }
    double   wait_push_ms() const { return static_cast<double>(wait_push_us()) / 1000.0; }
    double   wait_pop_ms()  const { return static_cast<double>(wait_pop_us()) / 1000.0; }

private:
    const size_t           cap_;
    const size_t           mask_;
    const int              spin_iters_;
    std::vector<T>         slots_;

    alignas(64) std::atomic<size_t>   head_{0u};
    alignas(64) std::atomic<size_t>   tail_{0u};
    alignas(64) std::atomic<bool>     closed_{false};
    alignas(64) std::atomic<bool>     aborted_{false};
    alignas(64) std::atomic<bool>     producer_waiting_{false};
    alignas(64) std::atomic<bool>     consumer_waiting_{false};
    alignas(64) std::atomic<uint64_t> wait_push_us_{0u};
    alignas(64) std::atomic<uint64_t> wait_pop_us_{0u};

    std::mutex              wait_mu_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_not_full_;
};

class PreFaultedFixedPool {
public:
    static constexpr uint32_t kMaxSlots       = 32u;
    static constexpr uint32_t kDefaultSlots   = 16u;
    static constexpr int32_t  kInvalidSlot    = -1;

    class SlotLease {
    public:
        SlotLease() noexcept = default;
        SlotLease(PreFaultedFixedPool *pool, int32_t slot, uint8_t *ptr, size_t cap) noexcept
            : pool_(pool), slot_(slot), ptr_(ptr), cap_(cap), len_(0u), tag_(0u) {}
        ~SlotLease() { release(); }

        SlotLease(const SlotLease &) = delete;
        SlotLease &operator=(const SlotLease &) = delete;

        SlotLease(SlotLease &&o) noexcept
            : pool_(o.pool_), slot_(o.slot_), ptr_(o.ptr_), cap_(o.cap_), len_(o.len_), tag_(o.tag_) {
            o.pool_ = nullptr;
            o.slot_ = kInvalidSlot;
            o.ptr_  = nullptr;
            o.cap_  = 0u;
            o.len_  = 0u;
            o.tag_  = 0u;
        }

        SlotLease &operator=(SlotLease &&o) noexcept {
            if (this != &o) {
                release();
                pool_   = o.pool_;
                slot_   = o.slot_;
                ptr_    = o.ptr_;
                cap_    = o.cap_;
                len_    = o.len_;
                tag_    = o.tag_;
                o.pool_ = nullptr;
                o.slot_ = kInvalidSlot;
                o.ptr_  = nullptr;
                o.cap_  = 0u;
                o.len_  = 0u;
                o.tag_  = 0u;
            }
            return *this;
        }

        void release() noexcept {
            if (pool_ && slot_ >= 0) {
                pool_->release_slot(slot_);
            }
            pool_ = nullptr;
            slot_ = kInvalidSlot;
            ptr_  = nullptr;
            cap_  = 0u;
            len_  = 0u;
            tag_  = 0u;
        }

        bool           valid() const noexcept { return ptr_ != nullptr && slot_ >= 0; }
        uint8_t       *data() noexcept { return ptr_; }
        const uint8_t *data() const noexcept { return ptr_; }
        float         *data_f32() noexcept { return reinterpret_cast<float *>(ptr_); }
        const float   *data_f32() const noexcept { return reinterpret_cast<const float *>(ptr_); }
        size_t         capacity() const noexcept { return cap_; }
        size_t         size() const noexcept { return len_; }
        void           set_size(size_t n) noexcept { len_ = (n <= cap_) ? n : cap_; }
        uint64_t       tag() const noexcept { return tag_; }
        void           set_tag(uint64_t t) noexcept { tag_ = t; }
        int32_t        slot_index() const noexcept { return slot_; }

    private:
        PreFaultedFixedPool *pool_ = nullptr;
        int32_t              slot_ = kInvalidSlot;
        uint8_t             *ptr_  = nullptr;
        size_t               cap_  = 0u;
        size_t               len_  = 0u;
        uint64_t             tag_  = 0u;
    };

    explicit PreFaultedFixedPool(size_t slot_bytes, uint32_t num_slots = kDefaultSlots)
        : PreFaultedFixedPool(num_slots, slot_bytes, 0u, 0u) {}

    PreFaultedFixedPool(uint32_t small_slots, size_t small_bytes,
                        uint32_t large_slots, size_t large_bytes) {
        const uint32_t s_cnt = std::min<uint32_t>(small_slots, kMaxSlots);
        const uint32_t l_cnt = std::min<uint32_t>(large_slots, kMaxSlots - s_cnt);
        num_small_ = s_cnt;
        num_large_ = l_cnt;
        num_slots_ = s_cnt + l_cnt;
        small_bytes_ = align64(small_bytes);
        large_bytes_ = align64(large_bytes);
        max_slot_bytes_ = std::max(small_bytes_, large_bytes_);

        uint32_t init_mask = 0u;
        uint32_t small_mask = 0u;
        uint32_t large_mask = 0u;
        size_t total_pf = 0u;

        for (uint32_t i = 0u; i < num_slots_; ++i) {
            const bool is_small = (i < num_small_);
            const size_t cap = is_small ? small_bytes_ : large_bytes_;
            if (cap == 0u) continue;
            void *p = nullptr;
#if !defined(_WIN32)
            if (::posix_memalign(&p, 64u, cap) != 0) p = nullptr;
#  ifdef MADV_HUGEPAGE
            if (p) (void)::madvise(p, cap, MADV_HUGEPAGE);
#  endif
#  ifdef MADV_WILLNEED
            if (p) (void)::madvise(p, cap, MADV_WILLNEED);
#  endif
#else
            p = std::malloc(cap);
#endif
            if (p) {

                uint8_t *bp = static_cast<uint8_t *>(p);
                std::memset(bp, 0, cap);
                slots_[i].ptr = bp;
                slots_[i].cap = cap;
                const uint32_t bit = (1u << i);
                init_mask |= bit;
                if (is_small) small_mask |= bit;
                else          large_mask |= bit;
                total_pf += cap;
            }
        }
        small_mask_       = small_mask;
        large_mask_       = large_mask;
        prefaulted_bytes_ = total_pf;
        free_mask_.store(init_mask, std::memory_order_release);
    }

    ~PreFaultedFixedPool() {
        abort();
        for (uint32_t i = 0u; i < num_slots_; ++i) {
            if (slots_[i].ptr) {
                std::free(slots_[i].ptr);
                slots_[i].ptr = nullptr;
                slots_[i].cap = 0u;
            }
        }
    }

    PreFaultedFixedPool(const PreFaultedFixedPool &) = delete;
    PreFaultedFixedPool &operator=(const PreFaultedFixedPool &) = delete;

    SlotLease try_acquire(size_t min_bytes = 0u) noexcept {
        if (min_bytes > max_slot_bytes_) {
            alloc_misses_.fetch_add(1u, std::memory_order_relaxed);
            return SlotLease{};
        }
        uint32_t elig = 0u;
        if (min_bytes <= small_bytes_) elig |= small_mask_;
        if (min_bytes <= large_bytes_) elig |= large_mask_;
        if (elig == 0u) {
            alloc_misses_.fetch_add(1u, std::memory_order_relaxed);
            return SlotLease{};
        }

        uint32_t cur = free_mask_.load(std::memory_order_acquire);
        for (;;) {
            const uint32_t avail = cur & elig;
            if (avail == 0u) {
                alloc_misses_.fetch_add(1u, std::memory_order_relaxed);
                return SlotLease{};
            }
            const uint32_t idx  = ctz32(avail);
            const uint32_t next = cur & ~(1u << idx);
            if (free_mask_.compare_exchange_weak(cur, next,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
                alloc_hits_.fetch_add(1u, std::memory_order_relaxed);
                const uint32_t in_use = num_slots_ - popcnt32(next);
                uint32_t pk = peak_in_use_.load(std::memory_order_relaxed);
                while (in_use > pk && !peak_in_use_.compare_exchange_weak(pk, in_use, std::memory_order_relaxed)) {}
                return SlotLease(this, static_cast<int32_t>(idx), slots_[idx].ptr, slots_[idx].cap);
            }
        }
    }

    SlotLease acquire_wait(size_t min_bytes = 0u, int spin_iters = 128, uint64_t *blocked_us_out = nullptr) {
        if (min_bytes > max_slot_bytes_) {
            alloc_misses_.fetch_add(1u, std::memory_order_relaxed);
            return SlotLease{};
        }
        SlotLease ls = try_acquire_no_miss_count(min_bytes);
        if (ls.valid()) return ls;

        const auto t0 = std::chrono::steady_clock::now();
        for (int s = 0; s < spin_iters; ++s) {
            if (aborted_.load(std::memory_order_acquire)) return SlotLease{};
            ls = try_acquire_no_miss_count(min_bytes);
            if (ls.valid()) {
                const uint64_t us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                wait_acquire_us_.fetch_add(us, std::memory_order_relaxed);
                if (blocked_us_out) *blocked_us_out += us;
                return ls;
            }
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#else
            std::this_thread::yield();
#endif
        }

        const uint32_t elig = eligible_mask(min_bytes);
        for (;;) {
            ls = try_acquire_no_miss_count(min_bytes);
            if (ls.valid()) {
                const uint64_t us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t0).count());
                wait_acquire_us_.fetch_add(us, std::memory_order_relaxed);
                if (blocked_us_out) *blocked_us_out += us;
                return ls;
            }
            if (aborted_.load(std::memory_order_acquire)) return SlotLease{};
            std::unique_lock<std::mutex> lk(wait_mu_);
            waiters_.fetch_add(1u, std::memory_order_seq_cst);
            if ((free_mask_.load(std::memory_order_seq_cst) & elig) == 0u &&
                !aborted_.load(std::memory_order_seq_cst)) {
                cv_avail_.wait(lk, [&]() {
                    return aborted_.load(std::memory_order_acquire) ||
                           ((free_mask_.load(std::memory_order_acquire) & elig) != 0u);
                });
            }
            waiters_.fetch_sub(1u, std::memory_order_seq_cst);
        }
    }

    void abort() {
        {
            std::lock_guard<std::mutex> lk(wait_mu_);
            aborted_.store(true, std::memory_order_seq_cst);
        }
        cv_avail_.notify_all();
    }

    void reset_abort() {
        aborted_.store(false, std::memory_order_release);
    }

    uint64_t alloc_hits() const noexcept { return alloc_hits_.load(std::memory_order_relaxed); }
    uint64_t alloc_misses() const noexcept { return alloc_misses_.load(std::memory_order_relaxed); }
    uint64_t wait_acquire_us() const noexcept { return wait_acquire_us_.load(std::memory_order_relaxed); }
    uint32_t peak_in_use() const noexcept { return peak_in_use_.load(std::memory_order_relaxed); }
    uint32_t slot_count() const noexcept { return num_slots_; }
    size_t   small_slot_bytes() const noexcept { return small_bytes_; }
    size_t   large_slot_bytes() const noexcept { return large_bytes_; }
    size_t   max_slot_bytes() const noexcept { return max_slot_bytes_; }
    size_t   prefaulted_bytes() const noexcept { return prefaulted_bytes_; }
    uint32_t active_leases() const noexcept {
        return num_slots_ - popcnt32(free_mask_.load(std::memory_order_acquire));
    }

    void reset_stats() noexcept {
        alloc_hits_.store(0u, std::memory_order_relaxed);
        alloc_misses_.store(0u, std::memory_order_relaxed);
        wait_acquire_us_.store(0u, std::memory_order_relaxed);
        peak_in_use_.store(active_leases(), std::memory_order_relaxed);
    }

private:
    struct alignas(64) Slot {
        uint8_t *ptr = nullptr;
        size_t   cap = 0u;
    };

    static inline size_t align64(size_t n) noexcept {
        return (n + 63u) & ~static_cast<size_t>(63u);
    }

    static inline uint32_t ctz32(uint32_t v) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        return static_cast<uint32_t>(__builtin_ctz(v));
#else
        uint32_t c = 0u;
        while ((v & 1u) == 0u) { v >>= 1u; ++c; }
        return c;
#endif
    }

    static inline uint32_t popcnt32(uint32_t v) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        return static_cast<uint32_t>(__builtin_popcount(v));
#else
        uint32_t c = 0u;
        while (v) { v &= (v - 1u); ++c; }
        return c;
#endif
    }

    uint32_t eligible_mask(size_t min_bytes) const noexcept {
        uint32_t elig = 0u;
        if (min_bytes <= small_bytes_) elig |= small_mask_;
        if (min_bytes <= large_bytes_) elig |= large_mask_;
        return elig;
    }

    SlotLease try_acquire_no_miss_count(size_t min_bytes) noexcept {
        const uint32_t elig = eligible_mask(min_bytes);
        if (elig == 0u) return SlotLease{};
        uint32_t cur = free_mask_.load(std::memory_order_acquire);
        for (;;) {
            const uint32_t avail = cur & elig;
            if (avail == 0u) return SlotLease{};
            const uint32_t idx  = ctz32(avail);
            const uint32_t next = cur & ~(1u << idx);
            if (free_mask_.compare_exchange_weak(cur, next,
                                                 std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
                alloc_hits_.fetch_add(1u, std::memory_order_relaxed);
                const uint32_t in_use = num_slots_ - popcnt32(next);
                uint32_t pk = peak_in_use_.load(std::memory_order_relaxed);
                while (in_use > pk && !peak_in_use_.compare_exchange_weak(pk, in_use, std::memory_order_relaxed)) {}
                return SlotLease(this, static_cast<int32_t>(idx), slots_[idx].ptr, slots_[idx].cap);
            }
        }
    }

    void release_slot(int32_t slot) noexcept {
        if (slot < 0 || static_cast<uint32_t>(slot) >= num_slots_) return;
        free_mask_.fetch_or(1u << static_cast<uint32_t>(slot), std::memory_order_seq_cst);
        if (waiters_.load(std::memory_order_seq_cst) > 0u) {
            std::lock_guard<std::mutex> lk(wait_mu_);
            cv_avail_.notify_all();
        }
    }

    uint32_t                       num_slots_        = 0u;
    uint32_t                       num_small_        = 0u;
    uint32_t                       num_large_        = 0u;
    uint32_t                       small_mask_       = 0u;
    uint32_t                       large_mask_       = 0u;
    size_t                         small_bytes_      = 0u;
    size_t                         large_bytes_      = 0u;
    size_t                         max_slot_bytes_   = 0u;
    size_t                         prefaulted_bytes_ = 0u;
    std::array<Slot, kMaxSlots>    slots_{};

    alignas(64) std::atomic<uint32_t> free_mask_{0u};
    alignas(64) std::atomic<uint32_t> waiters_{0u};
    alignas(64) std::atomic<bool>     aborted_{false};
    alignas(64) std::atomic<uint64_t> alloc_hits_{0u};
    alignas(64) std::atomic<uint64_t> alloc_misses_{0u};
    alignas(64) std::atomic<uint64_t> wait_acquire_us_{0u};
    alignas(64) std::atomic<uint32_t> peak_in_use_{0u};

    std::mutex              wait_mu_;
    std::condition_variable cv_avail_;
};

class ZeroCopySpscSlotChannel {
public:
    using SlotLease = PreFaultedFixedPool::SlotLease;

    explicit ZeroCopySpscSlotChannel(size_t slot_bytes,
                                     uint32_t num_slots = PreFaultedFixedPool::kDefaultSlots,
                                     int spin_iters = 64)
        : pool_(slot_bytes, num_slots),
          ring_(std::max<size_t>(16u, next_pow2_min4(num_slots)), spin_iters) {}

    ZeroCopySpscSlotChannel(uint32_t small_slots, size_t small_bytes,
                            uint32_t large_slots, size_t large_bytes,
                            int spin_iters = 64)
        : pool_(small_slots, small_bytes, large_slots, large_bytes),
          ring_(std::max<size_t>(16u, next_pow2_min4(small_slots + large_slots)), spin_iters) {}

    ZeroCopySpscSlotChannel(const ZeroCopySpscSlotChannel &) = delete;
    ZeroCopySpscSlotChannel &operator=(const ZeroCopySpscSlotChannel &) = delete;

    SlotLease acquire_slot(size_t min_bytes = 0u, uint64_t *blocked_us_out = nullptr) {
        return pool_.acquire_wait(min_bytes, 128, blocked_us_out);
    }

    SlotLease try_acquire_slot(size_t min_bytes = 0u) noexcept {
        return pool_.try_acquire(min_bytes);
    }

    bool push_slot(SlotLease &&lease, uint64_t *blocked_us_out = nullptr) {
        return ring_.push(std::move(lease), blocked_us_out);
    }

    bool try_push_slot(SlotLease &lease) {
        return ring_.try_push(lease);
    }

    bool pop_slot(SlotLease &lease_out, uint64_t *blocked_us_out = nullptr) {
        return ring_.pop(lease_out, blocked_us_out);
    }

    bool try_pop_slot(SlotLease &lease_out) {
        return ring_.try_pop(lease_out);
    }

    void close() { ring_.close(); }
    void abort() {
        pool_.abort();
        ring_.abort();
    }

    const PreFaultedFixedPool &pool() const noexcept { return pool_; }
    PreFaultedFixedPool       &pool() noexcept { return pool_; }
    double wait_push_ms() const { return ring_.wait_push_ms(); }
    double wait_pop_ms()  const { return ring_.wait_pop_ms(); }

private:
    PreFaultedFixedPool         pool_;
    LockFreeSpscRing<SlotLease> ring_;
};

}

#endif
