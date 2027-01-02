#ifndef HF_WIRE_FAST_CODEC_H
#define HF_WIRE_FAST_CODEC_H

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#include "hf_cpu_affinity_v5p2.h"

#if defined(__aarch64__) || defined(__ARM_NEON)
#  include <arm_neon.h>
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#  include <arm_acle.h>
#endif
#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
#  include <nmmintrin.h>
#endif

namespace hf {
namespace wire_fast {

static constexpr uint32_t kMagicFp16Outlier   = 0x314F4648u;
static constexpr uint32_t kMagicDelta6Safe    = 0x53364648u;
static constexpr uint32_t kMagicDelta8Safe    = 0x53384648u;
static constexpr uint32_t kGroupSize          = 64u;
static constexpr uint32_t kMaxSlots           = 8u;
static constexpr uint32_t kMaxSubs            = 16u;
static constexpr uint32_t kMaxThreads         = 8u;
static constexpr float    kFp16SafeThresh     = 32768.0f;
static constexpr float    kFp16MaxFinite      = 65504.0f;
static constexpr float    kMinColRms          = 1e-6f;
static constexpr float    kMaxColRms          = 262144.0f;
static constexpr float    kMinGroupScale      = 1e-6f;
static constexpr float    kDefaultZThrDelta6  = 10.0f;
static constexpr float    kDefaultZThrDelta8  = 16.0f;

enum FastWireEncoding : uint16_t {
    FAST_ENC_FP32_EXACT   = 2u,
    FAST_ENC_FP16_OUTLIER = 5u,
    FAST_ENC_DELTA6_SAFE  = 13u,
    FAST_ENC_DELTA8_SAFE  = 14u,
};

enum DeltaSafeFlags : uint32_t {
    kFlagIsDelta     = 1u << 0,
    kFlagHasAlpha    = 1u << 1,
    kFlagCommitBase  = 1u << 2,
    kFlagBits8       = 1u << 3,
    kFlagZeroClip    = 1u << 4,
};

#if defined(__GNUC__) || defined(__clang__)
#  define HF_WF_PACKED __attribute__((packed))
#  define HF_WF_LIKELY(x)   __builtin_expect(!!(x), 1)
#  define HF_WF_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#  define HF_WF_PACKED
#  define HF_WF_LIKELY(x)   (x)
#  define HF_WF_UNLIKELY(x) (x)
#endif

struct HF_WF_PACKED Fp16OutlierHdr {
    uint32_t sub_magic;
    uint32_t outlier_count;
    float    threshold;
    uint32_t reserved;
};
static_assert(sizeof(Fp16OutlierHdr) == 16u, "Fp16OutlierHdr must be 16 bytes");

struct HF_WF_PACKED OutlierEntry {
    uint32_t idx;
    float    val;
};
static_assert(sizeof(OutlierEntry) == 8u, "OutlierEntry must be 8 bytes");

struct HF_WF_PACKED DeltaSafeHdr {
    uint32_t sub_magic;
    uint32_t rows;
    uint32_t cols;
    uint32_t n_txt_rows;
    uint32_t flags;
    uint32_t step_idx;
    uint16_t image_slot;
    uint16_t sub_idx;
    uint32_t num_elem_bypass;
};
static_assert(sizeof(DeltaSafeHdr) == 32u, "DeltaSafeHdr must be 32 bytes");

struct FastCodecDiag {
    size_t   payload_bytes   = 0u;
    uint32_t sparse_outliers = 0u;
    uint32_t nonfinite_count = 0u;
    uint32_t crc32c          = 0u;
    bool     used_delta      = false;
    uint8_t  delta_bits      = 16u;
};

inline uint16_t f32_to_f16_rne_scalar(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const uint32_t exp  = (u >> 23u) & 0xFFu;
    const uint32_t man  = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (man != 0u) return static_cast<uint16_t>(sign | 0x7E00u | (man >> 13u));
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t sig   = man | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t hman = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t mid = 1u << (shift - 1u);
        if (rem > mid || (rem == mid && (hman & 1u) != 0u)) ++hman;
        return static_cast<uint16_t>(sign | hman);
    }
    uint32_t hman = man >> 13u;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hman & 1u) != 0u)) ++hman;
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(new_exp) << 10u) + hman));
}

inline float f16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    uint32_t man = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            exp = 127u - 14u;
            while ((man & 0x400u) == 0u) {
                man <<= 1u;
                --exp;
            }
            man &= 0x3FFu;
            u = sign | (exp << 23u) | (man << 13u);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (man << 13u);
    } else {
        u = sign | ((exp + 112u) << 23u) | (man << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline uint16_t f32_to_f16_fast(float f) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    return vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(f))), 0);
#else
    return f32_to_f16_rne_scalar(f);
#endif
}

inline float f16_to_f32_fast(uint16_t h) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
#else
    return f16_to_f32_scalar(h);
#endif
}

inline uint16_t sanitize_f16_bits(uint16_t h) noexcept {
    if ((h & 0x7C00u) != 0x7C00u) return h;
    if ((h & 0x03FFu) != 0u) return 0u;
    return static_cast<uint16_t>((h & 0x8000u) | 0x7BFFu);
}

inline float sanitize_recon_f32(float x) noexcept {
    if (!std::isfinite(x)) return 0.0f;
    if (x >  kFp16MaxFinite) return  kFp16MaxFinite;
    if (x < -kFp16MaxFinite) return -kFp16MaxFinite;
    return x;
}

inline uint16_t clamp_f32_to_f16_finite(float x) noexcept {
    if (!std::isfinite(x)) return 0u;
    if (x >  kFp16MaxFinite) x =  kFp16MaxFinite;
    if (x < -kFp16MaxFinite) x = -kFp16MaxFinite;
    return f32_to_f16_fast(x);
}

inline uint16_t f32_to_bf16_rne_scalar(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_to_f32_scalar(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
inline float32x4_t clamp_f32x4_finite_neon(float32x4_t v) noexcept {
    const float32x4_t vhi   = vdupq_n_f32(kFp16MaxFinite);
    const float32x4_t vlo   = vdupq_n_f32(-kFp16MaxFinite);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    const uint32x4_t  ok    = vceqq_f32(v, v);
    const float32x4_t cln   = vbslq_f32(ok, v, vzero);
    return vmaxnmq_f32(vlo, vminnmq_f32(vhi, cln));
}

inline uint16x4_t clamp_f32x4_to_f16_safe_neon(float32x4_t v) noexcept {
    return vreinterpret_u16_f16(vcvt_f16_f32(clamp_f32x4_finite_neon(v)));
}

inline void bf16x8_to_f32x4x2_neon(uint16x8_t u, float32x4_t &lo, float32x4_t &hi) noexcept {
    lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16));
    hi = vreinterpretq_f32_u32(vshll_high_n_u16(u, 16));
}

inline uint16x4_t f32x4_to_bf16_rne_finite_neon(float32x4_t v) noexcept {
    const uint32x4_t v_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v_one  = vdupq_n_u32(1u);
    const uint32x4_t u      = vreinterpretq_u32_f32(v);
    const uint32x4_t r      = vaddq_u32(u, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u, 16), v_one)));
    return vshrn_n_u32(r, 16);
}
#endif

inline int round_rne_clamp_i32(float x, int lo, int hi) noexcept {
    if (!std::isfinite(x)) return 0;
    const float r = std::nearbyintf(x);
    if (r <= static_cast<float>(lo)) return lo;
    if (r >= static_cast<float>(hi)) return hi;
    return static_cast<int>(r);
}

namespace detail {

inline const std::array<std::array<uint32_t, 256>, 8> &crc32c_tables() noexcept {
    static const auto tbl = []() {
        std::array<std::array<uint32_t, 256>, 8> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1u)) : (c >> 1u);
            }
            t[0][i] = c;
        }
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = t[0][i];
            for (size_t k = 1u; k < 8u; ++k) {
                c = t[0][c & 0xFFu] ^ (c >> 8u);
                t[k][i] = c;
            }
        }
        return t;
    }();
    return tbl;
}

inline uint32_t gf2_mat_vec(const uint32_t mat[32], uint32_t vec) noexcept {
    uint32_t sum = 0u;
    int i = 0;
    while (vec != 0u) {
        if (vec & 1u) sum ^= mat[i];
        vec >>= 1u;
        ++i;
    }
    return sum;
}

inline void gf2_mat_sq(uint32_t sq[32], const uint32_t mat[32]) noexcept {
    for (int n = 0; n < 32; ++n) sq[n] = gf2_mat_vec(mat, mat[n]);
}

}

inline uint32_t crc32c_fast(const void *data, size_t nbytes, uint32_t init = 0u) noexcept {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint32_t crc = ~init;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    while (nbytes >= 24u) {
        uint64_t w0 = 0u, w1 = 0u, w2 = 0u;
        std::memcpy(&w0, p +  0u, 8u);
        std::memcpy(&w1, p +  8u, 8u);
        std::memcpy(&w2, p + 16u, 8u);
        crc = __crc32cd(crc, w0);
        crc = __crc32cd(crc, w1);
        crc = __crc32cd(crc, w2);
        p += 24u;
        nbytes -= 24u;
    }
    while (nbytes >= 8u) {
        uint64_t w = 0u;
        std::memcpy(&w, p, 8u);
        crc = __crc32cd(crc, w);
        p += 8u;
        nbytes -= 8u;
    }
    while (nbytes >= 4u) {
        uint32_t w = 0u;
        std::memcpy(&w, p, 4u);
        crc = __crc32cw(crc, w);
        p += 4u;
        nbytes -= 4u;
    }
    while (nbytes > 0u) {
        crc = __crc32cb(crc, *p++);
        --nbytes;
    }
#elif defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
    uint64_t crc64 = crc;
    while (nbytes >= 24u) {
        uint64_t w0 = 0u, w1 = 0u, w2 = 0u;
        std::memcpy(&w0, p +  0u, 8u);
        std::memcpy(&w1, p +  8u, 8u);
        std::memcpy(&w2, p + 16u, 8u);
        crc64 = _mm_crc32_u64(crc64, w0);
        crc64 = _mm_crc32_u64(crc64, w1);
        crc64 = _mm_crc32_u64(crc64, w2);
        p += 24u;
        nbytes -= 24u;
    }
    while (nbytes >= 8u) {
        uint64_t w = 0u;
        std::memcpy(&w, p, 8u);
        crc64 = _mm_crc32_u64(crc64, w);
        p += 8u;
        nbytes -= 8u;
    }
    crc = static_cast<uint32_t>(crc64);
    while (nbytes > 0u) {
        crc = _mm_crc32_u8(crc, *p++);
        --nbytes;
    }
#else
    const auto &t = detail::crc32c_tables();
    while (nbytes >= 8u) {
        uint32_t lo = 0u, hi = 0u;
        std::memcpy(&lo, p + 0u, 4u);
        std::memcpy(&hi, p + 4u, 4u);
        crc ^= lo;
        crc = t[7][crc & 0xFFu] ^ t[6][(crc >> 8u) & 0xFFu] ^
              t[5][(crc >> 16u) & 0xFFu] ^ t[4][crc >> 24u] ^
              t[3][hi & 0xFFu] ^ t[2][(hi >> 8u) & 0xFFu] ^
              t[1][(hi >> 16u) & 0xFFu] ^ t[0][hi >> 24u];
        p += 8u;
        nbytes -= 8u;
    }
    while (nbytes > 0u) {
        crc = t[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8u);
        --nbytes;
    }
#endif
    return ~crc;
}

inline uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, size_t len2) noexcept {
    if (len2 == 0u) return crc1;
    uint32_t odd[32];
    uint32_t even[32];
    odd[0] = 0x82F63B78u;
    uint32_t row = 1u;
    for (int n = 1; n < 32; ++n) {
        odd[n] = row;
        row <<= 1u;
    }
    detail::gf2_mat_sq(even, odd);
    detail::gf2_mat_sq(odd, even);
    do {
        detail::gf2_mat_sq(even, odd);
        if (len2 & 1u) crc1 = detail::gf2_mat_vec(even, crc1);
        len2 >>= 1u;
        if (len2 == 0u) break;
        detail::gf2_mat_sq(odd, even);
        if (len2 & 1u) crc1 = detail::gf2_mat_vec(odd, crc1);
        len2 >>= 1u;
    } while (len2 != 0u);
    return crc1 ^ crc2;
}

struct alignas(64) FastSpinBarrier {
    uint32_t target = 1u;
    alignas(64) std::atomic<uint32_t> count{0u};
    alignas(64) std::atomic<uint32_t> gen{0u};

    explicit FastSpinBarrier(uint32_t n) : target(n) {}

    void wait() noexcept {
        if (target <= 1u) return;
        const uint32_t my_gen = gen.load(std::memory_order_acquire);
        if (count.fetch_add(1u, std::memory_order_acq_rel) + 1u == target) {
            count.store(0u, std::memory_order_relaxed);
            gen.store(my_gen + 1u, std::memory_order_release);
        } else {
            uint32_t spins = 0u;
            while (gen.load(std::memory_order_acquire) == my_gen) {
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#endif
                if (++spins >= 64u) {
                    std::this_thread::yield();
                    spins = 0u;
                }
            }
        }
    }
};

inline std::atomic<int> &wire_pool_threads_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void set_wire_pool_threads_override(int n) {
    wire_pool_threads_override_slot().store(n, std::memory_order_release);
}

inline uint32_t active_wire_pool_threads() {
    const int ov = wire_pool_threads_override_slot().load(std::memory_order_acquire);
    if (ov >= 1) return std::min<uint32_t>(kMaxThreads, static_cast<uint32_t>(ov));
    const char *e = std::getenv("HF_WIRE_POOL_THREADS");
    if (e && e[0]) {
        const int v = std::atoi(e);
        if (v >= 1) return std::min<uint32_t>(kMaxThreads, static_cast<uint32_t>(v));
    }
    return hf::cpu_aff::exp5_affinity_fix_enabled() ? 4u : 6u;
}

class FastWirePool {
public:
    static constexpr uint32_t kDefaultThreads = 6u;

    static uint32_t active_threads() { return active_wire_pool_threads(); }

    explicit FastWirePool(uint32_t req_threads = kDefaultThreads) {
        const unsigned hw = std::thread::hardware_concurrency();
        const uint32_t cap = std::min<uint32_t>(kMaxThreads, std::max<uint32_t>(1u, req_threads));
        num_threads_ = (hw > 0u) ? std::min<uint32_t>(cap, hw) : cap;
        if (num_threads_ > 1u) {
            workers_.reserve(num_threads_ - 1u);
            for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
                workers_.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }

    ~FastWirePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_seq_cst);
            gen_.fetch_add(1u, std::memory_order_seq_cst);
        }
        cv_.notify_all();
        for (auto &w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    FastWirePool(const FastWirePool &) = delete;
    FastWirePool &operator=(const FastWirePool &) = delete;

    static FastWirePool &tx_pool() {
        static FastWirePool p(kDefaultThreads);
        return p;
    }
    static FastWirePool &rx_pool() {
        static FastWirePool p(kDefaultThreads);
        return p;
    }

    uint32_t num_threads() const noexcept { return num_threads_; }

    template <typename Fn>
    void parallel_run(uint32_t ntasks, Fn &&fn) {
        const uint32_t eff = std::min<uint32_t>(std::max<uint32_t>(1u, ntasks), num_threads_);
        if (eff <= 1u || workers_.empty()) {
            fn(0u);
            return;
        }
        using FnT = std::remove_reference_t<Fn>;
        std::lock_guard<std::mutex> run_lk(run_mu_);
        fn_call_    = [](void *p, uint32_t tid) { (*static_cast<FnT *>(p))(tid); };
        fn_ctx_     = &fn;
        cur_ntasks_ = eff;
        remaining_.store(eff - 1u, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0u) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_.notify_all();
        }
        fn(0u);
        uint32_t spins = 0u;
        while (remaining_.load(std::memory_order_acquire) != 0u) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
            if (++spins >= 128u) {
                std::this_thread::yield();
                spins = 0u;
            }
        }
    }

private:
    void worker_loop(uint32_t tid) {
        (void)hf::cpu_aff::restore_allowed_mask("hf_wire_w");
        uint64_t my_gen = 0u;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                uint32_t spin = 0u;
                while ((g = gen_.load(std::memory_order_acquire)) == my_gen &&
                       !stop_.load(std::memory_order_acquire) && spin < 16384u) {
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#else
                    if ((spin & 511u) == 511u) std::this_thread::yield();
#endif
                    ++spin;
                }
                if (g == my_gen && !stop_.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.fetch_add(1u, std::memory_order_seq_cst);
                    g = gen_.load(std::memory_order_seq_cst);
                    if (g == my_gen && !stop_.load(std::memory_order_seq_cst)) {
                        cv_.wait(lk, [&]() {
                            return stop_.load(std::memory_order_acquire) ||
                                   gen_.load(std::memory_order_acquire) != my_gen;
                        });
                    }
                    sleeping_.fetch_sub(1u, std::memory_order_seq_cst);
                    g = gen_.load(std::memory_order_acquire);
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            my_gen = g;
            if (tid < cur_ntasks_ && fn_call_) {
                fn_call_(fn_ctx_, tid);
                remaining_.fetch_sub(1u, std::memory_order_acq_rel);
            }
        }
    }

    uint32_t                        num_threads_ = 1u;
    std::vector<std::thread>        workers_;
    std::mutex                      run_mu_;
    std::mutex                      mu_;
    std::condition_variable         cv_;
    void                          (*fn_call_)(void *, uint32_t) = nullptr;
    void                           *fn_ctx_      = nullptr;
    uint32_t                        cur_ntasks_  = 0u;
    alignas(64) std::atomic<uint64_t> gen_{0u};
    alignas(64) std::atomic<uint32_t> remaining_{0u};
    alignas(64) std::atomic<uint32_t> sleeping_{0u};
    alignas(64) std::atomic<bool>     stop_{false};
};

struct DeltaSafeSubBuf {
    uint32_t              rows      = 0u;
    uint32_t              cols      = 0u;
    uint32_t              last_step = 0xFFFFFFFFu;
    uint64_t              epoch     = 0u;
    std::vector<uint16_t> base_f16;

    bool matches(uint64_t ep, uint32_t expect_step, uint32_t r, uint32_t c) const noexcept {
        return epoch == ep && last_step == expect_step && rows == r && cols == c &&
               base_f16.size() == static_cast<size_t>(r) * static_cast<size_t>(c);
    }

    uint16_t *prepare(uint64_t ep, uint32_t r, uint32_t c) {
        const size_t n = static_cast<size_t>(r) * static_cast<size_t>(c);
        if (base_f16.size() != n) base_f16.resize(n);
        rows  = r;
        cols  = c;
        epoch = ep;
        return base_f16.data();
    }
};

struct DeltaSafePeerState {
    uint64_t epoch = 1u;
    std::array<std::array<DeltaSafeSubBuf, kMaxSubs>, kMaxSlots> subs{};

    void reset_epoch() noexcept {
        ++epoch;
        if (epoch == 0u) epoch = 1u;
    }

    void clear_memory() {
        reset_epoch();
        for (auto &sl : subs) {
            for (auto &sb : sl) {
                sb.last_step = 0xFFFFFFFFu;
                std::vector<uint16_t>().swap(sb.base_f16);
            }
        }
    }

    DeltaSafeSubBuf *slot_for(uint32_t image_id, uint32_t sub_idx) noexcept {
        if (sub_idx >= kMaxSubs) return nullptr;
        return &subs[image_id % kMaxSlots][sub_idx];
    }

    bool record_from_fp16_outlier_payload(uint32_t image_id, uint32_t sub_idx, uint32_t step_idx,
                                          uint32_t rows, uint32_t cols,
                                          const uint8_t *payload, size_t payload_len) {
        if (!payload || payload_len < sizeof(Fp16OutlierHdr)) return false;
        Fp16OutlierHdr hdr{};
        std::memcpy(&hdr, payload, sizeof(hdr));
        if (hdr.sub_magic != kMagicFp16Outlier) return false;
        const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
        const size_t f16_bytes = numel * sizeof(uint16_t);
        const size_t sp_bytes  = static_cast<size_t>(hdr.outlier_count) * sizeof(OutlierEntry);
        if (payload_len != sizeof(Fp16OutlierHdr) + f16_bytes + sp_bytes) return false;

        DeltaSafeSubBuf *sb = slot_for(image_id, sub_idx);
        if (!sb) return false;
        uint16_t *dst = sb->prepare(epoch, rows, cols);
        if (f16_bytes > 0u) {
            std::memcpy(dst, payload + sizeof(Fp16OutlierHdr), f16_bytes);
            for (size_t i = 0u; i < numel; ++i) {
                if ((dst[i] & 0x7C00u) == 0x7C00u) dst[i] = sanitize_f16_bits(dst[i]);
            }
        }

        const uint8_t *sp = payload + sizeof(Fp16OutlierHdr) + f16_bytes;
        for (uint32_t k = 0u; k < hdr.outlier_count; ++k) {
            OutlierEntry e{};
            std::memcpy(&e, sp + static_cast<size_t>(k) * sizeof(e), sizeof(e));
            if (e.idx < numel && std::isfinite(e.val)) {
                dst[e.idx] = clamp_f32_to_f16_finite(e.val);
            }
        }
        sb->last_step = step_idx;
        return true;
    }
};

struct FastCodecScratch {
    uint32_t stride_cols = 0u;
    std::vector<double> acc_xx;
    std::vector<double> acc_xb;
    std::vector<double> acc_bb;
    std::vector<float>  alpha_f32;
    std::vector<float>  col_inv;
    std::array<std::vector<OutlierEntry>, kMaxThreads> sp;

    void prepare(uint32_t nth, uint32_t cols) {
        const uint32_t aligned = (cols + 15u) & ~15u;
        stride_cols = aligned;
        if (cols > 0u) {
            const size_t n2 = static_cast<size_t>(nth) * static_cast<size_t>(aligned);
            if (acc_xx.size()    < n2)      acc_xx.resize(n2);
            if (acc_xb.size()    < n2)      acc_xb.resize(n2);
            if (acc_bb.size()    < n2)      acc_bb.resize(n2);
            if (alpha_f32.size() < aligned) alpha_f32.resize(aligned);
            if (col_inv.size()   < aligned) col_inv.resize(aligned);
        }
        for (uint32_t t = 0u; t < nth && t < kMaxThreads; ++t) {
            sp[t].clear();
        }
    }
};

namespace kernels {

#if defined(__aarch64__) && defined(__ARM_NEON)

inline void emit_masked_outliers_4(const float *src, uint32_t base_idx, uint32x4_t ok_mask,
                                   std::vector<OutlierEntry> &out_vec, uint32_t &loc_nf) {
    static const uint32_t kLaneBits[4] = {1u, 2u, 4u, 8u};
    const uint32x4_t bad = vmvnq_u32(ok_mask);
    uint32_t bits = vaddvq_u32(vandq_u32(bad, vld1q_u32(kLaneBits)));
    while (bits != 0u) {
        const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(bits));
        bits &= (bits - 1u);
        const float v = src[lane];
        if (!std::isfinite(v)) ++loc_nf;
        out_vec.push_back(OutlierEntry{base_idx + lane, v});
    }
}

inline void emit_masked_outliers_4_bf16(const uint16_t *src_bf16, uint32_t base_idx, uint32x4_t ok_mask,
                                        std::vector<OutlierEntry> &out_vec, uint32_t &loc_nf) {
    static const uint32_t kLaneBits[4] = {1u, 2u, 4u, 8u};
    const uint32x4_t bad = vmvnq_u32(ok_mask);
    uint32_t bits = vaddvq_u32(vandq_u32(bad, vld1q_u32(kLaneBits)));
    while (bits != 0u) {
        const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(bits));
        bits &= (bits - 1u);
        const float v = bf16_to_f32_scalar(src_bf16[lane]);
        if (!std::isfinite(v)) ++loc_nf;
        out_vec.push_back(OutlierEntry{base_idx + lane, v});
    }
}
#endif

inline uint32_t fp16_outlier_encode_range_neon(const float * __restrict src,
                                               size_t i0, size_t i1,
                                               uint16_t * __restrict dst16,
                                               uint16_t * __restrict base_copy,
                                               std::vector<OutlierEntry> &out_vec,
                                               uint32_t &loc_nf,
                                               float thresh = kFp16SafeThresh,
                                               bool compute_crc = true) {
    uint32_t crc = 0u;
    static constexpr size_t kL1Chunk = 2048u;
    size_t i = i0;

#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vthr  = vdupq_n_f32(thresh);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
#endif

    while (i < i1) {
        const size_t blk_end = std::min<size_t>(i1, i + kL1Chunk);
        size_t j = i;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; j + 32u <= blk_end; j += 32u) {
            if (j + 128u < blk_end) {
                __builtin_prefetch(src + j + 128u, 0, 0);
            }
            const float32x4_t f0 = vld1q_f32(src + j +  0u);
            const float32x4_t f1 = vld1q_f32(src + j +  4u);
            const float32x4_t f2 = vld1q_f32(src + j +  8u);
            const float32x4_t f3 = vld1q_f32(src + j + 12u);
            const float32x4_t f4 = vld1q_f32(src + j + 16u);
            const float32x4_t f5 = vld1q_f32(src + j + 20u);
            const float32x4_t f6 = vld1q_f32(src + j + 24u);
            const float32x4_t f7 = vld1q_f32(src + j + 28u);

            const uint32x4_t m0 = vcaleq_f32(f0, vthr);
            const uint32x4_t m1 = vcaleq_f32(f1, vthr);
            const uint32x4_t m2 = vcaleq_f32(f2, vthr);
            const uint32x4_t m3 = vcaleq_f32(f3, vthr);
            const uint32x4_t m4 = vcaleq_f32(f4, vthr);
            const uint32x4_t m5 = vcaleq_f32(f5, vthr);
            const uint32x4_t m6 = vcaleq_f32(f6, vthr);
            const uint32x4_t m7 = vcaleq_f32(f7, vthr);

            const uint32x4_t ok0123 = vandq_u32(vandq_u32(m0, m1), vandq_u32(m2, m3));
            const uint32x4_t ok4567 = vandq_u32(vandq_u32(m4, m5), vandq_u32(m6, m7));
            const uint32x4_t all_ok = vandq_u32(ok0123, ok4567);

            if (HF_WF_LIKELY(vminvq_u32(all_ok) == 0xFFFFFFFFu)) {
                const uint16x8_t h01 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
                const uint16x8_t h23 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f2), vcvt_f16_f32(f3)));
                const uint16x8_t h45 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f4), vcvt_f16_f32(f5)));
                const uint16x8_t h67 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f6), vcvt_f16_f32(f7)));
                vst1q_u16(dst16 + j +  0u, h01);
                vst1q_u16(dst16 + j +  8u, h23);
                vst1q_u16(dst16 + j + 16u, h45);
                vst1q_u16(dst16 + j + 24u, h67);
                if (base_copy) {
                    vst1q_u16(base_copy + j +  0u, h01);
                    vst1q_u16(base_copy + j +  8u, h23);
                    vst1q_u16(base_copy + j + 16u, h45);
                    vst1q_u16(base_copy + j + 24u, h67);
                }
            } else {
                const uint16x8_t h01 = vreinterpretq_u16_f16(vcombine_f16(
                    vcvt_f16_f32(vbslq_f32(m0, f0, vzero)), vcvt_f16_f32(vbslq_f32(m1, f1, vzero))));
                const uint16x8_t h23 = vreinterpretq_u16_f16(vcombine_f16(
                    vcvt_f16_f32(vbslq_f32(m2, f2, vzero)), vcvt_f16_f32(vbslq_f32(m3, f3, vzero))));
                const uint16x8_t h45 = vreinterpretq_u16_f16(vcombine_f16(
                    vcvt_f16_f32(vbslq_f32(m4, f4, vzero)), vcvt_f16_f32(vbslq_f32(m5, f5, vzero))));
                const uint16x8_t h67 = vreinterpretq_u16_f16(vcombine_f16(
                    vcvt_f16_f32(vbslq_f32(m6, f6, vzero)), vcvt_f16_f32(vbslq_f32(m7, f7, vzero))));
                vst1q_u16(dst16 + j +  0u, h01);
                vst1q_u16(dst16 + j +  8u, h23);
                vst1q_u16(dst16 + j + 16u, h45);
                vst1q_u16(dst16 + j + 24u, h67);
                if (base_copy) {
                    vst1q_u16(base_copy + j +  0u, h01);
                    vst1q_u16(base_copy + j +  8u, h23);
                    vst1q_u16(base_copy + j + 16u, h45);
                    vst1q_u16(base_copy + j + 24u, h67);
                }
                if (vminvq_u32(m0) != 0xFFFFFFFFu) emit_masked_outliers_4(src + j +  0u, static_cast<uint32_t>(j +  0u), m0, out_vec, loc_nf);
                if (vminvq_u32(m1) != 0xFFFFFFFFu) emit_masked_outliers_4(src + j +  4u, static_cast<uint32_t>(j +  4u), m1, out_vec, loc_nf);
                if (vminvq_u32(m2) != 0xFFFFFFFFu) emit_masked_outliers_4(src + j +  8u, static_cast<uint32_t>(j +  8u), m2, out_vec, loc_nf);
                if (vminvq_u32(m3) != 0xFFFFFFFFu) emit_masked_outliers_4(src + j + 12u, static_cast<uint32_t>(j + 12u), m3, out_vec, loc_nf);
                if (vminvq_u32(m4) != 0xFFFFFFFFu) emit_masked_outliers_4(src + j + 16u, static_cast<uint32_t>(j + 16u), m4, out_vec, loc_nf);
                if (vminvq_u32(m5) != 0xFFFFFFFFu) emit_masked_outliers_4(src + j + 20u, static_cast<uint32_t>(j + 20u), m5, out_vec, loc_nf);
                if (vminvq_u32(m6) != 0xFFFFFFFFu) emit_masked_outliers_4(src + j + 24u, static_cast<uint32_t>(j + 24u), m6, out_vec, loc_nf);
                if (vminvq_u32(m7) != 0xFFFFFFFFu) emit_masked_outliers_4(src + j + 28u, static_cast<uint32_t>(j + 28u), m7, out_vec, loc_nf);
            }
        }
#endif
        for (; j < blk_end; ++j) {
            const float v = src[j];
            if (HF_WF_UNLIKELY(!std::isfinite(v))) {
                ++loc_nf;
                dst16[j] = 0u;
                if (base_copy) base_copy[j] = 0u;
                out_vec.push_back(OutlierEntry{static_cast<uint32_t>(j), v});
            } else if (HF_WF_UNLIKELY(std::fabs(v) > thresh)) {
                dst16[j] = 0u;
                if (base_copy) base_copy[j] = 0u;
                out_vec.push_back(OutlierEntry{static_cast<uint32_t>(j), v});
            } else {
                const uint16_t h = f32_to_f16_fast(v);
                dst16[j] = h;
                if (base_copy) base_copy[j] = h;
            }
        }
        if (compute_crc) {
            crc = crc32c_fast(dst16 + i, (blk_end - i) * sizeof(uint16_t), crc);
        }
        i = blk_end;
    }
    return crc;
}

inline uint32_t fp16_outlier_decode_range_neon(const uint16_t * __restrict src16,
                                               size_t i0, size_t i1,
                                               float * __restrict dst_f32,
                                               uint16_t * __restrict base_copy,
                                               bool compute_crc = true) noexcept {
    uint32_t crc = 0u;
    static constexpr size_t kL1Chunk = 2048u;
    size_t i = i0;
    while (i < i1) {
        const size_t blk_end = std::min<size_t>(i1, i + kL1Chunk);
        if (compute_crc) {
            crc = crc32c_fast(src16 + i, (blk_end - i) * sizeof(uint16_t), crc);
        }
        size_t j = i;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; j + 32u <= blk_end; j += 32u) {
            if (j + 128u < blk_end) {
                __builtin_prefetch(src16 + j + 128u, 0, 0);
            }
            const uint16x8_t u01 = vld1q_u16(src16 + j +  0u);
            const uint16x8_t u23 = vld1q_u16(src16 + j +  8u);
            const uint16x8_t u45 = vld1q_u16(src16 + j + 16u);
            const uint16x8_t u67 = vld1q_u16(src16 + j + 24u);
            if (base_copy) {
                vst1q_u16(base_copy + j +  0u, u01);
                vst1q_u16(base_copy + j +  8u, u23);
                vst1q_u16(base_copy + j + 16u, u45);
                vst1q_u16(base_copy + j + 24u, u67);
                const uint16x8_t emask = vdupq_n_u16(0x7C00u);
                const uint16x8_t b01 = vceqq_u16(vandq_u16(u01, emask), emask);
                const uint16x8_t b23 = vceqq_u16(vandq_u16(u23, emask), emask);
                const uint16x8_t b45 = vceqq_u16(vandq_u16(u45, emask), emask);
                const uint16x8_t b67 = vceqq_u16(vandq_u16(u67, emask), emask);
                const uint16x8_t any_bad = vorrq_u16(vorrq_u16(b01, b23), vorrq_u16(b45, b67));
                if (HF_WF_UNLIKELY(vmaxvq_u16(any_bad) != 0u)) {
                    for (size_t k = 0u; k < 32u; ++k) {
                        const uint16_t h = base_copy[j + k];
                        if ((h & 0x7C00u) == 0x7C00u) base_copy[j + k] = sanitize_f16_bits(h);
                    }
                }
            }
            const float16x8_t h01 = vreinterpretq_f16_u16(u01);
            const float16x8_t h23 = vreinterpretq_f16_u16(u23);
            const float16x8_t h45 = vreinterpretq_f16_u16(u45);
            const float16x8_t h67 = vreinterpretq_f16_u16(u67);
            vst1q_f32(dst_f32 + j +  0u, vcvt_f32_f16(vget_low_f16(h01)));
            vst1q_f32(dst_f32 + j +  4u, vcvt_f32_f16(vget_high_f16(h01)));
            vst1q_f32(dst_f32 + j +  8u, vcvt_f32_f16(vget_low_f16(h23)));
            vst1q_f32(dst_f32 + j + 12u, vcvt_f32_f16(vget_high_f16(h23)));
            vst1q_f32(dst_f32 + j + 16u, vcvt_f32_f16(vget_low_f16(h45)));
            vst1q_f32(dst_f32 + j + 20u, vcvt_f32_f16(vget_high_f16(h45)));
            vst1q_f32(dst_f32 + j + 24u, vcvt_f32_f16(vget_low_f16(h67)));
            vst1q_f32(dst_f32 + j + 28u, vcvt_f32_f16(vget_high_f16(h67)));
        }
#endif
        for (; j < blk_end; ++j) {
            const uint16_t h = src16[j];
            if (base_copy) base_copy[j] = ((h & 0x7C00u) == 0x7C00u) ? sanitize_f16_bits(h) : h;
            dst_f32[j] = f16_to_f32_fast(h);
        }
        i = blk_end;
    }
    return crc;
}

inline uint32_t fp16_outlier_encode_range_bf16_neon(const uint16_t * __restrict src_bf16,
                                                    size_t i0, size_t i1,
                                                    uint16_t * __restrict dst16,
                                                    uint16_t * __restrict base_copy,
                                                    std::vector<OutlierEntry> &out_vec,
                                                    uint32_t &loc_nf,
                                                    float thresh = kFp16SafeThresh,
                                                    bool compute_crc = true) {
    uint32_t crc = 0u;
    static constexpr size_t kL1Chunk = 2048u;
    size_t i = i0;

#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vthr  = vdupq_n_f32(thresh);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
#endif

    while (i < i1) {
        const size_t blk_end = std::min<size_t>(i1, i + kL1Chunk);
        size_t j = i;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; j + 32u <= blk_end; j += 32u) {
            if (j + 128u < blk_end) {
                __builtin_prefetch(src_bf16 + j + 128u, 0, 0);
            }
            const uint16x8_t b01 = vld1q_u16(src_bf16 + j +  0u);
            const uint16x8_t b23 = vld1q_u16(src_bf16 + j +  8u);
            const uint16x8_t b45 = vld1q_u16(src_bf16 + j + 16u);
            const uint16x8_t b67 = vld1q_u16(src_bf16 + j + 24u);

            float32x4_t f0, f1, f2, f3, f4, f5, f6, f7;
            bf16x8_to_f32x4x2_neon(b01, f0, f1);
            bf16x8_to_f32x4x2_neon(b23, f2, f3);
            bf16x8_to_f32x4x2_neon(b45, f4, f5);
            bf16x8_to_f32x4x2_neon(b67, f6, f7);

            const uint32x4_t m0 = vcaleq_f32(f0, vthr);
            const uint32x4_t m1 = vcaleq_f32(f1, vthr);
            const uint32x4_t m2 = vcaleq_f32(f2, vthr);
            const uint32x4_t m3 = vcaleq_f32(f3, vthr);
            const uint32x4_t m4 = vcaleq_f32(f4, vthr);
            const uint32x4_t m5 = vcaleq_f32(f5, vthr);
            const uint32x4_t m6 = vcaleq_f32(f6, vthr);
            const uint32x4_t m7 = vcaleq_f32(f7, vthr);

            const uint32x4_t ok0123 = vandq_u32(vandq_u32(m0, m1), vandq_u32(m2, m3));
            const uint32x4_t ok4567 = vandq_u32(vandq_u32(m4, m5), vandq_u32(m6, m7));
            const uint32x4_t all_ok = vandq_u32(ok0123, ok4567);

            if (HF_WF_LIKELY(vminvq_u32(all_ok) == 0xFFFFFFFFu)) {
                const uint16x8_t h01 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1)));
                const uint16x8_t h23 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f2), vcvt_f16_f32(f3)));
                const uint16x8_t h45 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f4), vcvt_f16_f32(f5)));
                const uint16x8_t h67 = vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(f6), vcvt_f16_f32(f7)));
                vst1q_u16(dst16 + j +  0u, h01);
                vst1q_u16(dst16 + j +  8u, h23);
                vst1q_u16(dst16 + j + 16u, h45);
                vst1q_u16(dst16 + j + 24u, h67);
                if (base_copy) {
                    vst1q_u16(base_copy + j +  0u, h01);
                    vst1q_u16(base_copy + j +  8u, h23);
                    vst1q_u16(base_copy + j + 16u, h45);
                    vst1q_u16(base_copy + j + 24u, h67);
                }
            } else {
                const uint16x8_t h01 = vreinterpretq_u16_f16(vcombine_f16(
                    vcvt_f16_f32(vbslq_f32(m0, f0, vzero)), vcvt_f16_f32(vbslq_f32(m1, f1, vzero))));
                const uint16x8_t h23 = vreinterpretq_u16_f16(vcombine_f16(
                    vcvt_f16_f32(vbslq_f32(m2, f2, vzero)), vcvt_f16_f32(vbslq_f32(m3, f3, vzero))));
                const uint16x8_t h45 = vreinterpretq_u16_f16(vcombine_f16(
                    vcvt_f16_f32(vbslq_f32(m4, f4, vzero)), vcvt_f16_f32(vbslq_f32(m5, f5, vzero))));
                const uint16x8_t h67 = vreinterpretq_u16_f16(vcombine_f16(
                    vcvt_f16_f32(vbslq_f32(m6, f6, vzero)), vcvt_f16_f32(vbslq_f32(m7, f7, vzero))));
                vst1q_u16(dst16 + j +  0u, h01);
                vst1q_u16(dst16 + j +  8u, h23);
                vst1q_u16(dst16 + j + 16u, h45);
                vst1q_u16(dst16 + j + 24u, h67);
                if (base_copy) {
                    vst1q_u16(base_copy + j +  0u, h01);
                    vst1q_u16(base_copy + j +  8u, h23);
                    vst1q_u16(base_copy + j + 16u, h45);
                    vst1q_u16(base_copy + j + 24u, h67);
                }
                if (vminvq_u32(m0) != 0xFFFFFFFFu) emit_masked_outliers_4_bf16(src_bf16 + j +  0u, static_cast<uint32_t>(j +  0u), m0, out_vec, loc_nf);
                if (vminvq_u32(m1) != 0xFFFFFFFFu) emit_masked_outliers_4_bf16(src_bf16 + j +  4u, static_cast<uint32_t>(j +  4u), m1, out_vec, loc_nf);
                if (vminvq_u32(m2) != 0xFFFFFFFFu) emit_masked_outliers_4_bf16(src_bf16 + j +  8u, static_cast<uint32_t>(j +  8u), m2, out_vec, loc_nf);
                if (vminvq_u32(m3) != 0xFFFFFFFFu) emit_masked_outliers_4_bf16(src_bf16 + j + 12u, static_cast<uint32_t>(j + 12u), m3, out_vec, loc_nf);
                if (vminvq_u32(m4) != 0xFFFFFFFFu) emit_masked_outliers_4_bf16(src_bf16 + j + 16u, static_cast<uint32_t>(j + 16u), m4, out_vec, loc_nf);
                if (vminvq_u32(m5) != 0xFFFFFFFFu) emit_masked_outliers_4_bf16(src_bf16 + j + 20u, static_cast<uint32_t>(j + 20u), m5, out_vec, loc_nf);
                if (vminvq_u32(m6) != 0xFFFFFFFFu) emit_masked_outliers_4_bf16(src_bf16 + j + 24u, static_cast<uint32_t>(j + 24u), m6, out_vec, loc_nf);
                if (vminvq_u32(m7) != 0xFFFFFFFFu) emit_masked_outliers_4_bf16(src_bf16 + j + 28u, static_cast<uint32_t>(j + 28u), m7, out_vec, loc_nf);
            }
        }
#endif
        for (; j < blk_end; ++j) {
            const float v = bf16_to_f32_scalar(src_bf16[j]);
            if (HF_WF_UNLIKELY(!std::isfinite(v))) {
                ++loc_nf;
                dst16[j] = 0u;
                if (base_copy) base_copy[j] = 0u;
                out_vec.push_back(OutlierEntry{static_cast<uint32_t>(j), v});
            } else if (HF_WF_UNLIKELY(std::fabs(v) > thresh)) {
                dst16[j] = 0u;
                if (base_copy) base_copy[j] = 0u;
                out_vec.push_back(OutlierEntry{static_cast<uint32_t>(j), v});
            } else {
                const uint16_t h = f32_to_f16_fast(v);
                dst16[j] = h;
                if (base_copy) base_copy[j] = h;
            }
        }
        if (compute_crc) {
            crc = crc32c_fast(dst16 + i, (blk_end - i) * sizeof(uint16_t), crc);
        }
        i = blk_end;
    }
    return crc;
}

inline uint32_t fp16_outlier_decode_range_bf16_neon(const uint16_t * __restrict src16,
                                                    size_t i0, size_t i1,
                                                    uint16_t * __restrict dst_bf16,
                                                    uint16_t * __restrict base_copy,
                                                    bool compute_crc = true) noexcept {
    uint32_t crc = 0u;
    static constexpr size_t kL1Chunk = 2048u;
    size_t i = i0;
    while (i < i1) {
        const size_t blk_end = std::min<size_t>(i1, i + kL1Chunk);
        if (compute_crc) {
            crc = crc32c_fast(src16 + i, (blk_end - i) * sizeof(uint16_t), crc);
        }
        size_t j = i;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; j + 32u <= blk_end; j += 32u) {
            if (j + 128u < blk_end) {
                __builtin_prefetch(src16 + j + 128u, 0, 0);
            }
            const uint16x8_t u01 = vld1q_u16(src16 + j +  0u);
            const uint16x8_t u23 = vld1q_u16(src16 + j +  8u);
            const uint16x8_t u45 = vld1q_u16(src16 + j + 16u);
            const uint16x8_t u67 = vld1q_u16(src16 + j + 24u);
            if (base_copy) {
                vst1q_u16(base_copy + j +  0u, u01);
                vst1q_u16(base_copy + j +  8u, u23);
                vst1q_u16(base_copy + j + 16u, u45);
                vst1q_u16(base_copy + j + 24u, u67);
                const uint16x8_t emask = vdupq_n_u16(0x7C00u);
                const uint16x8_t b01 = vceqq_u16(vandq_u16(u01, emask), emask);
                const uint16x8_t b23 = vceqq_u16(vandq_u16(u23, emask), emask);
                const uint16x8_t b45 = vceqq_u16(vandq_u16(u45, emask), emask);
                const uint16x8_t b67 = vceqq_u16(vandq_u16(u67, emask), emask);
                const uint16x8_t any_bad = vorrq_u16(vorrq_u16(b01, b23), vorrq_u16(b45, b67));
                if (HF_WF_UNLIKELY(vmaxvq_u16(any_bad) != 0u)) {
                    for (size_t k = 0u; k < 32u; ++k) {
                        const uint16_t h = base_copy[j + k];
                        if ((h & 0x7C00u) == 0x7C00u) base_copy[j + k] = sanitize_f16_bits(h);
                    }
                }
            }
            const float16x8_t h01 = vreinterpretq_f16_u16(u01);
            const float16x8_t h23 = vreinterpretq_f16_u16(u23);
            const float16x8_t h45 = vreinterpretq_f16_u16(u45);
            const float16x8_t h67 = vreinterpretq_f16_u16(u67);
            vst1q_u16(dst_bf16 + j +  0u, vcombine_u16(
                f32x4_to_bf16_rne_finite_neon(vcvt_f32_f16(vget_low_f16(h01))),
                f32x4_to_bf16_rne_finite_neon(vcvt_f32_f16(vget_high_f16(h01)))));
            vst1q_u16(dst_bf16 + j +  8u, vcombine_u16(
                f32x4_to_bf16_rne_finite_neon(vcvt_f32_f16(vget_low_f16(h23))),
                f32x4_to_bf16_rne_finite_neon(vcvt_f32_f16(vget_high_f16(h23)))));
            vst1q_u16(dst_bf16 + j + 16u, vcombine_u16(
                f32x4_to_bf16_rne_finite_neon(vcvt_f32_f16(vget_low_f16(h45))),
                f32x4_to_bf16_rne_finite_neon(vcvt_f32_f16(vget_high_f16(h45)))));
            vst1q_u16(dst_bf16 + j + 24u, vcombine_u16(
                f32x4_to_bf16_rne_finite_neon(vcvt_f32_f16(vget_low_f16(h67))),
                f32x4_to_bf16_rne_finite_neon(vcvt_f32_f16(vget_high_f16(h67)))));
        }
#endif
        for (; j < blk_end; ++j) {
            const uint16_t h = src16[j];
            if (base_copy) base_copy[j] = ((h & 0x7C00u) == 0x7C00u) ? sanitize_f16_bits(h) : h;
            dst_bf16[j] = f32_to_bf16_rne_scalar(f16_to_f32_fast(h));
        }
        i = blk_end;
    }
    return crc;
}

inline void pack6_64_neon(const uint8_t u6[64], uint8_t dst48[48]) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint8x16x4_t v = vld4q_u8(u6);
    uint8x16x3_t packed;
    packed.val[0] = vorrq_u8(v.val[0], vshlq_n_u8(v.val[1], 6));
    packed.val[1] = vorrq_u8(vshrq_n_u8(v.val[1], 2), vshlq_n_u8(v.val[2], 4));
    packed.val[2] = vorrq_u8(vshrq_n_u8(v.val[2], 4), vshlq_n_u8(v.val[3], 2));
    vst3q_u8(dst48, packed);
#else
    for (uint32_t k = 0u; k < 16u; ++k) {
        const uint8_t a = static_cast<uint8_t>(u6[4u * k + 0u] & 0x3Fu);
        const uint8_t b = static_cast<uint8_t>(u6[4u * k + 1u] & 0x3Fu);
        const uint8_t c = static_cast<uint8_t>(u6[4u * k + 2u] & 0x3Fu);
        const uint8_t d = static_cast<uint8_t>(u6[4u * k + 3u] & 0x3Fu);
        dst48[3u * k + 0u] = static_cast<uint8_t>(a | (b << 6));
        dst48[3u * k + 1u] = static_cast<uint8_t>((b >> 2) | (c << 4));
        dst48[3u * k + 2u] = static_cast<uint8_t>((c >> 4) | (d << 2));
    }
#endif
}

inline void unpack6_64_neon(const uint8_t src48[48], int8_t q64[64]) noexcept {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint8x16_t mask6 = vdupq_n_u8(0x3Fu);
    const uint8x16_t bias  = vdupq_n_u8(32u);
    const uint8x16x3_t p   = vld3q_u8(src48);
    const uint8x16_t u0    = vandq_u8(p.val[0], mask6);
    const uint8x16_t u1    = vandq_u8(vorrq_u8(vshrq_n_u8(p.val[0], 6), vshlq_n_u8(p.val[1], 2)), mask6);
    const uint8x16_t u2    = vandq_u8(vorrq_u8(vshrq_n_u8(p.val[1], 4), vshlq_n_u8(p.val[2], 4)), mask6);
    const uint8x16_t u3    = vshrq_n_u8(p.val[2], 2);
    int8x16x4_t sq;
    sq.val[0] = vreinterpretq_s8_u8(vsubq_u8(u0, bias));
    sq.val[1] = vreinterpretq_s8_u8(vsubq_u8(u1, bias));
    sq.val[2] = vreinterpretq_s8_u8(vsubq_u8(u2, bias));
    sq.val[3] = vreinterpretq_s8_u8(vsubq_u8(u3, bias));
    vst4q_s8(q64, sq);
#else
    for (uint32_t k = 0u; k < 16u; ++k) {
        const uint8_t b0 = src48[3u * k + 0u];
        const uint8_t b1 = src48[3u * k + 1u];
        const uint8_t b2 = src48[3u * k + 2u];
        const uint8_t u0 = static_cast<uint8_t>(b0 & 0x3Fu);
        const uint8_t u1 = static_cast<uint8_t>(((b0 >> 6) | (b1 << 2)) & 0x3Fu);
        const uint8_t u2 = static_cast<uint8_t>(((b1 >> 4) | (b2 << 4)) & 0x3Fu);
        const uint8_t u3 = static_cast<uint8_t>(b2 >> 2);
        q64[4u * k + 0u] = static_cast<int8_t>(static_cast<int>(u0) - 32);
        q64[4u * k + 1u] = static_cast<int8_t>(static_cast<int>(u1) - 32);
        q64[4u * k + 2u] = static_cast<int8_t>(static_cast<int>(u2) - 32);
        q64[4u * k + 3u] = static_cast<int8_t>(static_cast<int>(u3) - 32);
    }
#endif
}

}

inline size_t fp16_outlier_base_bytes(uint32_t rows, uint32_t cols) noexcept {
    return sizeof(Fp16OutlierHdr) + static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(uint16_t);
}

inline size_t fp16_outlier_max_bytes(uint32_t rows, uint32_t cols) noexcept {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    return sizeof(Fp16OutlierHdr) + numel * sizeof(uint16_t) + numel * sizeof(OutlierEntry);
}

inline bool fp16_outlier_encode_fast(const float *src, uint32_t rows, uint32_t cols,
                                     uint8_t *dst, size_t dst_cap, size_t *out_bytes,
                                     uint32_t *out_crc32c = nullptr,
                                     FastCodecDiag *diag = nullptr,
                                     FastWirePool *pool_ptr = nullptr,
                                     DeltaSafePeerState *commit_state = nullptr,
                                     uint32_t step_idx = 0u, uint32_t image_id = 0u,
                                     uint32_t sub_idx = 0u,
                                     float thresh = kFp16SafeThresh,
                                     uint16_t *direct_base_dst = nullptr) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if ((!src && numel > 0u) || !dst || !out_bytes) return false;
    if (diag) *diag = FastCodecDiag{};

    const size_t hdr_sz  = sizeof(Fp16OutlierHdr);
    const size_t body_sz = numel * sizeof(uint16_t);
    const size_t base_sz = hdr_sz + body_sz;
    if (dst_cap < base_sz) return false;

    uint16_t *dst16 = reinterpret_cast<uint16_t *>(dst + hdr_sz);
    DeltaSafeSubBuf *sb = commit_state ? commit_state->slot_for(image_id, sub_idx) : nullptr;
    uint16_t *base_ptr  = (sb && commit_state) ? sb->prepare(commit_state->epoch, rows, cols) : direct_base_dst;

    FastWirePool &pool = pool_ptr ? *pool_ptr : FastWirePool::tx_pool();
    const uint32_t nth = (numel >= 65536u) ? std::min<uint32_t>(FastWirePool::active_threads(), pool.num_threads()) : 1u;
    const bool want_crc = (out_crc32c != nullptr || diag != nullptr);

    thread_local FastCodecScratch sc_tls;
    FastCodecScratch *sc_ptr = &sc_tls;
    sc_ptr->prepare(nth, 0u);
    std::array<uint32_t, kMaxThreads> th_crc{};
    std::array<size_t,   kMaxThreads> th_len{};
    std::atomic<uint32_t> nf_tot{0u};

    pool.parallel_run(nth, [&](uint32_t tid) {
        const size_t nblk32 = numel / 32u;
        const size_t i0 = ((nblk32 * tid) / nth) * 32u;
        const size_t i1 = (tid + 1u == nth) ? numel : (((nblk32 * (tid + 1u)) / nth) * 32u);
        uint32_t loc_nf = 0u;
        th_crc[tid] = kernels::fp16_outlier_encode_range_neon(
            src, i0, i1, dst16, base_ptr, sc_ptr->sp[tid], loc_nf, thresh, want_crc);
        th_len[tid] = (i1 - i0) * sizeof(uint16_t);
        if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
    });

    size_t n_out = 0u;
    for (uint32_t t = 0u; t < nth; ++t) n_out += sc_ptr->sp[t].size();
    const size_t sp_sz    = n_out * sizeof(OutlierEntry);
    const size_t total_sz = base_sz + sp_sz;
    if (dst_cap < total_sz) return false;

    Fp16OutlierHdr hdr{};
    hdr.sub_magic     = kMagicFp16Outlier;
    hdr.outlier_count = static_cast<uint32_t>(n_out);
    hdr.threshold     = thresh;
    hdr.reserved      = 0u;
    std::memcpy(dst, &hdr, hdr_sz);

    uint8_t *op = dst + base_sz;
    for (uint32_t t = 0u; t < nth; ++t) {
        if (!sc_ptr->sp[t].empty()) {
            const size_t nb = sc_ptr->sp[t].size() * sizeof(OutlierEntry);
            std::memcpy(op, sc_ptr->sp[t].data(), nb);
            op += nb;
            if (base_ptr) {
                for (const auto &e : sc_ptr->sp[t]) {
                    if (e.idx < numel && std::isfinite(e.val)) {
                        base_ptr[e.idx] = clamp_f32_to_f16_finite(e.val);
                    }
                }
            }
        }
    }
    if (sb && commit_state) sb->last_step = step_idx;

    uint32_t comb = 0u;
    if (want_crc) {
        comb = crc32c_fast(dst, hdr_sz);
        for (uint32_t t = 0u; t < nth; ++t) comb = crc32c_combine(comb, th_crc[t], th_len[t]);
        if (sp_sz > 0u) comb = crc32c_combine(comb, crc32c_fast(dst + base_sz, sp_sz), sp_sz);
        if (out_crc32c) *out_crc32c = comb;
    }

    *out_bytes = total_sz;
    if (diag) {
        diag->payload_bytes   = total_sz;
        diag->sparse_outliers = hdr.outlier_count;
        diag->nonfinite_count = nf_tot.load(std::memory_order_relaxed);
        diag->crc32c          = comb;
        diag->used_delta      = false;
        diag->delta_bits      = 16u;
    }
    return true;
}

inline bool fp16_outlier_decode_fast(const uint8_t *src, size_t src_bytes,
                                     uint32_t rows, uint32_t cols,
                                     float *dst_f32,
                                     const uint32_t *expected_crc32c = nullptr,
                                     uint32_t *computed_crc32c_out = nullptr,
                                     FastWirePool *pool_ptr = nullptr,
                                     DeltaSafePeerState *commit_state = nullptr,
                                     uint32_t step_idx = 0u, uint32_t image_id = 0u,
                                     uint32_t sub_idx = 0u,
                                     uint16_t *direct_base_dst = nullptr) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if ((!dst_f32 && numel > 0u) || !src || src_bytes < sizeof(Fp16OutlierHdr)) return false;

    Fp16OutlierHdr hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.sub_magic != kMagicFp16Outlier) return false;

    const size_t hdr_sz  = sizeof(Fp16OutlierHdr);
    const size_t body_sz = numel * sizeof(uint16_t);
    const size_t sp_sz   = static_cast<size_t>(hdr.outlier_count) * sizeof(OutlierEntry);
    if (src_bytes != hdr_sz + body_sz + sp_sz) return false;

    const uint16_t *src16 = reinterpret_cast<const uint16_t *>(src + hdr_sz);
    DeltaSafeSubBuf *sb   = commit_state ? commit_state->slot_for(image_id, sub_idx) : nullptr;
    uint16_t *base_ptr    = (sb && commit_state) ? sb->prepare(commit_state->epoch, rows, cols) : direct_base_dst;

    FastWirePool &pool = pool_ptr ? *pool_ptr : FastWirePool::rx_pool();
    const uint32_t nth = (numel >= 65536u) ? std::min<uint32_t>(FastWirePool::active_threads(), pool.num_threads()) : 1u;
    const bool want_crc = (expected_crc32c != nullptr || computed_crc32c_out != nullptr);

    std::array<uint32_t, kMaxThreads> th_crc{};
    std::array<size_t,   kMaxThreads> th_len{};

    pool.parallel_run(nth, [&](uint32_t tid) {
        const size_t nblk32 = numel / 32u;
        const size_t i0 = ((nblk32 * tid) / nth) * 32u;
        const size_t i1 = (tid + 1u == nth) ? numel : (((nblk32 * (tid + 1u)) / nth) * 32u);
        th_crc[tid] = kernels::fp16_outlier_decode_range_neon(src16, i0, i1, dst_f32, base_ptr, want_crc);
        th_len[tid] = (i1 - i0) * sizeof(uint16_t);
    });

    const uint8_t *op = src + hdr_sz + body_sz;
    for (uint32_t k = 0u; k < hdr.outlier_count; ++k) {
        OutlierEntry e{};
        std::memcpy(&e, op + static_cast<size_t>(k) * sizeof(e), sizeof(e));
        if (e.idx >= numel) return false;
        dst_f32[e.idx] = e.val;
        if (base_ptr && std::isfinite(e.val)) {
            base_ptr[e.idx] = clamp_f32_to_f16_finite(e.val);
        }
    }
    if (sb && commit_state) sb->last_step = step_idx;

    if (want_crc) {
        uint32_t comb = crc32c_fast(src, hdr_sz);
        for (uint32_t t = 0u; t < nth; ++t) comb = crc32c_combine(comb, th_crc[t], th_len[t]);
        if (sp_sz > 0u) comb = crc32c_combine(comb, crc32c_fast(op, sp_sz), sp_sz);
        if (computed_crc32c_out) *computed_crc32c_out = comb;
        if (expected_crc32c && comb != *expected_crc32c) return false;
    }
    return true;
}

inline bool fp16_outlier_encode_fast_bf16(const uint16_t *src_bf16, uint32_t rows, uint32_t cols,
                                          uint8_t *dst, size_t dst_cap, size_t *out_bytes,
                                          uint32_t *out_crc32c = nullptr,
                                          FastCodecDiag *diag = nullptr,
                                          FastWirePool *pool_ptr = nullptr,
                                          DeltaSafePeerState *commit_state = nullptr,
                                          uint32_t step_idx = 0u, uint32_t image_id = 0u,
                                          uint32_t sub_idx = 0u,
                                          float thresh = kFp16SafeThresh,
                                          uint16_t *direct_base_dst = nullptr) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if ((!src_bf16 && numel > 0u) || !dst || !out_bytes) return false;
    if (diag) *diag = FastCodecDiag{};

    const size_t hdr_sz  = sizeof(Fp16OutlierHdr);
    const size_t body_sz = numel * sizeof(uint16_t);
    const size_t base_sz = hdr_sz + body_sz;
    if (dst_cap < base_sz) return false;

    uint16_t *dst16 = reinterpret_cast<uint16_t *>(dst + hdr_sz);
    DeltaSafeSubBuf *sb = commit_state ? commit_state->slot_for(image_id, sub_idx) : nullptr;
    uint16_t *base_ptr  = (sb && commit_state) ? sb->prepare(commit_state->epoch, rows, cols) : direct_base_dst;

    FastWirePool &pool = pool_ptr ? *pool_ptr : FastWirePool::tx_pool();
    const uint32_t nth = (numel >= 65536u) ? std::min<uint32_t>(FastWirePool::active_threads(), pool.num_threads()) : 1u;
    const bool want_crc = (out_crc32c != nullptr || diag != nullptr);

    thread_local FastCodecScratch sc_tls;
    FastCodecScratch *sc_ptr = &sc_tls;
    sc_ptr->prepare(nth, 0u);
    std::array<uint32_t, kMaxThreads> th_crc{};
    std::array<size_t,   kMaxThreads> th_len{};
    std::atomic<uint32_t> nf_tot{0u};

    pool.parallel_run(nth, [&](uint32_t tid) {
        const size_t nblk32 = numel / 32u;
        const size_t i0 = ((nblk32 * tid) / nth) * 32u;
        const size_t i1 = (tid + 1u == nth) ? numel : (((nblk32 * (tid + 1u)) / nth) * 32u);
        uint32_t loc_nf = 0u;
        th_crc[tid] = kernels::fp16_outlier_encode_range_bf16_neon(
            src_bf16, i0, i1, dst16, base_ptr, sc_ptr->sp[tid], loc_nf, thresh, want_crc);
        th_len[tid] = (i1 - i0) * sizeof(uint16_t);
        if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
    });

    size_t n_out = 0u;
    for (uint32_t t = 0u; t < nth; ++t) n_out += sc_ptr->sp[t].size();
    const size_t sp_sz    = n_out * sizeof(OutlierEntry);
    const size_t total_sz = base_sz + sp_sz;
    if (dst_cap < total_sz) return false;

    Fp16OutlierHdr hdr{};
    hdr.sub_magic     = kMagicFp16Outlier;
    hdr.outlier_count = static_cast<uint32_t>(n_out);
    hdr.threshold     = thresh;
    hdr.reserved      = 0u;
    std::memcpy(dst, &hdr, hdr_sz);

    uint8_t *op = dst + base_sz;
    for (uint32_t t = 0u; t < nth; ++t) {
        if (!sc_ptr->sp[t].empty()) {
            const size_t nb = sc_ptr->sp[t].size() * sizeof(OutlierEntry);
            std::memcpy(op, sc_ptr->sp[t].data(), nb);
            op += nb;
            if (base_ptr) {
                for (const auto &e : sc_ptr->sp[t]) {
                    if (e.idx < numel && std::isfinite(e.val)) {
                        base_ptr[e.idx] = clamp_f32_to_f16_finite(e.val);
                    }
                }
            }
        }
    }
    if (sb && commit_state) sb->last_step = step_idx;

    uint32_t comb = 0u;
    if (want_crc) {
        comb = crc32c_fast(dst, hdr_sz);
        for (uint32_t t = 0u; t < nth; ++t) comb = crc32c_combine(comb, th_crc[t], th_len[t]);
        if (sp_sz > 0u) comb = crc32c_combine(comb, crc32c_fast(dst + base_sz, sp_sz), sp_sz);
        if (out_crc32c) *out_crc32c = comb;
    }

    *out_bytes = total_sz;
    if (diag) {
        diag->payload_bytes   = total_sz;
        diag->sparse_outliers = hdr.outlier_count;
        diag->nonfinite_count = nf_tot.load(std::memory_order_relaxed);
        diag->crc32c          = comb;
        diag->used_delta      = false;
        diag->delta_bits      = 16u;
    }
    return true;
}

inline bool fp16_outlier_decode_fast_bf16(const uint8_t *src, size_t src_bytes,
                                          uint32_t rows, uint32_t cols,
                                          uint16_t *dst_bf16,
                                          const uint32_t *expected_crc32c = nullptr,
                                          uint32_t *computed_crc32c_out = nullptr,
                                          FastWirePool *pool_ptr = nullptr,
                                          DeltaSafePeerState *commit_state = nullptr,
                                          uint32_t step_idx = 0u, uint32_t image_id = 0u,
                                          uint32_t sub_idx = 0u,
                                          uint16_t *direct_base_dst = nullptr) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if ((!dst_bf16 && numel > 0u) || !src || src_bytes < sizeof(Fp16OutlierHdr)) return false;

    Fp16OutlierHdr hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.sub_magic != kMagicFp16Outlier) return false;

    const size_t hdr_sz  = sizeof(Fp16OutlierHdr);
    const size_t body_sz = numel * sizeof(uint16_t);
    const size_t sp_sz   = static_cast<size_t>(hdr.outlier_count) * sizeof(OutlierEntry);
    if (src_bytes != hdr_sz + body_sz + sp_sz) return false;

    const uint16_t *src16 = reinterpret_cast<const uint16_t *>(src + hdr_sz);
    DeltaSafeSubBuf *sb   = commit_state ? commit_state->slot_for(image_id, sub_idx) : nullptr;
    uint16_t *base_ptr    = (sb && commit_state) ? sb->prepare(commit_state->epoch, rows, cols) : direct_base_dst;

    FastWirePool &pool = pool_ptr ? *pool_ptr : FastWirePool::rx_pool();
    const uint32_t nth = (numel >= 65536u) ? std::min<uint32_t>(FastWirePool::active_threads(), pool.num_threads()) : 1u;
    const bool want_crc = (expected_crc32c != nullptr || computed_crc32c_out != nullptr);

    std::array<uint32_t, kMaxThreads> th_crc{};
    std::array<size_t,   kMaxThreads> th_len{};

    pool.parallel_run(nth, [&](uint32_t tid) {
        const size_t nblk32 = numel / 32u;
        const size_t i0 = ((nblk32 * tid) / nth) * 32u;
        const size_t i1 = (tid + 1u == nth) ? numel : (((nblk32 * (tid + 1u)) / nth) * 32u);
        th_crc[tid] = kernels::fp16_outlier_decode_range_bf16_neon(src16, i0, i1, dst_bf16, base_ptr, want_crc);
        th_len[tid] = (i1 - i0) * sizeof(uint16_t);
    });

    const uint8_t *op = src + hdr_sz + body_sz;
    for (uint32_t k = 0u; k < hdr.outlier_count; ++k) {
        OutlierEntry e{};
        std::memcpy(&e, op + static_cast<size_t>(k) * sizeof(e), sizeof(e));
        if (e.idx >= numel) return false;
        dst_bf16[e.idx] = f32_to_bf16_rne_scalar(e.val);
        if (base_ptr && std::isfinite(e.val)) {
            base_ptr[e.idx] = clamp_f32_to_f16_finite(e.val);
        }
    }
    if (sb && commit_state) sb->last_step = step_idx;

    if (want_crc) {
        uint32_t comb = crc32c_fast(src, hdr_sz);
        for (uint32_t t = 0u; t < nth; ++t) comb = crc32c_combine(comb, th_crc[t], th_len[t]);
        if (sp_sz > 0u) comb = crc32c_combine(comb, crc32c_fast(op, sp_sz), sp_sz);
        if (computed_crc32c_out) *computed_crc32c_out = comb;
        if (expected_crc32c && comb != *expected_crc32c) return false;
    }
    return true;
}

inline bool fp16_outlier_encode_bf16_fast(const uint16_t *src_bf16, uint32_t rows, uint32_t cols,
                                          uint8_t *dst, size_t dst_cap, size_t *out_bytes,
                                          uint32_t *out_crc32c = nullptr,
                                          FastCodecDiag *diag = nullptr,
                                          FastWirePool *pool_ptr = nullptr,
                                          DeltaSafePeerState *commit_state = nullptr,
                                          uint32_t step_idx = 0u, uint32_t image_id = 0u,
                                          uint32_t sub_idx = 0u,
                                          float thresh = kFp16SafeThresh,
                                          uint16_t *direct_base_dst = nullptr) {
    return fp16_outlier_encode_fast_bf16(
        src_bf16, rows, cols, dst, dst_cap, out_bytes, out_crc32c, diag,
        pool_ptr, commit_state, step_idx, image_id, sub_idx, thresh, direct_base_dst);
}

inline bool fp16_outlier_decode_bf16_fast(const uint8_t *src, size_t src_bytes,
                                          uint32_t rows, uint32_t cols,
                                          uint16_t *dst_bf16,
                                          const uint32_t *expected_crc32c = nullptr,
                                          uint32_t *computed_crc32c_out = nullptr,
                                          FastWirePool *pool_ptr = nullptr,
                                          DeltaSafePeerState *commit_state = nullptr,
                                          uint32_t step_idx = 0u, uint32_t image_id = 0u,
                                          uint32_t sub_idx = 0u,
                                          uint16_t *direct_base_dst = nullptr) {
    return fp16_outlier_decode_fast_bf16(
        src, src_bytes, rows, cols, dst_bf16, expected_crc32c, computed_crc32c_out,
        pool_ptr, commit_state, step_idx, image_id, sub_idx, direct_base_dst);
}

inline size_t delta_safe_group_bytes(bool is_delta, uint32_t bits) noexcept {
    if (!is_delta || bits == 8u) return 66u;
    return 50u;
}

inline size_t delta_safe_base_bytes(uint32_t rows, uint32_t cols, uint32_t n_txt_in,
                                    bool is_delta, uint32_t bits) noexcept {
    if (cols == 0u || (cols % kGroupSize) != 0u) return 0u;
    const uint32_t n_txt = (n_txt_in > 0u && rows > n_txt_in) ? n_txt_in : 0u;
    const uint32_t n_img = rows - n_txt;
    const uint32_t ng    = cols / kGroupSize;
    const size_t hdr_sz  = sizeof(DeltaSafeHdr);
    const size_t txt_sz  = static_cast<size_t>(n_txt) * cols * sizeof(uint16_t);
    const size_t rms_sz  = (n_img > 0u) ? (static_cast<size_t>(cols) * sizeof(float)) : 0u;
    const size_t alp_sz  = (n_img > 0u && is_delta) ? (static_cast<size_t>(cols) * sizeof(uint16_t)) : 0u;
    const size_t grp_b   = delta_safe_group_bytes(is_delta, bits);
    const size_t body_sz = static_cast<size_t>(n_img) * ng * grp_b;
    return hdr_sz + txt_sz + rms_sz + alp_sz + body_sz;
}

inline size_t delta_safe_max_bytes(uint32_t rows, uint32_t cols, uint32_t n_txt_in) noexcept {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    return delta_safe_base_bytes(rows, cols, n_txt_in, false, 8u) + numel * sizeof(OutlierEntry);
}

inline bool delta_safe_encode_fast(const float *src, uint32_t rows, uint32_t cols,
                                   uint32_t step_idx, uint32_t image_id, uint32_t sub_idx,
                                   uint32_t n_txt_in, uint32_t bits,
                                   DeltaSafePeerState *state,
                                   uint8_t *dst, size_t dst_cap, size_t *out_bytes,
                                   uint32_t *out_crc32c = nullptr,
                                   FastCodecDiag *diag = nullptr,
                                   FastWirePool *pool_ptr = nullptr,
                                   float z_bypass_thr_override = -1.0f) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if ((!src && numel > 0u) || !dst || !out_bytes || cols == 0u || (cols % kGroupSize) != 0u) {
        return false;
    }
    if (bits != 6u && bits != 8u) return false;
    if (diag) *diag = FastCodecDiag{};

    const uint32_t n_txt = (n_txt_in > 0u && rows > n_txt_in) ? n_txt_in : 0u;
    const uint32_t n_img = rows - n_txt;
    const uint32_t ng    = cols / kGroupSize;

    DeltaSafeSubBuf *sb = state ? state->slot_for(image_id, sub_idx) : nullptr;
    const bool use_delta = (sb != nullptr) && (n_img > 0u) && (step_idx >= 1u) &&
                           sb->matches(state->epoch, step_idx - 1u, rows, cols);
    const bool commit_base = (sb != nullptr);
    const uint32_t eff_bits = use_delta ? bits : 8u;
    const float z_byp_thr = (z_bypass_thr_override > 0.0f)
        ? z_bypass_thr_override
        : ((z_bypass_thr_override == 0.0f)
               ? 1e30f
               : ((eff_bits == 6u) ? kDefaultZThrDelta6 : kDefaultZThrDelta8));

    const size_t base_sz = delta_safe_base_bytes(rows, cols, n_txt, use_delta, eff_bits);
    if (dst_cap < base_sz) return false;

    uint16_t *base_ptr = commit_base ? sb->prepare(state->epoch, rows, cols) : nullptr;

    const size_t hdr_sz  = sizeof(DeltaSafeHdr);
    const size_t txt_sz  = static_cast<size_t>(n_txt) * cols * sizeof(uint16_t);
    const size_t rms_sz  = (n_img > 0u) ? (static_cast<size_t>(cols) * sizeof(float)) : 0u;
    const size_t alp_sz  = (n_img > 0u && use_delta) ? (static_cast<size_t>(cols) * sizeof(uint16_t)) : 0u;
    const size_t grp_b   = delta_safe_group_bytes(use_delta, eff_bits);

    uint16_t *txt_dst    = reinterpret_cast<uint16_t *>(dst + hdr_sz);
    float    *col_rms    = reinterpret_cast<float *>(dst + hdr_sz + txt_sz);
    uint16_t *alpha_f16  = reinterpret_cast<uint16_t *>(dst + hdr_sz + txt_sz + rms_sz);
    uint8_t  *body_dst   = dst + hdr_sz + txt_sz + rms_sz + alp_sz;

    FastWirePool &pool = pool_ptr ? *pool_ptr : FastWirePool::tx_pool();
    const uint32_t nth = (numel >= 65536u) ? std::min<uint32_t>(FastWirePool::active_threads(), pool.num_threads()) : 1u;
    const bool want_crc = (out_crc32c != nullptr || diag != nullptr);

    thread_local FastCodecScratch sc_tls;
    FastCodecScratch *sc_ptr = &sc_tls;
    sc_ptr->prepare(nth, cols);
    float *alpha_f32 = sc_ptr->alpha_f32.data();
    float *col_inv   = sc_ptr->col_inv.data();
    const uint32_t sc_stride = sc_ptr->stride_cols;

    std::array<uint32_t, kMaxThreads> crc_txt{};
    std::array<size_t,   kMaxThreads> len_txt{};
    std::array<uint32_t, kMaxThreads> crc_body{};
    std::array<size_t,   kMaxThreads> len_body{};
    std::atomic<uint32_t> nf_tot{0u};
    FastSpinBarrier bar(nth);

    const uint32_t stat_stride = (n_img >= 512u) ? 4u : ((n_img >= 128u) ? 2u : 1u);
    const uint32_t n_sub       = (n_img > 0u) ? ((n_img + stat_stride - 1u) / stat_stride) : 0u;
    const int   qmax_i   = (eff_bits == 6u) ? 31 : 127;
    const float inv_qmax = 1.0f / static_cast<float>(qmax_i);

    pool.parallel_run(nth, [&](uint32_t tid) {
        uint32_t loc_nf = 0u;
        auto &loc_sp = sc_ptr->sp[tid];

        if (n_txt > 0u) {
            const size_t txt_el = static_cast<size_t>(n_txt) * cols;
            const size_t nblk32 = txt_el / 32u;
            const size_t e0 = ((nblk32 * tid) / nth) * 32u;
            const size_t e1 = (tid + 1u == nth) ? txt_el : (((nblk32 * (tid + 1u)) / nth) * 32u);
            crc_txt[tid] = kernels::fp16_outlier_encode_range_neon(
                src, e0, e1, txt_dst, base_ptr, loc_sp, loc_nf, kFp16SafeThresh, want_crc);
            len_txt[tid] = (e1 - e0) * sizeof(uint16_t);
        }

        if (n_img > 0u) {

            double *s_xx = sc_ptr->acc_xx.data() + static_cast<size_t>(tid) * sc_stride;
            double *s_xb = sc_ptr->acc_xb.data() + static_cast<size_t>(tid) * sc_stride;
            double *s_bb = sc_ptr->acc_bb.data() + static_cast<size_t>(tid) * sc_stride;
            std::memset(s_xx, 0, cols * sizeof(double));
            if (use_delta) {
                std::memset(s_xb, 0, cols * sizeof(double));
                std::memset(s_bb, 0, cols * sizeof(double));
            }
            const uint32_t s0 = (n_sub * tid) / nth;
            const uint32_t s1 = (n_sub * (tid + 1u)) / nth;

            for (uint32_t s_blk = s0; s_blk < s1; s_blk += 16u) {
                const uint32_t s_end = std::min<uint32_t>(s_blk + 16u, s1);
                for (uint32_t s = s_blk; s < s_end; ++s) {
                    const uint32_t r  = n_txt + s * stat_stride;
                    const float   *sp = src + static_cast<size_t>(r) * cols;
                    if (use_delta) {
                        const uint16_t *bp = base_ptr + static_cast<size_t>(r) * cols;
                        uint32_t c = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                        const float32x4_t vthr  = vdupq_n_f32(kFp16SafeThresh);
                        const float32x4_t vzero = vdupq_n_f32(0.0f);
                        for (; c + 8u <= cols; c += 8u) {
                            const float32x4_t xr0 = vld1q_f32(sp + c + 0u);
                            const float32x4_t xr1 = vld1q_f32(sp + c + 4u);
                            const uint32x4_t  ok0 = vcaleq_f32(xr0, vthr);
                            const uint32x4_t  ok1 = vcaleq_f32(xr1, vthr);
                            const float32x4_t x0  = vbslq_f32(ok0, xr0, vzero);
                            const float32x4_t x1  = vbslq_f32(ok1, xr1, vzero);
                            const float16x8_t bh  = vreinterpretq_f16_u16(vld1q_u16(bp + c));
                            const float32x4_t b0  = vbslq_f32(ok0, vcvt_f32_f16(vget_low_f16(bh)),  vzero);
                            const float32x4_t b1  = vbslq_f32(ok1, vcvt_f32_f16(vget_high_f16(bh)), vzero);

                            const float32x4_t xx0 = vmulq_f32(x0, x0);
                            const float32x4_t xx1 = vmulq_f32(x1, x1);
                            const float32x4_t xb0 = vmulq_f32(x0, b0);
                            const float32x4_t xb1 = vmulq_f32(x1, b1);
                            const float32x4_t bb0 = vmulq_f32(b0, b0);
                            const float32x4_t bb1 = vmulq_f32(b1, b1);

                            vst1q_f64(s_xx + c + 0u, vaddq_f64(vld1q_f64(s_xx + c + 0u), vcvt_f64_f32(vget_low_f32(xx0))));
                            vst1q_f64(s_xx + c + 2u, vaddq_f64(vld1q_f64(s_xx + c + 2u), vcvt_high_f64_f32(xx0)));
                            vst1q_f64(s_xx + c + 4u, vaddq_f64(vld1q_f64(s_xx + c + 4u), vcvt_f64_f32(vget_low_f32(xx1))));
                            vst1q_f64(s_xx + c + 6u, vaddq_f64(vld1q_f64(s_xx + c + 6u), vcvt_high_f64_f32(xx1)));

                            vst1q_f64(s_xb + c + 0u, vaddq_f64(vld1q_f64(s_xb + c + 0u), vcvt_f64_f32(vget_low_f32(xb0))));
                            vst1q_f64(s_xb + c + 2u, vaddq_f64(vld1q_f64(s_xb + c + 2u), vcvt_high_f64_f32(xb0)));
                            vst1q_f64(s_xb + c + 4u, vaddq_f64(vld1q_f64(s_xb + c + 4u), vcvt_f64_f32(vget_low_f32(xb1))));
                            vst1q_f64(s_xb + c + 6u, vaddq_f64(vld1q_f64(s_xb + c + 6u), vcvt_high_f64_f32(xb1)));

                            vst1q_f64(s_bb + c + 0u, vaddq_f64(vld1q_f64(s_bb + c + 0u), vcvt_f64_f32(vget_low_f32(bb0))));
                            vst1q_f64(s_bb + c + 2u, vaddq_f64(vld1q_f64(s_bb + c + 2u), vcvt_high_f64_f32(bb0)));
                            vst1q_f64(s_bb + c + 4u, vaddq_f64(vld1q_f64(s_bb + c + 4u), vcvt_f64_f32(vget_low_f32(bb1))));
                            vst1q_f64(s_bb + c + 6u, vaddq_f64(vld1q_f64(s_bb + c + 6u), vcvt_high_f64_f32(bb1)));
                        }
#endif
                        for (; c < cols; ++c) {
                            const float xv = sp[c];
                            if (std::isfinite(xv) && std::fabs(xv) <= kFp16SafeThresh) {
                                const double xd = static_cast<double>(xv);
                                const double bd = static_cast<double>(f16_to_f32_fast(bp[c]));
                                s_xx[c] += xd * xd;
                                s_xb[c] += xd * bd;
                                s_bb[c] += bd * bd;
                            }
                        }
                    } else {
                        uint32_t c = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                        const float32x4_t vthr  = vdupq_n_f32(kFp16SafeThresh);
                        const float32x4_t vzero = vdupq_n_f32(0.0f);
                        for (; c + 8u <= cols; c += 8u) {
                            const float32x4_t xr0 = vld1q_f32(sp + c + 0u);
                            const float32x4_t xr1 = vld1q_f32(sp + c + 4u);
                            const float32x4_t x0  = vbslq_f32(vcaleq_f32(xr0, vthr), xr0, vzero);
                            const float32x4_t x1  = vbslq_f32(vcaleq_f32(xr1, vthr), xr1, vzero);
                            const float32x4_t xx0 = vmulq_f32(x0, x0);
                            const float32x4_t xx1 = vmulq_f32(x1, x1);
                            vst1q_f64(s_xx + c + 0u, vaddq_f64(vld1q_f64(s_xx + c + 0u), vcvt_f64_f32(vget_low_f32(xx0))));
                            vst1q_f64(s_xx + c + 2u, vaddq_f64(vld1q_f64(s_xx + c + 2u), vcvt_high_f64_f32(xx0)));
                            vst1q_f64(s_xx + c + 4u, vaddq_f64(vld1q_f64(s_xx + c + 4u), vcvt_f64_f32(vget_low_f32(xx1))));
                            vst1q_f64(s_xx + c + 6u, vaddq_f64(vld1q_f64(s_xx + c + 6u), vcvt_high_f64_f32(xx1)));
                        }
#endif
                        for (; c < cols; ++c) {
                            const float xv = sp[c];
                            if (std::isfinite(xv) && std::fabs(xv) <= kFp16SafeThresh) {
                                const double xd = static_cast<double>(xv);
                                s_xx[c] += xd * xd;
                            }
                        }
                    }
                }
            }
            bar.wait();

            const uint32_t c0 = (cols * tid) / nth;
            const uint32_t c1 = (cols * (tid + 1u)) / nth;
            const double inv_ns = 1.0 / static_cast<double>(std::max<uint32_t>(1u, n_sub));
            for (uint32_t c = c0; c < c1; ++c) {
                double t_xx = 0.0, t_xb = 0.0, t_bb = 0.0;
                for (uint32_t t = 0u; t < nth; ++t) {
                    const size_t idx = static_cast<size_t>(t) * sc_stride + c;
                    t_xx += sc_ptr->acc_xx[idx];
                    if (use_delta) {
                        t_xb += sc_ptr->acc_xb[idx];
                        t_bb += sc_ptr->acc_bb[idx];
                    }
                }
                double res_sq = t_xx;
                if (use_delta) {
                    double a_raw = (t_bb > 1e-12 && std::isfinite(t_xb) && std::isfinite(t_bb))
                                       ? (t_xb / t_bb) : 1.0;
                    if (a_raw < 0.0) a_raw = 0.0;
                    if (a_raw > 2.0) a_raw = 2.0;
                    const uint16_t ah = f32_to_f16_fast(static_cast<float>(a_raw));
                    const float af    = f16_to_f32_fast(ah);
                    alpha_f16[c] = ah;
                    alpha_f32[c] = af;
                    const double ad = static_cast<double>(af);
                    res_sq = t_xx - 2.0 * ad * t_xb + ad * ad * t_bb;
                    if (res_sq < 0.0 || !std::isfinite(res_sq)) res_sq = 0.0;
                }
                const double rms_d = std::sqrt(std::max(0.0, res_sq * inv_ns));
                const float rms = std::clamp(
                    std::isfinite(rms_d) ? static_cast<float>(rms_d) : kMinColRms,
                    kMinColRms, kMaxColRms);
                col_rms[c] = rms;
                col_inv[c] = 1.0f / rms;
            }
            bar.wait();

            const uint32_t r0 = (n_img * tid) / nth;
            const uint32_t r1 = (n_img * (tid + 1u)) / nth;
            const size_t row_body_bytes = static_cast<size_t>(ng) * grp_b;
            uint32_t row_crc = 0u;

            alignas(64) float pred_v[64];
            alignas(64) float norm_v[64];
            alignas(64) uint8_t uq[64];

            for (uint32_t lr = r0; lr < r1; ++lr) {
                const uint32_t r = n_txt + lr;
                const float * __restrict sp_row = src + static_cast<size_t>(r) * cols;
                uint16_t    * __restrict bp_row = base_ptr ? (base_ptr + static_cast<size_t>(r) * cols) : nullptr;
                uint8_t     * __restrict dp_row = body_dst + static_cast<size_t>(lr) * row_body_bytes;

                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t off = g * kGroupSize;
                    const float * __restrict sp = sp_row + off;
                    const float * __restrict ci = col_inv + off;
                    const float * __restrict cr = col_rms + off;
                    uint8_t     * __restrict dp = dp_row + static_cast<size_t>(g) * grp_b;
                    uint16_t    * __restrict bp = bp_row ? (bp_row + off) : nullptr;

                    float amax = 0.0f;
                    bool any_special = false;

#if defined(__aarch64__) && defined(__ARM_NEON)
                    if (g + 2u < ng) {
                        __builtin_prefetch(sp_row + off + 128u, 0, 0);
                        if (bp_row) __builtin_prefetch(bp_row + off + 128u, 0, 0);
                    }
                    const float32x4_t vfthr = vdupq_n_f32(kFp16SafeThresh);
                    const float32x4_t vzthr = vdupq_n_f32(z_byp_thr);
                    uint32x4_t ok_v = vdupq_n_u32(0xFFFFFFFFu);
                    float32x4_t vmax0 = vdupq_n_f32(0.0f);
                    float32x4_t vmax1 = vdupq_n_f32(0.0f);

                    if (use_delta) {
                        const float * __restrict ap = alpha_f32 + off;
                        for (uint32_t k = 0u; k < 64u; k += 8u) {
                            const float32x4_t x0 = vld1q_f32(sp + k + 0u);
                            const float32x4_t x1 = vld1q_f32(sp + k + 4u);
                            const float16x8_t bh = vreinterpretq_f16_u16(vld1q_u16(bp + k));
                            const float32x4_t p0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(bh)),  vld1q_f32(ap + k + 0u));
                            const float32x4_t p1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(bh)), vld1q_f32(ap + k + 4u));
                            vst1q_f32(pred_v + k + 0u, p0);
                            vst1q_f32(pred_v + k + 4u, p1);
                            const float32x4_t n0 = vmulq_f32(vsubq_f32(x0, p0), vld1q_f32(ci + k + 0u));
                            const float32x4_t n1 = vmulq_f32(vsubq_f32(x1, p1), vld1q_f32(ci + k + 4u));
                            vst1q_f32(norm_v + k + 0u, n0);
                            vst1q_f32(norm_v + k + 4u, n1);
                            ok_v = vandq_u32(ok_v, vandq_u32(
                                vandq_u32(vcaleq_f32(x0, vfthr), vcaleq_f32(x1, vfthr)),
                                vandq_u32(vcaleq_f32(n0, vzthr), vcaleq_f32(n1, vzthr))));
                            vmax0 = vmaxq_f32(vmax0, vabsq_f32(n0));
                            vmax1 = vmaxq_f32(vmax1, vabsq_f32(n1));
                        }
                    } else {
                        for (uint32_t k = 0u; k < 64u; k += 8u) {
                            const float32x4_t x0 = vld1q_f32(sp + k + 0u);
                            const float32x4_t x1 = vld1q_f32(sp + k + 4u);
                            const float32x4_t n0 = vmulq_f32(x0, vld1q_f32(ci + k + 0u));
                            const float32x4_t n1 = vmulq_f32(x1, vld1q_f32(ci + k + 4u));
                            vst1q_f32(norm_v + k + 0u, n0);
                            vst1q_f32(norm_v + k + 4u, n1);
                            ok_v = vandq_u32(ok_v, vandq_u32(
                                vandq_u32(vcaleq_f32(x0, vfthr), vcaleq_f32(x1, vfthr)),
                                vandq_u32(vcaleq_f32(n0, vzthr), vcaleq_f32(n1, vzthr))));
                            vmax0 = vmaxq_f32(vmax0, vabsq_f32(n0));
                            vmax1 = vmaxq_f32(vmax1, vabsq_f32(n1));
                        }
                    }
                    if (HF_WF_UNLIKELY(vminvq_u32(ok_v) != 0xFFFFFFFFu)) {
                        any_special = true;
                    } else {
                        amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
                    }
#else
                    any_special = true;
#endif
                    if (any_special) {
                        amax = 0.0f;
                        const float *ap = use_delta ? (alpha_f32 + off) : nullptr;
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            const float pv = use_delta ? (f16_to_f32_fast(bp[k]) * ap[k]) : 0.0f;
                            if (use_delta) pred_v[k] = pv;
                            const float xv = sp[k];
                            const uint32_t flat_idx = static_cast<uint32_t>(static_cast<size_t>(r) * cols + off + k);
                            if (HF_WF_UNLIKELY(!std::isfinite(xv))) {
                                ++loc_nf;
                                norm_v[k] = 0.0f;
                                loc_sp.push_back(OutlierEntry{flat_idx, xv});
                            } else if (HF_WF_UNLIKELY(std::fabs(xv) > kFp16SafeThresh)) {
                                norm_v[k] = 0.0f;
                                loc_sp.push_back(OutlierEntry{flat_idx, xv});
                            } else {
                                const float nv  = (xv - pv) * ci[k];
                                const float anv = std::fabs(nv);

                                if (HF_WF_UNLIKELY(anv > z_byp_thr || !std::isfinite(anv))) {
                                    norm_v[k] = 0.0f;
                                    loc_sp.push_back(OutlierEntry{flat_idx, xv});
                                } else {
                                    norm_v[k] = nv;
                                    if (anv > amax) amax = anv;
                                }
                            }
                        }
                    }

                    float sc_raw = amax * inv_qmax;
                    if (!std::isfinite(sc_raw) || sc_raw < kMinGroupScale) sc_raw = kMinGroupScale;
                    else if (sc_raw > kFp16MaxFinite) sc_raw = kFp16MaxFinite;
                    const uint16_t hsc = sanitize_f16_bits(f32_to_f16_fast(sc_raw));
                    const float sc_f   = f16_to_f32_fast(hsc);
                    const float qinv   = (std::isfinite(sc_f) && sc_f > 1e-20f) ? (1.0f / sc_f) : 0.0f;
                    std::memcpy(dp, &hsc, 2u);

                    if (eff_bits == 6u) {
#if defined(__aarch64__) && defined(__ARM_NEON)
                        const int16x4_t qlim  = vdup_n_s16(31);
                        const int16x4_t qneg  = vdup_n_s16(-31);
                        const int8x16_t vbias = vdupq_n_s8(32);
                        for (uint32_t k = 0u; k < 64u; k += 16u) {
                            const int16x4_t c0 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  0u), qinv)))));
                            const int16x4_t c1 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  4u), qinv)))));
                            const int16x4_t c2 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  8u), qinv)))));
                            const int16x4_t c3 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k + 12u), qinv)))));
                            const int8x16_t s8 = vcombine_s8(vqmovn_s16(vcombine_s16(c0, c1)), vqmovn_s16(vcombine_s16(c2, c3)));
                            vst1q_u8(uq + k, vreinterpretq_u8_s8(vaddq_s8(s8, vbias)));
                            if (bp) {
                                const float32x4_t r0 = vfmaq_f32(vld1q_f32(pred_v + k +  0u), vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c0)), sc_f), vld1q_f32(cr + k +  0u));
                                const float32x4_t r1 = vfmaq_f32(vld1q_f32(pred_v + k +  4u), vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c1)), sc_f), vld1q_f32(cr + k +  4u));
                                const float32x4_t r2 = vfmaq_f32(vld1q_f32(pred_v + k +  8u), vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c2)), sc_f), vld1q_f32(cr + k +  8u));
                                const float32x4_t r3 = vfmaq_f32(vld1q_f32(pred_v + k + 12u), vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c3)), sc_f), vld1q_f32(cr + k + 12u));
                                vst1q_u16(bp + k + 0u, vcombine_u16(
                                    clamp_f32x4_to_f16_safe_neon(r0),
                                    clamp_f32x4_to_f16_safe_neon(r1)));
                                vst1q_u16(bp + k + 8u, vcombine_u16(
                                    clamp_f32x4_to_f16_safe_neon(r2),
                                    clamp_f32x4_to_f16_safe_neon(r3)));
                            }
                        }
#else
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            const int q = round_rne_clamp_i32(norm_v[k] * qinv, -31, 31);
                            uq[k] = static_cast<uint8_t>(q + 32);
                            if (bp) {
                                const float rec = sanitize_recon_f32(std::fmaf(static_cast<float>(q) * sc_f, cr[k], pred_v[k]));
                                bp[k] = clamp_f32_to_f16_finite(rec);
                            }
                        }
#endif
                        kernels::pack6_64_neon(uq, dp + 2u);
                    } else {
                        int8_t *qp = reinterpret_cast<int8_t *>(dp + 2u);
#if defined(__aarch64__) && defined(__ARM_NEON)
                        const int16x4_t qlim  = vdup_n_s16(127);
                        const int16x4_t qneg  = vdup_n_s16(-127);
                        for (uint32_t k = 0u; k < 64u; k += 16u) {
                            const int16x4_t c0 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  0u), qinv)))));
                            const int16x4_t c1 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  4u), qinv)))));
                            const int16x4_t c2 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k +  8u), qinv)))));
                            const int16x4_t c3 = vmax_s16(qneg, vmin_s16(qlim, vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(norm_v + k + 12u), qinv)))));
                            const int8x16_t s8 = vcombine_s8(vqmovn_s16(vcombine_s16(c0, c1)), vqmovn_s16(vcombine_s16(c2, c3)));
                            vst1q_s8(qp + k, s8);
                            if (bp) {
                                const float32x4_t q0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c0)), sc_f);
                                const float32x4_t q1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c1)), sc_f);
                                const float32x4_t q2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c2)), sc_f);
                                const float32x4_t q3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(c3)), sc_f);
                                float32x4_t r0, r1, r2, r3;
                                if (use_delta) {
                                    r0 = vfmaq_f32(vld1q_f32(pred_v + k +  0u), q0, vld1q_f32(cr + k +  0u));
                                    r1 = vfmaq_f32(vld1q_f32(pred_v + k +  4u), q1, vld1q_f32(cr + k +  4u));
                                    r2 = vfmaq_f32(vld1q_f32(pred_v + k +  8u), q2, vld1q_f32(cr + k +  8u));
                                    r3 = vfmaq_f32(vld1q_f32(pred_v + k + 12u), q3, vld1q_f32(cr + k + 12u));
                                } else {
                                    r0 = vmulq_f32(q0, vld1q_f32(cr + k +  0u));
                                    r1 = vmulq_f32(q1, vld1q_f32(cr + k +  4u));
                                    r2 = vmulq_f32(q2, vld1q_f32(cr + k +  8u));
                                    r3 = vmulq_f32(q3, vld1q_f32(cr + k + 12u));
                                }
                                vst1q_u16(bp + k + 0u, vcombine_u16(
                                    clamp_f32x4_to_f16_safe_neon(r0),
                                    clamp_f32x4_to_f16_safe_neon(r1)));
                                vst1q_u16(bp + k + 8u, vcombine_u16(
                                    clamp_f32x4_to_f16_safe_neon(r2),
                                    clamp_f32x4_to_f16_safe_neon(r3)));
                            }
                        }
#else
                        for (uint32_t k = 0u; k < 64u; ++k) {
                            const int q = round_rne_clamp_i32(norm_v[k] * qinv, -127, 127);
                            qp[k] = static_cast<int8_t>(q);
                            if (bp) {
                                const float qs  = static_cast<float>(q) * sc_f;
                                const float rec = sanitize_recon_f32(use_delta ? std::fmaf(qs, cr[k], pred_v[k]) : (qs * cr[k]));
                                bp[k] = clamp_f32_to_f16_finite(rec);
                            }
                        }
#endif
                    }
                }
                if (want_crc) {
                    row_crc = crc32c_fast(dp_row, row_body_bytes, row_crc);
                }
            }
            crc_body[tid] = row_crc;
            len_body[tid] = static_cast<size_t>(r1 - r0) * row_body_bytes;
        }

        if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
    });

    size_t n_out = 0u;
    for (uint32_t t = 0u; t < nth; ++t) n_out += sc_ptr->sp[t].size();
    const size_t sp_sz    = n_out * sizeof(OutlierEntry);
    const size_t total_sz = base_sz + sp_sz;
    if (total_sz > dst_cap) return false;

    uint8_t *sp_dst = dst + base_sz;
    for (uint32_t t = 0u; t < nth; ++t) {
        if (!sc_ptr->sp[t].empty()) {
            const size_t nb = sc_ptr->sp[t].size() * sizeof(OutlierEntry);
            std::memcpy(sp_dst, sc_ptr->sp[t].data(), nb);
            sp_dst += nb;
            if (commit_base && base_ptr) {
                for (const auto &e : sc_ptr->sp[t]) {
                    if (e.idx < numel && std::isfinite(e.val)) {
                        base_ptr[e.idx] = clamp_f32_to_f16_finite(e.val);
                    }
                }
            }
        }
    }

    DeltaSafeHdr hdr{};
    hdr.sub_magic       = (bits == 8u) ? kMagicDelta8Safe : kMagicDelta6Safe;
    hdr.rows            = rows;
    hdr.cols            = cols;
    hdr.n_txt_rows      = n_txt;
    hdr.flags           = kFlagZeroClip |
                          (use_delta ? (kFlagIsDelta | kFlagHasAlpha) : 0u) |
                          (commit_base ? kFlagCommitBase : 0u) |
                          ((eff_bits == 8u) ? kFlagBits8 : 0u);
    hdr.step_idx        = step_idx;
    hdr.image_slot      = static_cast<uint16_t>(image_id % kMaxSlots);
    hdr.sub_idx         = static_cast<uint16_t>(sub_idx);
    hdr.num_elem_bypass = static_cast<uint32_t>(n_out);
    std::memcpy(dst, &hdr, hdr_sz);

    if (commit_base && sb) sb->last_step = step_idx;

    uint32_t comb = 0u;
    if (want_crc) {
        comb = crc32c_fast(dst, hdr_sz);
        if (txt_sz > 0u) {
            for (uint32_t t = 0u; t < nth; ++t) comb = crc32c_combine(comb, crc_txt[t], len_txt[t]);
        }
        if (rms_sz > 0u) comb = crc32c_combine(comb, crc32c_fast(col_rms, rms_sz), rms_sz);
        if (alp_sz > 0u) comb = crc32c_combine(comb, crc32c_fast(alpha_f16, alp_sz), alp_sz);
        if (n_img > 0u) {
            for (uint32_t t = 0u; t < nth; ++t) comb = crc32c_combine(comb, crc_body[t], len_body[t]);
        }
        if (sp_sz > 0u) comb = crc32c_combine(comb, crc32c_fast(dst + base_sz, sp_sz), sp_sz);
        if (out_crc32c) *out_crc32c = comb;
    }

    *out_bytes = total_sz;
    if (diag) {
        diag->payload_bytes   = total_sz;
        diag->sparse_outliers = hdr.num_elem_bypass;
        diag->nonfinite_count = nf_tot.load(std::memory_order_relaxed);
        diag->crc32c          = comb;
        diag->used_delta      = use_delta;
        diag->delta_bits      = static_cast<uint8_t>(eff_bits);
    }
    return true;
}

inline bool delta_safe_decode_fast(const uint8_t *src, size_t src_bytes,
                                   uint32_t expect_rows, uint32_t expect_cols,
                                   DeltaSafePeerState *state,
                                   float *dst_f32,
                                   const uint32_t *expected_crc32c = nullptr,
                                   uint32_t *computed_crc32c_out = nullptr,
                                   FastWirePool *pool_ptr = nullptr) {
    if (!src || !dst_f32 || src_bytes < sizeof(DeltaSafeHdr)) return false;
    DeltaSafeHdr hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    if ((hdr.sub_magic != kMagicDelta6Safe && hdr.sub_magic != kMagicDelta8Safe) ||
        hdr.rows != expect_rows || hdr.cols != expect_cols ||
        hdr.cols == 0u || (hdr.cols % kGroupSize) != 0u || hdr.n_txt_rows > hdr.rows) {
        return false;
    }

    const bool is_delta    = (hdr.flags & kFlagIsDelta) != 0u;
    const bool has_alpha   = (hdr.flags & kFlagHasAlpha) != 0u;
    const bool commit_base = (hdr.flags & kFlagCommitBase) != 0u;
    const uint32_t eff_bits = (hdr.flags & kFlagBits8) ? 8u : 6u;
    const uint32_t n_txt   = hdr.n_txt_rows;
    const uint32_t n_img   = hdr.rows - n_txt;
    const uint32_t ng      = hdr.cols / kGroupSize;
    const size_t grp_b     = delta_safe_group_bytes(is_delta, eff_bits);

    const size_t hdr_sz  = sizeof(DeltaSafeHdr);
    const size_t txt_sz  = static_cast<size_t>(n_txt) * hdr.cols * sizeof(uint16_t);
    const size_t rms_sz  = (n_img > 0u) ? (static_cast<size_t>(hdr.cols) * sizeof(float)) : 0u;
    const size_t alp_sz  = (n_img > 0u && is_delta && has_alpha)
                               ? (static_cast<size_t>(hdr.cols) * sizeof(uint16_t)) : 0u;
    const size_t row_body_bytes = static_cast<size_t>(ng) * grp_b;
    const size_t body_sz = static_cast<size_t>(n_img) * row_body_bytes;
    const size_t base_sz = hdr_sz + txt_sz + rms_sz + alp_sz + body_sz;
    const size_t sp_sz   = static_cast<size_t>(hdr.num_elem_bypass) * sizeof(OutlierEntry);
    if (src_bytes != base_sz + sp_sz) return false;

    DeltaSafeSubBuf *sb = state ? state->slot_for(hdr.image_slot, hdr.sub_idx) : nullptr;
    if (is_delta) {
        if (!sb || !state || hdr.step_idx == 0u ||
            !sb->matches(state->epoch, hdr.step_idx - 1u, hdr.rows, hdr.cols)) {
            return false;
        }
    }
    uint16_t *base_ptr = nullptr;
    if (is_delta) {
        base_ptr = sb->base_f16.data();
    } else if (commit_base && sb && state) {
        base_ptr = sb->prepare(state->epoch, hdr.rows, hdr.cols);
    }

    const uint16_t *txt_src   = reinterpret_cast<const uint16_t *>(src + hdr_sz);
    const float    *col_rms_w = reinterpret_cast<const float *>(src + hdr_sz + txt_sz);
    const uint16_t *alpha_f16 = reinterpret_cast<const uint16_t *>(src + hdr_sz + txt_sz + rms_sz);
    const uint8_t  *body_src  = src + hdr_sz + txt_sz + rms_sz + alp_sz;

    thread_local std::vector<float> col_rms_safe_tls;
    const float *col_rms = col_rms_w;
    if (n_img > 0u) {
        if (col_rms_safe_tls.size() < hdr.cols) col_rms_safe_tls.resize(hdr.cols);
        for (uint32_t c = 0u; c < hdr.cols; ++c) {
            float v = 0.0f;
            std::memcpy(&v, col_rms_w + c, sizeof(float));
            if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
            else if (v > kMaxColRms) v = kMaxColRms;
            col_rms_safe_tls[c] = v;
        }
        col_rms = col_rms_safe_tls.data();
    }

    thread_local std::vector<float> alpha_tls;
    const float *alpha_ptr = nullptr;
    if (n_img > 0u && is_delta && has_alpha) {
        if (alpha_tls.size() < hdr.cols) alpha_tls.resize(hdr.cols);
        for (uint32_t c = 0u; c < hdr.cols; ++c) {
            const float a = f16_to_f32_fast(sanitize_f16_bits(alpha_f16[c]));
            alpha_tls[c] = std::isfinite(a) ? std::clamp(a, -4.0f, 4.0f) : 1.0f;
        }
        alpha_ptr = alpha_tls.data();
    }

    const size_t numel = static_cast<size_t>(hdr.rows) * hdr.cols;
    FastWirePool &pool = pool_ptr ? *pool_ptr : FastWirePool::rx_pool();
    const uint32_t nth = (numel >= 65536u) ? std::min<uint32_t>(FastWirePool::active_threads(), pool.num_threads()) : 1u;
    const bool want_crc = (expected_crc32c != nullptr || computed_crc32c_out != nullptr);

    std::array<uint32_t, kMaxThreads> crc_txt{};
    std::array<size_t,   kMaxThreads> len_txt{};
    std::array<uint32_t, kMaxThreads> crc_body{};
    std::array<size_t,   kMaxThreads> len_body{};

    pool.parallel_run(nth, [&](uint32_t tid) {

        if (n_txt > 0u) {
            const size_t txt_el = static_cast<size_t>(n_txt) * hdr.cols;
            const size_t nblk32 = txt_el / 32u;
            const size_t e0 = ((nblk32 * tid) / nth) * 32u;
            const size_t e1 = (tid + 1u == nth) ? txt_el : (((nblk32 * (tid + 1u)) / nth) * 32u);
            crc_txt[tid] = kernels::fp16_outlier_decode_range_neon(
                txt_src, e0, e1, dst_f32, commit_base ? base_ptr : nullptr, want_crc);
            len_txt[tid] = (e1 - e0) * sizeof(uint16_t);
        }

        if (n_img > 0u) {
            const uint32_t r0 = (n_img * tid) / nth;
            const uint32_t r1 = (n_img * (tid + 1u)) / nth;
            uint32_t row_crc = 0u;
            alignas(64) int8_t q64[64];

            for (uint32_t lr = r0; lr < r1; ++lr) {
                const uint32_t r = n_txt + lr;
                float         * __restrict dp_row = dst_f32 + static_cast<size_t>(r) * hdr.cols;
                uint16_t      * __restrict bp_row = base_ptr ? (base_ptr + static_cast<size_t>(r) * hdr.cols) : nullptr;
                const uint8_t * __restrict sp_row = body_src + static_cast<size_t>(lr) * row_body_bytes;

                if (want_crc) {
                    row_crc = crc32c_fast(sp_row, row_body_bytes, row_crc);
                }

                for (uint32_t g = 0u; g < ng; ++g) {
                    const uint32_t off = g * kGroupSize;
                    const uint8_t * __restrict sp = sp_row + static_cast<size_t>(g) * grp_b;
                    const float   * __restrict cr = col_rms + off;
                    float         * __restrict dp = dp_row + off;
                    uint16_t      * __restrict bp = bp_row ? (bp_row + off) : nullptr;

                    uint16_t hsc = 0u;
                    std::memcpy(&hsc, sp, 2u);
                    const float sc_raw_d = f16_to_f32_fast(sanitize_f16_bits(hsc));
                    const float sc_f     = (std::isfinite(sc_raw_d) && sc_raw_d > 0.0f) ? sc_raw_d : 0.0f;

                    const int8_t *q_src = nullptr;
                    if (is_delta && eff_bits == 6u) {
                        kernels::unpack6_64_neon(sp + 2u, q64);
                        q_src = q64;
                    } else {
                        q_src = reinterpret_cast<const int8_t *>(sp + 2u);
                    }

                    const float *ap = alpha_ptr ? (alpha_ptr + off) : nullptr;

#if defined(__aarch64__) && defined(__ARM_NEON)
                    if (g + 2u < ng) {
                        __builtin_prefetch(sp_row + static_cast<size_t>(g + 2u) * grp_b, 0, 0);
                        if (bp_row) __builtin_prefetch(bp_row + off + 128u, 0, 0);
                    }
                    for (uint32_t k = 0u; k < 64u; k += 16u) {
                        const int8x16_t b8 = vld1q_s8(q_src + k);
                        const int16x8_t lo = vmovl_s8(vget_low_s8(b8));
                        const int16x8_t hi = vmovl_high_s8(b8);
                        const float32x4_t q0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), sc_f);
                        const float32x4_t q1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(lo)),          sc_f);
                        const float32x4_t q2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), sc_f);
                        const float32x4_t q3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(hi)),          sc_f);
                        float32x4_t d0, d1, d2, d3;
                        if (is_delta) {
                            const float16x8_t bh0 = vreinterpretq_f16_u16(vld1q_u16(bp + k + 0u));
                            const float16x8_t bh1 = vreinterpretq_f16_u16(vld1q_u16(bp + k + 8u));
                            float32x4_t p0 = vcvt_f32_f16(vget_low_f16(bh0));
                            float32x4_t p1 = vcvt_f32_f16(vget_high_f16(bh0));
                            float32x4_t p2 = vcvt_f32_f16(vget_low_f16(bh1));
                            float32x4_t p3 = vcvt_f32_f16(vget_high_f16(bh1));
                            if (ap) {
                                p0 = vmulq_f32(p0, vld1q_f32(ap + k +  0u));
                                p1 = vmulq_f32(p1, vld1q_f32(ap + k +  4u));
                                p2 = vmulq_f32(p2, vld1q_f32(ap + k +  8u));
                                p3 = vmulq_f32(p3, vld1q_f32(ap + k + 12u));
                            }
                            d0 = clamp_f32x4_finite_neon(vfmaq_f32(p0, q0, vld1q_f32(cr + k +  0u)));
                            d1 = clamp_f32x4_finite_neon(vfmaq_f32(p1, q1, vld1q_f32(cr + k +  4u)));
                            d2 = clamp_f32x4_finite_neon(vfmaq_f32(p2, q2, vld1q_f32(cr + k +  8u)));
                            d3 = clamp_f32x4_finite_neon(vfmaq_f32(p3, q3, vld1q_f32(cr + k + 12u)));
                        } else {
                            d0 = clamp_f32x4_finite_neon(vmulq_f32(q0, vld1q_f32(cr + k +  0u)));
                            d1 = clamp_f32x4_finite_neon(vmulq_f32(q1, vld1q_f32(cr + k +  4u)));
                            d2 = clamp_f32x4_finite_neon(vmulq_f32(q2, vld1q_f32(cr + k +  8u)));
                            d3 = clamp_f32x4_finite_neon(vmulq_f32(q3, vld1q_f32(cr + k + 12u)));
                        }
                        vst1q_f32(dp + k +  0u, d0);
                        vst1q_f32(dp + k +  4u, d1);
                        vst1q_f32(dp + k +  8u, d2);
                        vst1q_f32(dp + k + 12u, d3);
                        if (commit_base && bp) {
                            vst1q_u16(bp + k + 0u, vreinterpretq_u16_f16(vcombine_f16(
                                vcvt_f16_f32(d0), vcvt_f16_f32(d1))));
                            vst1q_u16(bp + k + 8u, vreinterpretq_u16_f16(vcombine_f16(
                                vcvt_f16_f32(d2), vcvt_f16_f32(d3))));
                        }
                    }
#else
                    for (uint32_t k = 0u; k < 64u; ++k) {
                        const float qs = static_cast<float>(q_src[k]) * sc_f;
                        float o = 0.0f;
                        if (is_delta) {
                            const float a  = ap ? ap[k] : 1.0f;
                            const float pv = f16_to_f32_fast(sanitize_f16_bits(bp[k])) * a;
                            o = sanitize_recon_f32(std::fmaf(qs, cr[k], pv));
                        } else {
                            o = sanitize_recon_f32(qs * cr[k]);
                        }
                        dp[k] = o;
                        if (commit_base && bp) bp[k] = clamp_f32_to_f16_finite(o);
                    }
#endif
                }
            }
            crc_body[tid] = row_crc;
            len_body[tid] = static_cast<size_t>(r1 - r0) * row_body_bytes;
        }
    });

    const uint8_t *sp_ptr = src + base_sz;
    for (uint32_t k = 0u; k < hdr.num_elem_bypass; ++k) {
        OutlierEntry e{};
        std::memcpy(&e, sp_ptr + static_cast<size_t>(k) * sizeof(e), sizeof(e));
        if (e.idx >= numel) return false;
        dst_f32[e.idx] = e.val;
        if (commit_base && base_ptr && std::isfinite(e.val)) {
            base_ptr[e.idx] = clamp_f32_to_f16_finite(e.val);
        }
    }
    if (commit_base && sb) sb->last_step = hdr.step_idx;

    if (want_crc) {
        uint32_t comb = crc32c_fast(src, hdr_sz);
        if (txt_sz > 0u) {
            for (uint32_t t = 0u; t < nth; ++t) comb = crc32c_combine(comb, crc_txt[t], len_txt[t]);
        }
        if (rms_sz > 0u) comb = crc32c_combine(comb, crc32c_fast(col_rms_w, rms_sz), rms_sz);
        if (alp_sz > 0u) comb = crc32c_combine(comb, crc32c_fast(alpha_f16, alp_sz), alp_sz);
        if (n_img > 0u) {
            for (uint32_t t = 0u; t < nth; ++t) comb = crc32c_combine(comb, crc_body[t], len_body[t]);
        }
        if (sp_sz > 0u) comb = crc32c_combine(comb, crc32c_fast(sp_ptr, sp_sz), sp_sz);
        if (computed_crc32c_out) *computed_crc32c_out = comb;
        if (expected_crc32c && comb != *expected_crc32c) return false;
    }
    return true;
}

#ifndef HF_FEAT_V6X_HVX_WIRE_EPILOGUE
#  define HF_FEAT_V6X_HVX_WIRE_EPILOGUE (1u << 22)
#endif
#ifndef HF_FLAG_V6X_WIRE_EPILOGUE
#  define HF_FLAG_V6X_WIRE_EPILOGUE     (1u << 17)
#endif

enum HfDspWireMode : uint32_t {
    HF_DSP_WIRE_MODE_OFF          = 0u,
    HF_DSP_WIRE_MODE_FP16_OUTLIER = 1u,
    HF_DSP_WIRE_MODE_DELTA8_SAFE  = 2u,
    HF_DSP_WIRE_MODE_DELTA6_SAFE  = 3u,
};

enum HfDspWireCtrlFlags : uint32_t {
    HF_DSP_WIRE_CTRL_SKIP_DX_WRITE = 1u << 4,
    HF_DSP_WIRE_CTRL_COMMIT_BASE   = 1u << 5,
    HF_DSP_WIRE_CTRL_COMPUTE_CRC   = 1u << 6,
    HF_DSP_WIRE_CTRL_ZERO_COPY_ION = 1u << 7,
};

inline uint32_t dsp_wire_pack_ctrl(uint32_t mode, uint32_t ctrl_flags,
                                   uint32_t step_idx, uint32_t image_slot, uint32_t sub_idx) noexcept {
    return (mode & 0xFu) |
           (ctrl_flags & 0xF0u) |
           ((step_idx & 0xFFu) << 8u) |
           ((image_slot & 0xFFu) << 16u) |
           ((sub_idx & 0xFFu) << 24u);
}

struct alignas(128) HfDspWireEpilogueMeta {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t wire_mode;
    uint32_t status;
    uint32_t payload_bytes;
    uint32_t outlier_count;
    uint32_t nonfinite_count;
    uint32_t payload_crc32c;
    uint32_t max_outliers_cap;
    uint32_t base_last_step;
    uint64_t base_epoch;
    float    z_bypass_thr;
    uint32_t dsp_wire_cycles_lo;
    uint32_t dsp_wire_cycles_hi;
    uint32_t reserved[17];
};
static_assert(sizeof(HfDspWireEpilogueMeta) == 128u, "HfDspWireEpilogueMeta must be 128 bytes");

static constexpr uint32_t kDspWireMetaMagic = 0x45574648u;

template <typename OpDescT>
inline void attach_op93_wire_epilogue(OpDescT *desc,
                                      uint64_t va_wire_dst, uint32_t sz_wire_dst,
                                      uint64_t va_wire_meta, uint32_t sz_wire_meta,
                                      uint64_t va_wire_base_f16, uint32_t sz_wire_base_f16,
                                      uint32_t mode, uint32_t ctrl_flags,
                                      uint32_t step_idx, uint32_t image_slot, uint32_t sub_idx,
                                      uint32_t n_txt_rows = 32u,
                                      float fp16_thresh = kFp16SafeThresh) noexcept {
    desc->flags       |= HF_FLAG_V6X_WIRE_EPILOGUE;
    desc->va_scale2    = va_wire_dst;
    desc->size_scale2  = sz_wire_dst;
    desc->va_scale3    = va_wire_meta;
    desc->size_scale3  = sz_wire_meta;
    desc->va_fold2     = va_wire_base_f16;
    desc->size_fold2   = sz_wire_base_f16;
    desc->param[1]     = dsp_wire_pack_ctrl(mode, ctrl_flags, step_idx, image_slot, sub_idx);
    desc->param[2]     = n_txt_rows;
    uint32_t tbits = 0u;
    std::memcpy(&tbits, &fp16_thresh, sizeof(tbits));
    desc->param[3]     = tbits;
}

}
}

#endif
