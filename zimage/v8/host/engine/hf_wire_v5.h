#ifndef HF_WIRE_V5_H
#define HF_WIRE_V5_H
#ifndef HF_WIRE_V4_H
#  define HF_WIRE_V4_H
#endif
#ifndef HF_WIRE_CLEAN_H
#  define HF_WIRE_CLEAN_H
#endif

#include "hf_safetensors.h"
#include "hf_host_hotpath_neon_v5p2.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#  include <arm_acle.h>
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
#  include <arm_neon.h>
#endif

#if !defined(_WIN32)
#  include <arpa/inet.h>
#  include <net/if.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

namespace hf {

static constexpr uint32_t kHfWireMagic       = 0x31574648u;
static constexpr uint16_t kHfWireVersion     = 1u;
static constexpr uint32_t kOutlierF16Magic   = 0x314F4648u;
static constexpr uint32_t kOutlierQ8Magic    = 0x324F4648u;
static constexpr uint32_t kOutlierQ8V5Magic  = 0x334F4648u;
static constexpr uint32_t kChRmsQ8Magic      = 0x38434648u;
static constexpr uint32_t kChRmsQ8HqMagic    = 0x48434648u;
static constexpr uint32_t kChRmsQ9Magic      = 0x39434648u;
static constexpr uint32_t kWireChunkMagic    = 0x4B434648u;

enum HfWireMsgType : uint16_t {
    HF_WIRE_MSG_ACT_FRAME     = 1u,
    HF_WIRE_MSG_LATENT        = 2u,
    HF_WIRE_MSG_VAE_STRIP     = 3u,
    HF_WIRE_MSG_CTRL_SYNC     = 4u,
    HF_WIRE_MSG_STEP_META     = 5u,
    HF_WIRE_MSG_VAE_MID       = 6u,
    HF_WIRE_MSG_VAE_GN_LOCAL  = 7u,
    HF_WIRE_MSG_VAE_GN_GLOBAL = 8u,
    HF_WIRE_MSG_ACT_STRIP     = 9u,
    HF_WIRE_MSG_CTRL_JOB      = 10u,
    HF_WIRE_MSG_CTRL_STATS    = 11u,
    HF_WIRE_MSG_CTRL_SHUTDOWN = 12u,
    HF_WIRE_MSG_TE_REQ        = 13u,
    HF_WIRE_MSG_TE_RESP       = 14u,
    HF_WIRE_MSG_SHUTDOWN_ACK  = 15u,
    HF_WIRE_MSG_CTRL_PREWARM_REQ = 16u,
    HF_WIRE_MSG_CTRL_PREWARM_ACK = 17u,
    HF_WIRE_MSG_PREWARM_RING_HOP = 18u,
};

struct __attribute__((packed, aligned(8))) PrewarmReqWire {
    uint32_t magic      = 0x5057524Du;
    uint32_t seq_id     = 1u;
    uint32_t flags      = 0xFu;
    uint32_t ring_bytes = 16384u;
    uint32_t reserved[4]{};
};
static_assert(sizeof(PrewarmReqWire) == 32u, "PrewarmReqWire must remain 32 bytes");

struct __attribute__((packed, aligned(8))) PrewarmAckWire {
    uint32_t magic          = 0x5057414Bu;
    uint32_t seq_id         = 1u;
    uint16_t rank           = 0u;
    uint16_t ok             = 0u;
    uint32_t warmed_vas     = 0u;
    uint64_t touched_bytes  = 0u;
    double   cdsp_ms        = 0.0;
    double   mesh_ms        = 0.0;
    double   vae_ms         = 0.0;
    double   te_ms          = 0.0;
    double   total_ms       = 0.0;
};
static_assert(sizeof(PrewarmAckWire) == 64u, "PrewarmAckWire must remain 64 bytes");

enum HfWireEncoding : uint16_t {
    HF_WIRE_ENC_FP16_LOSSLESS    = 1u,
    HF_WIRE_ENC_FP32_EXACT       = 2u,
    HF_WIRE_ENC_BLK32_Q8         = 3u,
    HF_WIRE_ENC_RAW_BYTES        = 4u,
    HF_WIRE_ENC_FP16_OUTLIER_F32 = 5u,
    HF_WIRE_ENC_Q8_OUTLIER_F32   = 6u,
    HF_WIRE_ENC_CHRMS_Q8         = 7u,
    HF_WIRE_ENC_CHRMS_Q8_HQ      = 8u,
    HF_WIRE_ENC_CHRMS_Q9         = 9u,
    HF_WIRE_ENC_DELTA6_ALPHA     = 10u,

    HF_WIRE_ENC_DELTA5_ALPHA     = 12u,
    HF_WIRE_ENC_DELTA6_SAFE      = 13u,
    HF_WIRE_ENC_DELTA8_SAFE      = 14u,
};

enum HfWireStatus : int32_t {
    HF_WIRE_OK              = 0,
    HF_WIRE_ERR_IO          = -1,
    HF_WIRE_ERR_MAGIC       = -2,
    HF_WIRE_ERR_HDR_CRC     = -3,
    HF_WIRE_ERR_PAYLOAD_CRC = -4,
    HF_WIRE_ERR_PAYLOAD_FNV = -5,
    HF_WIRE_ERR_SHAPE       = -6,
    HF_WIRE_ERR_ENCODING    = -7,
};

inline const char *wire_encoding_name(HfWireEncoding enc) {
    switch (enc) {
        case HF_WIRE_ENC_FP16_LOSSLESS:    return "fp16";
        case HF_WIRE_ENC_FP32_EXACT:       return "fp32";
        case HF_WIRE_ENC_BLK32_Q8:         return "blk32_q8";
        case HF_WIRE_ENC_RAW_BYTES:        return "raw";
        case HF_WIRE_ENC_FP16_OUTLIER_F32: return "fp16_outlier";
        case HF_WIRE_ENC_Q8_OUTLIER_F32:   return "q8_outlier";
        case HF_WIRE_ENC_CHRMS_Q8:         return "chrms_q8";
        case HF_WIRE_ENC_CHRMS_Q8_HQ:      return "chrms_q8_hq";
        case HF_WIRE_ENC_CHRMS_Q9:         return "chrms_q9";
        case HF_WIRE_ENC_DELTA6_ALPHA:     return "delta6_alpha";
        case HF_WIRE_ENC_DELTA5_ALPHA:     return "delta5_alpha";
        case HF_WIRE_ENC_DELTA6_SAFE:      return "delta6_safe";
        case HF_WIRE_ENC_DELTA8_SAFE:      return "delta8_safe";
        default:                           return "unknown";
    }
}

inline HfWireEncoding parse_wire_encoding_str(const std::string &s,
                                              HfWireEncoding def_enc = HF_WIRE_ENC_FP16_OUTLIER_F32) {
    if (s == "fp32" || s == "FP32") return HF_WIRE_ENC_FP32_EXACT;
    if (s == "fp16" || s == "FP16") return HF_WIRE_ENC_FP16_LOSSLESS;
    if (s == "blk32_q8" || s == "legacy_q8") return HF_WIRE_ENC_BLK32_Q8;
    if (s == "fp16_outlier" || s == "FP16_OUTLIER" || s == "fp16o") return HF_WIRE_ENC_FP16_OUTLIER_F32;
    if (s == "q8_outlier" || s == "Q8_OUTLIER" || s == "q8o" || s == "q8" || s == "Q8") {
        return HF_WIRE_ENC_Q8_OUTLIER_F32;
    }
    if (s == "chrms_q8" || s == "CHRMS_Q8" || s == "chrms" || s == "CHRMS") {
        return HF_WIRE_ENC_CHRMS_Q8;
    }
    if (s == "chrms_q8_hq" || s == "CHRMS_Q8_HQ" || s == "chrms_hq" || s == "step0_hq") {
        return HF_WIRE_ENC_CHRMS_Q8_HQ;
    }
    if (s == "chrms_q9" || s == "CHRMS_Q9" || s == "q9" || s == "step0_q9") {
        return HF_WIRE_ENC_CHRMS_Q9;
    }
    if (s == "delta6_alpha" || s == "DELTA6_ALPHA" || s == "delta6" || s == "DELTA6" || s == "d6") {
        return HF_WIRE_ENC_DELTA6_ALPHA;
    }
    if (s == "delta5_alpha" || s == "DELTA5_ALPHA" || s == "delta5" || s == "DELTA5" || s == "d5") {
        return HF_WIRE_ENC_DELTA5_ALPHA;
    }
    if (s == "delta6_safe" || s == "DELTA6_SAFE" || s == "d6s") {
        return HF_WIRE_ENC_DELTA6_SAFE;
    }
    if (s == "delta8_safe" || s == "DELTA8_SAFE" || s == "d8s") {
        return HF_WIRE_ENC_DELTA8_SAFE;
    }
    return def_enc;
}

inline uint32_t wire_crc32c(const void *data, size_t nbytes, uint32_t init = 0u) {
    return hotpath_v5p2::crc32c_hw_or_slice8(data, nbytes, init);
}

inline uint32_t wire_crc32c_combine(uint32_t crc1, uint32_t crc2, size_t len2) {
    return hotpath_v5p2::crc32c_combine(crc1, crc2, len2);
}

inline uint64_t wire_payload_digest64(const void *data, size_t nbytes, uint32_t crc0) {
    if (nbytes <= 4096u) {
        return fnv1a_64(data, nbytes);
    }
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint64_t mix = static_cast<uint64_t>(crc0) ^ (static_cast<uint64_t>(nbytes) * 0x9E3779B97F4A7C15ULL);
    const size_t nwords = nbytes / 8u;
    const size_t nsamples = 64u;
    for (size_t s = 0u; s < nsamples; ++s) {
        const size_t widx = (nwords * s) / nsamples;
        uint64_t v = 0u;
        std::memcpy(&v, p + widx * 8u, 8u);
        mix ^= v + 0x9E3779B97F4A7C15ULL + (mix << 6) + (mix >> 2);
    }
    const uint32_t hi = static_cast<uint32_t>((mix >> 32) ^ (mix & 0xFFFFFFFFULL));
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(crc0);
}

struct alignas(64) WireSpinBarrier {
    uint32_t target = 1u;
    alignas(64) std::atomic<uint32_t> count{0u};
    alignas(64) std::atomic<uint32_t> gen{0u};

    explicit WireSpinBarrier(uint32_t n) : target(n) {}

    void wait() {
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
                if (++spins >= 256u) {
                    std::this_thread::yield();
                    spins = 0u;
                }
            }
        }
    }
};

class WireCodecPool {
public:
    static constexpr uint32_t kDefaultWorkers = 4u;

    explicit WireCodecPool(uint32_t max_threads = kDefaultWorkers) {
        const unsigned hw = std::thread::hardware_concurrency();
        num_threads_ = std::clamp<uint32_t>(hw > 0u ? hw : 4u, 2u, std::max<uint32_t>(2u, max_threads));
        workers_.reserve(num_threads_ - 1u);
        for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~WireCodecPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_seq_cst);
            gen_.fetch_add(1u, std::memory_order_seq_cst);
        }
        cv_work_.notify_all();
        for (auto &w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    WireCodecPool(const WireCodecPool &) = delete;
    WireCodecPool &operator=(const WireCodecPool &) = delete;

    static WireCodecPool &tx_pool() {
        static WireCodecPool pool(4u);
        return pool;
    }
    static WireCodecPool &rx_pool() {
        static WireCodecPool pool(4u);
        return pool;
    }
    static WireCodecPool &vae_pool() {
        static WireCodecPool pool(2u);
        return pool;
    }
    static WireCodecPool &instance() { return tx_pool(); }

    uint32_t num_threads() const { return num_threads_; }

    template <typename Fn>
    void parallel_run(uint32_t ntasks, Fn &&fn) {
        if (ntasks <= 1u || workers_.empty()) {
            for (uint32_t t = 0u; t < ntasks; ++t) fn(t);
            return;
        }
        using FnT = std::remove_reference_t<Fn>;
        const uint32_t eff = std::min<uint32_t>(ntasks, num_threads_);
        std::lock_guard<std::mutex> run_lk(run_mu_);
        fn_call_    = [](void *p, uint32_t tid) { (*static_cast<FnT *>(p))(tid); };
        fn_ctx_     = &fn;
        cur_ntasks_ = eff;
        remaining_.store(eff - 1u, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0u) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_work_.notify_all();
        }

        fn(0u);

        uint32_t spins = 0u;
        while (remaining_.load(std::memory_order_acquire) != 0u) {
#if defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
            if (++spins >= 512u) {
                std::this_thread::yield();
                spins = 0u;
            }
        }
    }

private:
    void worker_loop(uint32_t tid) {
        uint64_t my_gen = 0u;
        for (;;) {
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                uint32_t spin = 0u;
                while ((g = gen_.load(std::memory_order_acquire)) == my_gen &&
                       !stop_.load(std::memory_order_acquire) && spin < 2048u) {
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#else
                    if ((spin & 255u) == 255u) std::this_thread::yield();
#endif
                    ++spin;
                }
                if (g == my_gen && !stop_.load(std::memory_order_acquire)) {
                    std::unique_lock<std::mutex> lk(mu_);
                    sleeping_.fetch_add(1u, std::memory_order_seq_cst);
                    g = gen_.load(std::memory_order_seq_cst);
                    if (g == my_gen && !stop_.load(std::memory_order_seq_cst)) {
                        cv_work_.wait(lk, [&]() {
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
    std::condition_variable         cv_work_;
    void                          (*fn_call_)(void *, uint32_t) = nullptr;
    void                           *fn_ctx_      = nullptr;
    uint32_t                        cur_ntasks_  = 0u;
    alignas(64) std::atomic<uint64_t> gen_{0u};
    alignas(64) std::atomic<uint32_t> remaining_{0u};
    alignas(64) std::atomic<uint32_t> sleeping_{0u};
    alignas(64) std::atomic<bool>     stop_{false};
};

inline uint16_t wire_f32_to_f16_fast(float f) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vf = vdupq_n_f32(f);
    const float16x4_t vh = vcvt_f16_f32(vf);
    const uint16x4_t vu = vreinterpret_u16_f16(vh);
    return vget_lane_u16(vu, 0);
#else
    return f32_to_f16(f);
#endif
}

inline float wire_f16_to_f32_fast(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint16x4_t vu = vdup_n_u16(h);
    const float32x4_t vf = vcvt_f32_f16(vreinterpret_f16_u16(vu));
    return vgetq_lane_f32(vf, 0);
#else
    return f16_to_f32(h);
#endif
}

inline uint32_t wire_count_nonfinite_fast(const float *p, size_t n) {
    uint32_t nf = 0u;
    size_t i = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    for (; i + 16u <= n; i += 16u) {
        const float32x4_t f0 = vld1q_f32(p + i +  0u);
        const float32x4_t f1 = vld1q_f32(p + i +  4u);
        const float32x4_t f2 = vld1q_f32(p + i +  8u);
        const float32x4_t f3 = vld1q_f32(p + i + 12u);
        const uint32x4_t ok0 = vceqq_f32(vsubq_f32(f0, f0), vzero);
        const uint32x4_t ok1 = vceqq_f32(vsubq_f32(f1, f1), vzero);
        const uint32x4_t ok2 = vceqq_f32(vsubq_f32(f2, f2), vzero);
        const uint32x4_t ok3 = vceqq_f32(vsubq_f32(f3, f3), vzero);
        const uint32x4_t all_ok = vandq_u32(vandq_u32(ok0, ok1), vandq_u32(ok2, ok3));
        if (vminvq_u32(all_ok) != 0xFFFFFFFFu) {
            for (size_t k = 0u; k < 16u; ++k) {
                if (!std::isfinite(p[i + k])) ++nf;
            }
        }
    }
#endif
    for (; i < n; ++i) {
        if (!std::isfinite(p[i])) ++nf;
    }
    return nf;
}

struct __attribute__((packed, aligned(8))) HfWireHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t msg_type;
    uint16_t encoding;
    uint16_t src_rank;
    uint16_t dst_rank;
    uint16_t rail_split_pct;
    uint32_t step_idx;
    uint32_t image_id;
    uint32_t block_id;
    uint32_t rows;
    uint32_t cols;
    uint32_t payload_bytes;
    uint32_t rail0_bytes;
    uint32_t rail1_bytes;
    uint32_t header_crc32c;
    uint32_t payload_crc32c;
    uint64_t payload_fnv1a64;
};
static_assert(sizeof(HfWireHeader) == 64u, "HfWireHeader must be exactly 64 bytes");

inline uint32_t wire_pack_strip_tag(uint32_t boundary_blk, uint32_t num_strips, uint32_t strip_idx) {
    return ((boundary_blk & 0xFFFFu) << 16) | ((num_strips & 0xFFu) << 8) | (strip_idx & 0xFFu);
}
inline void wire_unpack_strip_tag(uint32_t tag, uint32_t &boundary_blk, uint32_t &num_strips, uint32_t &strip_idx) {
    boundary_blk = (tag >> 16) & 0xFFFFu;
    num_strips   = (tag >> 8) & 0xFFu;
    strip_idx    = tag & 0xFFu;
}

inline HfWireEncoding wire_effective_encoding(uint32_t step_idx, HfWireEncoding requested) {
    if (step_idx == 0u &&
        (requested == HF_WIRE_ENC_BLK32_Q8 ||
         requested == HF_WIRE_ENC_Q8_OUTLIER_F32 ||
         requested == HF_WIRE_ENC_CHRMS_Q8 ||
         requested == HF_WIRE_ENC_CHRMS_Q9 ||
         requested == HF_WIRE_ENC_DELTA6_ALPHA ||
         requested == HF_WIRE_ENC_DELTA5_ALPHA ||
         requested == HF_WIRE_ENC_DELTA6_SAFE ||
         requested == HF_WIRE_ENC_DELTA8_SAFE)) {
        return HF_WIRE_ENC_FP16_OUTLIER_F32;
    }
    return requested;
}

inline void wire_seal_header_precomputed(HfWireHeader &h, size_t payload_len,
                                         uint32_t payload_crc32c, uint64_t payload_digest64) {
    h.magic           = kHfWireMagic;
    h.version         = kHfWireVersion;
    h.payload_bytes   = static_cast<uint32_t>(payload_len);
    h.payload_crc32c  = payload_crc32c;
    h.payload_fnv1a64 = payload_digest64;
    h.header_crc32c   = 0u;
    h.header_crc32c   = wire_crc32c(&h, 48u);
}

inline void wire_seal_header(HfWireHeader &h, const uint8_t *payload, size_t payload_len) {
    const uint32_t crc0 = wire_crc32c(payload, payload_len);
    const uint64_t dig  = wire_payload_digest64(payload, payload_len, crc0);
    wire_seal_header_precomputed(h, payload_len, crc0, dig);
}

inline HfWireStatus wire_verify_header_and_digest(const HfWireHeader &h, const uint8_t *payload, size_t payload_len) {
    if (h.magic != kHfWireMagic || h.version != kHfWireVersion) return HF_WIRE_ERR_MAGIC;
    const uint32_t exp_hcrc = wire_crc32c(&h, 48u);
    if (exp_hcrc != h.header_crc32c) return HF_WIRE_ERR_HDR_CRC;
    if (payload_len != h.payload_bytes ||
        static_cast<uint64_t>(h.rail0_bytes) + h.rail1_bytes != h.payload_bytes) {
        return HF_WIRE_ERR_SHAPE;
    }
    if (wire_payload_digest64(payload, payload_len, h.payload_crc32c) != h.payload_fnv1a64) {
        return HF_WIRE_ERR_PAYLOAD_FNV;
    }
    return HF_WIRE_OK;
}

inline HfWireStatus wire_verify_frame(const HfWireHeader &h, const uint8_t *payload, size_t payload_len) {
    if (h.magic != kHfWireMagic || h.version != kHfWireVersion) return HF_WIRE_ERR_MAGIC;
    const uint32_t exp_hcrc = wire_crc32c(&h, 48u);
    if (exp_hcrc != h.header_crc32c) return HF_WIRE_ERR_HDR_CRC;
    if (payload_len != h.payload_bytes ||
        static_cast<uint64_t>(h.rail0_bytes) + h.rail1_bytes != h.payload_bytes) {
        return HF_WIRE_ERR_SHAPE;
    }
    const uint32_t pcrc = wire_crc32c(payload, payload_len);
    if (pcrc != h.payload_crc32c) return HF_WIRE_ERR_PAYLOAD_CRC;
    if (wire_payload_digest64(payload, payload_len, pcrc) != h.payload_fnv1a64) return HF_WIRE_ERR_PAYLOAD_FNV;
    return HF_WIRE_OK;
}

struct __attribute__((packed)) WireFp16OutlierHdr {
    uint32_t sub_magic;
    uint32_t outlier_count;
    float    threshold;
    uint32_t reserved;
};
static_assert(sizeof(WireFp16OutlierHdr) == 16u, "WireFp16OutlierHdr must be 16 bytes");

struct __attribute__((packed)) WireQ8OutlierHdr {
    uint32_t sub_magic;
    uint32_t rows;
    uint32_t cols;
    uint32_t num_ch_bypass;
    uint32_t num_elem_bypass;
    float    body_rms;
};
static_assert(sizeof(WireQ8OutlierHdr) == 24u, "WireQ8OutlierHdr must be 24 bytes");

struct __attribute__((packed)) WireChRmsQ8Hdr {
    uint32_t sub_magic;
    uint32_t rows;
    uint32_t cols;
    uint32_t n_txt_rows;
    uint32_t group_size;
    uint32_t num_elem_bypass;
};
static_assert(sizeof(WireChRmsQ8Hdr) == 24u, "WireChRmsQ8Hdr must be 24 bytes");

struct __attribute__((packed)) WireChRmsHqHdr {
    uint32_t sub_magic;
    uint32_t rows;
    uint32_t cols;
    uint32_t n_txt_rows;
    uint16_t group_size;
    uint16_t num_ch_bypass;
    uint32_t num_f16_bypass;
    uint32_t num_f32_bypass;
    float    z_threshold;
};
static_assert(sizeof(WireChRmsHqHdr) == 32u, "WireChRmsHqHdr must be 32 bytes");

struct __attribute__((packed)) WireChRmsQ9Hdr {
    uint32_t sub_magic;
    uint32_t rows;
    uint32_t cols;
    uint32_t n_txt_rows;
    uint16_t group_size;
    uint16_t num_ch_bypass;
    uint32_t num_f32_bypass;
    uint32_t reserved;
    float    z_threshold;
};
static_assert(sizeof(WireChRmsQ9Hdr) == 32u, "WireChRmsQ9Hdr must be 32 bytes");

struct __attribute__((packed)) WireOutlierEntry {
    uint32_t idx;
    float    val;
};
static_assert(sizeof(WireOutlierEntry) == 8u, "WireOutlierEntry must be 8 bytes");

struct __attribute__((packed)) WireFp16OutlierEntry {
    uint32_t idx;
    uint16_t val_f16;
};
static_assert(sizeof(WireFp16OutlierEntry) == 6u, "WireFp16OutlierEntry must be 6 bytes");

static constexpr uint16_t kWireChunkFlagHasTxtRows = 1u << 0;
static constexpr uint16_t kWireChunkFlagCrcFused   = 1u << 1;

struct __attribute__((packed, aligned(8))) WireChunkHeader {
    uint32_t magic;
    uint16_t encoding;
    uint16_t chunk_idx;
    uint16_t num_chunks;
    uint16_t flags;
    uint32_t row_begin;
    uint32_t row_count;
    uint32_t cols;
    uint32_t payload_bytes;
    uint32_t payload_crc32c;
};
static_assert(sizeof(WireChunkHeader) == 32u, "WireChunkHeader must be 32 bytes");

struct WireCodecDiag {
    uint32_t channel_outliers  = 0u;
    uint32_t sparse_outliers   = 0u;
    uint32_t nonfinite_count   = 0u;
    float    body_rms          = 0.0f;
    size_t   payload_bytes     = 0u;
    double   encode_ms         = 0.0;
    bool     fell_back_to_fp16 = false;
};

struct WireCodecScratchV5p5 {
    static constexpr uint32_t kMaxThreads = 8u;
    uint32_t stride_floats = 0u;
    std::vector<float>   th_sq_flat;
    std::vector<float>   col_inv;
    std::vector<uint8_t> is_bypass;
    std::vector<uint16_t> ch_ids;
    std::array<std::vector<WireOutlierEntry>, kMaxThreads>     txt_sp32;
    std::array<std::vector<WireOutlierEntry>, kMaxThreads>     img_sp32;
    std::array<std::vector<WireOutlierEntry>, kMaxThreads>     ch_sp32;
    std::array<std::vector<WireFp16OutlierEntry>, kMaxThreads> img_sp16;

    void prepare(uint32_t nth, uint32_t cols) {
        const uint32_t aligned = (cols + 15u) & ~15u;
        stride_floats = aligned;
        const size_t need_sq = static_cast<size_t>(nth) * static_cast<size_t>(aligned);
        if (th_sq_flat.size() < need_sq) th_sq_flat.resize(need_sq, 0.0f);
        if (col_inv.size() < aligned)    col_inv.resize(aligned, 1.0f);
        if (is_bypass.size() < aligned)  is_bypass.resize(aligned, 0u);
        ch_ids.clear();
        for (uint32_t t = 0u; t < nth && t < kMaxThreads; ++t) {
            txt_sp32[t].clear();
            img_sp32[t].clear();
            ch_sp32[t].clear();
            img_sp16[t].clear();
        }
    }

    float *sq_row(uint32_t tid) {
        return th_sq_flat.data() + static_cast<size_t>(tid) * static_cast<size_t>(stride_floats);
    }
};

inline size_t wire_base_encoded_bytes(uint32_t rows, uint32_t cols,
                                      HfWireEncoding enc, uint32_t chrms_txt_rows = 32u) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (enc == HF_WIRE_ENC_FP32_EXACT)       return numel * sizeof(float);
    if (enc == HF_WIRE_ENC_FP16_LOSSLESS)    return numel * sizeof(uint16_t);
    if (enc == HF_WIRE_ENC_FP16_OUTLIER_F32) return sizeof(WireFp16OutlierHdr) + numel * sizeof(uint16_t);
    if (enc == HF_WIRE_ENC_BLK32_Q8)         return ((numel + 31u) / 32u) * 2u + numel;
    if (enc == HF_WIRE_ENC_CHRMS_Q8) {
        if (cols == 0u || (cols % 64u) != 0u) return sizeof(WireFp16OutlierHdr) + numel * sizeof(uint16_t);
        const uint32_t n_txt = (rows > chrms_txt_rows + 32u) ? chrms_txt_rows : 0u;
        const uint32_t n_img = rows - n_txt;
        return sizeof(WireChRmsQ8Hdr) +
               static_cast<size_t>(n_txt) * cols * sizeof(uint16_t) +
               (n_img > 0u ? static_cast<size_t>(cols) * sizeof(float) : 0u) +
               static_cast<size_t>(n_img) * (cols / 64u) * sizeof(uint16_t) +
               static_cast<size_t>(n_img) * cols;
    }
    if (enc == HF_WIRE_ENC_CHRMS_Q8_HQ) {
        if (cols == 0u || (cols % 32u) != 0u) return sizeof(WireFp16OutlierHdr) + numel * sizeof(uint16_t);
        const uint32_t n_txt = (rows > chrms_txt_rows + 32u) ? chrms_txt_rows : 0u;
        const uint32_t n_img = rows - n_txt;
        const uint32_t k_byp = (n_img >= 16u && cols >= 256u) ? std::min<uint32_t>(16u, cols / 16u) : 0u;
        return sizeof(WireChRmsHqHdr) +
               static_cast<size_t>(n_txt) * cols * sizeof(uint16_t) +
               (n_img > 0u ? static_cast<size_t>(cols) * sizeof(float) : 0u) +
               static_cast<size_t>(n_img) * (cols / 32u) * sizeof(uint16_t) +
               static_cast<size_t>(n_img) * cols +
               static_cast<size_t>(k_byp) * (sizeof(uint16_t) + static_cast<size_t>(n_img) * sizeof(uint16_t));
    }
    if (enc == HF_WIRE_ENC_CHRMS_Q9) {
        if (cols == 0u || (cols % 64u) != 0u) return sizeof(WireFp16OutlierHdr) + numel * sizeof(uint16_t);
        const uint32_t n_txt = (rows > chrms_txt_rows + 32u) ? chrms_txt_rows : 0u;
        const uint32_t n_img = rows - n_txt;
        const uint32_t k_byp = (n_img >= 16u && cols >= 256u) ? std::min<uint32_t>(16u, cols / 16u) : 0u;
        return sizeof(WireChRmsQ9Hdr) +
               static_cast<size_t>(n_txt) * cols * sizeof(uint16_t) +
               (n_img > 0u ? static_cast<size_t>(cols) * sizeof(float) : 0u) +
               static_cast<size_t>(n_img) * (cols / 64u) * sizeof(uint16_t) +
               static_cast<size_t>(n_img) * cols +
               static_cast<size_t>(n_img) * (cols / 8u) +
               static_cast<size_t>(k_byp) * (sizeof(uint16_t) + static_cast<size_t>(n_img) * sizeof(uint16_t));
    }
    return sizeof(WireFp16OutlierHdr) + numel * sizeof(uint16_t);
}

inline size_t wire_max_encoded_bytes(uint32_t rows, uint32_t cols,
                                     HfWireEncoding enc, uint32_t chrms_txt_rows = 32u) {
    const size_t base = wire_base_encoded_bytes(rows, cols, enc, chrms_txt_rows);
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (enc == HF_WIRE_ENC_FP32_EXACT || enc == HF_WIRE_ENC_FP16_LOSSLESS || enc == HF_WIRE_ENC_BLK32_Q8) {
        return base;
    }
    const size_t sp_head = std::max<size_t>(65536u, (numel / 32u) * sizeof(WireOutlierEntry));
    return base + sp_head;
}

inline void wire_select_top_channels(const float *col_rms, uint32_t cols, uint32_t k_bypass,
                                     std::vector<uint16_t> &ch_ids_out,
                                     std::vector<uint8_t> &is_bypass_out,
                                     float *col_inv_masked) {
    ch_ids_out.clear();
    std::memset(is_bypass_out.data(), 0, cols);
    if (k_bypass == 0u || cols == 0u) return;
    struct Pair { float rms; uint16_t c; };
    std::vector<Pair> cands(cols);
    for (uint32_t c = 0u; c < cols; ++c) cands[c] = Pair{col_rms[c], static_cast<uint16_t>(c)};
    const uint32_t k = std::min<uint32_t>(k_bypass, cols);
    std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                     [](const Pair &a, const Pair &b) {
                         return (a.rms != b.rms) ? (a.rms > b.rms) : (a.c < b.c);
                     });
    ch_ids_out.resize(k);
    for (uint32_t i = 0u; i < k; ++i) ch_ids_out[i] = cands[i].c;
    std::sort(ch_ids_out.begin(), ch_ids_out.end());
    for (uint16_t cid : ch_ids_out) {
        is_bypass_out[cid] = 1u;
        col_inv_masked[cid] = 0.0f;
    }
}

inline bool wire_encode_f32_2d_raw_crc(const float *src, uint32_t rows, uint32_t cols,
                                       HfWireEncoding enc,
                                       uint8_t *dst, size_t dst_cap, size_t *out_bytes,
                                       uint32_t *out_crc32c = nullptr,
                                       uint64_t *out_digest64 = nullptr,
                                       WireCodecDiag *diag = nullptr,
                                       HfWireEncoding *actual_enc_out = nullptr,
                                       WireCodecPool *pool_ptr = nullptr,
                                       uint32_t chrms_txt_rows = 32u) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if ((!src && numel > 0u) || !dst || !out_bytes) return false;
    if (diag) *diag = WireCodecDiag{};
    if (actual_enc_out) *actual_enc_out = enc;

    const bool want_crc = (out_crc32c != nullptr || out_digest64 != nullptr);
    WireCodecPool &pool = pool_ptr ? *pool_ptr : WireCodecPool::tx_pool();
    const uint32_t max_nth = std::min<uint32_t>(pool.num_threads(), WireCodecScratchV5p5::kMaxThreads);

    if (enc == HF_WIRE_ENC_FP32_EXACT) {
        const size_t nb = numel * sizeof(float);
        if (dst_cap < nb) return false;
        if (nb > 0u) std::memcpy(dst, src, nb);
        *out_bytes = nb;
        if (want_crc) {
            const uint32_t c = wire_crc32c(dst, nb);
            if (out_crc32c)   *out_crc32c   = c;
            if (out_digest64) *out_digest64 = wire_payload_digest64(dst, nb, c);
        }
        if (diag) {
            diag->payload_bytes   = nb;
            diag->nonfinite_count = wire_count_nonfinite_fast(src, numel);
        }
        return true;
    }

    if (enc == HF_WIRE_ENC_FP16_LOSSLESS) {
        const size_t nb = numel * sizeof(uint16_t);
        if (dst_cap < nb) return false;
        uint16_t *dst16 = reinterpret_cast<uint16_t *>(dst);
        const uint32_t nth = (numel >= 131072u) ? max_nth : 1u;
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> th_crc{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> th_len{};
        std::atomic<uint32_t> nf_tot{0u};
        pool.parallel_run(nth, [&](uint32_t tid) {
            const size_t nblk16 = numel / 16u;
            const size_t i0 = ((nblk16 * tid) / nth) * 16u;
            const size_t i1 = (tid + 1u == nth) ? numel : (((nblk16 * (tid + 1u)) / nth) * 16u);
            uint32_t loc_nf = 0u;
            uint32_t c = 0u;
            size_t i = i0;
            while (i < i1) {
                const size_t be = std::min<size_t>(i1, i + 512u);
                size_t j = i;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float32x4_t vzero = vdupq_n_f32(0.0f);
                for (; j + 8u <= be; j += 8u) {
                    const float32x4_t f0 = vld1q_f32(src + j);
                    const float32x4_t f1 = vld1q_f32(src + j + 4u);
                    const uint32x4_t ok = vandq_u32(vceqq_f32(vsubq_f32(f0, f0), vzero),
                                                    vceqq_f32(vsubq_f32(f1, f1), vzero));
                    if (__builtin_expect(vminvq_u32(ok) != 0xFFFFFFFFu, 0)) {
                        for (size_t k = 0u; k < 8u; ++k) {
                            if (!std::isfinite(src[j + k])) ++loc_nf;
                        }
                    }
                    vst1_u16(dst16 + j,      vreinterpret_u16_f16(vcvt_f16_f32(f0)));
                    vst1_u16(dst16 + j + 4u, vreinterpret_u16_f16(vcvt_f16_f32(f1)));
                }
#endif
                for (; j < be; ++j) {
                    if (!std::isfinite(src[j])) ++loc_nf;
                    dst16[j] = wire_f32_to_f16_fast(src[j]);
                }
                if (want_crc) c = wire_crc32c(dst16 + i, (be - i) * sizeof(uint16_t), c);
                i = be;
            }
            th_crc[tid] = c;
            th_len[tid] = (i1 - i0) * sizeof(uint16_t);
            if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
        });
        *out_bytes = nb;
        if (want_crc) {
            uint32_t comb = th_crc[0];
            for (uint32_t t = 1u; t < nth; ++t) comb = wire_crc32c_combine(comb, th_crc[t], th_len[t]);
            if (out_crc32c)   *out_crc32c   = comb;
            if (out_digest64) *out_digest64 = wire_payload_digest64(dst, nb, comb);
        }
        if (diag) {
            diag->payload_bytes   = nb;
            diag->nonfinite_count = nf_tot.load(std::memory_order_relaxed);
        }
        return true;
    }

    if (enc == HF_WIRE_ENC_FP16_OUTLIER_F32) {
        static constexpr float kFp16SafeThresh = 32768.0f;
        const size_t hdr_sz  = sizeof(WireFp16OutlierHdr);
        const size_t body_sz = numel * sizeof(uint16_t);
        const size_t base_sz = hdr_sz + body_sz;
        if (dst_cap < base_sz) return false;

        uint16_t *dst16 = reinterpret_cast<uint16_t *>(dst + hdr_sz);
        const uint32_t nth = (numel >= 131072u) ? max_nth : 1u;
        thread_local WireCodecScratchV5p5 scratch;
        WireCodecScratchV5p5 *sc_ptr = &scratch;
        sc_ptr->prepare(nth, 0u);
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> th_crc{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> th_len{};
        std::atomic<uint32_t> nf_tot{0u};

        pool.parallel_run(nth, [&](uint32_t tid) {
            const size_t nblk16 = numel / 16u;
            const size_t i0 = ((nblk16 * tid) / nth) * 16u;
            const size_t i1 = (tid + 1u == nth) ? numel : (((nblk16 * (tid + 1u)) / nth) * 16u);
            auto &loc = sc_ptr->img_sp32[tid];
            uint32_t loc_nf = 0u;
            auto emit = [&](uint32_t idx, float v) { loc.push_back(WireOutlierEntry{idx, v}); };
            th_crc[tid] = hotpath_v5p2::fp16_outlier_encode_range_fused_crc_neon(
                src, i0, i1, dst16, emit, loc_nf, kFp16SafeThresh, want_crc);
            th_len[tid] = (i1 - i0) * sizeof(uint16_t);
            if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
        });

        size_t total_out = 0u;
        for (uint32_t t = 0u; t < nth; ++t) total_out += sc_ptr->img_sp32[t].size();
        const size_t sp_sz    = total_out * sizeof(WireOutlierEntry);
        const size_t total_sz = base_sz + sp_sz;
        if (dst_cap < total_sz) return false;

        WireFp16OutlierHdr oh{};
        oh.sub_magic     = kOutlierF16Magic;
        oh.outlier_count = static_cast<uint32_t>(total_out);
        oh.threshold     = kFp16SafeThresh;
        oh.reserved      = 0u;
        std::memcpy(dst, &oh, hdr_sz);

        uint8_t *op = dst + base_sz;
        for (uint32_t t = 0u; t < nth; ++t) {
            if (!sc_ptr->img_sp32[t].empty()) {
                const size_t nb = sc_ptr->img_sp32[t].size() * sizeof(WireOutlierEntry);
                std::memcpy(op, sc_ptr->img_sp32[t].data(), nb);
                op += nb;
            }
        }
        *out_bytes = total_sz;
        if (want_crc) {
            uint32_t comb = wire_crc32c(dst, hdr_sz);
            for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, th_crc[t], th_len[t]);
            if (sp_sz > 0u) comb = wire_crc32c_combine(comb, wire_crc32c(dst + base_sz, sp_sz), sp_sz);
            if (out_crc32c)   *out_crc32c   = comb;
            if (out_digest64) *out_digest64 = wire_payload_digest64(dst, total_sz, comb);
        }
        if (diag) {
            diag->sparse_outliers = oh.outlier_count;
            diag->nonfinite_count = nf_tot.load(std::memory_order_relaxed);
            diag->payload_bytes   = total_sz;
        }
        return true;
    }

    if (enc == HF_WIRE_ENC_CHRMS_Q8 || enc == HF_WIRE_ENC_CHRMS_Q8_HQ || enc == HF_WIRE_ENC_CHRMS_Q9) {
        const uint32_t req_align = (enc == HF_WIRE_ENC_CHRMS_Q8_HQ) ? 32u : 64u;
        if (cols == 0u || (cols % req_align) != 0u) {
            return false;
        }
        static constexpr float kFp16SafeThresh = 32768.0f;
        const uint32_t n_txt = (rows > chrms_txt_rows + 32u) ? chrms_txt_rows : 0u;
        const uint32_t n_img = rows - n_txt;
        const uint32_t k_byp = (enc != HF_WIRE_ENC_CHRMS_Q8 && n_img >= 16u && cols >= 256u)
                               ? std::min<uint32_t>(16u, cols / 16u) : 0u;
        const uint32_t g_sz  = req_align;
        const uint32_t n_grp = cols / g_sz;

        const size_t hdr_sz    = (enc == HF_WIRE_ENC_CHRMS_Q8) ? sizeof(WireChRmsQ8Hdr)
                               : (enc == HF_WIRE_ENC_CHRMS_Q8_HQ ? sizeof(WireChRmsHqHdr) : sizeof(WireChRmsQ9Hdr));
        const size_t txt_sz    = static_cast<size_t>(n_txt) * cols * sizeof(uint16_t);
        const size_t rms_sz    = (n_img > 0u) ? (static_cast<size_t>(cols) * sizeof(float)) : 0u;
        const size_t scales_sz = static_cast<size_t>(n_img) * n_grp * sizeof(uint16_t);
        const size_t qhi_sz    = static_cast<size_t>(n_img) * cols;
        const size_t qlo_sz    = (enc == HF_WIRE_ENC_CHRMS_Q9) ? (static_cast<size_t>(n_img) * (cols / 8u)) : 0u;
        const size_t ch_ids_sz = static_cast<size_t>(k_byp) * sizeof(uint16_t);
        const size_t ch_f16_sz = static_cast<size_t>(k_byp) * static_cast<size_t>(n_img) * sizeof(uint16_t);
        const size_t base_sz   = hdr_sz + txt_sz + rms_sz + scales_sz + qhi_sz + qlo_sz + ch_ids_sz + ch_f16_sz;
        if (dst_cap < base_sz) return false;

        uint8_t  *p       = dst + hdr_sz;
        uint16_t *txt_dst = reinterpret_cast<uint16_t *>(p); p += txt_sz;
        float    *col_rms = reinterpret_cast<float *>(p);    p += rms_sz;
        uint16_t *scales  = reinterpret_cast<uint16_t *>(p); p += scales_sz;
        uint8_t  *qhi_ptr = p;                               p += qhi_sz;
        uint8_t  *qlo_ptr = p;                               p += qlo_sz;
        uint16_t *ch_ids_dst = reinterpret_cast<uint16_t *>(p); p += ch_ids_sz;
        uint16_t *ch_f16_dst = reinterpret_cast<uint16_t *>(p); p += ch_f16_sz;

        const uint32_t nth = (numel >= 131072u) ? max_nth : 1u;
        thread_local WireCodecScratchV5p5 scratch;
        WireCodecScratchV5p5 *sc_ptr = &scratch;
        sc_ptr->prepare(nth, cols);
        float   *col_inv   = sc_ptr->col_inv.data();
        uint8_t *is_bypass = sc_ptr->is_bypass.data();

        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> crc_txt_th{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> len_txt_th{};
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> crc_sc_th{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> len_sc_th{};
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> crc_qhi_th{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> len_qhi_th{};
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> crc_qlo_th{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> len_qlo_th{};
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> crc_ch_th{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> len_ch_th{};
        std::atomic<uint32_t> nf_tot{0u};
        WireSpinBarrier bar(nth);
        const double inv_n = (n_img > 0u) ? (1.0 / static_cast<double>(n_img)) : 1.0;

        pool.parallel_run(nth, [&](uint32_t tid) {
            uint32_t loc_nf = 0u;

            if (n_txt > 0u) {
                const size_t txt_el = static_cast<size_t>(n_txt) * cols;
                const size_t nblk16 = txt_el / 16u;
                const size_t e0 = ((nblk16 * tid) / nth) * 16u;
                const size_t e1 = (tid + 1u == nth) ? txt_el : (((nblk16 * (tid + 1u)) / nth) * 16u);
                auto &loc_t = sc_ptr->txt_sp32[tid];
                auto emit_t = [&](uint32_t idx, float v) { loc_t.push_back(WireOutlierEntry{idx, v}); };
                crc_txt_th[tid] = hotpath_v5p2::fp16_outlier_encode_range_fused_crc_neon(
                    src, e0, e1, txt_dst, emit_t, loc_nf, kFp16SafeThresh, want_crc);
                len_txt_th[tid] = (e1 - e0) * sizeof(uint16_t);
            }

            if (n_img == 0u) {
                if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
                return;
            }

            const uint32_t r0 = n_txt + (n_img * tid) / nth;
            const uint32_t r1 = n_txt + (n_img * (tid + 1u)) / nth;
            hotpath_v5p2::chrms_scan_col_rms_tile_neon(src, r0, r1, cols, sc_ptr->sq_row(tid), kFp16SafeThresh);

            bar.wait();

            {
                const uint32_t cblk4 = cols / 4u;
                const uint32_t c0 = ((cblk4 * tid) / nth) * 4u;
                const uint32_t c1 = (tid + 1u == nth) ? cols : (((cblk4 * (tid + 1u)) / nth) * 4u);
                for (uint32_t c = c0; c < c1; ++c) {
                    double sq = 0.0;
                    for (uint32_t t = 0u; t < nth; ++t) {
                        const float ts = sc_ptr->sq_row(t)[c];
                        if (std::isfinite(ts)) sq += static_cast<double>(ts);
                    }
                    const float rms = std::max(static_cast<float>(std::sqrt(sq * inv_n)), 1e-6f);
                    col_rms[c] = rms;
                    col_inv[c] = 1.0f / rms;
                }
            }

            bar.wait();

            if (k_byp > 0u) {
                if (tid == 0u) {
                    wire_select_top_channels(col_rms, cols, k_byp, sc_ptr->ch_ids, sc_ptr->is_bypass, col_inv);
                    std::memcpy(ch_ids_dst, sc_ptr->ch_ids.data(), ch_ids_sz);
                }
                bar.wait();
            }

            const uint32_t ir0 = (n_img * tid) / nth;
            const uint32_t ir1 = (n_img * (tid + 1u)) / nth;
            const uint32_t ir_cnt = ir1 - ir0;
            auto &loc_sp32 = sc_ptr->img_sp32[tid];
            auto emit_f32  = [&](uint32_t idx, float v) { loc_sp32.push_back(WireOutlierEntry{idx, v}); };

            if (enc == HF_WIRE_ENC_CHRMS_Q8) {
                hotpath_v5p2::chrms_q8_encode_rows_fused_crc_neon(
                    src, n_txt, cols, ir0, ir1, col_inv, scales, reinterpret_cast<int8_t *>(qhi_ptr),
                    emit_f32, loc_nf, want_crc, crc_sc_th[tid], crc_qhi_th[tid], kFp16SafeThresh, 6.5f);
                len_sc_th[tid]  = static_cast<size_t>(ir_cnt) * n_grp * sizeof(uint16_t);
                len_qhi_th[tid] = static_cast<size_t>(ir_cnt) * cols;
            } else if (enc == HF_WIRE_ENC_CHRMS_Q8_HQ) {
                auto &loc_sp16 = sc_ptr->img_sp16[tid];
                auto emit_f16  = [&](uint32_t idx, uint16_t hv) {
                    loc_sp16.push_back(WireFp16OutlierEntry{idx, hv});
                };
                hotpath_v5p2::chrms_q8_hq_encode_rows_fused_crc_neon(
                    src, n_txt, cols, ir0, ir1, col_inv, k_byp > 0u ? is_bypass : nullptr,
                    scales, reinterpret_cast<int8_t *>(qhi_ptr),
                    emit_f32, emit_f16, loc_nf, want_crc, crc_sc_th[tid], crc_qhi_th[tid],
                    kFp16SafeThresh, 3.8f);
                len_sc_th[tid]  = static_cast<size_t>(ir_cnt) * n_grp * sizeof(uint16_t);
                len_qhi_th[tid] = static_cast<size_t>(ir_cnt) * cols;
            } else {
                hotpath_v5p2::chrms_q9_encode_rows_fused_crc_neon(
                    src, n_txt, cols, ir0, ir1, col_inv, k_byp > 0u ? is_bypass : nullptr,
                    scales, qhi_ptr, qlo_ptr,
                    emit_f32, loc_nf, want_crc, crc_sc_th[tid], crc_qhi_th[tid], crc_qlo_th[tid],
                    kFp16SafeThresh, 6.5f);
                len_sc_th[tid]  = static_cast<size_t>(ir_cnt) * n_grp * sizeof(uint16_t);
                len_qhi_th[tid] = static_cast<size_t>(ir_cnt) * cols;
                len_qlo_th[tid] = static_cast<size_t>(ir_cnt) * (cols / 8u);
            }

            if (k_byp > 0u) {
                const uint32_t k0 = (k_byp * tid) / nth;
                const uint32_t k1 = (k_byp * (tid + 1u)) / nth;
                auto &loc_ch_sp = sc_ptr->ch_sp32[tid];
                uint32_t cc = 0u;
                for (uint32_t ki = k0; ki < k1; ++ki) {
                    const uint32_t c = sc_ptr->ch_ids[ki];
                    uint16_t *col_out = ch_f16_dst + static_cast<size_t>(ki) * n_img;
                    for (uint32_t ir = 0u; ir < n_img; ++ir) {
                        const size_t idx = static_cast<size_t>(n_txt + ir) * cols + c;
                        const float v = src[idx];
                        if (!std::isfinite(v)) {
                            ++loc_nf;
                            col_out[ir] = 0u;
                            loc_ch_sp.push_back(WireOutlierEntry{static_cast<uint32_t>(idx), v});
                        } else if (std::fabs(v) > kFp16SafeThresh) {
                            col_out[ir] = 0u;
                            loc_ch_sp.push_back(WireOutlierEntry{static_cast<uint32_t>(idx), v});
                        } else {
                            col_out[ir] = wire_f32_to_f16_fast(v);
                        }
                    }
                    if (want_crc) cc = wire_crc32c(col_out, static_cast<size_t>(n_img) * sizeof(uint16_t), cc);
                }
                crc_ch_th[tid] = cc;
                len_ch_th[tid] = static_cast<size_t>(k1 - k0) * n_img * sizeof(uint16_t);
            }

            if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
        });

        size_t sp16_tot = 0u;
        size_t sp32_tot = 0u;
        for (uint32_t t = 0u; t < nth; ++t) {
            sp16_tot += sc_ptr->img_sp16[t].size();
            sp32_tot += sc_ptr->txt_sp32[t].size() + sc_ptr->img_sp32[t].size() + sc_ptr->ch_sp32[t].size();
        }
        const size_t sp16_sz  = sp16_tot * sizeof(WireFp16OutlierEntry);
        const size_t sp32_sz  = sp32_tot * sizeof(WireOutlierEntry);
        const size_t total_sz = base_sz + sp16_sz + sp32_sz;
        if (dst_cap < total_sz) return false;

        if (enc == HF_WIRE_ENC_CHRMS_Q8) {
            WireChRmsQ8Hdr oh{};
            oh.sub_magic       = kChRmsQ8Magic;
            oh.rows            = rows;
            oh.cols            = cols;
            oh.n_txt_rows      = n_txt;
            oh.group_size      = 64u;
            oh.num_elem_bypass = static_cast<uint32_t>(sp32_tot);
            std::memcpy(dst, &oh, hdr_sz);
        } else if (enc == HF_WIRE_ENC_CHRMS_Q8_HQ) {
            WireChRmsHqHdr oh{};
            oh.sub_magic      = kChRmsQ8HqMagic;
            oh.rows           = rows;
            oh.cols           = cols;
            oh.n_txt_rows     = n_txt;
            oh.group_size     = 32u;
            oh.num_ch_bypass  = static_cast<uint16_t>(k_byp);
            oh.num_f16_bypass = static_cast<uint32_t>(sp16_tot);
            oh.num_f32_bypass = static_cast<uint32_t>(sp32_tot);
            oh.z_threshold    = 3.8f;
            std::memcpy(dst, &oh, hdr_sz);
        } else {
            WireChRmsQ9Hdr oh{};
            oh.sub_magic      = kChRmsQ9Magic;
            oh.rows           = rows;
            oh.cols           = cols;
            oh.n_txt_rows     = n_txt;
            oh.group_size     = 64u;
            oh.num_ch_bypass  = static_cast<uint16_t>(k_byp);
            oh.num_f32_bypass = static_cast<uint32_t>(sp32_tot);
            oh.reserved       = 0u;
            oh.z_threshold    = 6.5f;
            std::memcpy(dst, &oh, hdr_sz);
        }

        uint8_t *tail_p = dst + base_sz;
        for (uint32_t t = 0u; t < nth; ++t) {
            if (!sc_ptr->img_sp16[t].empty()) {
                const size_t nb = sc_ptr->img_sp16[t].size() * sizeof(WireFp16OutlierEntry);
                std::memcpy(tail_p, sc_ptr->img_sp16[t].data(), nb);
                tail_p += nb;
            }
        }
        for (uint32_t t = 0u; t < nth; ++t) {
            if (!sc_ptr->txt_sp32[t].empty()) {
                const size_t nb = sc_ptr->txt_sp32[t].size() * sizeof(WireOutlierEntry);
                std::memcpy(tail_p, sc_ptr->txt_sp32[t].data(), nb);
                tail_p += nb;
            }
        }
        for (uint32_t t = 0u; t < nth; ++t) {
            if (!sc_ptr->img_sp32[t].empty()) {
                const size_t nb = sc_ptr->img_sp32[t].size() * sizeof(WireOutlierEntry);
                std::memcpy(tail_p, sc_ptr->img_sp32[t].data(), nb);
                tail_p += nb;
            }
        }
        for (uint32_t t = 0u; t < nth; ++t) {
            if (!sc_ptr->ch_sp32[t].empty()) {
                const size_t nb = sc_ptr->ch_sp32[t].size() * sizeof(WireOutlierEntry);
                std::memcpy(tail_p, sc_ptr->ch_sp32[t].data(), nb);
                tail_p += nb;
            }
        }

        *out_bytes = total_sz;
        if (want_crc) {

            uint32_t comb = wire_crc32c(dst, hdr_sz);
            if (txt_sz > 0u) {
                for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, crc_txt_th[t], len_txt_th[t]);
            }
            if (rms_sz > 0u) {
                comb = wire_crc32c_combine(comb, wire_crc32c(col_rms, rms_sz), rms_sz);
            }
            if (scales_sz > 0u) {
                for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, crc_sc_th[t], len_sc_th[t]);
            }
            if (qhi_sz > 0u) {
                for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, crc_qhi_th[t], len_qhi_th[t]);
            }
            if (qlo_sz > 0u) {
                for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, crc_qlo_th[t], len_qlo_th[t]);
            }
            if (ch_ids_sz > 0u) {
                comb = wire_crc32c_combine(comb, wire_crc32c(ch_ids_dst, ch_ids_sz), ch_ids_sz);
            }
            if (ch_f16_sz > 0u) {
                for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, crc_ch_th[t], len_ch_th[t]);
            }
            const size_t tail_sz = sp16_sz + sp32_sz;
            if (tail_sz > 0u) {
                comb = wire_crc32c_combine(comb, wire_crc32c(dst + base_sz, tail_sz), tail_sz);
            }
            if (out_crc32c)   *out_crc32c   = comb;
            if (out_digest64) *out_digest64 = wire_payload_digest64(dst, total_sz, comb);
        }
        if (diag) {
            diag->channel_outliers  = k_byp;
            diag->sparse_outliers   = static_cast<uint32_t>(sp16_tot + sp32_tot);
            diag->nonfinite_count   = nf_tot.load(std::memory_order_relaxed);
            diag->payload_bytes     = total_sz;
            diag->fell_back_to_fp16 = false;
        }
        return true;
    }

    return false;
}

inline bool wire_decode_f32_2d_raw_crc(const uint8_t *payload, size_t payload_len,
                                       uint32_t rows, uint32_t cols,
                                       HfWireEncoding enc,
                                       float *dst, size_t dst_cap_elems,
                                       const uint32_t *expected_crc32c = nullptr,
                                       uint32_t *computed_crc32c_out = nullptr,
                                       WireCodecPool *pool_ptr = nullptr) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if ((!dst && numel > 0u) || (!payload && payload_len > 0u) || dst_cap_elems < numel) return false;

    const bool want_crc = (expected_crc32c != nullptr || computed_crc32c_out != nullptr);
    WireCodecPool &pool = pool_ptr ? *pool_ptr : WireCodecPool::rx_pool();
    const uint32_t max_nth = std::min<uint32_t>(pool.num_threads(), WireCodecScratchV5p5::kMaxThreads);

    if ((enc == HF_WIRE_ENC_Q8_OUTLIER_F32 || enc == HF_WIRE_ENC_CHRMS_Q8 ||
         enc == HF_WIRE_ENC_CHRMS_Q8_HQ || enc == HF_WIRE_ENC_CHRMS_Q9) && payload_len >= 4u) {
        uint32_t sub_magic = 0u;
        std::memcpy(&sub_magic, payload, 4u);
        if (sub_magic == kOutlierF16Magic)                                       enc = HF_WIRE_ENC_FP16_OUTLIER_F32;
        else if (sub_magic == kOutlierQ8Magic || sub_magic == kOutlierQ8V5Magic) enc = HF_WIRE_ENC_Q8_OUTLIER_F32;
        else if (sub_magic == kChRmsQ8Magic)                                     enc = HF_WIRE_ENC_CHRMS_Q8;
        else if (sub_magic == kChRmsQ8HqMagic)                                   enc = HF_WIRE_ENC_CHRMS_Q8_HQ;
        else if (sub_magic == kChRmsQ9Magic)                                     enc = HF_WIRE_ENC_CHRMS_Q9;
    }

    auto finalize_crc = [&](uint32_t c) -> bool {
        if (computed_crc32c_out) *computed_crc32c_out = c;
        if (expected_crc32c && c != *expected_crc32c) return false;
        return true;
    };

    if (enc == HF_WIRE_ENC_FP32_EXACT) {
        if (payload_len != numel * sizeof(float)) return false;
        if (want_crc && !finalize_crc(wire_crc32c(payload, payload_len))) return false;
        if (numel > 0u) std::memcpy(dst, payload, payload_len);
        return true;
    }

    if (enc == HF_WIRE_ENC_FP16_LOSSLESS) {
        if (payload_len != numel * sizeof(uint16_t)) return false;
        const uint16_t *src16 = reinterpret_cast<const uint16_t *>(payload);
        const uint32_t nth = (numel >= 65536u) ? max_nth : 1u;
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> th_crc{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> th_len{};
        pool.parallel_run(nth, [&](uint32_t tid) {
            const size_t nblk16 = numel / 16u;
            const size_t i0 = ((nblk16 * tid) / nth) * 16u;
            const size_t i1 = (tid + 1u == nth) ? numel : (((nblk16 * (tid + 1u)) / nth) * 16u);
            th_crc[tid] = hotpath_v5p2::fp16_outlier_decode_range_fused_crc_neon(src16, i0, i1, dst, want_crc);
            th_len[tid] = (i1 - i0) * sizeof(uint16_t);
        });
        if (want_crc) {
            uint32_t comb = th_crc[0];
            for (uint32_t t = 1u; t < nth; ++t) comb = wire_crc32c_combine(comb, th_crc[t], th_len[t]);
            if (!finalize_crc(comb)) return false;
        }
        return true;
    }

    if (enc == HF_WIRE_ENC_FP16_OUTLIER_F32) {
        const size_t hdr_sz  = sizeof(WireFp16OutlierHdr);
        const size_t body_sz = numel * sizeof(uint16_t);
        if (payload_len < hdr_sz + body_sz) return false;
        WireFp16OutlierHdr oh{};
        std::memcpy(&oh, payload, hdr_sz);
        if (oh.sub_magic != kOutlierF16Magic) return false;
        const size_t sp_sz = static_cast<size_t>(oh.outlier_count) * sizeof(WireOutlierEntry);
        if (payload_len != hdr_sz + body_sz + sp_sz) return false;

        const uint16_t *src16 = reinterpret_cast<const uint16_t *>(payload + hdr_sz);
        const uint32_t nth = (numel >= 65536u) ? max_nth : 1u;
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> th_crc{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> th_len{};
        pool.parallel_run(nth, [&](uint32_t tid) {
            const size_t nblk16 = numel / 16u;
            const size_t i0 = ((nblk16 * tid) / nth) * 16u;
            const size_t i1 = (tid + 1u == nth) ? numel : (((nblk16 * (tid + 1u)) / nth) * 16u);
            th_crc[tid] = hotpath_v5p2::fp16_outlier_decode_range_fused_crc_neon(src16, i0, i1, dst, want_crc);
            th_len[tid] = (i1 - i0) * sizeof(uint16_t);
        });

        const uint8_t *op = payload + hdr_sz + body_sz;
        for (uint32_t k = 0u; k < oh.outlier_count; ++k) {
            WireOutlierEntry e{};
            std::memcpy(&e, op + static_cast<size_t>(k) * sizeof(WireOutlierEntry), sizeof(WireOutlierEntry));
            if (e.idx >= numel) return false;
            dst[e.idx] = e.val;
        }
        if (want_crc) {
            uint32_t comb = wire_crc32c(payload, hdr_sz);
            for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, th_crc[t], th_len[t]);
            if (sp_sz > 0u) comb = wire_crc32c_combine(comb, wire_crc32c(op, sp_sz), sp_sz);
            if (!finalize_crc(comb)) return false;
        }
        return true;
    }

    if (enc == HF_WIRE_ENC_CHRMS_Q8 || enc == HF_WIRE_ENC_CHRMS_Q8_HQ || enc == HF_WIRE_ENC_CHRMS_Q9) {
        uint32_t n_txt = 0u, g_sz = 64u, k_byp = 0u, num_sp16 = 0u, num_sp32 = 0u;
        size_t hdr_sz = 0u;
        if (enc == HF_WIRE_ENC_CHRMS_Q8) {
            hdr_sz = sizeof(WireChRmsQ8Hdr);
            if (payload_len < hdr_sz) return false;
            WireChRmsQ8Hdr oh{};
            std::memcpy(&oh, payload, hdr_sz);
            if (oh.sub_magic != kChRmsQ8Magic || oh.rows != rows || oh.cols != cols ||
                oh.n_txt_rows > rows || oh.group_size != 64u || (cols % 64u) != 0u) {
                return false;
            }
            n_txt    = oh.n_txt_rows;
            g_sz     = 64u;
            num_sp32 = oh.num_elem_bypass;
        } else if (enc == HF_WIRE_ENC_CHRMS_Q8_HQ) {
            hdr_sz = sizeof(WireChRmsHqHdr);
            if (payload_len < hdr_sz) return false;
            WireChRmsHqHdr oh{};
            std::memcpy(&oh, payload, hdr_sz);
            if (oh.sub_magic != kChRmsQ8HqMagic || oh.rows != rows || oh.cols != cols ||
                oh.n_txt_rows > rows || oh.group_size != 32u || (cols % 32u) != 0u) {
                return false;
            }
            n_txt    = oh.n_txt_rows;
            g_sz     = 32u;
            k_byp    = oh.num_ch_bypass;
            num_sp16 = oh.num_f16_bypass;
            num_sp32 = oh.num_f32_bypass;
        } else {
            hdr_sz = sizeof(WireChRmsQ9Hdr);
            if (payload_len < hdr_sz) return false;
            WireChRmsQ9Hdr oh{};
            std::memcpy(&oh, payload, hdr_sz);
            if (oh.sub_magic != kChRmsQ9Magic || oh.rows != rows || oh.cols != cols ||
                oh.n_txt_rows > rows || oh.group_size != 64u || (cols % 64u) != 0u) {
                return false;
            }
            n_txt    = oh.n_txt_rows;
            g_sz     = 64u;
            k_byp    = oh.num_ch_bypass;
            num_sp32 = oh.num_f32_bypass;
        }

        const uint32_t n_img = rows - n_txt;
        const uint32_t n_grp = cols / g_sz;
        const size_t txt_sz    = static_cast<size_t>(n_txt) * cols * sizeof(uint16_t);
        const size_t rms_sz    = (n_img > 0u) ? (static_cast<size_t>(cols) * sizeof(float)) : 0u;
        const size_t scales_sz = static_cast<size_t>(n_img) * n_grp * sizeof(uint16_t);
        const size_t qhi_sz    = static_cast<size_t>(n_img) * cols;
        const size_t qlo_sz    = (enc == HF_WIRE_ENC_CHRMS_Q9) ? (static_cast<size_t>(n_img) * (cols / 8u)) : 0u;
        const size_t ch_ids_sz = static_cast<size_t>(k_byp) * sizeof(uint16_t);
        const size_t ch_f16_sz = static_cast<size_t>(k_byp) * static_cast<size_t>(n_img) * sizeof(uint16_t);
        const size_t sp16_sz   = static_cast<size_t>(num_sp16) * sizeof(WireFp16OutlierEntry);
        const size_t sp32_sz   = static_cast<size_t>(num_sp32) * sizeof(WireOutlierEntry);
        const size_t base_sz   = hdr_sz + txt_sz + rms_sz + scales_sz + qhi_sz + qlo_sz + ch_ids_sz + ch_f16_sz;
        if (payload_len != base_sz + sp16_sz + sp32_sz) return false;

        const uint8_t  *p         = payload + hdr_sz;
        const uint16_t *txt_src   = reinterpret_cast<const uint16_t *>(p); p += txt_sz;
        const float    *col_rms   = reinterpret_cast<const float *>(p);    p += rms_sz;
        const uint16_t *scales    = reinterpret_cast<const uint16_t *>(p); p += scales_sz;
        const uint8_t  *qhi_ptr   = p;                                     p += qhi_sz;
        const uint8_t  *qlo_ptr   = p;                                     p += qlo_sz;
        const uint16_t *ch_ids_p  = reinterpret_cast<const uint16_t *>(p); p += ch_ids_sz;
        const uint16_t *ch_f16_p  = reinterpret_cast<const uint16_t *>(p); p += ch_f16_sz;
        const uint8_t  *sp16_base = p;                                     p += sp16_sz;
        const uint8_t  *sp32_base = p;

        for (uint32_t k = 0u; k < k_byp; ++k) {
            uint16_t cid = 0u;
            std::memcpy(&cid, ch_ids_p + k, sizeof(uint16_t));
            if (cid >= cols) return false;
        }

        const uint32_t nth = (numel >= 65536u) ? max_nth : 1u;
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> crc_txt_th{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> len_txt_th{};
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> crc_sc_th{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> len_sc_th{};
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> crc_qhi_th{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> len_qhi_th{};
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> crc_qlo_th{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> len_qlo_th{};
        std::array<uint32_t, WireCodecScratchV5p5::kMaxThreads> crc_ch_th{};
        std::array<size_t,   WireCodecScratchV5p5::kMaxThreads> len_ch_th{};

        pool.parallel_run(nth, [&](uint32_t tid) {
            if (n_txt > 0u) {
                const size_t txt_el = static_cast<size_t>(n_txt) * cols;
                const size_t nblk16 = txt_el / 16u;
                const size_t e0 = ((nblk16 * tid) / nth) * 16u;
                const size_t e1 = (tid + 1u == nth) ? txt_el : (((nblk16 * (tid + 1u)) / nth) * 16u);
                crc_txt_th[tid] = hotpath_v5p2::fp16_outlier_decode_range_fused_crc_neon(txt_src, e0, e1, dst, want_crc);
                len_txt_th[tid] = (e1 - e0) * sizeof(uint16_t);
            }
            if (n_img > 0u) {
                const uint32_t ir0 = (n_img * tid) / nth;
                const uint32_t ir1 = (n_img * (tid + 1u)) / nth;
                const uint32_t ir_cnt = ir1 - ir0;
                if (enc == HF_WIRE_ENC_CHRMS_Q8) {
                    hotpath_v5p2::chrms_q8_decode_rows_fused_crc_neon(
                        n_txt, cols, ir0, ir1, col_rms, scales,
                        reinterpret_cast<const int8_t *>(qhi_ptr), dst,
                        want_crc, crc_sc_th[tid], crc_qhi_th[tid]);
                    len_sc_th[tid]  = static_cast<size_t>(ir_cnt) * n_grp * sizeof(uint16_t);
                    len_qhi_th[tid] = static_cast<size_t>(ir_cnt) * cols;
                } else if (enc == HF_WIRE_ENC_CHRMS_Q8_HQ) {
                    hotpath_v5p2::chrms_q8_hq_decode_rows_fused_crc_neon(
                        n_txt, cols, ir0, ir1, col_rms, scales,
                        reinterpret_cast<const int8_t *>(qhi_ptr), dst,
                        want_crc, crc_sc_th[tid], crc_qhi_th[tid]);
                    len_sc_th[tid]  = static_cast<size_t>(ir_cnt) * n_grp * sizeof(uint16_t);
                    len_qhi_th[tid] = static_cast<size_t>(ir_cnt) * cols;
                } else {
                    hotpath_v5p2::chrms_q9_decode_rows_fused_crc_neon(
                        n_txt, cols, ir0, ir1, col_rms, scales,
                        qhi_ptr, qlo_ptr, dst,
                        want_crc, crc_sc_th[tid], crc_qhi_th[tid], crc_qlo_th[tid]);
                    len_sc_th[tid]  = static_cast<size_t>(ir_cnt) * n_grp * sizeof(uint16_t);
                    len_qhi_th[tid] = static_cast<size_t>(ir_cnt) * cols;
                    len_qlo_th[tid] = static_cast<size_t>(ir_cnt) * (cols / 8u);
                }
            }
        });

        if (k_byp > 0u && n_img > 0u) {
            pool.parallel_run(nth, [&](uint32_t tid) {
                const uint32_t k0 = (k_byp * tid) / nth;
                const uint32_t k1 = (k_byp * (tid + 1u)) / nth;
                uint32_t cc = 0u;
                for (uint32_t ki = k0; ki < k1; ++ki) {
                    uint16_t cid = 0u;
                    std::memcpy(&cid, ch_ids_p + ki, sizeof(uint16_t));
                    const uint16_t *col_h = ch_f16_p + static_cast<size_t>(ki) * n_img;
                    if (want_crc) cc = wire_crc32c(col_h, static_cast<size_t>(n_img) * sizeof(uint16_t), cc);
                    for (uint32_t ir = 0u; ir < n_img; ++ir) {
                        dst[static_cast<size_t>(n_txt + ir) * cols + cid] = wire_f16_to_f32_fast(col_h[ir]);
                    }
                }
                crc_ch_th[tid] = cc;
                len_ch_th[tid] = static_cast<size_t>(k1 - k0) * n_img * sizeof(uint16_t);
            });
        }

        for (uint32_t k = 0u; k < num_sp16; ++k) {
            WireFp16OutlierEntry e{};
            std::memcpy(&e, sp16_base + static_cast<size_t>(k) * sizeof(WireFp16OutlierEntry),
                        sizeof(WireFp16OutlierEntry));
            if (e.idx >= numel) return false;
            dst[e.idx] = wire_f16_to_f32_fast(e.val_f16);
        }
        for (uint32_t k = 0u; k < num_sp32; ++k) {
            WireOutlierEntry e{};
            std::memcpy(&e, sp32_base + static_cast<size_t>(k) * sizeof(WireOutlierEntry),
                        sizeof(WireOutlierEntry));
            if (e.idx >= numel) return false;
            dst[e.idx] = e.val;
        }

        if (want_crc) {
            uint32_t comb = wire_crc32c(payload, hdr_sz);
            if (txt_sz > 0u) {
                for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, crc_txt_th[t], len_txt_th[t]);
            }
            if (rms_sz > 0u) {
                comb = wire_crc32c_combine(comb, wire_crc32c(col_rms, rms_sz), rms_sz);
            }
            if (scales_sz > 0u) {
                for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, crc_sc_th[t], len_sc_th[t]);
            }
            if (qhi_sz > 0u) {
                for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, crc_qhi_th[t], len_qhi_th[t]);
            }
            if (qlo_sz > 0u) {
                for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, crc_qlo_th[t], len_qlo_th[t]);
            }
            if (ch_ids_sz > 0u) {
                comb = wire_crc32c_combine(comb, wire_crc32c(ch_ids_p, ch_ids_sz), ch_ids_sz);
            }
            if (ch_f16_sz > 0u) {
                for (uint32_t t = 0u; t < nth; ++t) comb = wire_crc32c_combine(comb, crc_ch_th[t], len_ch_th[t]);
            }
            const size_t tail_sz = sp16_sz + sp32_sz;
            if (tail_sz > 0u) {
                comb = wire_crc32c_combine(comb, wire_crc32c(sp16_base, tail_sz), tail_sz);
            }
            if (!finalize_crc(comb)) return false;
        }
        return true;
    }

    return false;
}

inline bool wire_encode_f32_2d(const float *src, uint32_t rows, uint32_t cols,
                               HfWireEncoding enc, std::vector<uint8_t> &out,
                               WireCodecDiag *diag = nullptr,
                               HfWireEncoding *actual_enc_out = nullptr,
                               WireCodecPool *pool_ptr = nullptr,
                               uint32_t chrms_txt_rows = 32u) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (!src && numel > 0u) return false;
    if (diag) *diag = WireCodecDiag{};
    if (actual_enc_out) *actual_enc_out = enc;

    WireCodecPool &pool = pool_ptr ? *pool_ptr : WireCodecPool::tx_pool();

    if (enc == HF_WIRE_ENC_FP32_EXACT || enc == HF_WIRE_ENC_FP16_LOSSLESS ||
        enc == HF_WIRE_ENC_FP16_OUTLIER_F32 || enc == HF_WIRE_ENC_CHRMS_Q8 ||
        enc == HF_WIRE_ENC_CHRMS_Q8_HQ || enc == HF_WIRE_ENC_CHRMS_Q9) {
        if ((enc == HF_WIRE_ENC_CHRMS_Q8 || enc == HF_WIRE_ENC_CHRMS_Q9) && (cols == 0u || (cols % 64u) != 0u)) {
            return wire_encode_f32_2d(src, rows, cols, HF_WIRE_ENC_Q8_OUTLIER_F32, out,
                                      diag, actual_enc_out, &pool, chrms_txt_rows);
        }
        if (enc == HF_WIRE_ENC_CHRMS_Q8_HQ && (cols == 0u || (cols % 32u) != 0u)) {
            return wire_encode_f32_2d(src, rows, cols, HF_WIRE_ENC_FP16_OUTLIER_F32, out,
                                      diag, actual_enc_out, &pool, chrms_txt_rows);
        }
        const size_t est = wire_max_encoded_bytes(rows, cols, enc, chrms_txt_rows);
        if (out.size() < est) out.resize(est);
        size_t written = 0u;
        if (wire_encode_f32_2d_raw_crc(src, rows, cols, enc, out.data(), out.size(), &written,
                                       nullptr, nullptr, diag, actual_enc_out, &pool, chrms_txt_rows)) {
            out.resize(written);
            return true;
        }

        const size_t worst = wire_base_encoded_bytes(rows, cols, enc, chrms_txt_rows) +
                             numel * (sizeof(WireOutlierEntry) + sizeof(WireFp16OutlierEntry));
        out.resize(worst);
        if (!wire_encode_f32_2d_raw_crc(src, rows, cols, enc, out.data(), out.size(), &written,
                                        nullptr, nullptr, diag, actual_enc_out, &pool, chrms_txt_rows)) {
            return false;
        }
        out.resize(written);
        return true;
    }

    if (enc == HF_WIRE_ENC_BLK32_Q8) {
        const size_t ng = (numel + 31u) / 32u;
        out.resize(ng * 2u + numel);
        uint16_t *scales = reinterpret_cast<uint16_t *>(out.data());
        int8_t   *qdata  = reinterpret_cast<int8_t *>(out.data() + ng * 2u);
        const uint32_t nth = (ng >= 4096u) ? pool.num_threads() : 1u;
        std::atomic<uint32_t> nf_tot{0u};
        pool.parallel_run(nth, [&](uint32_t tid) {
            const size_t g0 = (ng * tid) / nth;
            const size_t g1 = (ng * (tid + 1u)) / nth;
            uint32_t loc_nf = 0u;
            for (size_t g = g0; g < g1; ++g) {
                const size_t i0 = g * 32u;
                const size_t i1 = std::min(numel, i0 + 32u);
                float amax = 0.0f;
                for (size_t i = i0; i < i1; ++i) {
                    if (!std::isfinite(src[i])) ++loc_nf;
                    else amax = std::max(amax, std::fabs(src[i]));
                }
                const float sc = std::max(amax / 127.0f, 1e-8f);
                const uint16_t sc16 = wire_f32_to_f16_fast(sc);
                scales[g] = sc16;
                const float inv = 1.0f / std::max(wire_f16_to_f32_fast(sc16), 1e-8f);
                for (size_t i = i0; i < i1; ++i) {
                    const int q = static_cast<int>(std::lrintf(src[i] * inv));
                    qdata[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
                }
            }
            if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
        });
        if (diag) {
            diag->payload_bytes   = out.size();
            diag->nonfinite_count = nf_tot.load(std::memory_order_relaxed);
        }
        return true;
    }

    if (enc == HF_WIRE_ENC_Q8_OUTLIER_F32) {
        static constexpr float kFp16SafeThresh = 32768.0f;
        const size_t ng = (numel + 31u) / 32u;
        std::vector<uint8_t> is_ch_bypass;
        std::vector<uint16_t> ch_ids;
        float body_rms = 0.0f;
        std::atomic<uint32_t> nf_tot{0u};

        const bool use_2d_channel_scan = (rows >= 8u && cols >= 64u && cols <= 65535u);
        if (use_2d_channel_scan) {
            const uint32_t p0_nth = (numel >= 262144u) ? pool.num_threads() : 1u;
            std::vector<std::vector<float>> th_sq(p0_nth, std::vector<float>(cols, 0.0f));
            std::vector<std::vector<float>> th_max(p0_nth, std::vector<float>(cols, 0.0f));
            std::vector<std::vector<uint8_t>> th_nf(p0_nth, std::vector<uint8_t>(cols, 0u));

            pool.parallel_run(p0_nth, [&](uint32_t tid) {
                const uint32_t r0 = (rows * tid) / p0_nth;
                const uint32_t r1 = (rows * (tid + 1u)) / p0_nth;
                float *lsq = th_sq[tid].data();
                float *lmx = th_max[tid].data();
                uint8_t *lnf = th_nf[tid].data();
                for (uint32_t r = r0; r < r1; ++r) {
                    const float *rowp = src + static_cast<size_t>(r) * cols;
                    uint32_t c = 0u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                    for (; c + 4u <= cols; c += 4u) {
                        const float32x4_t v  = vld1q_f32(rowp + c);
                        const float32x4_t av = vabsq_f32(v);
                        const float32x4_t s  = vfmaq_f32(vld1q_f32(lsq + c), v, v);
                        const float32x4_t mx = vmaxq_f32(vld1q_f32(lmx + c), av);
                        vst1q_f32(lsq + c, s);
                        vst1q_f32(lmx + c, mx);
                    }
#endif
                    for (; c < cols; ++c) {
                        const float v = rowp[c];
                        if (!std::isfinite(v)) {
                            lnf[c] = 1u;
                        } else {
                            const float av = std::fabs(v);
                            lsq[c] += v * v;
                            if (av > lmx[c]) lmx[c] = av;
                        }
                    }
                }
            });

            std::vector<float> ch_rms(cols, 0.0f);
            std::vector<float> ch_max(cols, 0.0f);
            std::vector<uint8_t> ch_nf(cols, 0u);
            const double inv_rows = 1.0 / static_cast<double>(rows);
            for (uint32_t c = 0u; c < cols; ++c) {
                double sq_acc = 0.0;
                float mx = 0.0f;
                uint8_t nf = 0u;
                for (uint32_t tid = 0u; tid < p0_nth; ++tid) {
                    const float ts = th_sq[tid][c];
                    const float tm = th_max[tid][c];
                    if (th_nf[tid][c] || !std::isfinite(ts) || !std::isfinite(tm)) {
                        nf = 1u;
                    } else {
                        sq_acc += static_cast<double>(ts);
                        if (tm > mx) mx = tm;
                    }
                }
                ch_nf[c]  = nf;
                ch_max[c] = mx;
                ch_rms[c] = nf ? 0.0f : static_cast<float>(std::sqrt(sq_acc * inv_rows));
            }

            std::vector<float> sorted_rms = ch_rms;
            std::nth_element(sorted_rms.begin(), sorted_rms.begin() + (cols / 2u), sorted_rms.end());
            body_rms = std::max(sorted_rms[cols / 2u], 1e-6f);

            const uint32_t max_ch_bypass = std::min<uint32_t>(
                std::max<uint32_t>(32u, cols / 48u), 64u);
            struct ChScore { uint32_t c; float score; };
            std::vector<ChScore> cands;
            cands.reserve(64u);
            for (uint32_t c = 0u; c < cols; ++c) {
                if (ch_nf[c] || ch_rms[c] > 2.0f * body_rms) {
                    const float sc = ch_nf[c] ? 1e30f : std::max(ch_max[c], ch_rms[c] * 3.0f);
                    cands.push_back(ChScore{c, sc});
                }
            }
            if (cands.size() > max_ch_bypass) {
                std::partial_sort(cands.begin(), cands.begin() + max_ch_bypass, cands.end(),
                                  [](const ChScore &a, const ChScore &b) { return a.score > b.score; });
                cands.resize(max_ch_bypass);
            }
            std::sort(cands.begin(), cands.end(),
                      [](const ChScore &a, const ChScore &b) { return a.c < b.c; });

            is_ch_bypass.assign(cols, 0u);
            ch_ids.reserve(cands.size());
            for (const auto &cs : cands) {
                is_ch_bypass[cs.c] = 1u;
                ch_ids.push_back(static_cast<uint16_t>(cs.c));
            }
        } else {
            std::vector<float> g_rms(ng, 0.0f);
            for (size_t g = 0u; g < ng; ++g) {
                const size_t i0 = g * 32u;
                const size_t i1 = std::min(numel, i0 + 32u);
                double sq = 0.0;
                uint32_t cnt = 0u;
                for (size_t i = i0; i < i1; ++i) {
                    if (std::isfinite(src[i])) { sq += static_cast<double>(src[i]) * src[i]; ++cnt; }
                }
                g_rms[g] = (cnt > 0u) ? static_cast<float>(std::sqrt(sq / static_cast<double>(cnt))) : 0.0f;
            }
            if (!g_rms.empty()) {
                std::nth_element(g_rms.begin(), g_rms.begin() + (ng / 2u), g_rms.end());
                body_rms = std::max(g_rms[ng / 2u], 1e-6f);
            } else {
                body_rms = 1.0f;
            }
        }

        const float global_spike_thr = std::min(16.0f * body_rms, kFp16SafeThresh);
        const float local_floor_thr  = 6.0f * body_rms;

        const size_t hdr_sz     = sizeof(WireQ8OutlierHdr);
        const size_t scales_sz  = ng * 2u;
        const size_t qdata_sz   = numel;
        const size_t ch_ids_sz  = ch_ids.size() * sizeof(uint16_t);
        const size_t ch_vals_sz = ch_ids.size() * static_cast<size_t>(rows) * sizeof(uint16_t);
        const size_t base_q8_sz = hdr_sz + scales_sz + qdata_sz + ch_ids_sz + ch_vals_sz;
        const size_t max_q8_sz  = std::max<size_t>(base_q8_sz + 4096u, (numel * 15u) / 8u);
        const size_t max_sparse_elems = (numel >= 4096u && max_q8_sz > base_q8_sz)
                                        ? ((max_q8_sz - base_q8_sz) / sizeof(WireOutlierEntry))
                                        : (numel / 4u + 256u);

        out.resize(base_q8_sz);
        uint16_t *scales = reinterpret_cast<uint16_t *>(out.data() + hdr_sz);
        int8_t   *qdata  = reinterpret_cast<int8_t *>(out.data() + hdr_sz + scales_sz);

        const uint32_t nth = (ng >= 4096u) ? pool.num_threads() : 1u;
        std::vector<std::vector<WireOutlierEntry>> per_th_sp(nth);
        std::atomic<bool> cap_exceeded{false};

        const bool fast_2d_aligned = (!is_ch_bypass.empty() && (cols % 32u) == 0u);
        std::vector<uint8_t> col_blk_has_bypass;
        if (fast_2d_aligned) {
            col_blk_has_bypass.assign(cols / 32u, 0u);
            for (uint16_t cid : ch_ids) col_blk_has_bypass[cid / 32u] = 1u;
        }
        const size_t per_th_cap = (max_sparse_elems / nth) + 2048u;

        pool.parallel_run(nth, [&](uint32_t tid) {
            auto &loc_sp = per_th_sp[tid];
            loc_sp.reserve(256u);
            uint32_t loc_nf = 0u;

            auto encode_slow_group = [&](size_t g, size_t i0, size_t glen, uint32_t col0) {
                float vals[32];
                uint8_t masked[32];
                float amax1 = 0.0f;
                float amax2 = 0.0f;
                double sq_sum = 0.0;
                uint32_t active_cnt = 0u;
                for (size_t k = 0u; k < glen; ++k) {
                    const size_t idx = i0 + k;
                    const bool byp = !is_ch_bypass.empty() &&
                                     is_ch_bypass[fast_2d_aligned ? (col0 + k) : (idx % cols)];
                    if (byp) {
                        vals[k] = 0.0f;
                        masked[k] = 1u;
                        continue;
                    }
                    const float v = src[idx];
                    if (!std::isfinite(v)) {
                        ++loc_nf;
                        vals[k] = 0.0f;
                        masked[k] = 1u;
                        loc_sp.push_back(WireOutlierEntry{static_cast<uint32_t>(idx), v});
                        continue;
                    }
                    const float av = std::fabs(v);
                    if (av > global_spike_thr) {
                        vals[k] = 0.0f;
                        masked[k] = 1u;
                        loc_sp.push_back(WireOutlierEntry{static_cast<uint32_t>(idx), v});
                        continue;
                    }
                    vals[k] = v;
                    masked[k] = 0u;
                    sq_sum += static_cast<double>(v) * static_cast<double>(v);
                    ++active_cnt;
                    if (av >= amax1) {
                        amax2 = amax1;
                        amax1 = av;
                    } else if (av > amax2) {
                        amax2 = av;
                    }
                }
                if (active_cnt >= 6u && amax1 > local_floor_thr) {
                    const double rest_sq = std::max(
                        0.0, sq_sum - static_cast<double>(amax1) * amax1 - static_cast<double>(amax2) * amax2);
                    const float trimmed_rms = static_cast<float>(
                        std::sqrt(rest_sq / static_cast<double>(active_cnt - 2u)));
                    const float local_thr = std::max(local_floor_thr, 6.0f * trimmed_rms);
                    if (amax1 > local_thr) {
                        amax1 = 0.0f;
                        for (size_t k = 0u; k < glen; ++k) {
                            if (masked[k]) continue;
                            const float av = std::fabs(vals[k]);
                            if (av > local_thr) {
                                loc_sp.push_back(
                                    WireOutlierEntry{static_cast<uint32_t>(i0 + k), vals[k]});
                                vals[k] = 0.0f;
                                masked[k] = 1u;
                            } else if (av > amax1) {
                                amax1 = av;
                            }
                        }
                    }
                }
                const float sc = std::max(amax1 / 127.0f, 1e-8f);
                const uint16_t sc16 = wire_f32_to_f16_fast(sc);
                scales[g] = sc16;
                const float inv = 1.0f / std::max(wire_f16_to_f32_fast(sc16), 1e-8f);
                for (size_t k = 0u; k < glen; ++k) {
                    if (masked[k]) {
                        qdata[i0 + k] = 0;
                    } else {
                        const int q = static_cast<int>(std::lrintf(vals[k] * inv));
                        qdata[i0 + k] = static_cast<int8_t>(std::clamp(q, -127, 127));
                    }
                }
            };

            if (fast_2d_aligned) {
                const uint32_t r0 = (rows * tid) / nth;
                const uint32_t r1 = (rows * (tid + 1u)) / nth;
                const uint32_t cblks = cols / 32u;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float32x4_t vfloor = vdupq_n_f32(std::min(local_floor_thr, global_spike_thr));
                const int16x8_t vmin127  = vdupq_n_s16(-127);
                const int16x8_t vmax127  = vdupq_n_s16(127);
#endif
                for (uint32_t r = r0; r < r1; ++r) {
                    if (cap_exceeded.load(std::memory_order_relaxed)) break;
                    const size_t row_base = static_cast<size_t>(r) * cols;
                    const size_t g_row    = static_cast<size_t>(r) * cblks;
                    for (uint32_t cb = 0u; cb < cblks; ++cb) {
                        const size_t g  = g_row + cb;
                        const size_t i0 = row_base + static_cast<size_t>(cb) * 32u;
                        if (col_blk_has_bypass[cb] == 0u) {
#if defined(__aarch64__) && defined(__ARM_NEON)
                            const float *sp = src + i0;
                            const float32x4_t f0 = vld1q_f32(sp +  0);
                            const float32x4_t f1 = vld1q_f32(sp +  4);
                            const float32x4_t f2 = vld1q_f32(sp +  8);
                            const float32x4_t f3 = vld1q_f32(sp + 12);
                            const float32x4_t f4 = vld1q_f32(sp + 16);
                            const float32x4_t f5 = vld1q_f32(sp + 20);
                            const float32x4_t f6 = vld1q_f32(sp + 24);
                            const float32x4_t f7 = vld1q_f32(sp + 28);
                            const uint32x4_t m01 = vandq_u32(vcaleq_f32(f0, vfloor), vcaleq_f32(f1, vfloor));
                            const uint32x4_t m23 = vandq_u32(vcaleq_f32(f2, vfloor), vcaleq_f32(f3, vfloor));
                            const uint32x4_t m45 = vandq_u32(vcaleq_f32(f4, vfloor), vcaleq_f32(f5, vfloor));
                            const uint32x4_t m67 = vandq_u32(vcaleq_f32(f6, vfloor), vcaleq_f32(f7, vfloor));
                            const uint32x4_t mall = vandq_u32(vandq_u32(m01, m23), vandq_u32(m45, m67));
                            if (vminvq_u32(mall) == 0xFFFFFFFFu) {
                                const float32x4_t a01 = vmaxq_f32(vabsq_f32(f0), vabsq_f32(f1));
                                const float32x4_t a23 = vmaxq_f32(vabsq_f32(f2), vabsq_f32(f3));
                                const float32x4_t a45 = vmaxq_f32(vabsq_f32(f4), vabsq_f32(f5));
                                const float32x4_t a67 = vmaxq_f32(vabsq_f32(f6), vabsq_f32(f7));
                                const float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(a01, a23), vmaxq_f32(a45, a67)));
                                const float sc = std::max(amax * (1.0f / 127.0f), 1e-8f);
                                const uint16_t sc16 = wire_f32_to_f16_fast(sc);
                                scales[g] = sc16;
                                const float inv = 1.0f / std::max(wire_f16_to_f32_fast(sc16), 1e-8f);
                                const float32x4_t vinv = vdupq_n_f32(inv);

                                int16x8_t s01 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f0, vinv))),
                                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f1, vinv))));
                                int16x8_t s23 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f2, vinv))),
                                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f3, vinv))));
                                int16x8_t s45 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f4, vinv))),
                                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f5, vinv))));
                                int16x8_t s67 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f6, vinv))),
                                                             vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(f7, vinv))));
                                s01 = vmaxq_s16(vminq_s16(s01, vmax127), vmin127);
                                s23 = vmaxq_s16(vminq_s16(s23, vmax127), vmin127);
                                s45 = vmaxq_s16(vminq_s16(s45, vmax127), vmin127);
                                s67 = vmaxq_s16(vminq_s16(s67, vmax127), vmin127);
                                vst1q_s8(qdata + i0 +  0, vcombine_s8(vmovn_s16(s01), vmovn_s16(s23)));
                                vst1q_s8(qdata + i0 + 16, vcombine_s8(vmovn_s16(s45), vmovn_s16(s67)));
                                continue;
                            }
#endif
                        }
                        encode_slow_group(g, i0, 32u, cb * 32u);
                        if (loc_sp.size() > per_th_cap) {
                            cap_exceeded.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                }
            } else {
                const size_t g0 = (ng * tid) / nth;
                const size_t g1 = (ng * (tid + 1u)) / nth;
                for (size_t g = g0; g < g1; ++g) {
                    if (cap_exceeded.load(std::memory_order_relaxed)) break;
                    const size_t i0 = g * 32u;
                    const size_t i1 = std::min(numel, i0 + 32u);
                    encode_slow_group(g, i0, i1 - i0, 0u);
                    if (loc_sp.size() > per_th_cap) {
                        cap_exceeded.store(true, std::memory_order_relaxed);
                        break;
                    }
                }
            }
            if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
        });

        std::vector<std::vector<WireOutlierEntry>> per_th_ch_ovf(nth);
        if (ch_vals_sz > 0u && !cap_exceeded.load()) {
            uint8_t *p_ch = out.data() + hdr_sz + scales_sz + qdata_sz;
            std::memcpy(p_ch, ch_ids.data(), ch_ids_sz);
            uint16_t *dst_col = reinterpret_cast<uint16_t *>(p_ch + ch_ids_sz);
            const uint32_t g_nth = (ch_ids.size() >= 4u && rows >= 256u) ? nth : 1u;
            pool.parallel_run(g_nth, [&](uint32_t tid) {
                const uint32_t r0 = (rows * tid) / g_nth;
                const uint32_t r1 = (rows * (tid + 1u)) / g_nth;
                auto &ovf = per_th_ch_ovf[tid];
                uint32_t loc_nf = 0u;
                for (size_t k = 0u; k < ch_ids.size(); ++k) {
                    const uint32_t c = ch_ids[k];
                    uint16_t *col_out = dst_col + k * static_cast<size_t>(rows);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const size_t idx = static_cast<size_t>(r) * cols + c;
                        const float v = src[idx];
                        if (!std::isfinite(v)) {
                            ++loc_nf;
                            col_out[r] = 0u;
                            ovf.push_back(WireOutlierEntry{static_cast<uint32_t>(idx), v});
                        } else if (std::fabs(v) > kFp16SafeThresh) {
                            col_out[r] = 0u;
                            ovf.push_back(WireOutlierEntry{static_cast<uint32_t>(idx), v});
                        } else {
                            col_out[r] = wire_f32_to_f16_fast(v);
                        }
                    }
                }
                if (loc_nf > 0u) nf_tot.fetch_add(loc_nf, std::memory_order_relaxed);
            });
        }

        size_t sp_tot = 0u;
        for (const auto &v : per_th_sp)     sp_tot += v.size();
        for (const auto &v : per_th_ch_ovf) sp_tot += v.size();
        const size_t sp_sz = sp_tot * sizeof(WireOutlierEntry);
        const size_t final_q8_sz = base_q8_sz + sp_sz;

        if (cap_exceeded.load() || (numel >= 4096u && final_q8_sz > max_q8_sz)) {
            WireCodecDiag fb_diag{};
            const bool ok = wire_encode_f32_2d(src, rows, cols, HF_WIRE_ENC_FP16_OUTLIER_F32, out,
                                               &fb_diag, actual_enc_out, &pool, chrms_txt_rows);
            if (diag) {
                *diag = fb_diag;
                diag->body_rms = body_rms;
                diag->fell_back_to_fp16 = true;
            }
            if (actual_enc_out) *actual_enc_out = HF_WIRE_ENC_FP16_OUTLIER_F32;
            return ok;
        }

        out.resize(final_q8_sz);
        WireQ8OutlierHdr oh{};
        oh.sub_magic       = kOutlierQ8V5Magic;
        oh.rows            = rows;
        oh.cols            = cols;
        oh.num_ch_bypass   = static_cast<uint32_t>(ch_ids.size());
        oh.num_elem_bypass = static_cast<uint32_t>(sp_tot);
        oh.body_rms        = body_rms;

        uint8_t *p = out.data();
        std::memcpy(p, &oh, hdr_sz);
        p += base_q8_sz;
        for (const auto &v : per_th_sp) {
            if (!v.empty()) {
                const size_t nb = v.size() * sizeof(WireOutlierEntry);
                std::memcpy(p, v.data(), nb);
                p += nb;
            }
        }
        for (const auto &v : per_th_ch_ovf) {
            if (!v.empty()) {
                const size_t nb = v.size() * sizeof(WireOutlierEntry);
                std::memcpy(p, v.data(), nb);
                p += nb;
            }
        }

        if (diag) {
            diag->channel_outliers  = oh.num_ch_bypass;
            diag->sparse_outliers   = oh.num_elem_bypass;
            diag->nonfinite_count   = nf_tot.load(std::memory_order_relaxed);
            diag->body_rms          = body_rms;
            diag->payload_bytes     = out.size();
            diag->fell_back_to_fp16 = false;
        }
        return true;
    }

    return false;
}

inline bool wire_decode_f32_2d(const uint8_t *payload, size_t payload_len,
                               uint32_t rows, uint32_t cols,
                               HfWireEncoding enc, std::vector<float> &out,
                               WireCodecPool *pool_ptr = nullptr) {
    const size_t numel = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    out.resize(numel);

    WireCodecPool &pool = pool_ptr ? *pool_ptr : WireCodecPool::rx_pool();

    if ((enc == HF_WIRE_ENC_Q8_OUTLIER_F32 || enc == HF_WIRE_ENC_CHRMS_Q8 ||
         enc == HF_WIRE_ENC_CHRMS_Q8_HQ || enc == HF_WIRE_ENC_CHRMS_Q9) && payload_len >= 4u) {
        uint32_t sub_magic = 0u;
        std::memcpy(&sub_magic, payload, 4u);
        if (sub_magic == kOutlierF16Magic)                                       enc = HF_WIRE_ENC_FP16_OUTLIER_F32;
        else if (sub_magic == kOutlierQ8Magic || sub_magic == kOutlierQ8V5Magic) enc = HF_WIRE_ENC_Q8_OUTLIER_F32;
        else if (sub_magic == kChRmsQ8Magic)                                     enc = HF_WIRE_ENC_CHRMS_Q8;
        else if (sub_magic == kChRmsQ8HqMagic)                                   enc = HF_WIRE_ENC_CHRMS_Q8_HQ;
        else if (sub_magic == kChRmsQ9Magic)                                     enc = HF_WIRE_ENC_CHRMS_Q9;
    }

    if (enc == HF_WIRE_ENC_FP32_EXACT || enc == HF_WIRE_ENC_FP16_LOSSLESS ||
        enc == HF_WIRE_ENC_FP16_OUTLIER_F32 || enc == HF_WIRE_ENC_CHRMS_Q8 ||
        enc == HF_WIRE_ENC_CHRMS_Q8_HQ || enc == HF_WIRE_ENC_CHRMS_Q9) {
        return wire_decode_f32_2d_raw_crc(payload, payload_len, rows, cols, enc,
                                          out.data(), out.size(), nullptr, nullptr, &pool);
    }

    if (enc == HF_WIRE_ENC_BLK32_Q8) {
        const size_t ng = (numel + 31u) / 32u;
        if (payload_len != ng * 2u + numel) return false;
        const uint16_t *scales = reinterpret_cast<const uint16_t *>(payload);
        const int8_t   *qdata  = reinterpret_cast<const int8_t *>(payload + ng * 2u);
        const uint32_t nth = (ng >= 4096u) ? pool.num_threads() : 1u;
        pool.parallel_run(nth, [&](uint32_t tid) {
            const size_t g0 = (ng * tid) / nth;
            const size_t g1 = (ng * (tid + 1u)) / nth;
            for (size_t g = g0; g < g1; ++g) {
                const float sc = wire_f16_to_f32_fast(scales[g]);
                const size_t i0 = g * 32u;
                const size_t i1 = std::min(numel, i0 + 32u);
#if defined(__aarch64__) && defined(__ARM_NEON)
                if (i1 - i0 == 32u) {
                    const float32x4_t vsc = vdupq_n_f32(sc);
                    const int8x16_t q0 = vld1q_s8(qdata + i0);
                    const int8x16_t q1 = vld1q_s8(qdata + i0 + 16u);
                    const int16x8_t w0 = vmovl_s8(vget_low_s8(q0));
                    const int16x8_t w1 = vmovl_s8(vget_high_s8(q0));
                    const int16x8_t w2 = vmovl_s8(vget_low_s8(q1));
                    const int16x8_t w3 = vmovl_s8(vget_high_s8(q1));
                    vst1q_f32(out.data() + i0 +  0u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))),  vsc));
                    vst1q_f32(out.data() + i0 +  4u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))), vsc));
                    vst1q_f32(out.data() + i0 +  8u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))),  vsc));
                    vst1q_f32(out.data() + i0 + 12u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))), vsc));
                    vst1q_f32(out.data() + i0 + 16u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))),  vsc));
                    vst1q_f32(out.data() + i0 + 20u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2))), vsc));
                    vst1q_f32(out.data() + i0 + 24u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))),  vsc));
                    vst1q_f32(out.data() + i0 + 28u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3))), vsc));
                    continue;
                }
#endif
                for (size_t i = i0; i < i1; ++i) out[i] = static_cast<float>(qdata[i]) * sc;
            }
        });
        return true;
    }

    if (enc == HF_WIRE_ENC_Q8_OUTLIER_F32) {
        const size_t hdr_sz = sizeof(WireQ8OutlierHdr);
        if (payload_len < hdr_sz) return false;
        WireQ8OutlierHdr oh{};
        std::memcpy(&oh, payload, hdr_sz);
        const bool is_v5_f16_ch = (oh.sub_magic == kOutlierQ8V5Magic);
        if ((!is_v5_f16_ch && oh.sub_magic != kOutlierQ8Magic) || oh.rows != rows || oh.cols != cols) {
            return false;
        }

        const size_t ng         = (numel + 31u) / 32u;
        const size_t scales_sz  = ng * 2u;
        const size_t qdata_sz   = numel;
        const size_t ch_ids_sz  = static_cast<size_t>(oh.num_ch_bypass) * sizeof(uint16_t);
        const size_t ch_elem_sz = is_v5_f16_ch ? sizeof(uint16_t) : sizeof(float);
        const size_t ch_vals_sz = static_cast<size_t>(oh.num_ch_bypass) * static_cast<size_t>(rows) * ch_elem_sz;
        const size_t sp_sz      = static_cast<size_t>(oh.num_elem_bypass) * sizeof(WireOutlierEntry);
        if (payload_len != hdr_sz + scales_sz + qdata_sz + ch_ids_sz + ch_vals_sz + sp_sz) return false;

        const uint8_t *p = payload + hdr_sz;
        const uint16_t *scales = reinterpret_cast<const uint16_t *>(p); p += scales_sz;
        const int8_t   *qdata  = reinterpret_cast<const int8_t *>(p);   p += qdata_sz;

        const uint32_t nth = (ng >= 4096u) ? pool.num_threads() : 1u;
        pool.parallel_run(nth, [&](uint32_t tid) {
            const size_t g0 = (ng * tid) / nth;
            const size_t g1 = (ng * (tid + 1u)) / nth;
            for (size_t g = g0; g < g1; ++g) {
                const float sc = wire_f16_to_f32_fast(scales[g]);
                const size_t i0 = g * 32u;
                const size_t i1 = std::min(numel, i0 + 32u);
#if defined(__aarch64__) && defined(__ARM_NEON)
                if (i1 - i0 == 32u) {
                    const float32x4_t vsc = vdupq_n_f32(sc);
                    const int8x16_t q0 = vld1q_s8(qdata + i0);
                    const int8x16_t q1 = vld1q_s8(qdata + i0 + 16u);
                    const int16x8_t w0 = vmovl_s8(vget_low_s8(q0));
                    const int16x8_t w1 = vmovl_s8(vget_high_s8(q0));
                    const int16x8_t w2 = vmovl_s8(vget_low_s8(q1));
                    const int16x8_t w3 = vmovl_s8(vget_high_s8(q1));
                    vst1q_f32(out.data() + i0 +  0u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))),  vsc));
                    vst1q_f32(out.data() + i0 +  4u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))), vsc));
                    vst1q_f32(out.data() + i0 +  8u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))),  vsc));
                    vst1q_f32(out.data() + i0 + 12u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))), vsc));
                    vst1q_f32(out.data() + i0 + 16u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))),  vsc));
                    vst1q_f32(out.data() + i0 + 20u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2))), vsc));
                    vst1q_f32(out.data() + i0 + 24u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))),  vsc));
                    vst1q_f32(out.data() + i0 + 28u, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3))), vsc));
                    continue;
                }
#endif
                for (size_t i = i0; i < i1; ++i) out[i] = static_cast<float>(qdata[i]) * sc;
            }
        });

        if (oh.num_ch_bypass > 0u) {
            std::vector<uint16_t> ch_ids(oh.num_ch_bypass);
            std::memcpy(ch_ids.data(), p, ch_ids_sz);
            p += ch_ids_sz;
            for (uint32_t k = 0u; k < oh.num_ch_bypass; ++k) {
                if (ch_ids[k] >= cols) return false;
            }
            const uint8_t *cols_base = p;
            const uint32_t s_nth = (oh.num_ch_bypass >= 4u && rows >= 256u) ? pool.num_threads() : 1u;
            pool.parallel_run(s_nth, [&](uint32_t tid) {
                const uint32_t r0 = (rows * tid) / s_nth;
                const uint32_t r1 = (rows * (tid + 1u)) / s_nth;
                for (uint32_t k = 0u; k < oh.num_ch_bypass; ++k) {
                    const uint32_t c = ch_ids[k];
                    const uint8_t *col_bytes = cols_base + static_cast<size_t>(k) * static_cast<size_t>(rows) * ch_elem_sz;
                    if (is_v5_f16_ch) {
                        const uint16_t *col_h = reinterpret_cast<const uint16_t *>(col_bytes);
                        for (uint32_t r = r0; r < r1; ++r) {
                            out[static_cast<size_t>(r) * cols + c] = wire_f16_to_f32_fast(col_h[r]);
                        }
                    } else {
                        for (uint32_t r = r0; r < r1; ++r) {
                            float v = 0.0f;
                            std::memcpy(&v, col_bytes + static_cast<size_t>(r) * sizeof(float), sizeof(float));
                            out[static_cast<size_t>(r) * cols + c] = v;
                        }
                    }
                }
            });
            p += ch_vals_sz;
        }

        for (uint32_t k = 0u; k < oh.num_elem_bypass; ++k) {
            WireOutlierEntry e{};
            std::memcpy(&e, p + static_cast<size_t>(k) * sizeof(WireOutlierEntry), sizeof(WireOutlierEntry));
            if (e.idx >= numel) return false;
            out[e.idx] = e.val;
        }
        return true;
    }

    return false;
}

inline bool wire_encode_f32(const float *src, size_t numel, HfWireEncoding enc, std::vector<uint8_t> &out) {
    return wire_encode_f32_2d(src, 1u, static_cast<uint32_t>(numel), enc, out, nullptr);
}
inline bool wire_decode_f32(const uint8_t *payload, size_t payload_len, size_t numel,
                            HfWireEncoding enc, std::vector<float> &out) {
    return wire_decode_f32_2d(payload, payload_len, 1u, static_cast<uint32_t>(numel), enc, out);
}

struct WireRowChunk {
    uint16_t chunk_idx  = 0u;
    uint16_t num_chunks = 1u;
    uint32_t row_begin  = 0u;
    uint32_t row_count  = 0u;
    uint32_t txt_rows   = 0u;
};

inline std::vector<WireRowChunk> wire_plan_stream_chunks(uint32_t total_rows,
                                                         uint32_t total_txt_rows = 32u,
                                                         uint32_t target_chunks = 8u) {
    std::vector<WireRowChunk> plan;
    if (total_rows == 0u) return plan;
    const uint32_t eff_txt = (total_rows > total_txt_rows + 32u) ? total_txt_rows : 0u;
    const uint32_t img_rows = total_rows - eff_txt;
    const uint32_t max_k = std::max<uint32_t>(1u, img_rows / 64u);
    const uint32_t K = std::clamp<uint32_t>(target_chunks, 1u, std::min<uint32_t>(64u, max_k));

    plan.reserve(K);
    uint32_t cur = 0u;
    for (uint32_t c = 0u; c < K; ++c) {
        const uint32_t img_b = (img_rows * c) / K;
        const uint32_t img_e = (img_rows * (c + 1u)) / K;
        const uint32_t img_cnt = img_e - img_b;
        const uint32_t chunk_txt = (c == 0u) ? eff_txt : 0u;
        const uint32_t rcnt = chunk_txt + img_cnt;
        plan.push_back(WireRowChunk{
            static_cast<uint16_t>(c),
            static_cast<uint16_t>(K),
            cur,
            rcnt,
            chunk_txt
        });
        cur += rcnt;
    }
    return plan;
}

inline size_t wire_chunk_max_bytes(uint32_t row_count, uint32_t cols,
                                   HfWireEncoding enc, uint32_t chunk_txt_rows = 0u) {
    return sizeof(WireChunkHeader) + wire_max_encoded_bytes(row_count, cols, enc, chunk_txt_rows);
}

inline bool encode_chunk_rows(const float *full_src, uint32_t total_rows, uint32_t cols,
                              uint32_t row_begin, uint32_t row_count,
                              uint16_t chunk_idx, uint16_t num_chunks,
                              HfWireEncoding enc, uint32_t total_txt_rows,
                              uint8_t *dst_buf, size_t dst_cap,
                              WireChunkHeader &hdr_out, size_t *total_bytes_out,
                              WireCodecDiag *diag = nullptr,
                              WireCodecPool *pool_ptr = nullptr) {
    if (!full_src || !dst_buf || !total_bytes_out || row_count == 0u ||
        row_begin + row_count > total_rows || dst_cap <= sizeof(WireChunkHeader)) {
        return false;
    }
    const uint32_t chunk_txt = (row_begin < total_txt_rows)
                               ? std::min<uint32_t>(row_count, total_txt_rows - row_begin) : 0u;
    const float *chunk_src = full_src + static_cast<size_t>(row_begin) * cols;
    size_t payload_bytes = 0u;
    uint32_t payload_crc = 0u;
    HfWireEncoding actual_enc = enc;
    const bool ok = wire_encode_f32_2d_raw_crc(
        chunk_src, row_count, cols, enc,
        dst_buf + sizeof(WireChunkHeader), dst_cap - sizeof(WireChunkHeader),
        &payload_bytes, &payload_crc, nullptr, diag, &actual_enc, pool_ptr, chunk_txt);
    if (!ok) return false;

    hdr_out.magic          = kWireChunkMagic;
    hdr_out.encoding       = static_cast<uint16_t>(actual_enc);
    hdr_out.chunk_idx      = chunk_idx;
    hdr_out.num_chunks     = num_chunks;
    hdr_out.flags          = kWireChunkFlagCrcFused | (chunk_txt > 0u ? kWireChunkFlagHasTxtRows : 0u);
    hdr_out.row_begin      = row_begin;
    hdr_out.row_count      = row_count;
    hdr_out.cols           = cols;
    hdr_out.payload_bytes  = static_cast<uint32_t>(payload_bytes);
    hdr_out.payload_crc32c = payload_crc;
    std::memcpy(dst_buf, &hdr_out, sizeof(WireChunkHeader));
    *total_bytes_out = sizeof(WireChunkHeader) + payload_bytes;
    return true;
}

inline bool decode_chunk_rows(const uint8_t *chunk_buf, size_t chunk_bytes,
                              float *full_dst, uint32_t total_rows, uint32_t cols,
                              WireChunkHeader *hdr_out = nullptr,
                              WireCodecPool *pool_ptr = nullptr) {
    if (!chunk_buf || !full_dst || chunk_bytes < sizeof(WireChunkHeader)) return false;
    WireChunkHeader hdr{};
    std::memcpy(&hdr, chunk_buf, sizeof(WireChunkHeader));
    if (hdr.magic != kWireChunkMagic || hdr.cols != cols || hdr.row_count == 0u ||
        hdr.row_begin + hdr.row_count > total_rows ||
        chunk_bytes != sizeof(WireChunkHeader) + static_cast<size_t>(hdr.payload_bytes)) {
        return false;
    }
    if (hdr_out) *hdr_out = hdr;

    float *chunk_dst = full_dst + static_cast<size_t>(hdr.row_begin) * cols;
    const size_t chunk_elems = static_cast<size_t>(hdr.row_count) * cols;
    const uint32_t exp_crc = hdr.payload_crc32c;
    return wire_decode_f32_2d_raw_crc(
        chunk_buf + sizeof(WireChunkHeader), hdr.payload_bytes,
        hdr.row_count, hdr.cols, static_cast<HfWireEncoding>(hdr.encoding),
        chunk_dst, chunk_elems, &exp_crc, nullptr, pool_ptr);
}

struct WireStats {
    uint64_t frames_sent       = 0u;
    uint64_t frames_recv       = 0u;
    uint64_t bytes_rail0_eth0  = 0u;
    uint64_t bytes_rail1_aware = 0u;
    uint64_t crc_errors        = 0u;
};

class HfClusterTransport {
public:
    virtual ~HfClusterTransport() = default;

    virtual HfWireStatus send_frame(uint16_t dst_rank, HfWireMsgType msg_type,
                                    uint32_t step_idx, uint32_t image_id, uint32_t block_id,
                                    uint32_t rows, uint32_t cols, HfWireEncoding enc,
                                    const float *data_f32) = 0;

    virtual HfWireStatus recv_frame(uint16_t expected_src_rank, HfWireHeader &hdr_out,
                                    std::vector<float> &data_f32_out) = 0;

    virtual WireStats stats() const = 0;
};

struct LoopbackWirePacket {
    HfWireHeader         hdr{};
    std::vector<uint8_t> rail0_slice;
    std::vector<uint8_t> rail1_slice;
};

}

#include "hf_wire_delta6_v7b.h"

#endif
