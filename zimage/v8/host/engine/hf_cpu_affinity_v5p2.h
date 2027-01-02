#ifndef HF_CPU_AFFINITY_V5P2_H
#define HF_CPU_AFFINITY_V5P2_H

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#  include <sched.h>
#  include <sys/prctl.h>
#  include <sys/resource.h>
#  include <unistd.h>
#endif

namespace hf {
namespace cpu_aff {

static constexpr uint32_t kMaxTrackedCpus = 64u;

enum class TopologyClass : uint32_t {
    UNKNOWN          = 0u,
    SM8850_ORYON = 1u,
    SM8750_ORYON = 2u,
    HETERO_BIG_PERF  = 3u,
    HOMOGENEOUS      = 4u,
};

enum class ThreadRole : uint32_t {
    FASTRPC_MAIN_DISPATCH = 0u,
    BOUNDARY_PRIME        = 1u,
    BOUNDARY_POOL_WORKER  = 2u,
    TX_SOCKET             = 3u,
    RX_SOCKET             = 4u,
    TX_SPSC_CODEC         = 5u,
    RX_SPSC_CODEC         = 6u,
    VAE_WORKER            = 7u,
    ADALN_PRECOMP         = 8u,
    ADALN_POOL_WORKER     = 9u,
    SPSC_RELAY            = 10u,
    CODEC_TX_POOL_WORKER  = 11u,
    CODEC_RX_POOL_WORKER  = 12u,
    ROLE_COUNT            = 13u,
};

inline const char *topology_class_name(TopologyClass tc) {
    switch (tc) {
        case TopologyClass::SM8850_ORYON: return "SM8850_ORYON_2P_6M";
        case TopologyClass::SM8750_ORYON: return "SM8750_ORYON_2P_6M";
        case TopologyClass::HETERO_BIG_PERF:  return "HETERO_BIG_PERF";
        case TopologyClass::HOMOGENEOUS:      return "HOMOGENEOUS_FALLBACK";
        default:                              return "UNKNOWN";
    }
}

inline const char *role_short_name(ThreadRole role) {

    switch (role) {
        case ThreadRole::FASTRPC_MAIN_DISPATCH: return "hf_fastrpc";
        case ThreadRole::BOUNDARY_PRIME:        return "hf_boundary";
        case ThreadRole::BOUNDARY_POOL_WORKER:  return "hf_bnd_pool";
        case ThreadRole::TX_SOCKET:             return "hf_tx_sock";
        case ThreadRole::RX_SOCKET:             return "hf_rx_sock";
        case ThreadRole::TX_SPSC_CODEC:         return "hf_tx_codec";
        case ThreadRole::RX_SPSC_CODEC:         return "hf_rx_codec";
        case ThreadRole::VAE_WORKER:            return "hf_vae";
        case ThreadRole::ADALN_PRECOMP:         return "hf_adaln";
        case ThreadRole::ADALN_POOL_WORKER:     return "hf_adaln_w";
        case ThreadRole::SPSC_RELAY:            return "hf_relay";
        case ThreadRole::CODEC_TX_POOL_WORKER:  return "hf_tx_pool";
        case ThreadRole::CODEC_RX_POOL_WORKER:  return "hf_rx_pool";
        default:                                return "hf_worker";
    }
}

struct CpuCoreInfo {
    uint32_t cpu_id       = 0u;
    uint64_t max_freq_khz = 0u;
    uint32_t capacity     = 0u;
    bool     online       = true;
    bool     allowed      = true;
    bool     is_prime     = false;
};

struct CpuTopology {
    TopologyClass            topo_class     = TopologyClass::UNKNOWN;
    std::string              sysfs_root     = "/sys/devices/system/cpu";
    uint64_t                 prime_max_khz  = 0u;
    uint64_t                 perf_max_khz   = 0u;
    uint64_t                 allowed_mask   = 0ULL;
    bool                     freq_probed    = false;
    std::vector<CpuCoreInfo> cores;
    std::vector<uint32_t>    prime_cpus;
    std::vector<uint32_t>    perf_cpus;

    bool is_valid() const { return !prime_cpus.empty() || !perf_cpus.empty(); }
    uint32_t total_usable() const {
        return static_cast<uint32_t>(prime_cpus.size() + perf_cpus.size());
    }
};

struct PinResult {
    bool     attempted = false;
    bool     applied   = false;
    int      err_no    = 0;
    uint64_t cpu_mask  = 0ULL;
    uint32_t primary_cpu = 0u;
    ThreadRole role    = ThreadRole::FASTRPC_MAIN_DISPATCH;
};

using SetAffinityHookFn = int (*)(uint64_t mask, int *err_out);

namespace detail {

inline bool read_u64_file(const std::string &path, uint64_t &val_out) {
    std::ifstream f(path);
    if (!f) return false;
    uint64_t v = 0u;
    f >> v;
    if (!f && !f.eof()) return false;
    val_out = v;
    return true;
}

inline bool file_exists_readable(const std::string &path) {
    std::ifstream f(path);
    return static_cast<bool>(f);
}

inline uint64_t query_process_allowed_mask() {
#if defined(__linux__) || defined(__ANDROID__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) == 0) {
        uint64_t mask = 0ULL;
        for (uint32_t c = 0u; c < kMaxTrackedCpus; ++c) {
            if (CPU_ISSET(static_cast<int>(c), &set)) {
                mask |= (1ULL << c);
            }
        }
        if (mask != 0ULL) return mask;
    }
    long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0) {
        uint32_t n = static_cast<uint32_t>(std::min<long>(ncpu, static_cast<long>(kMaxTrackedCpus)));
        return (n >= 64u) ? ~0ULL : ((1ULL << n) - 1ULL);
    }
#endif
    return 0xFFULL;
}

inline int os_apply_affinity_mask(uint64_t mask, int *err_out) {
    if (err_out) *err_out = 0;
    if (mask == 0ULL) {
        if (err_out) *err_out = EINVAL;
        return -1;
    }
#if defined(__linux__) || defined(__ANDROID__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (uint32_t c = 0u; c < kMaxTrackedCpus; ++c) {
        if ((mask & (1ULL << c)) != 0ULL) {
            CPU_SET(static_cast<int>(c), &set);
        }
    }
    if (::sched_setaffinity(0, sizeof(set), &set) != 0) {
        if (err_out) *err_out = errno;
        return -1;
    }
    return 0;
#else
    (void)mask;
    return 0;
#endif
}

inline void os_set_thread_name(const char *name) {
#if defined(__linux__) || defined(__ANDROID__)
    if (!name || !name[0]) return;
    char buf[16];
    std::strncpy(buf, name, 15u);
    buf[15] = '\0';
    (void)::prctl(PR_SET_NAME, buf, 0, 0, 0);
#else
    (void)name;
#endif
}

}

inline CpuTopology probe_topology(const std::string &sysfs_root = "/sys/devices/system/cpu",
                                  uint64_t override_allowed_mask = 0ULL,
                                  uint32_t max_scan_cpus = 32u) {
    CpuTopology topo{};
    topo.sysfs_root   = sysfs_root;
    topo.allowed_mask = (override_allowed_mask != 0ULL)
                            ? override_allowed_mask
                            : detail::query_process_allowed_mask();
    const uint32_t scan_lim = std::min<uint32_t>(max_scan_cpus, kMaxTrackedCpus);

    uint64_t max_freq_seen = 0u;
    uint32_t max_cap_seen  = 0u;

    for (uint32_t c = 0u; c < scan_lim; ++c) {
        const std::string cdir = sysfs_root + "/cpu" + std::to_string(c);
        const std::string f_max_freq = cdir + "/cpufreq/cpuinfo_max_freq";
        const std::string f_scl_freq = cdir + "/cpufreq/scaling_max_freq";
        const std::string f_cap      = cdir + "/cpu_capacity";
        const std::string f_online   = cdir + "/online";
        const std::string f_top_id   = cdir + "/topology/core_id";

        const bool has_any_file = detail::file_exists_readable(f_max_freq) ||
                                  detail::file_exists_readable(f_scl_freq) ||
                                  detail::file_exists_readable(f_cap)      ||
                                  detail::file_exists_readable(f_online)   ||
                                  detail::file_exists_readable(f_top_id);
        if (!has_any_file) {
            if (c > 0u && topo.cores.empty() && c >= 8u) break;
            continue;
        }

        CpuCoreInfo info{};
        info.cpu_id  = c;
        info.online  = true;
        info.allowed = ((topo.allowed_mask & (1ULL << c)) != 0ULL);

        uint64_t on_v = 1u;
        if (detail::read_u64_file(f_online, on_v)) {
            info.online = (on_v != 0u);
        }

        uint64_t fq = 0u;
        if (detail::read_u64_file(f_max_freq, fq) && fq > 0u) {
            info.max_freq_khz = fq;
            topo.freq_probed  = true;
        } else if (detail::read_u64_file(f_scl_freq, fq) && fq > 0u) {
            info.max_freq_khz = fq;
            topo.freq_probed  = true;
        }

        uint64_t cap = 0u;
        if (detail::read_u64_file(f_cap, cap) && cap > 0u) {
            info.capacity = static_cast<uint32_t>(cap);
        }

        if (info.online && info.allowed) {
            if (info.max_freq_khz > max_freq_seen) max_freq_seen = info.max_freq_khz;
            if (info.capacity > max_cap_seen)      max_cap_seen  = info.capacity;
        }
        topo.cores.push_back(info);
    }

    if (topo.cores.empty()) {
        for (uint32_t c = 0u; c < scan_lim; ++c) {
            if ((topo.allowed_mask & (1ULL << c)) != 0ULL) {
                CpuCoreInfo info{};
                info.cpu_id  = c;
                info.online  = true;
                info.allowed = true;
                topo.cores.push_back(info);
            }
        }
    }

    std::vector<size_t> usable;
    usable.reserve(topo.cores.size());
    for (size_t i = 0u; i < topo.cores.size(); ++i) {
        if (topo.cores[i].online && topo.cores[i].allowed) usable.push_back(i);
    }
    if (usable.empty()) {
        topo.topo_class = TopologyClass::UNKNOWN;
        return topo;
    }

    bool classified_hetero = false;
    if (max_freq_seen > 0u) {

        const uint64_t prime_thresh = (max_freq_seen * 95u) / 100u;
        std::vector<uint32_t> p_list, m_list;
        uint64_t best_perf_khz = 0u;
        for (size_t idx : usable) {
            auto &ci = topo.cores[idx];
            if (ci.max_freq_khz >= prime_thresh) {
                ci.is_prime = true;
                p_list.push_back(ci.cpu_id);
            } else {
                ci.is_prime = false;
                m_list.push_back(ci.cpu_id);
                if (ci.max_freq_khz > best_perf_khz) best_perf_khz = ci.max_freq_khz;
            }
        }
        if (!p_list.empty() && !m_list.empty()) {
            classified_hetero  = true;
            topo.prime_cpus    = std::move(p_list);
            topo.perf_cpus     = std::move(m_list);
            topo.prime_max_khz = max_freq_seen;
            topo.perf_max_khz  = best_perf_khz;
        }
    } else if (max_cap_seen > 0u) {
        const uint32_t cap_thresh = (max_cap_seen * 95u) / 100u;
        std::vector<uint32_t> p_list, m_list;
        for (size_t idx : usable) {
            auto &ci = topo.cores[idx];
            if (ci.capacity >= cap_thresh) {
                ci.is_prime = true;
                p_list.push_back(ci.cpu_id);
            } else {
                ci.is_prime = false;
                m_list.push_back(ci.cpu_id);
            }
        }
        if (!p_list.empty() && !m_list.empty()) {
            classified_hetero = true;
            topo.prime_cpus   = std::move(p_list);
            topo.perf_cpus    = std::move(m_list);
        }
    }

    if (!classified_hetero) {

        const size_t n_u = usable.size();
        const size_t n_p = (n_u >= 4u) ? 2u : 1u;
        const size_t split = (n_u > n_p) ? (n_u - n_p) : 0u;
        for (size_t k = 0u; k < n_u; ++k) {
            auto &ci = topo.cores[usable[k]];
            if (k >= split) {
                ci.is_prime = true;
                topo.prime_cpus.push_back(ci.cpu_id);
            } else {
                ci.is_prime = false;
                topo.perf_cpus.push_back(ci.cpu_id);
            }
        }
        topo.prime_max_khz = max_freq_seen;
        topo.perf_max_khz  = max_freq_seen;
        topo.topo_class    = TopologyClass::HOMOGENEOUS;
    } else if (topo.prime_cpus.size() == 2u && topo.perf_cpus.size() == 6u && topo.prime_max_khz >= 4450000ULL) {
        topo.topo_class = TopologyClass::SM8850_ORYON;
    } else if (topo.prime_cpus.size() == 2u && topo.perf_cpus.size() == 6u && topo.prime_max_khz >= 4000000ULL) {
        topo.topo_class = TopologyClass::SM8750_ORYON;
    } else {
        topo.topo_class = TopologyClass::HETERO_BIG_PERF;
    }

    std::sort(topo.prime_cpus.begin(), topo.prime_cpus.end());
    std::sort(topo.perf_cpus.begin(), topo.perf_cpus.end());
    return topo;
}

inline uint64_t compute_role_mask(const CpuTopology &topo, ThreadRole role,
                                  uint32_t worker_idx = 0u,
                                  uint32_t *primary_cpu_out = nullptr) {
    auto pick_prime = [&](uint32_t idx) -> uint32_t {
        if (!topo.prime_cpus.empty()) return topo.prime_cpus[idx % topo.prime_cpus.size()];
        if (!topo.perf_cpus.empty())  return topo.perf_cpus[idx % topo.perf_cpus.size()];
        return 0u;
    };
    auto pick_perf = [&](uint32_t idx) -> uint32_t {
        if (!topo.perf_cpus.empty())  return topo.perf_cpus[idx % topo.perf_cpus.size()];
        if (!topo.prime_cpus.empty()) return topo.prime_cpus[idx % topo.prime_cpus.size()];
        return 0u;
    };

    uint32_t cpu = 0u;
    uint64_t mask = 0ULL;

    switch (role) {
        case ThreadRole::FASTRPC_MAIN_DISPATCH:

            cpu  = pick_prime(0u);
            mask = (1ULL << cpu);
            break;

        case ThreadRole::BOUNDARY_PRIME:

            cpu  = pick_prime(1u);
            mask = (1ULL << cpu);
            break;

        case ThreadRole::BOUNDARY_POOL_WORKER:

            if (worker_idx < static_cast<uint32_t>(topo.prime_cpus.size())) {
                cpu = pick_prime(worker_idx);
            } else {
                const uint32_t extra = worker_idx - static_cast<uint32_t>(topo.prime_cpus.size());
                const uint32_t nperf = static_cast<uint32_t>(topo.perf_cpus.size());
                if (nperf >= 6u) {

                    cpu = topo.perf_cpus[4u + (extra % 2u)];
                } else {
                    cpu = pick_perf(extra);
                }
            }
            mask = (1ULL << cpu);
            break;

        case ThreadRole::TX_SOCKET:
            cpu  = pick_perf(0u);
            mask = (1ULL << cpu);
            break;

        case ThreadRole::RX_SOCKET:
            cpu  = pick_perf(1u);
            mask = (1ULL << cpu);
            break;

        case ThreadRole::TX_SPSC_CODEC:
            cpu  = pick_perf(2u);
            mask = (1ULL << cpu);
            break;

        case ThreadRole::RX_SPSC_CODEC:
            cpu  = pick_perf(3u);
            mask = (1ULL << cpu);
            break;

        case ThreadRole::VAE_WORKER:
            cpu  = pick_perf(4u + (worker_idx % 2u));
            if (topo.perf_cpus.size() >= 6u && worker_idx == 0u) cpu = topo.perf_cpus[4u];
            mask = (1ULL << cpu);
            break;

        case ThreadRole::ADALN_PRECOMP:
            cpu  = (topo.perf_cpus.size() >= 6u) ? topo.perf_cpus[5u] : pick_perf(5u);
            mask = (1ULL << cpu);
            break;

        case ThreadRole::ADALN_POOL_WORKER:

            if (worker_idx < static_cast<uint32_t>(topo.prime_cpus.size())) {
                cpu = pick_prime(worker_idx);
            } else {
                const uint32_t nperf = static_cast<uint32_t>(topo.perf_cpus.size());
                cpu = (nperf >= 6u) ? topo.perf_cpus[5u - ((worker_idx - 2u) % 2u)] : pick_perf(worker_idx);
            }
            mask = (1ULL << cpu);
            break;

        case ThreadRole::SPSC_RELAY:
            cpu  = (topo.perf_cpus.size() >= 6u) ? topo.perf_cpus[4u + (worker_idx % 2u)] : pick_perf(4u + worker_idx);
            mask = (1ULL << cpu);
            break;

        case ThreadRole::CODEC_TX_POOL_WORKER:

            if (topo.perf_cpus.size() >= 6u) {
                cpu = (worker_idx % 2u == 0u) ? topo.perf_cpus[2u] : topo.perf_cpus[5u];
            } else {
                cpu = pick_perf(2u + worker_idx);
            }
            mask = (1ULL << cpu);
            break;

        case ThreadRole::CODEC_RX_POOL_WORKER:

            if (topo.perf_cpus.size() >= 6u) {
                cpu = (worker_idx % 2u == 0u) ? topo.perf_cpus[3u] : topo.perf_cpus[4u];
            } else {
                cpu = pick_perf(3u + worker_idx);
            }
            mask = (1ULL << cpu);
            break;

        default:
            cpu  = pick_perf(worker_idx);
            mask = (1ULL << cpu);
            break;
    }

    if (primary_cpu_out) *primary_cpu_out = cpu;
    return mask;
}

class AffinityManager {
public:
    static AffinityManager &instance() {
        static AffinityManager mgr;
        return mgr;
    }

    AffinityManager() {
        const char *dis = std::getenv("HF_DISABLE_CPU_AFFINITY");
        if (dis && (std::strcmp(dis, "1") == 0 || std::strcmp(dis, "true") == 0)) {
            disabled_.store(true, std::memory_order_relaxed);
        }
        topo_ = probe_topology();
    }

    explicit AffinityManager(CpuTopology custom_topo, SetAffinityHookFn hook = nullptr)
        : topo_(std::move(custom_topo)), hook_(hook) {}

    const CpuTopology &topology() const { return topo_; }
    bool is_disabled() const { return disabled_.load(std::memory_order_relaxed); }
    void set_disabled(bool v) { disabled_.store(v, std::memory_order_relaxed); }
    void set_affinity_hook(SetAffinityHookFn hook) { hook_ = hook; }

    uint32_t recommended_boundary_threads() const {
        if (topo_.prime_cpus.size() == 2u && topo_.perf_cpus.size() == 6u) {

            return 4u;
        }
        const uint32_t n = topo_.total_usable();
        return std::clamp<uint32_t>(n >= 4u ? 4u : n, 1u, 4u);
    }

    uint32_t recommended_codec_pool_threads() const {
        if (topo_.perf_cpus.size() >= 6u) return 2u;
        return std::clamp<uint32_t>(topo_.total_usable() / 4u, 1u, 2u);
    }

    PinResult pin_current_thread(ThreadRole role, uint32_t worker_idx = 0u,
                                 bool set_name = true) {
        PinResult res{};
        res.role = role;
        if (set_name) {
            detail::os_set_thread_name(role_short_name(role));
        }
        if (disabled_.load(std::memory_order_relaxed) || !topo_.is_valid()) {
            return res;
        }

        uint32_t prim = 0u;
        const uint64_t mask = compute_role_mask(topo_, role, worker_idx, &prim);
        res.attempted   = true;
        res.cpu_mask    = mask;
        res.primary_cpu = prim;
        attempts_.fetch_add(1u, std::memory_order_relaxed);

        int err = 0;
        const int rc = hook_ ? hook_(mask, &err) : detail::os_apply_affinity_mask(mask, &err);
        if (rc == 0) {
            res.applied = true;
            res.err_no  = 0;
            successes_.fetch_add(1u, std::memory_order_relaxed);
        } else {
            res.applied = false;
            res.err_no  = err;
            failures_.fetch_add(1u, std::memory_order_relaxed);
        }
        return res;
    }

    static std::atomic<int> &exp5_affinity_fix_override_slot() {
        static std::atomic<int> ov{-1};
        return ov;
    }

    static void set_exp5_affinity_fix_override(int mode) {
        exp5_affinity_fix_override_slot().store(mode, std::memory_order_release);
    }

    static bool exp5_affinity_fix_enabled() {
        const int ov = exp5_affinity_fix_override_slot().load(std::memory_order_acquire);
        if (ov == 0) return false;
        if (ov == 1) return true;
        const char *e = std::getenv("HF_EXP5_FIX_AFFINITY");
        return !(e && e[0] == '0');
    }

    bool restore_allowed_mask_current_thread(const char *short_name = nullptr) {
        if (short_name && short_name[0]) {
            detail::os_set_thread_name(short_name);
        }
        if (!exp5_affinity_fix_enabled() || disabled_.load(std::memory_order_relaxed) || !topo_.is_valid()) {
            return false;
        }
        return restore_allowed_mask_unconditional_impl();
    }

    bool restore_allowed_mask_unconditional(const char *short_name = nullptr) {
        if (short_name && short_name[0]) {
            detail::os_set_thread_name(short_name);
        }
        if (disabled_.load(std::memory_order_relaxed) || !topo_.is_valid()) {
            return false;
        }
        return restore_allowed_mask_unconditional_impl();
    }

    bool restore_allowed_mask_unconditional_impl() {
        uint64_t mask = topo_.allowed_mask;
        if (mask == 0ULL) {
            for (uint32_t c : topo_.prime_cpus) {
                if (c < 64u) mask |= (1ULL << c);
            }
            for (uint32_t c : topo_.perf_cpus) {
                if (c < 64u) mask |= (1ULL << c);
            }
        }
        if (mask == 0ULL) return false;
        int err = 0;
        const int rc = hook_ ? hook_(mask, &err) : detail::os_apply_affinity_mask(mask, &err);
        return (rc == 0);
    }

    bool verify_zero_contention_layout() const {
        if (topo_.prime_cpus.size() < 2u || topo_.perf_cpus.size() < 6u) return false;
        static constexpr ThreadRole kCoreRoles[8] = {
            ThreadRole::FASTRPC_MAIN_DISPATCH,
            ThreadRole::BOUNDARY_PRIME,
            ThreadRole::TX_SOCKET,
            ThreadRole::RX_SOCKET,
            ThreadRole::TX_SPSC_CODEC,
            ThreadRole::RX_SPSC_CODEC,
            ThreadRole::VAE_WORKER,
            ThreadRole::ADALN_PRECOMP,
        };
        uint64_t union_mask = 0ULL;
        for (ThreadRole r : kCoreRoles) {
            const uint64_t m = compute_role_mask(topo_, r, 0u, nullptr);
            if (m == 0ULL || (union_mask & m) != 0ULL) return false;
            union_mask |= m;
        }
        return true;
    }

    uint32_t pin_attempts()  const { return attempts_.load(std::memory_order_relaxed); }
    uint32_t pin_successes() const { return successes_.load(std::memory_order_relaxed); }
    uint32_t pin_failures()  const { return failures_.load(std::memory_order_relaxed); }

    std::string summary_json() const {
        std::ostringstream oss;
        oss << "{\"topo_class\":\"" << topology_class_name(topo_.topo_class) << "\""
            << ",\"freq_probed\":" << (topo_.freq_probed ? "true" : "false")
            << ",\"disabled\":" << (is_disabled() ? "true" : "false")
            << ",\"prime_max_khz\":" << topo_.prime_max_khz
            << ",\"perf_max_khz\":" << topo_.perf_max_khz
            << ",\"prime_cpus\":[";
        for (size_t i = 0u; i < topo_.prime_cpus.size(); ++i) {
            if (i) oss << ",";
            oss << topo_.prime_cpus[i];
        }
        oss << "],\"perf_cpus\":[";
        for (size_t i = 0u; i < topo_.perf_cpus.size(); ++i) {
            if (i) oss << ",";
            oss << topo_.perf_cpus[i];
        }
        oss << "],\"zero_contention_8role\":" << (verify_zero_contention_layout() ? "true" : "false")
            << ",\"pin_attempts\":" << pin_attempts()
            << ",\"pin_successes\":" << pin_successes()
            << ",\"pin_failures\":" << pin_failures()
            << "}";
        return oss.str();
    }

private:
    CpuTopology           topo_;
    SetAffinityHookFn     hook_ = nullptr;
    std::atomic<bool>     disabled_{false};
    std::atomic<uint32_t> attempts_{0u};
    std::atomic<uint32_t> successes_{0u};
    std::atomic<uint32_t> failures_{0u};
};

inline PinResult pin_this_thread(ThreadRole role, uint32_t worker_idx = 0u) {
    return AffinityManager::instance().pin_current_thread(role, worker_idx, true);
}

inline void set_exp5_affinity_fix_override(int mode) {
    AffinityManager::set_exp5_affinity_fix_override(mode);
}

inline bool exp5_affinity_fix_enabled() {
    return AffinityManager::exp5_affinity_fix_enabled();
}

inline bool restore_allowed_mask(const char *short_name = nullptr) {
    return AffinityManager::instance().restore_allowed_mask_current_thread(short_name);
}

inline bool restore_allowed_mask_unconditional(const char *short_name = nullptr) {
    return AffinityManager::instance().restore_allowed_mask_unconditional(short_name);
}

inline bool set_thread_background_nice(int nice_val = 4) {
#if defined(__linux__) || defined(__ANDROID__)
    const int clamped = std::clamp<int>(nice_val, 1, 19);
    return (::setpriority(PRIO_PROCESS, 0, clamped) == 0);
#else
    (void)nice_val;
    return true;
#endif
}

inline std::atomic<int> &vae_tail_fix_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void set_vae_tail_fix_override(int mode) {
    vae_tail_fix_override_slot().store(mode, std::memory_order_release);
}

inline bool vae_tail_fix_enabled() {
    const int ov = vae_tail_fix_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_VAE_TAIL_FIX");
    return !(e && (e[0] == '0' || e[0] == 'f' || e[0] == 'F'));
}

struct LocalDitWindowHooks {
    using Fn = void (*)() noexcept;
    std::atomic<Fn> on_active_enter{nullptr};
    std::atomic<Fn> on_active_leave{nullptr};
    std::atomic<Fn> on_drain_enter{nullptr};
    std::atomic<Fn> on_drain_leave{nullptr};
};

inline LocalDitWindowHooks &local_dit_window_hooks() {
    static LocalDitWindowHooks h{};
    return h;
}

struct ScopedLocalDitActive {
    ScopedLocalDitActive() noexcept {
        if (auto fn = local_dit_window_hooks().on_active_enter.load(std::memory_order_acquire)) fn();
    }
    ~ScopedLocalDitActive() noexcept {
        if (auto fn = local_dit_window_hooks().on_active_leave.load(std::memory_order_acquire)) fn();
    }
    ScopedLocalDitActive(const ScopedLocalDitActive &) = delete;
    ScopedLocalDitActive &operator=(const ScopedLocalDitActive &) = delete;
};

struct ScopedLocalDitWaitRx {
    ScopedLocalDitWaitRx() noexcept {
        if (auto fn = local_dit_window_hooks().on_drain_enter.load(std::memory_order_acquire)) fn();
    }
    ~ScopedLocalDitWaitRx() noexcept {
        if (auto fn = local_dit_window_hooks().on_drain_leave.load(std::memory_order_acquire)) fn();
    }
    ScopedLocalDitWaitRx(const ScopedLocalDitWaitRx &) = delete;
    ScopedLocalDitWaitRx &operator=(const ScopedLocalDitWaitRx &) = delete;
};

}

using cpu_aff::vae_tail_fix_override_slot;
using cpu_aff::set_vae_tail_fix_override;
using cpu_aff::vae_tail_fix_enabled;

}

#endif
