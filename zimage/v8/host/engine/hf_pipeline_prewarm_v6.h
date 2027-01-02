#ifndef HF_PIPELINE_PREWARM_V6_H
#define HF_PIPELINE_PREWARM_V6_H

#include "hf_wire_v5.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace hf {
namespace prewarm_v6 {

inline std::atomic<int> &prewarm_pipeline_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void set_prewarm_pipeline_override(int mode) {
    prewarm_pipeline_override_slot().store(mode, std::memory_order_release);
}

inline bool prewarm_pipeline_enabled() {
    const int ov = prewarm_pipeline_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *ev = std::getenv("HF_PREWARM_PIPELINE");
    return (ev != nullptr) && (ev[0] == '1' || ev[0] == 't' || ev[0] == 'T' || ev[0] == 'y' || ev[0] == 'Y');
}

enum class PrewarmState : uint32_t {
    IDLE    = 0u,
    RUNNING = 1u,
    DONE    = 2u,
    FAILED  = 3u,
};

inline const char *prewarm_state_name(PrewarmState st) {
    switch (st) {
        case PrewarmState::IDLE:    return "idle";
        case PrewarmState::RUNNING: return "running";
        case PrewarmState::DONE:    return "done";
        case PrewarmState::FAILED:  return "failed";
        default:                    return "idle";
    }
}

struct PrewarmStageMetrics {
    bool     ok               = false;
    uint32_t warmed_vas       = 0u;
    uint64_t pages_touched    = 0u;
    uint32_t ranks_participated = 1u;
    double   cdsp_ms          = 0.0;
    double   mesh_rail0_ms    = 0.0;
    double   mesh_dual_ms     = 0.0;
    double   mesh_ms          = 0.0;
    double   vae_ms           = 0.0;
    double   te_ms            = 0.0;
    double   total_ms         = 0.0;
};

struct PrewarmSnapshot {
    PrewarmState state              = PrewarmState::IDLE;
    bool         prewarm_done       = false;
    uint32_t     run_count          = 0u;
    uint32_t     warmed_vas         = 0u;
    uint64_t     pages_touched      = 0u;
    uint32_t     ranks_participated = 0u;
    double       prewarm_ms         = 0.0;
    double       cdsp_ms            = 0.0;
    double       mesh_ms            = 0.0;
    double       vae_ms             = 0.0;
    double       te_ms              = 0.0;
};

class PrewarmStateMachine {
public:
    using RunFn = std::function<PrewarmStageMetrics(uint32_t seq_id)>;

    PrewarmStateMachine() = default;

    PrewarmSnapshot snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        return snap_;
    }

    bool is_done() const noexcept {
        return done_flag_.load(std::memory_order_acquire);
    }

    double last_prewarm_ms() const noexcept {
        return prewarm_ms_x1000_.load(std::memory_order_acquire) * 1e-3;
    }

    void reset_for_test() {
        std::lock_guard<std::mutex> lk(mu_);
        snap_ = PrewarmSnapshot{};
        in_progress_ = false;
        seq_gen_ = 0u;
        done_flag_.store(false, std::memory_order_release);
        prewarm_ms_x1000_.store(0u, std::memory_order_release);
    }

    PrewarmSnapshot execute(const RunFn &fn, bool force_rerun = false) {
        uint32_t my_seq = 0u;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (in_progress_) {
                const uint32_t active_seq = seq_gen_;
                cv_.wait(lk, [&]() { return !in_progress_ && seq_gen_ >= active_seq; });
                return snap_;
            }
            if (!force_rerun && snap_.prewarm_done && snap_.state == PrewarmState::DONE) {
                return snap_;
            }
            in_progress_ = true;
            my_seq = ++seq_gen_;
            snap_.state = PrewarmState::RUNNING;
        }

        PrewarmStageMetrics m{};
        const auto t0 = std::chrono::steady_clock::now();
        if (fn) {
            m = fn(my_seq);
        }
        const double wall_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        if (m.total_ms <= 0.0) {
            m.total_ms = wall_ms;
        }

        PrewarmSnapshot out{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            snap_.state              = m.ok ? PrewarmState::DONE : PrewarmState::FAILED;
            snap_.prewarm_done       = m.ok;
            snap_.run_count         += 1u;
            snap_.warmed_vas         = m.warmed_vas;
            snap_.pages_touched      = m.pages_touched;
            snap_.ranks_participated = m.ranks_participated;
            snap_.prewarm_ms         = m.total_ms;
            snap_.cdsp_ms            = m.cdsp_ms;
            snap_.mesh_ms            = m.mesh_ms;
            snap_.vae_ms             = m.vae_ms;
            snap_.te_ms              = m.te_ms;
            in_progress_             = false;
            done_flag_.store(m.ok, std::memory_order_release);
            prewarm_ms_x1000_.store(
                static_cast<uint64_t>(std::max(0.0, m.total_ms * 1000.0)),
                std::memory_order_release);
            out = snap_;
        }
        cv_.notify_all();
        return out;
    }

    std::string format_ping_json_fragment() const {
        const PrewarmSnapshot s = snapshot();
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << ",\"prewarm_enabled\":" << (prewarm_pipeline_enabled() ? "true" : "false")
            << ",\"prewarm_done\":" << (s.prewarm_done ? "true" : "false")
            << ",\"prewarm_ms\":" << s.prewarm_ms
            << ",\"prewarm_state\":\"" << prewarm_state_name(s.state) << "\""
            << ",\"prewarm_runs\":" << s.run_count
            << ",\"prewarm_warmed_vas\":" << s.warmed_vas
            << ",\"prewarm_cdsp_ms\":" << s.cdsp_ms
            << ",\"prewarm_mesh_ms\":" << s.mesh_ms
            << ",\"prewarm_vae_ms\":" << s.vae_ms
            << ",\"prewarm_te_ms\":" << s.te_ms;
        return oss.str();
    }

    static std::string format_cmd_reply_json(const PrewarmSnapshot &s, bool already_warm) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "{\"ok\":" << (s.prewarm_done ? "true" : "false")
            << ",\"cmd\":\"PREWARM\""
            << ",\"prewarm_done\":" << (s.prewarm_done ? "true" : "false")
            << ",\"already_warm\":" << (already_warm ? "true" : "false")
            << ",\"state\":\"" << prewarm_state_name(s.state) << "\""
            << ",\"prewarm_ms\":" << s.prewarm_ms
            << ",\"cdsp_ms\":" << s.cdsp_ms
            << ",\"mesh_ms\":" << s.mesh_ms
            << ",\"vae_ms\":" << s.vae_ms
            << ",\"te_ms\":" << s.te_ms
            << ",\"warmed_vas\":" << s.warmed_vas
            << ",\"pages_touched\":" << s.pages_touched
            << ",\"ranks\":" << s.ranks_participated
            << ",\"run_count\":" << s.run_count
            << "}";
        return oss.str();
    }

private:
    mutable std::mutex      mu_;
    std::condition_variable cv_;
    PrewarmSnapshot         snap_{};
    bool                    in_progress_ = false;
    uint32_t                seq_gen_     = 0u;
    std::atomic<bool>       done_flag_{false};
    std::atomic<uint64_t>   prewarm_ms_x1000_{0u};
};

struct LocalRankPrewarmCallbacks {

    std::function<bool(uint32_t &warmed_vas, uint64_t &pages_touched, double &cdsp_ms)> run_cdsp;

    std::function<bool(uint32_t seq_id, uint32_t ring_bytes, double &r0_ms, double &dr_ms)> run_mesh_ring;

    std::function<bool(uint32_t seq_id, double &vae_ms)> run_vae;

    std::function<bool(double &te_ms)> run_te;
};

inline PrewarmAckWire execute_worker_prewarm(uint16_t my_rank,
                                             const PrewarmReqWire &req,
                                             const LocalRankPrewarmCallbacks &cbs) {
    const auto t_all0 = std::chrono::steady_clock::now();
    PrewarmAckWire ack{};
    ack.magic  = 0x5057414Bu;
    ack.seq_id = req.seq_id;
    ack.rank   = my_rank;

    bool ok_cdsp = true, ok_vae = true, ok_te = true, ok_mesh = true;
    uint32_t w_vas = 0u;
    uint64_t p_tch = 0u;
    double cdsp_ms = 0.0, vae_ms = 0.0, te_ms = 0.0, r0_ms = 0.0, dr_ms = 0.0;

    if ((req.flags & 0x1u) != 0u && cbs.run_cdsp) {
        ok_cdsp = cbs.run_cdsp(w_vas, p_tch, cdsp_ms);
    }
    if ((req.flags & 0x8u) != 0u && cbs.run_te) {
        ok_te = cbs.run_te(te_ms);
    }
    if ((req.flags & 0x2u) != 0u && cbs.run_mesh_ring) {
        ok_mesh = cbs.run_mesh_ring(req.seq_id, req.ring_bytes, r0_ms, dr_ms);
    }
    if ((req.flags & 0x4u) != 0u && cbs.run_vae) {
        ok_vae = cbs.run_vae(req.seq_id, vae_ms);
    }

    ack.ok            = (ok_cdsp && ok_mesh && ok_vae && ok_te) ? 1u : 0u;
    ack.warmed_vas    = w_vas;
    ack.touched_bytes = p_tch * 4096ULL;
    ack.cdsp_ms       = cdsp_ms;
    ack.mesh_ms       = r0_ms + dr_ms;
    ack.vae_ms        = vae_ms;
    ack.te_ms         = te_ms;
    ack.total_ms      = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_all0).count();
    return ack;
}

}
}

#endif
