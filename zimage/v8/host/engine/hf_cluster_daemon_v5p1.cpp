#include "hf_cpu_affinity_v5p2.h"
#include "hf_host_hotpath_neon_v5p2.h"
#include "hf_wire_v5.h"
#include "hf_cluster_spec_v5p5.h"
#include "hf_zero_bubble_planner_v5.h"
#include "hf_spsc_ring_v5p1.h"
#include "hf_tcp_transport_v5p1.h"
#include "hf_dit_strip_runner_v5p1.h"
#include "hf_resident_runtime_v5p1.h"
#include "hf_vae_cluster_v5p1.h"
#include "hf_pipeline_prewarm_v6.h"
#include "hf_vae_tile_v6.h"
#include "te_bpe_v81.h"
#include "te_v81_runner_v5.h"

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
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <vector>

#if !defined(_WIN32)
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <signal.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

namespace {

bool file_exists(const std::string &path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

bool ensure_dir(const std::string &dir) {
    if (dir.empty()) return false;
#if !defined(_WIN32)
    std::string cur;
    for (size_t i = 0u; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' && cur.size() > 1u) ::mkdir(cur.c_str(), 0755);
    }
    ::mkdir(cur.c_str(), 0755);
#endif
    return true;
}

bool read_f32_file(const std::string &path, std::vector<float> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    out.resize(static_cast<size_t>(sz) / 4u);
    f.seekg(0);
    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), sz));
}

bool write_bin_file(const std::string &path, const void *data, size_t nbytes) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    return static_cast<bool>(f.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(nbytes)));
}

bool write_bin_file_atomic(const std::string &path, const void *data, size_t nbytes) {
    const std::string tmp_path = path + ".part";
    if (!write_bin_file(tmp_path, data, nbytes)) return false;
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return write_bin_file(path, data, nbytes);
    }
    return true;
}

std::string resolve_shard_path(const std::string &weights_dir, const std::string &filename) {
    const std::string p1 = weights_dir + "/" + filename;
    if (file_exists(p1)) return p1;
    const std::string p2 = weights_dir + "/shards/" + filename;
    if (file_exists(p2)) return p2;
    return p1;
}

uint32_t count_csv_tokens(const std::string &csv) {
    if (csv.empty()) return 0u;
    uint32_t cnt = 1u;
    for (char ch : csv) {
        if (ch == ',') ++cnt;
    }
    return cnt;
}

bool parse_peers_csv_n(const std::string &csv, uint16_t expected_ranks,
                       std::vector<hf::TcpPeerEndpoint> &out, bool allow_optional = false) {
    if (csv.empty()) {
        out.clear();
        return false;
    }
    return hf::parse_peers_csv_n(csv, static_cast<uint32_t>(expected_ranks), out, allow_optional);
}

struct UnifiedClusterCuts {
    uint16_t                                        world_size   = 4u;
    std::array<uint32_t, hf::kClusterMaxRanks - 1u> cuts         = {
        9u, 19u, 26u, 34u, 34u, 34u, 34u, 34u, 34u, 34u, 34u, 34u, 34u, 34u, 34u
    };
    uint32_t                                        total_blocks = 34u;

    uint16_t num_cuts() const { return (world_size > 1u) ? static_cast<uint16_t>(world_size - 1u) : 0u; }
    uint16_t final_rank() const { return (world_size > 0u) ? static_cast<uint16_t>(world_size - 1u) : 0u; }

    bool valid() const {
        if (world_size < hf::kClusterMinRanks || world_size > hf::kClusterMaxRanks) return false;
        if (total_blocks < static_cast<uint32_t>(world_size)) return false;
        const uint16_t nc = num_cuts();
        uint32_t prev = 0u;
        for (uint16_t i = 0u; i < nc; ++i) {
            if (cuts[i] <= prev || cuts[i] >= total_blocks) return false;
            prev = cuts[i];
        }
        return true;
    }

    uint32_t rank_begin(uint32_t rank) const {
        if (rank == 0u) return 0u;
        if (rank < static_cast<uint32_t>(world_size)) return cuts[rank - 1u];
        return total_blocks;
    }

    uint32_t rank_end(uint32_t rank) const {
        if (rank + 1u < static_cast<uint32_t>(world_size)) return cuts[rank];
        if (rank + 1u == static_cast<uint32_t>(world_size)) return total_blocks;
        return total_blocks;
    }

    hf::ClusterSpec to_cluster_spec(uint16_t hub_rank, int hub_rank2, uint16_t te_rank) const {
        hf::ClusterSpec s{};
        s.world_size   = world_size;
        s.hub_rank     = hub_rank;
        s.hub_rank2    = hub_rank2;
        s.te_rank      = te_rank;
        s.total_blocks = total_blocks;
        s.cuts         = cuts;
        return s;
    }

    hf::ClusterCuts to_cluster_cuts_4p() const {
        hf::ClusterCuts c{};
        c.total_blocks = total_blocks;
        c.world_size   = world_size;
        c.cuts_ext.fill(total_blocks);
        for (uint32_t i = 0u; i < cuts.size(); ++i) {
            c.set_cut(i, cuts[i]);
        }
        return c;
    }

    std::string format_json_array() const {
        std::ostringstream oss;
        oss << "[";
        const uint16_t nc = num_cuts();
        for (uint16_t i = 0u; i < nc; ++i) {
            if (i) oss << ",";
            oss << cuts[i];
        }
        oss << "]";
        return oss.str();
    }

    bool same_cuts(const UnifiedClusterCuts &o) const {
        if (world_size != o.world_size) return false;
        const uint16_t nc = num_cuts();
        for (uint16_t i = 0u; i < nc; ++i) {
            if (cuts[i] != o.cuts[i]) return false;
        }
        return true;
    }
};

bool parse_unified_cuts_csv(const std::string &csv, uint16_t world_size,
                            UnifiedClusterCuts &out, uint32_t total_blocks = 34u) {
    if (world_size < hf::kClusterMinRanks || world_size > hf::kClusterMaxRanks) return false;
    std::array<uint32_t, hf::kClusterMaxRanks - 1u> parsed{};
    if (!hf::parse_cluster_cuts_csv(csv, world_size, parsed, total_blocks)) return false;
    out = UnifiedClusterCuts{};
    out.world_size   = world_size;
    out.total_blocks = total_blocks;
    out.cuts         = parsed;
    return out.valid();
}

UnifiedClusterCuts default_cuts_for(uint16_t world_size, uint16_t hub_rank,
                                    hf::zb::ModelWeightProfile model,
                                    hf::zb::ThermalState thermal,
                                    bool explicit_thermal_profile) {
    UnifiedClusterCuts u{};
    u.world_size   = world_size;
    u.total_blocks = 34u;
    u.cuts.fill(34u);
    if (world_size == 5u) {

        const std::array<uint32_t, 4> c5 = (thermal == hf::zb::ThermalState::WARM)
            ? std::array<uint32_t, 4>{8u, 16u, 21u, 29u}
            : std::array<uint32_t, 4>{8u, 16u, 22u, 29u};
        for (size_t i = 0u; i < c5.size(); ++i) u.cuts[i] = c5[i];
        return u;
    }
    if (world_size != 4u) {
        const auto cs = hf::ClusterSpec::make_dynamic(
            world_size, hub_rank, -1, -1, (thermal == hf::zb::ThermalState::WARM), 34u);
        u.cuts = cs.cuts;
        return u;
    }
    if (!explicit_thermal_profile) {
        const std::array<uint32_t, 3> c4 = (hub_rank == 1u)
            ? std::array<uint32_t, 3>{10u, 20u, 28u}
            : std::array<uint32_t, 3>{12u, 20u, 28u};
        for (size_t i = 0u; i < c4.size(); ++i) u.cuts[i] = c4[i];
        return u;
    }
    if (model == hf::zb::ModelWeightProfile::PROD_V2P1_HQ) {
        const std::array<uint32_t, 3> c4 = (thermal == hf::zb::ThermalState::WARM)
            ? std::array<uint32_t, 3>{8u, 18u, 27u}
            : std::array<uint32_t, 3>{8u, 18u, 25u};
        for (size_t i = 0u; i < c4.size(); ++i) u.cuts[i] = c4[i];
    } else {
        const std::array<uint32_t, 3> c4 = (thermal == hf::zb::ThermalState::WARM)
            ? std::array<uint32_t, 3>{10u, 19u, 27u}
            : std::array<uint32_t, 3>{9u, 19u, 26u};
        for (size_t i = 0u; i < c4.size(); ++i) u.cuts[i] = c4[i];
    }
    return u;
}

bool parse_dual_hub_csv(const std::string &csv, uint16_t &h1_out, int &h2_out) {
    const size_t comma = csv.find(',');
    if (comma == std::string::npos) return false;
    const std::string s1 = csv.substr(0u, comma);
    const std::string s2 = csv.substr(comma + 1u);
    if (s1.empty() || s2.empty() || s2.find(',') != std::string::npos) return false;
    char *e1 = nullptr;
    char *e2 = nullptr;
    const long v1 = std::strtol(s1.c_str(), &e1, 10);
    const long v2 = std::strtol(s2.c_str(), &e2, 10);
    if (e1 == nullptr || *e1 != '\0' || e2 == nullptr || *e2 != '\0') return false;
    if (v1 < 0 || v2 < 0 || v1 == v2) return false;
    h1_out = static_cast<uint16_t>(v1);
    h2_out = static_cast<int>(v2);
    return true;
}

struct DualV81TopologyReport {
    uint16_t world_size            = 4u;
    uint16_t hub_rank              = 1u;
    int      hub_rank2             = -1;
    bool     dual_v81_active       = false;
    bool     ring_1hop_active      = false;
    uint32_t forward_hops_total    = 3u;
    uint32_t forward_direct_1hop   = 2u;
    uint32_t forward_2hop_relayed  = 1u;
    double   forward_1hop_pct      = 66.6667;
    bool     zero_forward_relay    = false;
    bool     return_hop_eth0_only  = true;
    std::array<uint8_t, hf::kClusterMaxRanks - 1u> hop_is_direct{};
    std::array<int, hf::kClusterMaxRanks - 1u>     hop_hub_owner{};
};

DualV81TopologyReport analyze_dual_v81_topology(uint16_t world_size, uint16_t hub_rank, int hub_rank2,
                                                bool ring_1hop = false) {
    DualV81TopologyReport rep{};
    rep.world_size         = world_size;
    rep.hub_rank           = hub_rank;
    rep.hub_rank2          = (world_size == 5u && hub_rank2 >= 0 && hub_rank2 < 5 &&
                              static_cast<uint16_t>(hub_rank2) != hub_rank)
                                 ? hub_rank2 : -1;
    rep.dual_v81_active    = (rep.hub_rank2 >= 0);
    rep.ring_1hop_active   = ring_1hop || (world_size >= 6u);
    rep.forward_hops_total = static_cast<uint32_t>(world_size - 1u);
    rep.forward_direct_1hop  = 0u;
    rep.forward_2hop_relayed = 0u;
    rep.hop_is_direct.fill(0u);
    rep.hop_hub_owner.fill(-1);

    auto is_hub = [&](uint32_t r) -> bool {
        return (r == static_cast<uint32_t>(rep.hub_rank)) ||
               (rep.hub_rank2 >= 0 && r == static_cast<uint32_t>(rep.hub_rank2));
    };

    for (uint32_t h = 0u; h < rep.forward_hops_total && h < (hf::kClusterMaxRanks - 1u); ++h) {
        const uint32_t src = h;
        const uint32_t dst = h + 1u;
        if (rep.ring_1hop_active || is_hub(src) || is_hub(dst)) {
            rep.hop_is_direct[h] = 1u;
            rep.hop_hub_owner[h] = rep.ring_1hop_active
                ? static_cast<int>(dst)
                : (is_hub(dst) ? static_cast<int>(dst) : static_cast<int>(src));
            ++rep.forward_direct_1hop;
        } else {
            rep.hop_is_direct[h] = 0u;
            rep.hop_hub_owner[h] = static_cast<int>(rep.hub_rank);
            ++rep.forward_2hop_relayed;
        }
    }
    rep.forward_1hop_pct   = (rep.forward_hops_total > 0u)
                                 ? (100.0 * static_cast<double>(rep.forward_direct_1hop) /
                                    static_cast<double>(rep.forward_hops_total))
                                 : 0.0;
    rep.zero_forward_relay = (rep.forward_2hop_relayed == 0u);
    rep.return_hop_eth0_only = true;
    return rep;
}

struct Vae5StripPlan {
    int                                      H_lat        = 0;
    int                                      W_lat        = 0;
    int                                      eff_ov_lat   = 8;
    std::array<hf::zb::VaeBalancedStrip, 5>  strips{};
    int                                      max_strip_px = 0;
    int                                      max_core_px  = 0;
    bool                                     valid        = false;
};

Vae5StripPlan plan_vae_5strips_balanced(int H_lat, int W_lat, int req_ov_lat = 8,
                                        int hub_rank = 1, int hub_rank2 = 3) {
    Vae5StripPlan plan{};
    plan.H_lat = H_lat;
    plan.W_lat = W_lat;
    if (H_lat < 10 || W_lat < 2 || (H_lat & 1) != 0 || (W_lat & 1) != 0 || H_lat * W_lat > 16384) {
        return plan;
    }
    int ov = std::max(0, req_ov_lat) & ~1;
    if (ov > (H_lat / 2)) ov = (H_lat / 2) & ~1;
    plan.eff_ov_lat = ov;

    const int total_pairs = H_lat / 2;
    const int base_pairs  = total_pairs / 5;
    int rem_pairs         = total_pairs % 5;
    std::array<int, 5> core_h = {
        base_pairs * 2, base_pairs * 2, base_pairs * 2, base_pairs * 2, base_pairs * 2
    };

    const int h1 = (hub_rank >= 0 && hub_rank < 5) ? hub_rank : 1;
    const int h2 = (hub_rank2 >= 0 && hub_rank2 < 5 && hub_rank2 != h1) ? hub_rank2 : ((h1 == 3) ? 1 : 3);
    std::array<int, 5> order{};
    order[0] = h1;
    order[1] = h2;
    int oi = 2;
    for (int r = 0; r < 5; ++r) {
        if (r != h1 && r != h2) order[static_cast<size_t>(oi++)] = r;
    }
    for (int i = 0; i < 5 && rem_pairs > 0; ++i) {
        core_h[static_cast<size_t>(order[static_cast<size_t>(i)])] += 2;
        --rem_pairs;
    }

    int cur = 0;
    int max_sp = 0;
    int max_cp = 0;
    bool ok = true;
    for (int r = 0; r < 5; ++r) {
        const int ch   = core_h[static_cast<size_t>(r)];
        const int next = cur + ch;
        const int y0   = std::max(0, cur - ov);
        const int y1   = std::min(H_lat, next + ov);
        const int hs   = y1 - y0;
        const int cy0  = cur - y0;
        const int cy1  = next - y0;
        plan.strips[static_cast<size_t>(r)] = hf::zb::VaeBalancedStrip{y0, y1, cy0, cy1, ch};
        cur = next;

        const int sp = hs * W_lat;
        const int cp = ch * W_lat;
        if (sp > max_sp) max_sp = sp;
        if (cp > max_cp) max_cp = cp;
        if (ch <= 0 || (ch & 1) != 0 || hs <= 0 || (hs & 1) != 0) ok = false;
        if (y0 < 0 || y1 > H_lat || cy0 < 0 || cy0 >= cy1 || cy1 > hs) ok = false;
        if (sp > 6144 || cp > 6144) ok = false;
    }
    if (cur != H_lat) ok = false;
    plan.max_strip_px = max_sp;
    plan.max_core_px  = max_cp;
    plan.valid        = ok;
    return plan;
}

hf::CdspVaBudget estimate_unified_1k_va_budget(uint32_t rank, const UnifiedClusterCuts &ucuts,
                                               uint32_t te_rank,
                                               hf::zb::ModelWeightProfile model,
                                               bool resident_te = true) {
    hf::CdspVaBudget b{};
    b.rank = rank;
    const bool is_hq = (model == hf::zb::ModelWeightProfile::PROD_V2P1_HQ) ||
                       (model == hf::zb::ModelWeightProfile::PROD_V2P1_HQ_CR_HOST);
    const auto &tbl = is_hq ? hf::zb::kProdV2p1HqBlockWeightMib
                            : hf::zb::kProdV2SafeBlockWeightMib;
    const bool cr_host = hf::default_cr_host_cpu();
    const uint32_t b0 = ucuts.rank_begin(rank);
    const uint32_t b1 = std::min<uint32_t>(ucuts.rank_end(rank), 34u);
    double w_mib = 0.0;
    for (uint32_t i = b0; i < b1; ++i) {
        if (cr_host && i < 2u) continue;
        w_mib += tbl[i];
    }
    b.dit_weights_bytes      = static_cast<uint64_t>(std::llround(w_mib * 1048576.0));
    b.dit_workspace_bytes    = 554979328ULL;
    b.te_stream_pool_bytes   = (rank == te_rank && resident_te) ? (193ULL * 1024ULL * 1024ULL) : 0ULL;
    b.vae_cdsp_bytes         = 0ULL;
    b.fastrpc_overhead_bytes = 32ULL * 1024ULL * 1024ULL;
    return b;
}

bool decode_base64(const std::string &in, std::string &out) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((in.size() * 3u) / 4u + 1u);
    uint32_t acc = 0u;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int8_t v = kDec[c];
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

bool decode_hex(const std::string &in, std::string &out) {
    if ((in.size() & 1u) != 0u) return false;
    out.clear();
    out.reserve(in.size() / 2u);
    auto nibble = [](char ch) -> int {
        if (ch >= '0' && ch <= '9') return ch - '0';
        if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
        if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
        return -1;
    };
    for (size_t i = 0u; i < in.size(); i += 2u) {
        const int hi = nibble(in[i]);
        const int lo = nibble(in[i + 1u]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    return true;
}

struct PrefetchTeCmd {
    std::string prompt;
    std::string prompt_file;
    bool        sync_wait = false;
    bool        valid     = false;
};

PrefetchTeCmd parse_prefetch_te_cmd(const std::string &line) {
    PrefetchTeCmd res{};
    if (line.rfind("PREFETCH_TE", 0u) != 0u) return res;
    size_t pos = 11u;
    if (pos < line.size() && line[pos] != ' ' && line[pos] != '\t') return res;
    while (pos < line.size()) {
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos >= line.size()) break;
        if (line.compare(pos, 7u, "prompt=") == 0) {
            res.prompt = line.substr(pos + 7u);
            while (!res.prompt.empty() && (res.prompt.back() == '\r' || res.prompt.back() == '\n')) {
                res.prompt.pop_back();
            }
            res.valid = !res.prompt.empty();
            return res;
        }
        size_t sp = line.find_first_of(" \t", pos);
        if (sp == std::string::npos) sp = line.size();
        const std::string tok = line.substr(pos, sp - pos);
        const size_t eq = tok.find('=');
        if (eq != std::string::npos) {
            const std::string k = tok.substr(0u, eq);
            const std::string v = tok.substr(eq + 1u);
            if (k == "sync") {
                res.sync_wait = (v == "1" || v == "true");
            } else if (k == "prompt_file") {
                res.prompt_file = v;
                res.valid = !v.empty();
            } else if (k == "prompt_b64") {
                std::string dec;
                if (decode_base64(v, dec) && !dec.empty()) {
                    res.prompt = std::move(dec);
                    res.valid = true;
                } else {
                    res.valid = false;
                    return res;
                }
            } else if (k == "prompt_hex") {
                std::string dec;
                if (decode_hex(v, dec) && !dec.empty()) {
                    res.prompt = std::move(dec);
                    res.valid = true;
                } else {
                    res.valid = false;
                    return res;
                }
            }
        }
        pos = sp;
    }
    return res;
}

struct RankThermalSnapshot {
    uint32_t    rank                     = 0u;
    uint32_t    blocks_executed          = 0u;
    double      dit_compute_ms           = 0.0;
    double      ms_per_block             = 0.0;
    double      cold_baseline_ms_per_blk = 0.0;
    double      thermal_slowdown_pct     = 0.0;
    double      compute_share_pct        = 0.0;
    uint32_t    alert_severity           = 0u;
    const char *alert_label              = "OK";
};

struct ClusterThermalReport {
    uint16_t                                            world_size              = 4u;
    uint32_t                                            w_lat                   = 128u;
    uint32_t                                            h_lat                   = 128u;
    std::array<RankThermalSnapshot, hf::kClusterMaxRanks> ranks{};
    double                             cluster_imbalance_pct   = 0.0;
    uint32_t                           bottleneck_rank         = 0u;
    uint32_t                           worst_severity          = 0u;
    const char                        *alert_level             = "OK";
    std::vector<uint32_t>              alert_ranks;
    hf::zb::ThermalState               recommended_thermal     = hf::zb::ThermalState::COLD;
    UnifiedClusterCuts                 recommended_cuts{};
    bool                               rebalance_suggested     = false;
    bool                               has_data                = false;
};

class ClusterThermalTracker {
public:
    static const char *severity_label(uint32_t sev) {
        switch (sev) {
            case 3u: return "SEVERE";
            case 2u: return "THROTTLED";
            case 1u: return "WARM";
            default: return "OK";
        }
    }

    static uint32_t classify_slowdown(double slowdown_pct) {
        if (slowdown_pct >= 40.0) return 3u;
        if (slowdown_pct >= 22.0) return 2u;
        if (slowdown_pct >= 10.0) return 1u;
        return 0u;
    }

    ClusterThermalReport update(uint16_t world_size, uint16_t hub_rank,
                                const UnifiedClusterCuts &active_cuts,
                                hf::zb::ModelWeightProfile model,
                                uint32_t w_lat, uint32_t h_lat,
                                const double *rank_compute_ms,
                                const uint32_t *rank_blocks_exec) {
        std::lock_guard<std::mutex> lk(mu_);
        ClusterThermalReport rep{};
        rep.world_size = world_size;
        rep.w_lat      = w_lat;
        rep.h_lat      = h_lat;
        rep.has_data   = true;

        double sum_c = 0.0;
        double max_c = 0.0;
        uint32_t bn_r = 0u;
        for (uint32_t r = 0u; r < static_cast<uint32_t>(world_size) && r < hf::kClusterMaxRanks; ++r) {
            const double c = rank_compute_ms[r];
            sum_c += c;
            if (c > max_c) {
                max_c = c;
                bn_r = r;
            }
        }
        const double avg_c = (world_size > 0u) ? (sum_c / static_cast<double>(world_size)) : 0.0;
        rep.cluster_imbalance_pct = (avg_c > 1e-6) ? std::max(0.0, ((max_c / avg_c) - 1.0) * 100.0) : 0.0;
        rep.bottleneck_rank       = bn_r;

        for (uint32_t r = 0u; r < static_cast<uint32_t>(world_size) && r < hf::kClusterMaxRanks; ++r) {
            auto &rs = rep.ranks[r];
            rs.rank            = r;
            rs.blocks_executed = rank_blocks_exec[r];
            rs.dit_compute_ms  = rank_compute_ms[r];
            rs.ms_per_block    = (rs.blocks_executed > 0u)
                                     ? (rs.dit_compute_ms / static_cast<double>(rs.blocks_executed))
                                     : 0.0;
            rs.compute_share_pct = (sum_c > 1e-6) ? (100.0 * rs.dit_compute_ms / sum_c) : 0.0;

            const uint64_t key = (static_cast<uint64_t>(r) << 32) |
                                 (static_cast<uint64_t>(w_lat & 0xFFFFu) << 16) |
                                 static_cast<uint64_t>(h_lat & 0xFFFFu);
            if (rs.ms_per_block > 1e-4) {
                auto it = cold_base_ms_per_blk_.find(key);
                if (it == cold_base_ms_per_blk_.end() || rs.ms_per_block < it->second) {
                    cold_base_ms_per_blk_[key] = rs.ms_per_block;
                }
                rs.cold_baseline_ms_per_blk = cold_base_ms_per_blk_[key];
                rs.thermal_slowdown_pct = (rs.cold_baseline_ms_per_blk > 1e-6)
                                              ? std::max(0.0, ((rs.ms_per_block / rs.cold_baseline_ms_per_blk) - 1.0) * 100.0)
                                              : 0.0;
            }
            rs.alert_severity = classify_slowdown(rs.thermal_slowdown_pct);
            rs.alert_label    = severity_label(rs.alert_severity);
            if (rs.alert_severity > rep.worst_severity) rep.worst_severity = rs.alert_severity;
            if (rs.alert_severity > 0u) rep.alert_ranks.push_back(r);
        }

        rep.alert_level = severity_label(rep.worst_severity);
        const bool want_warm = (rep.worst_severity >= 1u) || (rep.cluster_imbalance_pct > 15.0);
        rep.recommended_thermal = want_warm ? hf::zb::ThermalState::WARM : hf::zb::ThermalState::COLD;
        rep.recommended_cuts = default_cuts_for(world_size, hub_rank, model, rep.recommended_thermal, true);
        rep.rebalance_suggested = want_warm && (!rep.recommended_cuts.same_cuts(active_cuts));
        last_ = rep;
        return rep;
    }

    ClusterThermalReport last_snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_;
    }

    std::string format_status_json() const {
        const auto s = last_snapshot();
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(4);
        oss << "{\"ok\":true,\"has_data\":" << (s.has_data ? "true" : "false")
            << ",\"world_size\":" << s.world_size
            << ",\"w_lat\":" << s.w_lat
            << ",\"h_lat\":" << s.h_lat
            << ",\"thermal_alert_level\":\"" << s.alert_level << "\""
            << ",\"bottleneck_rank\":" << s.bottleneck_rank
            << ",\"cluster_imbalance_pct\":" << s.cluster_imbalance_pct
            << ",\"recommended_thermal_profile\":\"" << hf::zb::thermal_state_name(s.recommended_thermal) << "\""
            << ",\"recommended_cuts\":" << s.recommended_cuts.format_json_array()
            << ",\"rebalance_suggested\":" << (s.rebalance_suggested ? "true" : "false")
            << ",\"thermal_alert_ranks\":[";
        for (size_t i = 0u; i < s.alert_ranks.size(); ++i) {
            if (i) oss << ",";
            oss << s.alert_ranks[i];
        }
        oss << "],\"ranks\":[";
        for (uint32_t r = 0u; r < static_cast<uint32_t>(s.world_size) && r < hf::kClusterMaxRanks; ++r) {
            const auto &rs = s.ranks[r];
            if (r) oss << ",";
            oss << "{\"rank\":" << rs.rank
                << ",\"blocks_executed\":" << rs.blocks_executed
                << ",\"dit_compute_ms\":" << rs.dit_compute_ms
                << ",\"ms_per_block\":" << rs.ms_per_block
                << ",\"cold_baseline_ms_per_block\":" << rs.cold_baseline_ms_per_blk
                << ",\"thermal_slowdown_pct\":" << rs.thermal_slowdown_pct
                << ",\"compute_share_pct\":" << rs.compute_share_pct
                << ",\"thermal_alert\":\"" << rs.alert_label << "\""
                << "}";
        }
        oss << "]}";
        return oss.str();
    }

private:
    mutable std::mutex         mu_;
    std::map<uint64_t, double> cold_base_ms_per_blk_;
    ClusterThermalReport       last_{};
};

namespace spd09_bridge {

template <typename T, typename = void>
struct has_c3_member : std::false_type {};
template <typename T>
struct has_c3_member<T, std::void_t<decltype(std::declval<T &>().c3)>> : std::true_type {};

template <typename T, typename = void>
struct has_world_size_member : std::false_type {};
template <typename T>
struct has_world_size_member<T, std::void_t<decltype(std::declval<T &>().world_size)>> : std::true_type {};

template <typename T, typename = void>
struct has_hub_rank2_member : std::false_type {};
template <typename T>
struct has_hub_rank2_member<T, std::void_t<decltype(std::declval<T &>().hub_rank2)>> : std::true_type {};

template <typename T, typename = void>
struct has_kmax_ranks : std::false_type {};
template <typename T>
struct has_kmax_ranks<T, std::void_t<decltype(T::kMaxRanks)>> : std::true_type {};

#if !defined(_WIN32)
template <typename MeshT>
inline constexpr uint32_t compiled_mesh_max_ranks_impl() {
    if constexpr (has_kmax_ranks<MeshT>::value) {
        return static_cast<uint32_t>(MeshT::kMaxRanks);
    } else {
        return static_cast<uint32_t>(MeshT::kNumRanks);
    }
}
inline constexpr uint32_t compiled_mesh_max_ranks() {
    return compiled_mesh_max_ranks_impl<hf::HfDualRailTcpMesh>();
}
#else
inline constexpr uint32_t compiled_mesh_max_ranks() { return 4u; }
#endif

inline constexpr bool header_supports_5phone_runtime() {
    return (compiled_mesh_max_ranks() >= 5u) &&
           has_c3_member<hf::ClusterCuts>::value &&
           has_world_size_member<hf::ResidentClusterContext>::value;
}

template <typename CutsT>
inline void apply_cuts_ext_impl(CutsT &cuts, const UnifiedClusterCuts &ucuts) {
    if constexpr (has_c3_member<CutsT>::value) {
        cuts.c3 = ucuts.cuts[3];
    }
    if constexpr (has_world_size_member<CutsT>::value) {
        cuts.world_size = ucuts.world_size;
    }
    (void)cuts;
    (void)ucuts;
}

template <typename CtxT>
inline void apply_ctx_ext_impl(CtxT &ctx, const UnifiedClusterCuts &ucuts, int hub_rank2) {
    if constexpr (has_world_size_member<CtxT>::value) {
        ctx.world_size = ucuts.world_size;
    }
    if constexpr (has_hub_rank2_member<CtxT>::value) {
        ctx.hub_rank2 = hub_rank2;
    }
    (void)ctx;
    (void)ucuts;
    (void)hub_rank2;
}

inline void apply_unified_cuts_to_ctx(hf::ResidentClusterContext &ctx,
                                      const UnifiedClusterCuts &ucuts,
                                      int hub_rank2) {
    ctx.cuts.total_blocks = ucuts.total_blocks;
    ctx.cuts.cuts_ext.fill(ucuts.total_blocks);
    for (uint32_t i = 0u; i < ucuts.cuts.size(); ++i) {
        ctx.cuts.set_cut(i, ucuts.cuts[i]);
    }
    apply_cuts_ext_impl(ctx.cuts, ucuts);
    apply_ctx_ext_impl(ctx, ucuts, hub_rank2);
}

template <typename T, typename = void>
struct has_set_secondary_hub : std::false_type {};
template <typename T>
struct has_set_secondary_hub<
    T, std::void_t<decltype(std::declval<T &>().set_secondary_hub_rank(std::declval<int>()))>>
    : std::true_type {};

template <typename MeshT>
inline void set_secondary_hub_if_supported(MeshT &mesh, int hub_rank2) {
    if constexpr (has_set_secondary_hub<MeshT>::value) {
        mesh.set_secondary_hub_rank(hub_rank2);
    } else {
        (void)mesh;
        (void)hub_rank2;
    }
}

inline hf::RankTelemetryWire get_outcome_tel(const hf::JobRunOutcome &out, uint32_t r) {
    if (r < out.all_tels.size()) return out.all_tels[r];
    hf::RankTelemetryWire empty{};
    empty.rank = r;
    return empty;
}

}

std::vector<float> make_deterministic_noise(uint32_t seed, uint32_t img_idx, size_t elems) {
    std::vector<float> v(elems);
    std::mt19937 rng(seed + img_idx * 7919u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float &x : v) x = nd(rng);
    return v;
}

void generate_deterministic_noises_parallel(uint32_t seed, uint32_t total_imgs, size_t elems,
                                            bool skip_img0,
                                            std::vector<std::vector<float>> &out) {
    if (out.size() < total_imgs) out.resize(total_imgs);
    std::vector<uint32_t> todo;
    todo.reserve(total_imgs);
    for (uint32_t img = 0u; img < total_imgs; ++img) {
        if (img == 0u && skip_img0) continue;
        todo.push_back(img);
    }
    if (todo.empty()) return;
    if (todo.size() == 1u || elems < 4096u) {
        for (uint32_t img : todo) out[img] = make_deterministic_noise(seed, img, elems);
        return;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const uint32_t max_w = std::min<uint32_t>(4u, std::max<uint32_t>(1u, hw > 0u ? hw : 4u));
    const uint32_t nth = std::min<uint32_t>(max_w, static_cast<uint32_t>(todo.size()));
    std::vector<std::thread> workers;
    workers.reserve(nth > 1u ? (nth - 1u) : 0u);
    auto run_range = [&](uint32_t tid) {
        for (size_t k = tid; k < todo.size(); k += nth) {
            const uint32_t img = todo[k];
            out[img] = make_deterministic_noise(seed, img, elems);
        }
    };
    for (uint32_t tid = 1u; tid < nth; ++tid) {
        workers.emplace_back(run_range, tid);
    }
    run_range(0u);
    for (auto &w : workers) {
        if (w.joinable()) w.join();
    }
}

class AsyncFileDumpQueue {
public:
    AsyncFileDumpQueue() = default;
    ~AsyncFileDumpQueue() { flush_and_stop(); }

    AsyncFileDumpQueue(const AsyncFileDumpQueue &) = delete;
    AsyncFileDumpQueue &operator=(const AsyncFileDumpQueue &) = delete;

    void start() {
        std::lock_guard<std::mutex> lk(mu_);
        if (started_) return;
        stop_ = false;
        started_ = true;
        worker_ = std::thread([this]() { worker_loop(); });
    }

    void enqueue_f32(std::string path, std::vector<float> data) {
        if (data.empty()) return;
        Item it{};
        it.path   = std::move(path);
        it.f32    = std::move(data);
        it.nbytes = it.f32.size() * sizeof(float);
        push_item(std::move(it));
    }

    void enqueue_text(std::string path, std::string text) {
        if (path.empty() || text.empty()) return;
        Item it{};
        it.path   = std::move(path);
        it.bytes.assign(text.begin(), text.end());
        it.nbytes = it.bytes.size();
        push_item(std::move(it));
    }

    void enqueue_deferred_free(std::vector<std::vector<float>> &&vecs) {
        if (vecs.empty()) return;
        Item it{};
        it.drop_vecs = std::move(vecs);
        it.nbytes    = 0u;
        dropped_batches_.fetch_add(1u, std::memory_order_relaxed);
        push_item(std::move(it));
    }

    void enqueue_deferred_free_vec(std::vector<float> &&vec) {
        if (vec.empty()) return;
        Item it{};
        it.f32    = std::move(vec);
        it.nbytes = 0u;
        dropped_batches_.fetch_add(1u, std::memory_order_relaxed);
        push_item(std::move(it));
    }

    uint64_t files_written() const { return files_written_.load(std::memory_order_relaxed); }
    uint64_t deferred_frees() const { return dropped_batches_.load(std::memory_order_relaxed); }

    void flush_and_stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stop_ = true;
        }
        cv_in_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mu_);
        started_ = false;
        queued_bytes_ = 0u;
    }

private:
    static constexpr size_t kMaxQueuedBytes = 256u * 1024u * 1024u;

    struct Item {
        std::string                     path;
        std::vector<float>              f32;
        std::vector<uint8_t>            bytes;
        std::vector<std::vector<float>> drop_vecs;
        size_t                          nbytes = 0u;
    };

    void push_item(Item &&it) {
        std::unique_lock<std::mutex> lk(mu_);
        if (!started_) {

            lk.unlock();
            write_item(it);
            return;
        }
        if (it.nbytes > 0u) {
            cv_space_.wait(lk, [&]() { return stop_ || (queued_bytes_ < kMaxQueuedBytes); });
            if (stop_) return;
            queued_bytes_ += it.nbytes;
        }
        q_.push_back(std::move(it));
        cv_in_.notify_one();
    }

    static bool write_item(const Item &it) {
        if (it.path.empty()) return false;
        if (!it.f32.empty()) {
            return write_bin_file_atomic(it.path, it.f32.data(), it.f32.size() * sizeof(float));
        } else if (!it.bytes.empty()) {
            return write_bin_file_atomic(it.path, it.bytes.data(), it.bytes.size());
        }
        return false;
    }

    void worker_loop() {
        for (;;) {
            Item it{};
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_in_.wait(lk, [&]() { return stop_ || !q_.empty(); });
                if (stop_ && q_.empty()) return;
                it = std::move(q_.front());
                q_.pop_front();
                if (queued_bytes_ >= it.nbytes) queued_bytes_ -= it.nbytes;
                else queued_bytes_ = 0u;
            }
            cv_space_.notify_all();
            if (write_item(it)) {
                files_written_.fetch_add(1u, std::memory_order_relaxed);
            }

        }
    }

    std::mutex              mu_;
    std::condition_variable cv_in_;
    std::condition_variable cv_space_;
    std::deque<Item>        q_;
    size_t                  queued_bytes_    = 0u;
    bool                    started_         = false;
    bool                    stop_            = false;
    std::atomic<uint64_t>   files_written_{0u};
    std::atomic<uint64_t>   dropped_batches_{0u};
    std::thread             worker_;
};

struct CondFileCacheEntry {
    std::string        path;
    uint64_t           mtime_sec = 0u;
    uint64_t           file_size = 0u;
    std::vector<float> cond_raw;
};

bool read_cond_f32_cached(const std::string &path, CondFileCacheEntry &cache, std::vector<float> &out) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return false;
    const uint64_t mt = static_cast<uint64_t>(st.st_mtime);
    const uint64_t sz = static_cast<uint64_t>(st.st_size);
    if (cache.path == path && cache.mtime_sec == mt && cache.file_size == sz && !cache.cond_raw.empty()) {
        out = cache.cond_raw;
        return true;
    }
    if (!read_f32_file(path, out) || out.empty() || (out.size() % 2560u) != 0u) return false;
    cache.path      = path;
    cache.mtime_sec = mt;
    cache.file_size = sz;
    cache.cond_raw  = out;
    return true;
}

struct LayerDistSpec {
    const char *name;
    double      h_out_rms;
    double      top16_e_share;
    double      peak_spike;
    uint32_t    num_extreme_spikes;
    uint32_t    num_moderate_ch;
    double      txt_row_scale;
};

struct CodecEvalResult {
    std::string layer_name;
    std::string codec_name;
    size_t      raw_f32_bytes       = 0u;
    size_t      wire_bytes          = 0u;
    double      bw_savings_pct      = 0.0;
    double      full_snr_db         = 0.0;
    double      body_snr_db         = 0.0;
    double      worst_channel_db    = 0.0;
    double      outlier_max_abs_err = 0.0;
    double      global_max_abs_err  = 0.0;
    uint32_t    inf_count           = 0u;
    uint32_t    nan_count           = 0u;
    uint32_t    nonfinite_fused     = 0u;
    uint32_t    channel_outliers    = 0u;
    uint32_t    sparse_outliers     = 0u;
    double      encode_ms           = 0.0;
    double      decode_ms           = 0.0;
    double      seal_ms             = 0.0;
    double      verify_ms           = 0.0;
    double      crc_only_ms         = 0.0;
    double      tensor_kurtosis     = 0.0;
    bool        fell_back_to_fp16   = false;
};

int cmd_zb_plan(int argc, char **argv) {
    std::string out_json;
    uint32_t v81_rank   = 1u;
    uint32_t world_size = 4u;
    int      hub_rank2  = 3;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out-json") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (std::strcmp(argv[i], "--v81-rank") == 0 && i + 1 < argc) {
            v81_rank = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--world-size") == 0 && i + 1 < argc) {
            world_size = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--hub-rank2") == 0 && i + 1 < argc) {
            hub_rank2 = std::atoi(argv[++i]);
        }
    }
    if (world_size != 4u && world_size != 5u) world_size = 4u;

    const auto prof_opt1 = hf::zb::make_opt1_target_profile();
    const auto prof_v4   = hf::zb::make_v4_tier2a_profile();
    const auto topo_5p   = analyze_dual_v81_topology(5u, static_cast<uint16_t>(v81_rank % 5u), hub_rank2);
    const auto cuts_5p_cold = default_cuts_for(5u, static_cast<uint16_t>(v81_rank % 5u),
                                               hf::zb::ModelWeightProfile::PROD_V2P1_HQ, hf::zb::ThermalState::COLD, true);
    const auto cuts_5p_warm = default_cuts_for(5u, static_cast<uint16_t>(v81_rank % 5u),
                                               hf::zb::ModelWeightProfile::PROD_V2P1_HQ, hf::zb::ThermalState::WARM, true);
    bool all_ok = true;
    bool all_5p_vae_ok = true;
    bool all_5p_va_ok = true;

    for (uint32_t rk = 0u; rk < 5u; ++rk) {
        const auto vc_hq = estimate_unified_1k_va_budget(rk, cuts_5p_cold, 1u, hf::zb::ModelWeightProfile::PROD_V2P1_HQ, true);
        const auto vw_hq = estimate_unified_1k_va_budget(rk, cuts_5p_warm, 1u, hf::zb::ModelWeightProfile::PROD_V2P1_HQ, true);
        if (!vc_hq.within_v81_target() || !vw_hq.within_v81_target()) all_5p_va_ok = false;
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"ok\":true,\"world_size\":" << world_size
        << ",\"v81_rank\":" << v81_rank
        << ",\"compiled_mesh_max_ranks\":" << spd09_bridge::compiled_mesh_max_ranks()
        << ",\"fixed_steps\":5,\"global_kv_pct\":100.0,\"data_parallel_pct\":0.0"
        << ",\"resolutions\":[";
    for (size_t i = 0u; i < hf::zb::kImgGen7Resolutions.size(); ++i) {
        const auto &r = hf::zb::kImgGen7Resolutions[i];
        const auto ac_opt1 = hf::zb::auto_cuts(r.width_px, r.height_px, v81_rank % 4u, prof_opt1);
        const auto ac_v4   = hf::zb::auto_cuts(r.width_px, r.height_px, v81_rank % 4u, prof_v4);
        const auto vae_p   = hf::zb::plan_vae_4strips_balanced(static_cast<int>(r.h_lat),
                                                               static_cast<int>(r.w_lat),
                                                               8, static_cast<int>(v81_rank % 4u));
        const auto vae5_p  = plan_vae_5strips_balanced(static_cast<int>(r.h_lat),
                                                       static_cast<int>(r.w_lat),
                                                       8, static_cast<int>(v81_rank % 5u), hub_rank2);
        const auto s4  = hf::zb::plan_token_strips_32(r.m_full_32txt, 4u);
        const auto s8  = hf::zb::plan_token_strips_32(r.m_full_32txt, 8u);
        const auto s16 = hf::zb::plan_token_strips_32(r.m_full_32txt, 16u);
        const bool s_ok = hf::zb::validate_token_strips_32(s4, r.m_full_32txt) &&
                          hf::zb::validate_token_strips_32(s8, r.m_full_32txt) &&
                          hf::zb::validate_token_strips_32(s16, r.m_full_32txt);
        const auto v2_ev = hf::zb::evaluate_v2_vs_v1(r, 4u, 5u, 8u, prof_opt1);
        if (!ac_opt1.all_va_safe || !vae_p.valid || !s_ok) all_ok = false;
        if (!vae5_p.valid) all_5p_vae_ok = false;

        double ltf = 0.0, atf = 0.0, ttf = 0.0;
        hf::zb::compute_imggen_5step_tflops(r.m_full_32txt, 5u, ltf, atf, ttf);

        if (i) oss << ",";
        oss << "{\"name\":\"" << r.name << "\""
            << ",\"category\":\"" << r.category << "\""
            << ",\"width_px\":" << r.width_px
            << ",\"height_px\":" << r.height_px
            << ",\"w_lat\":" << r.w_lat
            << ",\"h_lat\":" << r.h_lat
            << ",\"l_img\":" << r.l_img
            << ",\"m_full\":" << r.m_full_32txt
            << ",\"flops_5step_tflops\":{\"linear\":" << ltf << ",\"attn\":" << atf << ",\"total\":" << ttf
            << ",\"attn_share_pct\":" << ac_opt1.attn_share_pct << "}"
            << ",\"strips_32_aligned_ok\":" << (s_ok ? "true" : "false")
            << ",\"recommended_strips\":" << ac_opt1.recommended_strips
            << ",\"s8_rows\":[";
        for (size_t k = 0u; k < s8.size(); ++k) { if (k) oss << ","; oss << s8[k].rows(); }
        oss << "],\"vae_4phone\":{\"valid\":" << (vae_p.valid ? "true" : "false")
            << ",\"eff_ov_lat\":" << vae_p.eff_ov_lat
            << ",\"max_strip_px\":" << vae_p.max_strip_px
            << ",\"max_core_px\":" << vae_p.max_core_px
            << ",\"core_h\":[" << vae_p.strips[0].core_h << "," << vae_p.strips[1].core_h << ","
                               << vae_p.strips[2].core_h << "," << vae_p.strips[3].core_h << "]"
            << ",\"h_strip\":[" << vae_p.strips[0].h_strip() << "," << vae_p.strips[1].h_strip() << ","
                                << vae_p.strips[2].h_strip() << "," << vae_p.strips[3].h_strip() << "]}"
            << ",\"vae_5phone\":{\"valid\":" << (vae5_p.valid ? "true" : "false")
            << ",\"eff_ov_lat\":" << vae5_p.eff_ov_lat
            << ",\"max_strip_px\":" << vae5_p.max_strip_px
            << ",\"max_core_px\":" << vae5_p.max_core_px
            << ",\"core_h\":[" << vae5_p.strips[0].core_h << "," << vae5_p.strips[1].core_h << ","
                               << vae5_p.strips[2].core_h << "," << vae5_p.strips[3].core_h << ","
                               << vae5_p.strips[4].core_h << "]"
            << ",\"h_strip\":[" << vae5_p.strips[0].h_strip() << "," << vae5_p.strips[1].h_strip() << ","
                                << vae5_p.strips[2].h_strip() << "," << vae5_p.strips[3].h_strip() << ","
                                << vae5_p.strips[4].h_strip() << "]}"
            << ",\"auto_cuts_opt1\":{\"cuts\":[" << ac_opt1.cuts[0] << "," << ac_opt1.cuts[1] << "," << ac_opt1.cuts[2] << "]"
            << ",\"heavy_blocks\":[" << ac_opt1.heavy_blocks[0] << "," << ac_opt1.heavy_blocks[1] << ","
                                     << ac_opt1.heavy_blocks[2] << "," << ac_opt1.heavy_blocks[3] << "]"
            << ",\"stage_ms\":[" << ac_opt1.stage_ms[0] << "," << ac_opt1.stage_ms[1] << ","
                                 << ac_opt1.stage_ms[2] << "," << ac_opt1.stage_ms[3] << "]"
            << ",\"imbalance_pct\":" << ac_opt1.imbalance_pct
            << ",\"v81_va_gib\":" << ac_opt1.va_gib[v81_rank % 4u]
            << ",\"all_va_safe\":" << (ac_opt1.all_va_safe ? "true" : "false") << "}"
            << ",\"auto_cuts_v4\":{\"cuts\":[" << ac_v4.cuts[0] << "," << ac_v4.cuts[1] << "," << ac_v4.cuts[2] << "]"
            << ",\"imbalance_pct\":" << ac_v4.imbalance_pct
            << ",\"v81_va_gib\":" << ac_v4.va_gib[v81_rank % 4u] << "}"
            << ",\"v2_vs_v1_b4\":{\"v1_dit_wall_ms\":" << v2_ev.v1_dit_wall_ms
            << ",\"v1_util_pct\":" << v2_ev.v1_util_pct
            << ",\"v1_ring_closure_step_ms\":" << v2_ev.v1_ring_closure_step_ms
            << ",\"v2_ideal_dit_wall_ms\":" << v2_ev.v2_ideal_dit_wall_ms
            << ",\"v2_ideal_util_pct\":" << v2_ev.v2_ideal_util_pct
            << ",\"v2_real_dit_wall_ms\":" << v2_ev.v2_real_dit_wall_ms
            << ",\"v2_real_util_pct\":" << v2_ev.v2_real_util_pct
            << ",\"v2_ring_closure_step_ms\":" << v2_ev.v2_ring_closure_step_ms
            << ",\"v2_extra_wire_mb_per_img\":" << v2_ev.v2_extra_wire_mb_per_img
            << ",\"v2_net_gain_ideal_ms\":" << v2_ev.v2_net_gain_ideal_ms
            << ",\"v2_net_gain_real_ms\":" << v2_ev.v2_net_gain_real_ms
            << ",\"crossover_bw_mbs\":" << v2_ev.crossover_bw_mbs
            << ",\"v2_recommended\":" << (v2_ev.v2_recommended ? "true" : "false") << "}"
            << "}";
    }
    if (!all_5p_vae_ok || !all_5p_va_ok || !topo_5p.zero_forward_relay) all_ok = false;
    oss << "],\"cluster_5phone_dual_v81\":{\"world_size\":5"
        << ",\"hub_rank\":" << topo_5p.hub_rank
        << ",\"hub_rank2\":" << topo_5p.hub_rank2
        << ",\"dual_v81_active\":" << (topo_5p.dual_v81_active ? "true" : "false")
        << ",\"forward_direct_1hop\":" << topo_5p.forward_direct_1hop
        << ",\"forward_2hop_relayed\":" << topo_5p.forward_2hop_relayed
        << ",\"forward_1hop_pct\":" << topo_5p.forward_1hop_pct
        << ",\"zero_forward_relay\":" << (topo_5p.zero_forward_relay ? "true" : "false")
        << ",\"return_hop_eth0_only\":true"
        << ",\"recommended_min_batch\":5"
        << ",\"cuts_cold\":" << cuts_5p_cold.format_json_array()
        << ",\"cuts_warm\":" << cuts_5p_warm.format_json_array()
        << ",\"all_5_ranks_va_under_2p50gib\":" << (all_5p_va_ok ? "true" : "false")
        << ",\"all_7_res_vae5_valid\":" << (all_5p_vae_ok ? "true" : "false")
        << "},\"all_7_res_valid\":" << (all_ok ? "true" : "false") << "}";
    const std::string js = oss.str();
    std::printf("%s\n", js.c_str());
    if (!out_json.empty()) write_bin_file(out_json, js.data(), js.size());
    return all_ok ? 0 : 1;
}

class PersistentNoisePrepPool {
public:
    PersistentNoisePrepPool() = default;
    ~PersistentNoisePrepPool() { stop(); }

    PersistentNoisePrepPool(const PersistentNoisePrepPool &) = delete;
    PersistentNoisePrepPool &operator=(const PersistentNoisePrepPool &) = delete;

    void start(uint32_t num_workers = 4u) {
        std::lock_guard<std::mutex> lk(mu_);
        if (started_) return;
        const unsigned hw = std::thread::hardware_concurrency();
        const uint32_t nth = std::min<uint32_t>(num_workers, std::max<uint32_t>(1u, hw > 0u ? hw : 4u));
        stop_ = false;
        started_ = true;
        workers_.reserve(nth);
        for (uint32_t i = 0u; i < nth; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    void launch_async(uint32_t seed, uint32_t total_imgs, size_t elems, bool skip_img0,
                      std::vector<std::vector<float>> *out) {
        if (!out) return;
        if (out->size() < total_imgs) out->resize(total_imgs);
        if (!started_) {
            generate_deterministic_noises_parallel(seed, total_imgs, elems, skip_img0, *out);
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return !active_; });
        todo_.clear();
        for (uint32_t img = 0u; img < total_imgs; ++img) {
            if (img == 0u && skip_img0) continue;
            todo_.push_back(img);
        }
        if (todo_.empty()) return;
        seed_       = seed;
        elems_      = elems;
        out_        = out;
        next_idx_.store(0u, std::memory_order_relaxed);
        remaining_  = workers_.size();
        active_     = true;
        ++gen_;
        lk.unlock();
        cv_work_.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return !active_; });
    }

    void run_sync(uint32_t seed, uint32_t total_imgs, size_t elems, bool skip_img0,
                  std::vector<std::vector<float>> &out) {
        launch_async(seed, total_imgs, elems, skip_img0, &out);
        wait();
    }

    void stop() {
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (!started_) return;
            cv_done_.wait(lk, [&]() { return !active_; });
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto &w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        std::lock_guard<std::mutex> lk(mu_);
        started_ = false;
    }

private:
    void worker_loop(uint32_t ) {
        uint64_t seen_gen = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
            }
            for (;;) {
                const size_t k = next_idx_.fetch_add(1u, std::memory_order_relaxed);
                if (k >= todo_.size()) break;
                const uint32_t img = todo_[k];
                (*out_)[img] = make_deterministic_noise(seed_, img, elems_);
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (remaining_ > 0u) --remaining_;
                if (remaining_ == 0u) {
                    active_ = false;
                    cv_done_.notify_all();
                }
            }
        }
    }

    std::mutex                       mu_;
    std::condition_variable          cv_work_;
    std::condition_variable          cv_done_;
    std::vector<std::thread>         workers_;
    std::vector<uint32_t>            todo_;
    std::vector<std::vector<float>> *out_        = nullptr;
    uint32_t                         seed_       = 0u;
    size_t                           elems_      = 0u;
    std::atomic<size_t>              next_idx_{0u};
    size_t                           remaining_  = 0u;
    uint64_t                         gen_        = 0u;
    bool                             active_     = false;
    bool                             started_    = false;
    bool                             stop_       = false;
};

#if !defined(_WIN32)

class R0TePrefetchCoordinator {
public:
    using EncodeFn = std::function<bool(const std::string &prompt,
                                        uint32_t req_id,
                                        std::vector<float> &cond_out,
                                        uint32_t &seq_len_out,
                                        double &encode_ms_out,
                                        bool &cache_hit_out)>;

    struct PrefetchStatus {
        bool     in_flight          = false;
        bool     has_pending        = false;
        bool     last_ok            = false;
        uint32_t last_seq_len       = 0u;
        double   last_encode_ms     = 0.0;
        uint64_t requests_total     = 0u;
        uint64_t completed_total    = 0u;
        uint64_t coalesced_total    = 0u;
        uint64_t already_cached_cnt = 0u;
        uint64_t errors_total       = 0u;
        uint64_t infer_hits_total   = 0u;
        size_t   l0_cache_entries   = 0u;
    };

    explicit R0TePrefetchCoordinator(hf::te_math::TePromptLruCache &l0_cache)
        : l0_cache_(l0_cache) {}
    ~R0TePrefetchCoordinator() { stop(); }

    R0TePrefetchCoordinator(const R0TePrefetchCoordinator &) = delete;
    R0TePrefetchCoordinator &operator=(const R0TePrefetchCoordinator &) = delete;

    void start(EncodeFn fn) {
        std::lock_guard<std::mutex> lk(mu_);
        if (started_) return;
        encode_fn_ = std::move(fn);
        stop_      = false;
        started_   = true;
        worker_    = std::thread([this]() { worker_loop(); });
    }

    bool submit(const std::string &prompt, bool sync_wait,
                bool &already_cached_out, uint32_t &seq_len_out, double &encode_ms_out, bool &ok_out) {
        already_cached_out = false;
        seq_len_out        = 0u;
        encode_ms_out      = 0.0;
        ok_out             = true;

        std::vector<float> tmp_hit;
        if (l0_cache_.lookup(prompt, tmp_hit, &seq_len_out) && !tmp_hit.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            ++requests_total_;
            ++already_cached_cnt_;
            already_cached_out = true;
            return false;
        }

        uint64_t target_ticket = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++requests_total_;
            if (!started_) {
                ok_out = false;
                return false;
            }
            if (in_flight_ && in_flight_prompt_ == prompt) {
                target_ticket = in_flight_ticket_;
            } else {
                if (has_pending_) ++coalesced_total_;
                pending_prompt_ = prompt;
                pending_ticket_ = ++next_ticket_;
                has_pending_    = true;
                target_ticket   = pending_ticket_;
            }
        }
        cv_in_.notify_one();

        if (sync_wait) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() {
                return stop_ || (!in_flight_ && !has_pending_) || (done_ticket_ >= target_ticket && !in_flight_);
            });
            ok_out        = last_ok_;
            seq_len_out   = last_seq_len_;
            encode_ms_out = last_encode_ms_;
        }
        return true;
    }

    void quiesce_for_infer(const std::function<void()> &on_wait_cb = nullptr) {
        bool was_in_flight = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            paused_for_infer_ = true;
            was_in_flight     = in_flight_;
        }
        if (was_in_flight && on_wait_cb) {
            on_wait_cb();
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return !in_flight_; });
    }

    void resume_after_infer() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            paused_for_infer_ = false;
        }
        cv_in_.notify_one();
    }

    bool consume_prefetched_hit(const std::string &prompt) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = prefetched_keys_.find(prompt);
        if (it == prefetched_keys_.end()) return false;
        ++infer_hits_total_;
        return true;
    }

    PrefetchStatus status() const {
        std::lock_guard<std::mutex> lk(mu_);
        PrefetchStatus s{};
        s.in_flight          = in_flight_;
        s.has_pending        = has_pending_;
        s.last_ok            = last_ok_;
        s.last_seq_len       = last_seq_len_;
        s.last_encode_ms     = last_encode_ms_;
        s.requests_total     = requests_total_;
        s.completed_total    = completed_total_;
        s.coalesced_total    = coalesced_total_;
        s.already_cached_cnt = already_cached_cnt_;
        s.errors_total       = errors_total_;
        s.infer_hits_total   = infer_hits_total_;
        s.l0_cache_entries   = l0_cache_.size();
        return s;
    }

    std::string format_status_json() const {
        const auto s = status();
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "{\"ok\":true,\"in_flight\":" << (s.in_flight ? "true" : "false")
            << ",\"has_pending\":" << (s.has_pending ? "true" : "false")
            << ",\"last_ok\":" << (s.last_ok ? "true" : "false")
            << ",\"last_seq_len\":" << s.last_seq_len
            << ",\"last_encode_ms\":" << s.last_encode_ms
            << ",\"requests_total\":" << s.requests_total
            << ",\"completed_total\":" << s.completed_total
            << ",\"coalesced_total\":" << s.coalesced_total
            << ",\"already_cached_total\":" << s.already_cached_cnt
            << ",\"errors_total\":" << s.errors_total
            << ",\"infer_hits_total\":" << s.infer_hits_total
            << ",\"l0_cache_entries\":" << s.l0_cache_entries
            << "}";
        return oss.str();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
            stop_        = true;
            has_pending_ = false;
            pending_prompt_.clear();
        }
        cv_in_.notify_all();
        if (worker_.joinable()) worker_.join();
        std::lock_guard<std::mutex> lk(mu_);
        started_ = false;
        prefetched_keys_.clear();
    }

private:
    void worker_loop() {
        uint32_t req_seq = 0x80000001u;
        for (;;) {
            std::string prompt;
            uint64_t ticket = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_in_.wait(lk, [&]() { return stop_ || (!paused_for_infer_ && has_pending_); });
                if (stop_) return;
                prompt            = std::move(pending_prompt_);
                ticket            = pending_ticket_;
                has_pending_      = false;
                in_flight_        = true;
                in_flight_prompt_ = prompt;
                in_flight_ticket_ = ticket;
            }

            std::vector<float> cond_out;
            uint32_t seq_l = 0u;
            double ems = 0.0;
            bool chit = false;
            const bool ok = encode_fn_ ? encode_fn_(prompt, req_seq++, cond_out, seq_l, ems, chit) : false;
            if (ok && !cond_out.empty()) {
                l0_cache_.insert(prompt, seq_l, cond_out);
            }

            {
                std::lock_guard<std::mutex> lk(mu_);
                in_flight_ = false;
                in_flight_prompt_.clear();
                done_ticket_    = ticket;
                last_ok_        = ok && !cond_out.empty();
                last_seq_len_   = seq_l;
                last_encode_ms_ = ems;
                if (last_ok_) {
                    ++completed_total_;
                    prefetched_keys_[prompt] = true;
                    if (prefetched_keys_.size() > 128u) prefetched_keys_.clear();
                } else {
                    ++errors_total_;
                }
            }
            cv_done_.notify_all();
        }
    }

    hf::te_math::TePromptLruCache &l0_cache_;
    EncodeFn                       encode_fn_;
    mutable std::mutex             mu_;
    std::condition_variable        cv_in_;
    std::condition_variable        cv_done_;
    std::thread                    worker_;
    std::string                    pending_prompt_;
    std::string                    in_flight_prompt_;
    uint64_t                       next_ticket_        = 0u;
    uint64_t                       pending_ticket_     = 0u;
    uint64_t                       in_flight_ticket_   = 0u;
    uint64_t                       done_ticket_        = 0u;
    bool                           has_pending_        = false;
    bool                           in_flight_          = false;
    bool                           paused_for_infer_   = false;
    bool                           started_            = false;
    bool                           stop_               = false;
    bool                           last_ok_            = false;
    uint32_t                       last_seq_len_       = 0u;
    double                         last_encode_ms_     = 0.0;
    uint64_t                       requests_total_     = 0u;
    uint64_t                       completed_total_    = 0u;
    uint64_t                       coalesced_total_    = 0u;
    uint64_t                       already_cached_cnt_ = 0u;
    uint64_t                       errors_total_       = 0u;
    uint64_t                       infer_hits_total_   = 0u;
    std::map<std::string, bool>    prefetched_keys_;
};

int create_ctrl_listener(uint16_t port, bool loopback_only) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in sa{};
    sa.sin_family      = AF_INET;
    sa.sin_addr.s_addr = htonl(loopback_only ? INADDR_LOOPBACK : INADDR_ANY);
    sa.sin_port        = htons(port);
    if (::bind(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0 || ::listen(fd, 16) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

[[maybe_unused]] bool read_ctrl_line(int fd, std::string &line_out) {
    line_out.clear();
    char ch = 0;
    while (line_out.size() < 65536u) {
        const ssize_t n = ::recv(fd, &ch, 1, 0);
        if (n <= 0) return !line_out.empty();
        if (ch == '\n') return true;
        if (ch != '\r') line_out.push_back(ch);
    }
    return true;
}

void write_ctrl_reply(int fd, const std::string &msg) {
    const std::string full = msg + "\n";
    size_t sent = 0u;
    while (sent < full.size()) {
        const ssize_t n = ::send(fd, full.data() + sent, full.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

bool parse_infer_cmd(const std::string &line, uint32_t next_job_id,
                     hf::JobSpecWire &job, std::string &out_dir,
                     std::string &cond_path, std::string &noise_path,
                     bool &live_te_out, std::string &prompt_file_out,
                     std::string &inline_prompt_out,
                     bool &write_files_out,
                     hf::stream::InferStreamOpts *stream_opts_out = nullptr) {
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    if (cmd != "INFER") return false;

    live_te_out     = false;
    write_files_out = true;
    prompt_file_out.clear();
    inline_prompt_out.clear();
    if (stream_opts_out) *stream_opts_out = hf::stream::InferStreamOpts{};

    job = hf::JobSpecWire{};
    job.job_id           = next_job_id;
    job.batch_size       = 1u;
    job.steps            = 5u;
    job.w_lat            = 128u;
    job.h_lat            = 128u;
    job.n_txt_raw        = 32u;
    job.syn_dim          = 64u;
    job.seed             = 2036858u;
    {

        const hf::HfWireEncoding def0 = hf::HF_WIRE_ENC_FP16_OUTLIER_F32;
        const char *e0 = std::getenv("HF_WIRE_STEP0_ENC");
        job.step0_enc = static_cast<uint16_t>((e0 && e0[0]) ? hf::parse_wire_encoding_str(e0, def0) : def0);

        const char *ed6 = std::getenv("HF_WIRE_DELTA6");
        hf::HfWireEncoding def14 = (ed6 && ed6[0] == '0')
            ? hf::HF_WIRE_ENC_CHRMS_Q8
            : hf::HF_WIRE_ENC_DELTA6_ALPHA;
        const char *e14 = std::getenv("HF_WIRE_STEP14_ENC");
        job.step14_enc = static_cast<uint16_t>((e14 && e14[0]) ? hf::parse_wire_encoding_str(e14, def14) : def14);
    }
    job.micro_strips     = 0u;
    job.flags            = hf::kJobFlagGpuAsyncVae | hf::kJobFlagPipelinedCodec |
                           hf::kJobFlagAsyncEmbedPrep | hf::kJobFlagAsyncTePrefetch;
    job.queue_batches    = 1u;
    job.in_flight_window = 0u;

    std::string kv;
    while (iss >> kv) {
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = kv.substr(0u, eq);
        const std::string v = kv.substr(eq + 1u);
        if (k == "batch")                   job.batch_size          = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "queue_batches")      job.queue_batches       = static_cast<uint16_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "in_flight")          job.in_flight_window    = static_cast<uint16_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "steps")              job.steps               = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "w_lat")              job.w_lat               = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "h_lat")              job.h_lat               = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "width") {
            const uint32_t wpx = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
            job.w_lat = ((wpx % 16u) == 0u) ? (wpx / 8u) : 0u;
        } else if (k == "height") {
            const uint32_t hpx = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
            job.h_lat = ((hpx % 16u) == 0u) ? (hpx / 8u) : 0u;
        }
        else if (k == "n_txt")              job.n_txt_raw           = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "syn_dim")            job.syn_dim             = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "seed")               job.seed                = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "strips")             job.micro_strips        = static_cast<uint16_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "wire0") {
            if (v == "delta4_alpha" || v == "DELTA4_ALPHA" || v == "delta4" || v == "d4") return false;
            job.step0_enc = static_cast<uint16_t>(hf::parse_wire_encoding_str(v, hf::HF_WIRE_ENC_FP16_OUTLIER_F32));
        }
        else if (k == "wire14") {
            if (v == "delta4_alpha" || v == "DELTA4_ALPHA" || v == "delta4" || v == "d4") return false;
            job.step14_enc = static_cast<uint16_t>(hf::parse_wire_encoding_str(v, hf::HF_WIRE_ENC_DELTA6_ALPHA));
        }
        else if (k == "delay_blk_ms")       job.delay_blk_ms        = static_cast<float>(std::atof(v.c_str()));
        else if (k == "delay_vae_ms")       job.delay_vae_ms        = static_cast<float>(std::atof(v.c_str()));
        else if (k == "delay_wire_ms")      job.delay_wire_ms       = static_cast<float>(std::atof(v.c_str()));
        else if (k == "delay_te_ms")        job.delay_te_ms         = static_cast<float>(std::atof(v.c_str()));
        else if (k == "delay_embed_ms")     job.delay_embed_ms      = static_cast<float>(std::atof(v.c_str()));
        else if (k == "wire_codec_delay_ms")job.wire_codec_delay_ms = static_cast<float>(std::atof(v.c_str()));
        else if (k == "skip_vae")           { if (v == "1" || v == "true") job.flags |= hf::kJobFlagSkipVae; }
        else if (k == "pipelined_codec")    { if (v == "0" || v == "false") job.flags &= static_cast<uint16_t>(~hf::kJobFlagPipelinedCodec);
                                              else job.flags |= hf::kJobFlagPipelinedCodec; }
        else if (k == "async_embed")        { if (v == "0" || v == "false") job.flags &= static_cast<uint16_t>(~hf::kJobFlagAsyncEmbedPrep);
                                              else job.flags |= hf::kJobFlagAsyncEmbedPrep; }
        else if (k == "async_te")           { if (v == "0" || v == "false") job.flags &= static_cast<uint16_t>(~hf::kJobFlagAsyncTePrefetch);
                                              else job.flags |= hf::kJobFlagAsyncTePrefetch; }
        else if (k == "res_aware")          { if (v == "1" || v == "true") job.flags |= hf::kJobFlagResAwareDelay;
                                              else job.flags &= static_cast<uint16_t>(~hf::kJobFlagResAwareDelay); }
        else if (k == "write_files")        { write_files_out = !(v == "0" || v == "false"); }
        else if (k == "out_dir")            out_dir          = v;
        else if (k == "cond_f32")           cond_path        = v;
        else if (k == "init_noise")         noise_path       = v;
        else if (k == "live_te")            { if (v == "1" || v == "true") live_te_out = true; }
        else if (k == "prompt_file")        { prompt_file_out = v; live_te_out = true; }
        else if (k == "prompt_b64") {
            std::string dec;
            if (!decode_base64(v, dec) || dec.empty()) return false;
            inline_prompt_out = std::move(dec);
            live_te_out = true;
        } else if (k == "prompt_hex") {
            std::string dec;
            if (!decode_hex(v, dec) || dec.empty()) return false;
            inline_prompt_out = std::move(dec);
            live_te_out = true;
        } else if (stream_opts_out && k != "prompt_b64") {
            (void)hf::stream::parse_stream_kv(k, v, *stream_opts_out, live_te_out);
        }
    }
    if (!write_files_out) {
        job.flags |= hf::kJobFlagNoFileDump;
    }

    if (job.steps != 5u) {
        return false;
    }
    return true;
}

std::string format_job_outcome_json(const hf::ResidentClusterContext &ctx,
                                    const UnifiedClusterCuts &ucuts,
                                    const DualV81TopologyReport &topo,
                                    const ClusterThermalReport &therm,
                                    const hf::HfDualRailTcpMesh &mesh,
                                    const hf::JobSpecWire &job,
                                    const hf::JobRunOutcome &out,
                                    bool live_te_used = false,
                                    double te_encode_ms = 0.0,
                                    uint32_t te_seq_len = 0u,
                                    bool te_cache_hit = false,
                                    bool te_prefetch_hit = false,
                                    double r0_ctrl_overhead_ms = 0.0,
                                    bool vae_dual_rail = false,
                                    uint64_t vae_bytes_r0 = 0u,
                                    uint64_t vae_bytes_r1 = 0u,
                                    double te_rpc_wire_ms = 0.0,
                                    double extra_stream_tail_ms = 0.0,
                                    const char *v7_vae_mode_str = "4phone_fast",
                                    bool v7_overlapped_vae_active = false) {
    const uint32_t P = static_cast<uint32_t>(ucuts.world_size);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4);
    double sum_compute = 0.0, sum_enc = 0.0, sum_dec = 0.0;
    double sum_wait_rx = 0.0, sum_wait_tx = 0.0, sum_ramp_up = 0.0, sum_ramp_dn = 0.0;
    double sum_codec_saved = 0.0;
    uint32_t sum_crc = 0u, sum_nan = 0u;
    uint32_t sum_ch_calls = 0u, sum_ch_blocks = 0u, sum_ch_rpc = 0u, sum_ch_ops = 0u;
    uint64_t sum_r0 = 0u, sum_r1 = 0u;
    for (uint32_t r = 0u; r < P; ++r) {
        const auto t = spd09_bridge::get_outcome_tel(out, r);
        sum_compute     += t.dit_compute_ms;
        sum_enc         += t.wire_encode_ms;
        sum_dec         += t.wire_decode_ms;
        sum_wait_rx     += t.wait_rx_bubble_ms;
        sum_wait_tx     += t.wait_tx_bubble_ms;
        sum_ramp_up     += t.ramp_up_bubble_ms;
        sum_ramp_dn     += t.ramp_down_bubble_ms;
        sum_codec_saved += t.codec_overlap_saved_ms;
        sum_crc         += t.crc_errors;
        sum_nan         += t.nan_count;
        sum_ch_calls    += t.chained_calls;
        sum_ch_blocks   += t.chained_blocks;
        sum_ch_rpc      += t.chained_fastrpc_calls;
        sum_ch_ops      += t.chained_ops_dispatched;
        sum_r0          += t.bytes_rail0;
        sum_r1          += t.bytes_rail1;
    }
    const auto t0 = spd09_bridge::get_outcome_tel(out, 0u);
    const double dit_wall = t0.dit_wall_ms;
    const double denom_p  = static_cast<double>(P);
    const double cluster_util_pct = (dit_wall > 1e-6) ? (100.0 * sum_compute / (denom_p * dit_wall)) : 0.0;
    const double steady_denom     = std::max(1e-6, denom_p * dit_wall - sum_ramp_up - sum_ramp_dn);
    const double steady_util_pct  = std::min(100.0, 100.0 * sum_compute / steady_denom);
    const double eff_te_exp       = te_encode_ms + out.te_exposed_ms;

    const double e2e_ms           = t0.total_req_wall_ms + te_encode_ms + te_rpc_wire_ms +
                                    r0_ctrl_overhead_ms + extra_stream_tail_ms;
    const double vae_hidden_pct   = (out.vae_sum_ms > 1e-6) ? (100.0 * out.vae_overlap_saved_ms / out.vae_sum_ms) : 0.0;
    const double dit_outer_gap_ms = std::max(
        0.0, t0.total_req_wall_ms - dit_wall - t0.vae_wall_ms - out.te_exposed_ms);
    const double real_serial_gap_ms   = eff_te_exp + dit_outer_gap_ms;
    const double three_engine_gap_pct = (e2e_ms > 1e-6) ? (100.0 * real_serial_gap_ms / e2e_ms) : 0.0;

    oss << "{\"ok\":" << ((out.ok && sum_crc == 0u && sum_nan == 0u) ? "true" : "false")
        << ",\"version\":\"7.0-v7b03-delta6-fasttail\""
        << ",\"world_size\":" << P
        << ",\"final_rank\":" << ucuts.final_rank()
        << ",\"dit_runner\":\"HfDitBlockRunnerV6\""
        << ",\"dit_workspace\":\"HfDitWorkspaceV6\""
        << ",\"hf_max_batch_ops\":" << static_cast<unsigned>(HF_MAX_BATCH_OPS)
        << ",\"default_skel_so\":\"" << ctx.backend.loaded_so() << "\""
        << ",\"v6x_megatile_enabled\":" << (hf::dit_v6x::is_v6x_active(&ctx.backend) ? "true" : "false")
        << ",\"v6x_res_mode\":\"" << hf::dit_v6x::v6x_res_mode_name(hf::dit_v6x::resolve_v6x_res_mode()) << "\""
        << ",\"v6x_f32_res_supported\":" << (ctx.backend.supports_v6x_f32_residual() ? "true" : "false")
        << ",\"v6_bubble_crush_enabled\":" << (hf::v6_bubble_crush_enabled() ? "true" : "false")
        << ",\"async_final_layer_enabled\":" << (hf::v6_async_final_layer_enabled() ? "true" : "false")
        << ",\"latent_wire_encoding\":\"" << hf::wire_encoding_name(hf::v6_latent_wire_encoding()) << "\""
        << ",\"job_id\":" << job.job_id
        << ",\"requests_served\":" << ctx.requests_served
        << ",\"hub_rank\":" << ctx.hub_rank
        << ",\"hub_rank2\":" << topo.hub_rank2
        << ",\"dual_v81_hub\":" << (topo.dual_v81_active ? "true" : "false")
        << ",\"forward_1hop_pct\":" << topo.forward_1hop_pct
        << ",\"zero_forward_relay\":" << (topo.zero_forward_relay ? "true" : "false")
        << ",\"te_rank\":" << ctx.te_rank
        << ",\"cuts\":" << ucuts.format_json_array()
        << ",\"cluster_spec\":" << ctx.cluster_spec.format_summary_json()
        << ",\"w_lat\":" << job.w_lat
        << ",\"h_lat\":" << job.h_lat
        << ",\"batch\":" << job.batch_size
        << ",\"queue_batches\":" << job.queue_batches
        << ",\"total_images\":" << out.total_images
        << ",\"in_flight_used\":" << out.in_flight_used
        << ",\"steps\":" << job.steps
        << ",\"strips\":" << out.eff_strips
        << ",\"wire0\":\"" << hf::wire_encoding_name(static_cast<hf::HfWireEncoding>(job.step0_enc)) << "\""
        << ",\"wire14\":\"" << hf::wire_encoding_name(static_cast<hf::HfWireEncoding>(job.step14_enc)) << "\""
        << ",\"dual_rail_active\":" << (mesh.dual_rail_active() ? "true" : "false")
        << ",\"tri_rail_active\":" << (mesh.tri_rail_active() ? "true" : "false")
        << ",\"dual_rail_v2\":" << (mesh.dual_rail_v2_active() ? "true" : "false")
        << ",\"ring_1hop\":" << (mesh.ring_1hop_active() ? "true" : "false")
        << ",\"max_cluster_nodes\":" << mesh.max_cluster_nodes()
        << ",\"dr2_eth0_bytes\":" << mesh.dr2_eth0_bytes()
        << ",\"dr2_wifi_bytes\":" << mesh.dr2_wifi_bytes()
        << ",\"dr2_band0_preempts\":" << mesh.dr2_band0_preempts()
        << ",\"dr2_waterfill_splits\":" << mesh.dr2_waterfill_splits()
        << ",\"rail1_peer_mask\":" << mesh.rail1_peer_mask()
        << ",\"rail2_peer_mask\":" << mesh.rail2_peer_mask()
        << ",\"bytes_rail2_tx\":" << mesh.bytes_rail2_tx()
        << ",\"bytes_rail2_rx\":" << mesh.bytes_rail2_rx()
        << ",\"rail1_reconnect_attempts\":" << mesh.rail1_reconnect_attempts()
        << ",\"rail1_reconnect_success\":" << mesh.rail1_reconnect_success()
        << ",\"rail2_reconnect_attempts\":" << mesh.rail2_reconnect_attempts()
        << ",\"rail2_reconnect_success\":" << mesh.rail2_reconnect_success()
        << ",\"oneshot_b12x_active\":" << (mesh.oneshot_b12x_active() ? "true" : "false")
        << ",\"oneshot_hot_spin_iters\":" << mesh.oneshot_hot_spin_iters()
        << ",\"latent_dual_rail_active\":" << (hf::HfDualRailTcpMesh::latent_dual_rail_enabled() ? "true" : "false")
        << ",\"latent_dual_rail_frames\":" << mesh.latent_dual_rail_frames()
        << ",\"rail0_buf_promoted_16m\":" << mesh.rail0_buf_promoted_16m()
        << ",\"vae_dual_rail_active\":" << (vae_dual_rail ? "true" : "false")
        << ",\"vae_bytes_rail0\":" << vae_bytes_r0
        << ",\"vae_bytes_rail1\":" << vae_bytes_r1
        << ",\"live_te_used\":" << (live_te_used ? "true" : "false")
        << ",\"te_cache_hit\":" << (te_cache_hit ? "true" : "false")
        << ",\"te_prefetch_hit\":" << (te_prefetch_hit ? "true" : "false")
        << ",\"te_seq_len\":" << te_seq_len
        << ",\"te_encode_ms\":" << eff_te_exp
        << ",\"te_rpc_wire_ms\":" << te_rpc_wire_ms
        << ",\"te_overlap_saved_ms\":" << out.te_overlap_saved_ms
        << ",\"r0_ctrl_overhead_ms\":" << r0_ctrl_overhead_ms
        << ",\"rail1b_peer_mask\":" << mesh.rail1b_peer_mask()
        << ",\"cold_weights_load_ms\":" << ctx.cold_weights_load_ms
        << ",\"cold_mesh_init_ms\":" << ctx.cold_mesh_init_ms
        << ",\"req_weights_load_ms\":" << t0.weights_load_ms
        << ",\"req_mesh_init_ms\":" << t0.mesh_init_ms
        << ",\"dit_wall_ms\":" << dit_wall
        << ",\"vae_tail_ms\":" << t0.vae_wall_ms
        << ",\"vae_sum_ms\":" << out.vae_sum_ms
        << ",\"vae_overlap_saved_ms\":" << out.vae_overlap_saved_ms
        << ",\"vae_hidden_pct\":" << vae_hidden_pct
        << ",\"v7_vae_mode\":\"" << (v7_vae_mode_str ? v7_vae_mode_str : "4phone_fast") << "\""
        << ",\"v7_vae_schedule\":\"" << hf::v7_tail::v7_vae_schedule_name(hf::v7_tail::parse_v7_vae_schedule_env()) << "\""
        << ",\"v7_vae_drain_trigger\":\"" << hf::v7_tail::v7_vae_drain_trigger_name(hf::v7_tail::parse_v7_vae_drain_trigger_env()) << "\""
        << ",\"v7_overlapped_vae_active\":" << (v7_overlapped_vae_active ? "true" : "false")
        << ",\"three_engine_serial_gap_pct\":" << three_engine_gap_pct
        << ",\"total_req_wall_ms\":" << t0.total_req_wall_ms
        << ",\"total_e2e_with_te_ms\":" << e2e_ms
        << ",\"cluster_utilization_pct\":" << cluster_util_pct
        << ",\"steady_state_util_pct\":" << steady_util_pct
        << ",\"cluster_imbalance_pct\":" << therm.cluster_imbalance_pct
        << ",\"bottleneck_rank\":" << therm.bottleneck_rank
        << ",\"thermal_alert_level\":\"" << therm.alert_level << "\""
        << ",\"recommended_thermal_profile\":\"" << hf::zb::thermal_state_name(therm.recommended_thermal) << "\""
        << ",\"recommended_cuts\":" << therm.recommended_cuts.format_json_array()
        << ",\"rebalance_suggested\":" << (therm.rebalance_suggested ? "true" : "false")
        << ",\"thermal_alert_ranks\":[";
    for (size_t i = 0u; i < therm.alert_ranks.size(); ++i) {
        if (i) oss << ",";
        oss << therm.alert_ranks[i];
    }
    oss << "],\"ring_closure_bubble_ms\":" << t0.ring_closure_bubble_ms
        << ",\"sum_wait_rx_bubble_ms\":" << sum_wait_rx
        << ",\"sum_wait_tx_bubble_ms\":" << sum_wait_tx
        << ",\"sum_ramp_up_bubble_ms\":" << sum_ramp_up
        << ",\"sum_ramp_down_bubble_ms\":" << sum_ramp_dn
        << ",\"sum_codec_overlap_saved_ms\":" << sum_codec_saved
        << ",\"embed_overlap_saved_ms\":" << t0.embed_overlap_saved_ms
        << ",\"total_wire_encode_ms\":" << sum_enc
        << ",\"total_wire_decode_ms\":" << sum_dec
        << ",\"total_bytes_rail0\":" << sum_r0
        << ",\"total_bytes_rail1\":" << sum_r1
        << ",\"total_crc_errors\":" << sum_crc
        << ",\"total_nan_count\":" << sum_nan
        << ",\"total_chained_calls\":" << sum_ch_calls
        << ",\"total_chained_blocks\":" << sum_ch_blocks
        << ",\"total_chained_fastrpc_calls\":" << sum_ch_rpc
        << ",\"total_chained_ops_dispatched\":" << sum_ch_ops
        << ",\"batch_dit_done_ms\":[";
    for (size_t bi = 0u; bi < out.batch_dit_done_ms.size(); ++bi) {
        if (bi) oss << ",";
        oss << out.batch_dit_done_ms[bi];
    }
    oss << "],\"ranks\":[";
    for (uint32_t r = 0u; r < P; ++r) {
        const auto t = spd09_bridge::get_outcome_tel(out, r);
        const auto &rs = therm.ranks[r];
        const bool is_v81 = (r == static_cast<uint32_t>(topo.hub_rank)) ||
                            (topo.hub_rank2 >= 0 && r == static_cast<uint32_t>(topo.hub_rank2));
        if (r) oss << ",";
        oss << "{\"rank\":" << t.rank
            << ",\"is_v81_hub\":" << (is_v81 ? "true" : "false")
            << ",\"block_range\":[" << ucuts.rank_begin(r) << "," << ucuts.rank_end(r) << "]"
            << ",\"blocks_executed\":" << t.blocks_executed
            << ",\"weights_load_ms\":" << t.weights_load_ms
            << ",\"mesh_init_ms\":" << t.mesh_init_ms
            << ",\"dit_compute_ms\":" << t.dit_compute_ms
            << ",\"ms_per_block\":" << rs.ms_per_block
            << ",\"cold_baseline_ms_per_block\":" << rs.cold_baseline_ms_per_blk
            << ",\"thermal_slowdown_pct\":" << rs.thermal_slowdown_pct
            << ",\"compute_share_pct\":" << rs.compute_share_pct
            << ",\"thermal_alert\":\"" << rs.alert_label << "\""
            << ",\"dit_wall_ms\":" << t.dit_wall_ms
            << ",\"wait_rx_bubble_ms\":" << t.wait_rx_bubble_ms
            << ",\"wait_tx_bubble_ms\":" << t.wait_tx_bubble_ms
            << ",\"ring_closure_bubble_ms\":" << t.ring_closure_bubble_ms
            << ",\"ramp_up_bubble_ms\":" << t.ramp_up_bubble_ms
            << ",\"ramp_down_bubble_ms\":" << t.ramp_down_bubble_ms
            << ",\"codec_overlap_saved_ms\":" << t.codec_overlap_saved_ms
            << ",\"embed_overlap_saved_ms\":" << t.embed_overlap_saved_ms
            << ",\"te_overlap_saved_ms\":" << t.te_overlap_saved_ms
            << ",\"tcp_send_ms\":" << t.tcp_send_ms
            << ",\"tcp_recv_ms\":" << t.tcp_recv_ms
            << ",\"wire_encode_ms\":" << t.wire_encode_ms
            << ",\"wire_decode_ms\":" << t.wire_decode_ms
            << ",\"bytes_rail0\":" << t.bytes_rail0
            << ",\"bytes_rail1\":" << t.bytes_rail1
            << ",\"rail0_pct\":" << t.effective_rail0_pct
            << ",\"rail1_relayed_mask\":" << t.rail1_relayed_mask
            << ",\"frames_sent\":" << t.frames_sent
            << ",\"frames_recv\":" << t.frames_recv
            << ",\"crc_errors\":" << t.crc_errors
            << ",\"nan_count\":" << t.nan_count
            << ",\"chained_calls\":" << t.chained_calls
            << ",\"chained_blocks\":" << t.chained_blocks
            << ",\"chained_fastrpc_calls\":" << t.chained_fastrpc_calls
            << ",\"chained_ops_dispatched\":" << t.chained_ops_dispatched
            << ",\"cdsp_va_mib\":" << (static_cast<double>(t.cdsp_va_bytes) / 1048576.0)
            << "}";
    }
    oss << "]}";
    return oss.str();
}

int cmd_daemon(int argc, char **argv) {
    ::signal(SIGPIPE, SIG_IGN);

    uint16_t world_size          = 4u;
    bool     world_size_explicit = false;
    uint16_t rank                = 0u;
    uint16_t hub_rank            = 1u;
    int      hub_rank2_arg       = -2;
    int      te_rank_arg         = -1;
    std::string cuts_csv;
    std::string thermal_prof_s;
    std::string model_prof_s;
    std::string peers_csv        = "127.0.0.1:19700,127.0.0.1:19701,127.0.0.1:19702,127.0.0.1:19703";
    bool        peers_explicit   = false;
    std::string peers1_csv;
    std::string peers2_csv;
    uint16_t    rail0_pct        = 28u;
    uint16_t    ctrl_port        = 19800u;
    std::string dsp_dir          = "/data/local/tmp/hf_mainline";
    std::string so_override;
    std::string weights_dir      = "/data/local/tmp/hf_mainline_weights";
    std::string vae_st           = "/data/local/tmp/hf_cluster_v2/ae.safetensors";
    std::string vae_mode         = "single";
    std::string vae_prec_s       = "fast_h16";
    std::string vae_peers_csv;
    std::string vae_peers1_csv;
    std::string te_st;
    std::string te_tok_dir;
    std::string default_out      = ".";
    bool        host_ref         = false;
    bool        force_star_hub   = false;
    bool        validate_5p_only = false;
    int         dsp_gov_ds_arg   = -1;

    for (int i = 2; i < argc; ++i) {
        std::string a(argv[i]);
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
        if (a == "--world-size")               { world_size = static_cast<uint16_t>(std::atoi(next_s().c_str())); world_size_explicit = true; }
        else if (a == "--rank")                rank            = static_cast<uint16_t>(std::atoi(next_s().c_str()));
        else if (a == "--hub-rank")            hub_rank        = static_cast<uint16_t>(std::atoi(next_s().c_str()));
        else if (a == "--hub-rank2" || a == "--hub2-rank") hub_rank2_arg = std::atoi(next_s().c_str());
        else if (a == "--dual-v81-hubs") {
            const std::string hcsv = next_s();
            if (!parse_dual_hub_csv(hcsv, hub_rank, hub_rank2_arg)) {
                std::fprintf(stderr, "[DAEMON-R%u] Invalid --dual-v81-hubs %s\n", rank, hcsv.c_str());
                return 2;
            }
        }
        else if (a == "--te-rank")             te_rank_arg     = std::atoi(next_s().c_str());
        else if (a == "--cuts")                cuts_csv        = next_s();
        else if (a == "--thermal-profile")     thermal_prof_s  = next_s();
        else if (a == "--model-profile")       model_prof_s    = next_s();
        else if (a == "--peers")               { peers_csv = next_s(); peers_explicit = true; }
        else if (a == "--peers-rail1")         peers1_csv      = next_s();
        else if (a == "--peers-rail2")         peers2_csv      = next_s();
        else if (a == "--rail0-pct")           rail0_pct       = static_cast<uint16_t>(std::atoi(next_s().c_str()));
        else if (a == "--ctrl-port")           ctrl_port       = static_cast<uint16_t>(std::atoi(next_s().c_str()));
        else if (a == "--dsp-dir")             dsp_dir         = next_s();
        else if (a == "--so")                  so_override     = next_s();
        else if (a == "--weights-dir")         weights_dir     = next_s();
        else if (a == "--vae-st")              vae_st          = next_s();
        else if (a == "--vae-mode")            vae_mode        = next_s();
        else if (a == "--vae-prec")            vae_prec_s      = next_s();
        else if (a == "--vae-peers")           vae_peers_csv   = next_s();
        else if (a == "--vae-peers-rail1")     vae_peers1_csv  = next_s();
        else if (a == "--te-st")               te_st           = next_s();
        else if (a == "--te-tok-dir")          te_tok_dir      = next_s();
        else if (a == "--out-dir")             default_out     = next_s();
        else if (a == "--host-ref")            host_ref        = true;
        else if (a == "--force-star-hub")      force_star_hub  = true;
        else if (a == "--validate-5phone-config" || a == "--dry-run-config") validate_5p_only = true;
        else if (a == "--b4-strips")           hf::set_b4_auto_strips_override(std::atoi(next_s().c_str()));
        else if (a == "--s1-wire-chunks")      hf::set_s1_wire_chunks_override(std::atoi(next_s().c_str()));
        else if (a == "--wire-pool-threads")   hf::wire_fast::set_wire_pool_threads_override(std::atoi(next_s().c_str()));
        else if (a == "--ack-window")          hf::set_exp5_ack_window_override(std::atoi(next_s().c_str()));
        else if (a == "--latent-prio-eth0")    hf::set_exp5_latent_dual_rail_override(0);
        else if (a == "--no-exp5-affinity-fix") hf::cpu_aff::set_exp5_affinity_fix_override(0);
        else if (a == "--no-bf16-qkv-strip")   hf::dit_v6x::set_bf16_qkv_strip_override(0);
        else if (a == "--no-async-tx-b4")      hf::set_async_tx_b4_override(0);
        else if (a == "--no-steal-tune")       hf::set_exp5_steal_tune_override(0);
        else if (a == "--no-os2-fast-guard")   hf::set_os2_fast_guard_override(0);
        else if (a == "--op81-thr-12oct")      hf::dit_v6x::set_op81_thr_12oct_override(1);
        else if (a == "--no-op81-thr-12oct")   hf::dit_v6x::set_op81_thr_12oct_override(0);
        else if (a == "--dsp-gov-ds")          dsp_gov_ds_arg = std::atoi(next_s().c_str());
        else if (a == "--op-breakdown")        hf::set_op_breakdown_override(1);
        else if (a == "--no-op-breakdown")     hf::set_op_breakdown_override(0);
        else if (a == "--vae-tail-fix")        hf::set_vae_tail_fix_override(1);
        else if (a == "--no-vae-tail-fix")     hf::set_vae_tail_fix_override(0);
        else if (a == "--blk2-bf16-chain")     hf::dit_v6x::set_blk2_bf16_chain_override(1);
        else if (a == "--no-blk2-bf16-chain")  hf::dit_v6x::set_blk2_bf16_chain_override(0);
        else if (a == "--prewarm-pipeline")    hf::prewarm_v6::set_prewarm_pipeline_override(1);
        else if (a == "--no-prewarm-pipeline") hf::prewarm_v6::set_prewarm_pipeline_override(0);
        else if (a == "--vae-tile-mode")       hf::vae_tile_v6::set_vae_tile_mode_override(1);
        else if (a == "--no-vae-tile-mode")    hf::vae_tile_v6::set_vae_tile_mode_override(0);
        else if (a == "--vae-backend") {
            const auto bk = hf::vae_tile_v6::parse_vae_backend_str(next_s().c_str());
            hf::vae_tile_v6::set_vae_backend_override(static_cast<int>(bk));
        }
        else if (a == "--dual-rail-v2")        hf::set_dual_rail_v2_override(1);
        else if (a == "--no-dual-rail-v2")     hf::set_dual_rail_v2_override(0);
        else if (a == "--ring-1hop")           hf::set_ring_1hop_override(1);
        else if (a == "--no-ring-1hop")        hf::set_ring_1hop_override(0);
    }

    if (!world_size_explicit) {
        if (peers_explicit) {
            const uint32_t np = count_csv_tokens(peers_csv);
            if (np >= hf::kClusterMinRanks && np <= hf::kClusterMaxRanks) {
                world_size = static_cast<uint16_t>(np);
            }
        } else if (!cuts_csv.empty()) {
            const uint32_t nc = count_csv_tokens(cuts_csv);
            if (nc + 1u >= hf::kClusterMinRanks && nc + 1u <= hf::kClusterMaxRanks) {
                world_size = static_cast<uint16_t>(nc + 1u);
            }
        }
    }
    if (world_size < hf::kClusterMinRanks || world_size > hf::kClusterMaxRanks) {
        std::fprintf(stderr, "[DAEMON-R%u] Invalid --world-size %u (must be in [2..%u])\n",
                     rank, world_size, hf::kClusterMaxRanks);
        return 2;
    }
    if (!peers_explicit && world_size != 4u) {
        std::string auto_peers;
        for (uint16_t r = 0u; r < world_size; ++r) {
            if (r) auto_peers += ",";
            auto_peers += "127.0.0.1:" + std::to_string(19700u + r);
        }
        peers_csv = std::move(auto_peers);
    }
    const int hub_rank2 = (hub_rank2_arg == -2)
        ? ((world_size == 5u) ? ((hub_rank == 3u) ? 1 : 3) : -1)
        : hub_rank2_arg;
    if (hub_rank >= world_size || rank >= world_size) {
        std::fprintf(stderr, "[DAEMON-R%u] Invalid --rank or --hub-rank for world_size=%u\n", rank, world_size);
        return 2;
    }
    if (hub_rank2 >= static_cast<int>(world_size) ||
        (hub_rank2 >= 0 && static_cast<uint16_t>(hub_rank2) == hub_rank)) {
        std::fprintf(stderr, "[DAEMON-R%u] Invalid --hub-rank2 %d for world_size=%u hub_rank=%u\n",
                     rank, hub_rank2, world_size, hub_rank);
        return 2;
    }
    if (te_rank_arg >= static_cast<int>(world_size)) {
        std::fprintf(stderr, "[DAEMON-R%u] Invalid --te-rank %d for world_size=%u\n",
                     rank, te_rank_arg, world_size);
        return 2;
    }

    const uint16_t default_te_rk = (world_size == 5u && hub_rank2 >= 0)
        ? static_cast<uint16_t>(hub_rank2) : 0u;
    const uint16_t te_rank = (te_rank_arg >= 0)
        ? static_cast<uint16_t>(te_rank_arg) : default_te_rk;

    const bool explicit_thermal = !thermal_prof_s.empty();
    const hf::zb::ThermalState thermal_state =
        (thermal_prof_s == "warm" || thermal_prof_s == "WARM")
            ? hf::zb::ThermalState::WARM : hf::zb::ThermalState::COLD;
    hf::zb::ModelWeightProfile model_profile = hf::zb::ModelWeightProfile::PROD_V2_SAFE;
    if (model_prof_s == "hq_28db" || model_prof_s == "prod_v2p1_hq" || model_prof_s == "hq") {
        model_profile = hf::zb::ModelWeightProfile::PROD_V2P1_HQ;
    } else if (model_prof_s.empty() &&
               (weights_dir.find("hq") != std::string::npos || weights_dir.find("28db") != std::string::npos)) {
        model_profile = hf::zb::ModelWeightProfile::PROD_V2P1_HQ;
    }

    UnifiedClusterCuts ucuts{};
    if (cuts_csv.empty()) {
        ucuts = default_cuts_for(world_size, hub_rank, model_profile, thermal_state, explicit_thermal);
    } else if (!parse_unified_cuts_csv(cuts_csv, world_size, ucuts, 34u)) {
        std::fprintf(stderr, "[DAEMON-R%u] Invalid --cuts %s for world_size=%u\n",
                     rank, cuts_csv.c_str(), world_size);
        return 2;
    }
    const auto topo = analyze_dual_v81_topology(world_size, hub_rank, hub_rank2, hf::ring_1hop_enabled(world_size));

    std::vector<hf::TcpPeerEndpoint> peers0, peers1, peers2;
    if (!parse_peers_csv_n(peers_csv, world_size, peers0, false)) {
        std::fprintf(stderr, "[DAEMON-R%u] Invalid --peers (expected %u valid endpoints)\n", rank, world_size);
        return 2;
    }
    if (!peers1_csv.empty() && !parse_peers_csv_n(peers1_csv, world_size, peers1, true)) {
        std::fprintf(stderr, "[DAEMON-R%u] Invalid --peers-rail1 (expected %u endpoints)\n", rank, world_size);
        return 2;
    }
    if (!peers2_csv.empty() && !parse_peers_csv_n(peers2_csv, world_size, peers2, true)) {
        std::fprintf(stderr, "[DAEMON-R%u] Invalid --peers-rail2 (expected %u endpoints)\n", rank, world_size);
        return 2;
    }
    if (vae_mode != "single" && vae_mode != "4phone" && vae_mode != "5phone" &&
        vae_mode != "8phone" && vae_mode != "9phone" && vae_mode != "cluster") {
        std::fprintf(stderr, "[DAEMON-R%u] Invalid --vae-mode %s (expected single|4phone|5phone|8phone|9phone|cluster)\n",
                     rank, vae_mode.c_str());
        return 2;
    }

    if (validate_5p_only) {
        bool all_va_ok = true;
        std::ostringstream voss;
        voss << std::fixed << std::setprecision(3)
             << "{\"ok\":true,\"mode\":\"validate_config\",\"world_size\":" << world_size
             << ",\"rank\":" << rank
             << ",\"hub_rank\":" << topo.hub_rank
             << ",\"hub_rank2\":" << topo.hub_rank2
             << ",\"dual_v81_hub\":" << (topo.dual_v81_active ? "true" : "false")
             << ",\"dual_rail_v2\":" << (hf::dual_rail_v2_enabled() ? "true" : "false")
             << ",\"ring_1hop\":" << (topo.ring_1hop_active ? "true" : "false")
             << ",\"max_cluster_nodes\":" << hf::kClusterMaxRanks
             << ",\"te_rank\":" << te_rank
             << ",\"model_profile\":\"" << hf::zb::model_weight_profile_name(model_profile) << "\""
             << ",\"thermal_profile\":\"" << hf::zb::thermal_state_name(thermal_state) << "\""
             << ",\"cuts\":" << ucuts.format_json_array()
             << ",\"vae_mode\":\"" << vae_mode << "\""
             << ",\"forward_direct_1hop\":" << topo.forward_direct_1hop
             << ",\"forward_2hop_relayed\":" << topo.forward_2hop_relayed
             << ",\"forward_1hop_pct\":" << topo.forward_1hop_pct
             << ",\"zero_forward_relay\":" << (topo.zero_forward_relay ? "true" : "false")
             << ",\"compiled_mesh_max_ranks\":" << spd09_bridge::compiled_mesh_max_ranks()
             << ",\"header_supports_5phone_runtime\":" << (spd09_bridge::header_supports_5phone_runtime() ? "true" : "false")
             << ",\"rank_va_budgets\":[";
        for (uint32_t rk = 0u; rk < static_cast<uint32_t>(world_size); ++rk) {
            const auto vb = estimate_unified_1k_va_budget(rk, ucuts, te_rank, model_profile, true);
            if (!vb.within_v81_target()) all_va_ok = false;
            if (rk) voss << ",";
            voss << "{\"rank\":" << rk
                 << ",\"blocks\":[" << ucuts.rank_begin(rk) << "," << ucuts.rank_end(rk) << "]"
                 << ",\"total_mib\":" << vb.total_mib()
                 << ",\"total_gib\":" << vb.total_gib()
                 << ",\"within_2p50gib\":" << (vb.within_v81_target() ? "true" : "false")
                 << "}";
        }
        voss << "],\"all_va_under_2p50gib\":" << (all_va_ok ? "true" : "false") << "}";
        std::printf("%s\n", voss.str().c_str());
        return all_va_ok ? 0 : 2;
    }

    if (world_size == 5u && !spd09_bridge::header_supports_5phone_runtime()) {
        std::fprintf(stderr,
                     "[DAEMON-R%u] 5-phone Dual-V81 config VALIDATED (cuts=%s, hubs=%u,%d, 1hop=%.1f%%), "
                     "but linked headers have compiled_mesh_max_ranks=%u (<5). "
                     "Merge Stage 7 SPD05/SPD07/SPD08 5-rank headers (kMaxRanks>=5, ClusterCuts::c3, world_size) "
                     "to bring up live 5-rank mesh, or pass --validate-5phone-config for offline gate.\n",
                     rank, ucuts.format_json_array().c_str(), topo.hub_rank, topo.hub_rank2,
                     topo.forward_1hop_pct, spd09_bridge::compiled_mesh_max_ranks());
        return 2;
    }

    const auto cspec = ucuts.to_cluster_spec(hub_rank, topo.hub_rank2, te_rank);

    hf::ResidentClusterContext ctx;
    ctx.rank          = rank;
    ctx.hub_rank      = hub_rank;
    ctx.te_rank       = te_rank;
    ctx.host_ref      = host_ref;
    ctx.vae_on_gpu    = true;
    ctx.cluster_spec  = cspec;
    spd09_bridge::apply_unified_cuts_to_ctx(ctx, ucuts, topo.hub_rank2);

    const bool is_v81_rank = cspec.is_hub_rank(rank);

    uint32_t dsp_gov_ds = 0u;
    if (dsp_gov_ds_arg >= 0) {
        dsp_gov_ds = static_cast<uint32_t>(std::clamp(dsp_gov_ds_arg, 0, 255));
    } else if (const char *ev_g = std::getenv("HF_DSP_GOV_DS")) {
        if (ev_g[0] != '\0') {
            dsp_gov_ds = static_cast<uint32_t>(std::clamp(std::atoi(ev_g), 0, 255));
        }
    }
    const uint32_t n_hvx_req = (dsp_gov_ds & 0xFFu) << 24u;
    if (dsp_gov_ds != 0u) {
        std::fprintf(stderr, "[K6-GOV] rank=%u dsp_gov_ds=%u n_hvx_req=0x%08x\n",
                     static_cast<unsigned>(rank), static_cast<unsigned>(dsp_gov_ds), n_hvx_req);
    }
    if (host_ref) {
        ctx.backend.init_host_ref(is_v81_rank ? HF_TARGET_HEXAGON_V81 : HF_TARGET_HEXAGON_V79);
    } else if (!ctx.backend.init_fastrpc(dsp_dir, n_hvx_req, so_override)) {
        std::fprintf(stderr, "[DAEMON-R%u] init_fastrpc failed\n", rank);
        return 3;
    }

    hf::HfDualRailTcpMesh mesh;
    mesh.set_codec_pools(&hf::WireCodecPool::tx_pool(), &hf::WireCodecPool::rx_pool());
    mesh.set_cluster_spec(cspec);
    spd09_bridge::set_secondary_hub_if_supported(mesh, topo.hub_rank2);
    std::string err;
    const auto tm0 = std::chrono::steady_clock::now();
    if (!mesh.init_mesh(rank, peers0, peers1, rail0_pct, 30000u, 180u, &err, 1500u, hub_rank, force_star_hub,
                        0u, true, -3, peers2)) {
        std::fprintf(stderr, "[DAEMON-R%u] Tri-rail mesh init failed: %s\n", rank, err.c_str());
        return 4;
    }
    ctx.cold_mesh_init_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tm0).count();

    const uint32_t b0         = ucuts.rank_begin(rank);
    const uint32_t b1         = ucuts.rank_end(rank);
    const uint16_t final_rank = ucuts.final_rank();
    const auto tl0 = std::chrono::steady_clock::now();
    {
        if (rank == 0u) {
            if (!ctx.embedders.load(resolve_shard_path(weights_dir, "global_embedders.safetensors"), &err)) {
                std::fprintf(stderr, "[DAEMON-R0] embedders load failed: %s\n", err.c_str());
                return 5;
            }
        }
        if (rank == final_rank) {
            if (!ctx.final_layer.load(resolve_shard_path(weights_dir, "final_layer.safetensors"), &err)) {
                std::fprintf(stderr, "[DAEMON-R%u] final_layer load failed: %s\n", rank, err.c_str());
                return 5;
            }
        }
        ctx.blocks.reserve(b1 - b0);
        uint64_t dma_w_bytes = 0u;
        const bool use_cr_host = (rank == 0u && b0 == 0u && b1 >= 2u &&
                                  hf::default_cr_host_cpu());
        if (use_cr_host) {
            if (!ctx.cr_host.load_pair(resolve_shard_path(weights_dir, "blk_00.safetensors"),
                                       resolve_shard_path(weights_dir, "blk_01.safetensors"), &err)) {
                std::fprintf(stderr, "[DAEMON-R0] CR0..1 host load failed: %s\n", err.c_str());
                return 5;
            }
            ctx.cr_on_host_cpu = true;
            std::fprintf(stderr, "[DAEMON-R0] CR0..1 HOST OFFLOAD ACTIVE: saved=%.2f MiB CDSP VA (host_ram=%.2f MiB)\n",
                         static_cast<double>(ctx.cr_host.cdsp_va_saved_bytes()) / 1048576.0,
                         static_cast<double>(ctx.cr_host.host_ram_bytes()) / 1048576.0);
        }
        for (uint32_t b = b0; b < b1; ++b) {
            if (use_cr_host && b < 2u) {
                ctx.blocks.push_back(nullptr);
                continue;
            }
            char fname[64];
            std::snprintf(fname, sizeof(fname), "blk_%02u.safetensors", b);
            auto blk = std::make_unique<hf::HfResidentBlockV5>();
            if (!blk->load_real(ctx.backend, resolve_shard_path(weights_dir, fname),
                                hf::imggen_block_prefix(b), &err)) {
                std::fprintf(stderr, "[DAEMON-R%u] load blk %u failed: %s\n", rank, b, err.c_str());
                return 5;
            }
            dma_w_bytes += blk->dma_va_bytes();
            ctx.blocks.push_back(std::move(blk));
        }
        bool rank_all_v6x_5op = hf::dit_v6x::is_v6x_active(&ctx.backend) && !ctx.blocks.empty();
        for (const auto &bp : ctx.blocks) {
            if (!bp) continue;
            for (int st = 0; st < 5 && rank_all_v6x_5op; ++st) {
                if (!bp->raw().route_for_step(st).full_5op_fp16) rank_all_v6x_5op = false;
            }
        }
        const bool ws_ok = rank_all_v6x_5op
            ? ctx.shared_ws.ensure_v6x_compact(ctx.backend, 4128u)
            : ctx.shared_ws.ensure(ctx.backend, 4128u);
        if (!ws_ok) {
            std::fprintf(stderr, "[DAEMON-R%u] shared_ws alloc failed\n", rank);
            return 5;
        }
        ctx.va_budget.rank                   = rank;
        ctx.va_budget.dit_weights_bytes      = dma_w_bytes;
        ctx.va_budget.dit_workspace_bytes    = ctx.shared_ws.total_bytes();
        ctx.va_budget.te_stream_pool_bytes   = (rank == te_rank && !te_st.empty()) ? (193ULL * 1024ULL * 1024ULL) : 0ULL;
        ctx.va_budget.vae_cdsp_bytes         = 0ULL;
        ctx.va_budget.fastrpc_overhead_bytes = 32ULL * 1024ULL * 1024ULL;
    }
    ctx.cold_weights_load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tl0).count();

    const bool vae_collab = (vae_mode == "4phone" || vae_mode == "5phone");
    const bool vae_5phone = (vae_mode == "5phone") || (vae_collab && world_size == 5u);
    std::vector<hf::TcpPeerEndpoint> vae_peers0, vae_peers1;
    if (vae_collab) {
        if (!vae_peers_csv.empty()) {
            if (!parse_peers_csv_n(vae_peers_csv, world_size, vae_peers0, false)) {
                std::fprintf(stderr, "[DAEMON-R%u] Invalid --vae-peers\n", rank);
                return 2;
            }
        } else {
            vae_peers0 = peers0;
            for (auto &ep : vae_peers0) ep.port = static_cast<uint16_t>(ep.port + 30u);
        }
        if (!vae_peers1_csv.empty()) {
            if (!parse_peers_csv_n(vae_peers1_csv, world_size, vae_peers1, true)) {
                std::fprintf(stderr, "[DAEMON-R%u] Invalid --vae-peers-rail1\n", rank);
                return 2;
            }
        } else if (!peers1.empty()) {
            vae_peers1 = peers1;
            for (auto &ep : vae_peers1) {
                if (ep.valid()) ep.port = static_cast<uint16_t>(ep.port + 30u);
            }
        }
    }

    const auto v7_vae_mode = hf::v7_tail::parse_v7_vae_mode_env();
    const uint32_t v7_vae_mode_code = static_cast<uint32_t>(v7_vae_mode);
    const bool want_r0_local_hybrid = (v7_vae_mode != hf::v7_tail::V7VaeOverlapMode::FOUR_PHONE_FAST);

#if defined(__ANDROID__)
    hf::HfVaeClusterService vae_svc;
    {
        hf_vae_ocl::GemmPrecision vprec = hf_vae_ocl::GemmPrecision::FAST_H16_CORE;
        if (vae_prec_s == "hybrid")       vprec = hf_vae_ocl::GemmPrecision::SMART_HYBRID;
        else if (vae_prec_s == "all_f32") vprec = hf_vae_ocl::GemmPrecision::ALL_F32_ACC;

        std::string verr;
        if (!vae_svc.init(rank, vae_st, vae_collab, vprec, vae_peers0, vae_peers1,
                          rail0_pct, hub_rank, force_star_hub, &verr, want_r0_local_hybrid)) {
            std::fprintf(stderr, "[DAEMON-R%u] Real HfVaeOclEngine init failed (%s): %s\n",
                         rank, vae_st.c_str(), verr.c_str());
            mesh.close_all();
            ctx.release_all();
            return 5;
        }
        if (rank == 0u) {
            ctx.async_vae.start(
                [&vae_svc](const hf::AsyncGpuVaeQueue::DecodeItem &it, std::vector<float> &rgb_out) -> bool {
                    return vae_svc.decode_rank0_ex(it.image_id, it.latent, it.h_lat, it.w_lat,
                                                   it.dit_still_active, rgb_out);
                },
                [&vae_svc, v7_vae_mode_code](const hf::AsyncGpuVaeQueue::DecodeItem &it, std::vector<uint8_t> &rgb_u8_out) -> bool {
                    uint32_t nans = 0u;
                    return vae_svc.decode_rank0_u8_v7(it.image_id, it.latent, it.h_lat, it.w_lat,
                                                      it.dit_still_active, v7_vae_mode_code,
                                                      rgb_u8_out, nans) && (nans == 0u);
                });
        }
    }
    const double gpu_vae_mib = static_cast<double>(vae_svc.total_gpu_bytes()) / 1048576.0;
    const bool r0_local_hybrid_ready = vae_svc.r0_local_hybrid_ready();
#else
    (void)v7_vae_mode_code;
    (void)want_r0_local_hybrid;
    {
        std::fprintf(stderr, "[DAEMON-R%u] Real GPU VAE requires Android Adreno OpenCL build!\n", rank);
        mesh.close_all();
        ctx.release_all();
        return 5;
    }
    const double gpu_vae_mib = 0.0;
    const bool r0_local_hybrid_ready = false;
#endif

    auto get_vae_mesh_info = [&](bool &dr_out, uint64_t &b0_out, uint64_t &b1_out) {
        dr_out = false; b0_out = 0u; b1_out = 0u;
#if defined(__ANDROID__)
        if (vae_collab) {
            dr_out = vae_svc.vae_dual_rail_active();
            const auto vs = vae_svc.vae_wire_stats();
            b0_out = vs.bytes_rail0_eth0;
            b1_out = vs.bytes_rail1_aware;
            return;
        }
#endif

    };

    hf::V81Tokenizer   te_tok;
    hf::V81TextEncoder te_enc;
    double cold_te_load_ms = 0.0;
    if (rank == te_rank && !te_st.empty() && !te_tok_dir.empty()) {
        const auto tte0 = std::chrono::steady_clock::now();
        std::string terr;
        hf::TeVaBudgetConfig te_vcfg{};
        te_vcfg.dit_weights_mib   = static_cast<double>(ctx.va_budget.dit_weights_bytes) / 1048576.0;
        te_vcfg.dit_workspace_mib = static_cast<double>(ctx.va_budget.dit_workspace_bytes) / 1048576.0 + 8.5;
        if (const char *ep = std::getenv("HF_TE_PIN_LAYERS")) {
            if (ep[0] != '\0' && std::strcmp(ep, "auto") != 0 && std::strcmp(ep, "AUTO") != 0) {
                const int parsed = std::atoi(ep);
                if (parsed >= 0) {
                    te_vcfg.max_pin_layers = static_cast<uint32_t>(parsed);
                }
            }
        }
        if (!te_tok.load_dir(te_tok_dir, &terr) ||
            !te_enc.load(ctx.backend, te_st, false, -2, &terr, &te_vcfg)) {
            std::fprintf(stderr, "[DAEMON-R%u] Native V81 TE load failed: %s\n", rank, terr.c_str());
            ctx.async_vae.stop();
#if defined(__ANDROID__)
            vae_svc.shutdown();
#endif
            mesh.close_all();
            ctx.release_all();
            return 5;
        }
        cold_te_load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tte0).count();
        const auto &vr = te_enc.va_budget_report();
        ctx.va_budget.te_stream_pool_bytes = static_cast<uint64_t>(vr.te_total_mib * 1048576.0);
        std::fprintf(stderr,
                     "[DAEMON-V5P2-R%u] TE_TURBO_VA pinned=%u stream_slots=%u te_mib=%.2f v81_va_gib=%.3f "
                     "uncached=%d stage_thr=%u ram_cache=%u(%.1fMiB)\n",
                     rank, vr.pinned_layers, vr.stream_slots, vr.te_total_mib, vr.total_v81_va_gib,
                     te_enc.stream_slots_uncached() ? 1 : 0, te_enc.stage_thread_count(),
                     te_enc.ram_cache_layer_count(),
                     static_cast<double>(te_enc.ram_cache_bytes()) / 1048576.0);
    }

    bool vae_htp_ready = false;
    bool vae_htp_w8a8  = false;
#if defined(__ANDROID__)
    if (!host_ref && !vae_st.empty() && hf::vae_tile_v6::resolve_vae_backend() != hf::vae_tile_v6::VaeBackendKind::OCL) {
        const double avail_va_mib = std::max(0.0, 2500.0 - ctx.va_budget.total_mib());
        std::string herr;
        if (vae_svc.attach_htp_backend(&ctx.backend, vae_st, avail_va_mib, &herr,
                                       &ctx.shared_ws.d_big1, &ctx.shared_ws.d_big0, &ctx.shared_ws.d_x)) {
            vae_htp_ready = vae_svc.htp_ready();
            vae_htp_w8a8  = vae_svc.htp_uses_w8a8();
            std::fprintf(stderr,
                         "[DAEMON-V6-R%u] HTP_VAE READY w8a8=%d weight_va_mib=%.2f avail_va_before=%.1fMiB\n",
                         rank, vae_htp_w8a8 ? 1 : 0,
                         static_cast<double>(vae_svc.htp_weight_va_bytes()) / 1048576.0,
                         avail_va_mib);
        } else {
            std::fprintf(stderr,
                         "[DAEMON-V6-R%u] HTP_VAE skipped/fallback to OCL (mode=%s): %s\n",
                         rank, hf::vae_tile_v6::vae_backend_name(hf::vae_tile_v6::resolve_vae_backend()),
                         herr.c_str());
        }
    }
#endif

    auto run_local_te = [&](const std::string &prompt, std::vector<float> &cond_out,
                            uint32_t &seq_len_out, double &ms_out, bool &hit_out) -> bool {
        if (te_enc.is_loaded() && te_tok.is_loaded()) {
            const auto t0 = std::chrono::steady_clock::now();
            const auto ids = te_tok.encode_imggen_prompt(prompt);
            if (ids.empty()) return false;
            hf::TeV81RunOptions topt{};
            topt.pad_m_align      = 1u;
            topt.exact_seq_m_exec = true;
            topt.dual_act_w8a8x2  = true;
            topt.enable_swapacc   = true;
            topt.cpu_swiglu       = false;
            topt.fused_mlp_op23   = true;
            topt.async_prefetch   = true;
            topt.use_cache        = true;
            hf::TeV81EncodeStats testats{};
            std::string terr;
            if (!te_enc.encode(ids, cond_out, topt, &testats, &terr)) {
                std::fprintf(stderr, "[DAEMON-TE-R%u] encode failed (seq=%zu): %s\n", rank, ids.size(), terr.c_str());
                std::fflush(stderr);
                return false;
            }
            seq_len_out = static_cast<uint32_t>(ids.size());
            hit_out     = testats.cache_hit;
            ms_out      = hit_out ? 0.0 : std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
            return true;
        }

        return false;
    };

    AsyncFileDumpQueue                     async_dump;
    PersistentNoisePrepPool                noise_pool;
    hf::v7_tail::V7OverlappedVaeStreamEngine v7_vae_engine(4u);
    hf::te_math::TePromptLruCache          r0_te_l0_cache(64u);
    CondFileCacheEntry                     r0_cond_file_cache{};
    R0TePrefetchCoordinator                prefetch_coord(r0_te_l0_cache);
    ClusterThermalTracker                  thermal_tracker;
    std::string                            last_ensured_out_dir;

    if (rank == 0u) {
        async_dump.start();
        noise_pool.start(4u);

#if defined(__ANDROID__)
        {
            v7_vae_engine.set_pipelined_u8_hooks(
                [&vae_svc, v7_vae_mode_code](
                    uint32_t img_id, const std::vector<float> &lat,
                    uint32_t hl, uint32_t wl, bool dit_active,
                    const hf::v7_tail::V7OverlappedVaeStreamEngine::HasNextReadyFn &has_next,
                    const hf::v7_tail::V7OverlappedVaeStreamEngine::OnDeferredCompleteFn &on_prev_done,
                    std::vector<uint8_t> &chw_u8_out, uint32_t &nans_out, bool &deferred_out,
                    hf::v7_tail::TailPng *tail_png) -> bool {
                    auto bridge_cb = [&on_prev_done](hf::HfVaeClusterService::PipelinedVaeDone &&done) {
                        if (!on_prev_done) return;
                        hf::v7_tail::V7OverlappedVaeStreamEngine::DeferredVaeResult res{};
                        res.image_id          = done.image_id;
                        res.ok                = done.ok;
                        res.vae_ms            = done.vae_ms;
                        res.nan_count         = done.nan_count;
                        res.dit_still_running = done.dit_still_active;
                        res.chw_u8            = std::move(done.rgb_chw_u8);
                        on_prev_done(std::move(res));
                    };
                    return vae_svc.decode_rank0_u8_v7_pipelined(
                        img_id, lat, hl, wl, dit_active, v7_vae_mode_code,
                        has_next, bridge_cb, chw_u8_out, nans_out, deferred_out, tail_png);
                },
                [&vae_svc](const hf::v7_tail::V7OverlappedVaeStreamEngine::OnDeferredCompleteFn &on_prev_done) {
                    auto bridge_cb = [&on_prev_done](hf::HfVaeClusterService::PipelinedVaeDone &&done) {
                        if (!on_prev_done) return;
                        hf::v7_tail::V7OverlappedVaeStreamEngine::DeferredVaeResult res{};
                        res.image_id          = done.image_id;
                        res.ok                = done.ok;
                        res.vae_ms            = done.vae_ms;
                        res.nan_count         = done.nan_count;
                        res.dit_still_running = done.dit_still_active;
                        res.chw_u8            = std::move(done.rgb_chw_u8);
                        on_prev_done(std::move(res));
                    };
                    vae_svc.flush_pipelined_gather(bridge_cb);
                });
            v7_vae_engine.start(
                [&vae_svc, v7_vae_mode_code](uint32_t img_id, const std::vector<float> &lat,
                                             uint32_t hl, uint32_t wl, bool dit_active,
                                             std::vector<uint8_t> &chw_u8_out, uint32_t &nans_out) -> bool {
                    return vae_svc.decode_rank0_u8_v7(img_id, lat, hl, wl, dit_active,
                                                      v7_vae_mode_code, chw_u8_out, nans_out);
                },
                nullptr);
        }
#endif
        prefetch_coord.start([&](const std::string &prompt, uint32_t req_id,
                                 std::vector<float> &cond_out, uint32_t &seq_out,
                                 double &ems_out, bool &hit_out) -> bool {
            if (te_rank == 0u) {
                return run_local_te(prompt, cond_out, seq_out, ems_out, hit_out);
            }
            if (mesh.send_te_req(te_rank, req_id, prompt) != hf::HF_WIRE_OK) return false;
            hf::TeRespWireHdr thdr{};
            if (mesh.recv_te_resp(te_rank, thdr, cond_out) != hf::HF_WIRE_OK) return false;
            mesh.arm_peer_quickack(te_rank);
            if (thdr.ok == 0u || cond_out.empty()) return false;
            seq_out = thdr.seq_len;
            ems_out = thdr.encode_ms;
            hit_out = (thdr.cache_hit != 0u);
            return true;
        });
    }

    {
        static constexpr uint32_t kClusterReadyMagic = 0x52445937u;
        if (rank == 0u) {
            std::atomic<uint32_t> ready_cnt{0u};
            std::vector<std::thread> rdy_thrs;
            rdy_thrs.reserve(world_size > 1u ? static_cast<size_t>(world_size - 1u) : 0u);
            for (uint16_t r = 1u; r < world_size; ++r) {
                rdy_thrs.emplace_back([&, r]() {
                    hf::HfWireHeader rhdr{};
                    std::vector<uint8_t> rraw;
                    if (mesh.recv_priority_raw_frame(r, rhdr, rraw, 90000u) == hf::HF_WIRE_OK &&
                        rhdr.msg_type == hf::HF_WIRE_MSG_CTRL_SYNC && rraw.size() == sizeof(uint32_t)) {
                        uint32_t got_magic = 0u;
                        std::memcpy(&got_magic, rraw.data(), sizeof(uint32_t));
                        if (got_magic == kClusterReadyMagic) {
                            mesh.arm_peer_quickack(r);
                            ready_cnt.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                });
            }
            for (auto &t : rdy_thrs) {
                if (t.joinable()) t.join();
            }
            if (ready_cnt.load() != static_cast<uint32_t>(world_size - 1u)) {
                std::fprintf(stderr, "[DAEMON-R0] Cluster-ready barrier failed (%u/%u workers ready)\n",
                             ready_cnt.load(), static_cast<unsigned>(world_size - 1u));
                prefetch_coord.stop();
                v7_vae_engine.stop();
                noise_pool.stop();
                async_dump.flush_and_stop();
                ctx.async_vae.stop();
#if defined(__ANDROID__)
                vae_svc.shutdown();
#endif
                mesh.close_all();
                ctx.release_all();
                return 6;
            }
        } else {
            const uint32_t magic = kClusterReadyMagic;
            if (mesh.send_raw_frame(0u, hf::HF_WIRE_MSG_CTRL_SYNC, 0u, 0u, rank,
                                    1u, sizeof(uint32_t), &magic, sizeof(uint32_t)) != hf::HF_WIRE_OK) {
                std::fprintf(stderr, "[DAEMON-R%u] Failed sending cluster-ready barrier to R0\n", rank);
                ctx.async_vae.stop();
#if defined(__ANDROID__)
                vae_svc.shutdown();
#endif
                te_enc.unload();
                mesh.close_all();
                ctx.release_all();
                return 6;
            }
        }
    }

    if (hf::cpu_aff::exp5_affinity_fix_enabled()) {
        (void)hf::wire_fast::FastWirePool::tx_pool().num_threads();
        (void)hf::wire_fast::FastWirePool::rx_pool().num_threads();
        (void)hf::FastCodecPoolV5p3::tx_pool().num_threads();
        (void)hf::FastCodecPoolV5p3::rx_pool().num_threads();
    }

    const auto main_pin = hf::cpu_aff::pin_this_thread(hf::cpu_aff::ThreadRole::FASTRPC_MAIN_DISPATCH, 0u);
    (void)main_pin;

    std::fprintf(stderr,
                 "[DAEMON-V5P2-R%u] CPU_AFFINITY %s\n",
                 rank, hf::cpu_aff::AffinityManager::instance().summary_json().c_str());
    std::fprintf(stderr,
                 "[DAEMON-V5P5-SPD09-R%u] RESIDENT READY | P=%u | runner=HfDitBlockRunnerV5 max_ops=%u skel=%s | "
                 "hub=R%u hub2=%d(1hop=%.1f%%) te=R%u | blks=[%u,%u) | cuts=%s | "
                 "dual_rail=%s(mask=0x%x,relayed=0x%x) | "
                 "cold_load=%.2fms | cold_mesh=%.2fms | CDSP_VA=%.2fMiB | GPU_VAE=%.2fMiB(%s) | TE=%s(%.2fms)\n",
                 rank, world_size, static_cast<unsigned>(HF_MAX_BATCH_OPS), ctx.backend.loaded_so().c_str(),
                 hub_rank, topo.hub_rank2, topo.forward_1hop_pct, te_rank, b0, b1,
                 ucuts.format_json_array().c_str(),
                 mesh.dual_rail_active() ? "ON" : "OFF", mesh.rail1_peer_mask(), mesh.rail1_relayed_mask(),
                 ctx.cold_weights_load_ms, ctx.cold_mesh_init_ms,
                 ctx.va_budget.total_mib(), gpu_vae_mib,
                 vae_mode.c_str(),
                 te_enc.is_loaded() ? "READY" : "OFF",
                 cold_te_load_ms);
    std::fflush(stderr);

    hf::prewarm_v6::PrewarmStateMachine prewarm_sm;
    hf::prewarm_v6::LocalRankPrewarmCallbacks local_pw_cbs{};
    local_pw_cbs.run_cdsp = [&](uint32_t &warmed_vas_out, uint64_t &pages_touched_out, double &cdsp_ms_out) -> bool {
        const auto t0 = std::chrono::steady_clock::now();
        warmed_vas_out    = 0u;
        pages_touched_out = 0u;
        size_t host_pages = 0u;
        ctx.ensure_rope(128u, 128u, 32u, 0u);
        if (!ctx.cached_rope_cs.empty()) {
            host_pages += hf::prewarm_touch_host_pages(
                ctx.cached_rope_cs.data(), ctx.cached_rope_cs.size() * sizeof(float), false);
        }
        const size_t hot_elems = static_cast<size_t>(1056u) * 3840u;
        hf::RecycleFloatVecPool::global().prefault(2u, hot_elems);
        hf::RecycleU16VecPool::global().prefault(2u, hot_elems);

        if (!ctx.backend.is_ready()) {
            pages_touched_out = host_pages;
            cdsp_ms_out = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            return true;
        }
        std::vector<hf::StaticPrewarmEntry> entries;
        entries.reserve(ctx.blocks.size() * 20u + 16u);
        for (const auto &blk : ctx.blocks) {
            if (blk) blk->raw().collect_static_prewarm_entries(entries, host_pages);
        }
        size_t cdsp_pages = 0u;
        double dsp_exec_ms = 0.0;
        const bool ok = ctx.backend.prewarm_static_entries_and_wake_hmx(
            entries, warmed_vas_out, cdsp_pages, dsp_exec_ms);
        (void)dsp_exec_ms;
        pages_touched_out = host_pages + cdsp_pages;
        cdsp_ms_out = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return ok;
    };
    local_pw_cbs.run_mesh_ring = [&](uint32_t seq_id, uint32_t ring_bytes,
                                     double &r0_ms_out, double &dr_ms_out) -> bool {
        return mesh.run_dual_rail_ring_prewarm(seq_id, ring_bytes, r0_ms_out, dr_ms_out);
    };
    local_pw_cbs.run_vae = [&](uint32_t seq_id, double &vae_ms_out) -> bool {
        vae_ms_out = 0.0;
        if (rank != 0u) return true;
#if defined(__ANDROID__)
        {
            return vae_svc.prewarm_pipeline_rank0(seq_id, vae_ms_out);
        }
#endif
        return true;
    };
    local_pw_cbs.run_te = [&](double &te_ms_out) -> bool {
        te_ms_out = 0.0;
        if (rank != te_rank) return true;
        const auto t0 = std::chrono::steady_clock::now();
        if (te_tok.is_loaded()) {
            const auto warm_ids = te_tok.encode_imggen_prompt("warmup");
            if (warm_ids.empty()) return false;
        }
        if (te_enc.is_loaded()) {
            (void)te_enc.wait_ram_warmup_done(1200u);
        }
        te_ms_out = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return true;
    };

    auto run_cluster_prewarm_rank0 = [&](uint32_t seq_id) -> hf::prewarm_v6::PrewarmStageMetrics {
        const auto t_all0 = std::chrono::steady_clock::now();
        hf::prewarm_v6::PrewarmStageMetrics m{};
        m.ranks_participated = world_size;

        hf::PrewarmReqWire req{};
        req.magic      = 0x5057524Du;
        req.seq_id     = seq_id;
        req.flags      = 0xFu;
        req.ring_bytes = 16384u;

        bool tx_all_ok = true;
        for (uint16_t r = 1u; r < world_size; ++r) {
            if (mesh.send_prewarm_req(r, req) != hf::HF_WIRE_OK) {
                tx_all_ok = false;
            }
        }
        if (!tx_all_ok) {
            m.ok = false;
            m.total_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_all0).count();
            return m;
        }

        uint32_t r0_vas = 0u;
        uint64_t r0_pgs = 0u;
        double r0_cdsp = 0.0, r0_te = 0.0, r0_rail0 = 0.0, r0_dual = 0.0, r0_vae = 0.0;
        const bool ok_cdsp = local_pw_cbs.run_cdsp(r0_vas, r0_pgs, r0_cdsp);
        const bool ok_te   = local_pw_cbs.run_te(r0_te);
        const bool ok_mesh = local_pw_cbs.run_mesh_ring(seq_id, req.ring_bytes, r0_rail0, r0_dual);
        const bool ok_vae  = local_pw_cbs.run_vae(seq_id, r0_vae);

        bool all_ok       = ok_cdsp && ok_te && ok_mesh && ok_vae;
        uint32_t sum_vas  = r0_vas;
        uint64_t sum_pgs  = r0_pgs;
        double max_cdsp   = r0_cdsp;
        double max_mesh   = r0_rail0 + r0_dual;
        double max_vae    = r0_vae;
        double max_te     = r0_te;

        for (uint16_t r = 1u; r < world_size; ++r) {
            hf::PrewarmAckWire wack{};
            if (mesh.recv_prewarm_ack(r, wack, 20000u) != hf::HF_WIRE_OK ||
                wack.seq_id != seq_id || wack.ok == 0u) {
                all_ok = false;
                continue;
            }
            mesh.arm_peer_quickack(r);
            sum_vas += wack.warmed_vas;
            sum_pgs += wack.touched_bytes / 4096ULL;
            max_cdsp = std::max(max_cdsp, wack.cdsp_ms);
            max_mesh = std::max(max_mesh, wack.mesh_ms);
            max_vae  = std::max(max_vae,  wack.vae_ms);
            max_te   = std::max(max_te,   wack.te_ms);
        }

        m.ok            = all_ok;
        m.warmed_vas    = sum_vas;
        m.pages_touched = sum_pgs;
        m.cdsp_ms       = max_cdsp;
        m.mesh_rail0_ms = r0_rail0;
        m.mesh_dual_ms  = r0_dual;
        m.mesh_ms       = max_mesh;
        m.vae_ms        = max_vae;
        m.te_ms         = max_te;
        m.total_ms      = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_all0).count();
        std::fprintf(stderr,
                     "[DAEMON-V6-PREWARM-R0] ok=%d seq=%u total_ms=%.2f (cdsp=%.2f mesh=%.2f[r0=%.2f,dr=%.2f] vae=%.2f te=%.2f) "
                     "warmed_vas=%u pages=%llu\n",
                     all_ok ? 1 : 0, seq_id, m.total_ms, m.cdsp_ms, m.mesh_ms,
                     m.mesh_rail0_ms, m.mesh_dual_ms, m.vae_ms, m.te_ms,
                     m.warmed_vas, static_cast<unsigned long long>(m.pages_touched));
        std::fflush(stderr);
        return m;
    };

    if (rank == 0u) {
        if (hf::prewarm_v6::prewarm_pipeline_enabled()) {
            (void)prewarm_sm.execute(run_cluster_prewarm_rank0, false);
        }
        v7_vae_engine.set_stream_all_png_in_tile_mode(hf::vae_tile_v6::vae_tile_mode_enabled());
        const bool ctrl_lo_only = (peers0[0].host == "127.0.0.1" || peers0[0].host == "::1");
        int ctrl_fd = create_ctrl_listener(ctrl_port, ctrl_lo_only);
        if (ctrl_fd < 0) {
            std::fprintf(stderr, "[DAEMON-V5-R0] Failed to bind control port %u\n", ctrl_port);
            prefetch_coord.stop();
            v7_vae_engine.stop();
            noise_pool.stop();
            async_dump.flush_and_stop();
            for (uint16_t r = 1u; r < world_size; ++r) mesh.send_shutdown(r);
            return 6;
        }
        std::fprintf(stderr, "[DAEMON-V5-R0] Listening for control commands on TCP :%u (lo_only=%d, P=%u)\n",
                     ctrl_port, ctrl_lo_only ? 1 : 0, world_size);
        std::fflush(stderr);

        uint32_t next_job_id = 1u;
        bool running = true;
        hf::v7_tail::InitNoiseRamCache r0_noise_ram_cache(8u);
        while (running) {
            int cfd = ::accept(ctrl_fd, nullptr, nullptr);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                break;
            }
            hf::v7_tail::BufferedCtrlLineReader ctrl_reader(cfd);
            std::string line;
            while (running && ctrl_reader.read_line(line)) {
                if (line.empty()) continue;
                if (line == "PING") {
                    bool vdr = false; uint64_t vb0 = 0u, vb1 = 0u;
                    get_vae_mesh_info(vdr, vb0, vb1);
                    const auto th_snap = thermal_tracker.last_snapshot();
                    std::ostringstream oss;
                    oss << std::fixed << std::setprecision(3)
                        << "{\"ok\":true,\"ready\":true,\"version\":\"mainline\",\"rank\":0"
                        << ",\"steps_locked\":5,\"wire0_default\":\"fp16_outlier\",\"delta4_banned\":true"
                        << ",\"op23_nf4\":" << (hf::dit_v6x::op23_nf4_requested() ? "true" : "false")
                        << ",\"attn_v8b_enable\":" << (hf::dit_v6x::attn_v8b_enable_requested() ? "true" : "false")
                        << ",\"vae_dit_overlap\":" << (hf::v7_tail::vae_dit_overlap_enabled() ? "true" : "false")
                        << ",\"spd5_01_transport\":true,\"async_fa0_service\":" << (mesh.async_fa0_service_active() ? "true" : "false")
                        << ",\"pipelined_ack\":" << (mesh.pipelined_ack_enabled() ? "true" : "false")
                        << ",\"relay_yield_chunk\":0,\"relay_slots\":" << hf::HfDualRailTcpMesh::kRelaySlots
                        << ",\"codec_pool_threads\":" << hf::FastCodecPoolV5p3::kDefaultThreads
                        << ",\"delta6_alpha_default\":true,\"steal_3pipe\":true,\"steal_default_on\":true,\"steal_enabled\":"
              << (mesh.steal_enabled() ? "true" : "false")
              << ",\"te_ram_floor_mib_default\":1100,\"four_tier_zero_split\":true,\"nf4_vlut32_supported\":true,\"hextriton_abi_v1\":true,\"htr_w2_op20\":"
              << (hf::dit_v6x::htr_w2_op20_requested() ? "true" : "false")
              << ",\"sparse_norm_w2\":" << (hf::dit_v6x::sparse_norm_w2_requested() ? "true" : "false")
              << ",\"v72_proto_b_supported\":" << (ctx.backend.supports_sparse_norm_hvx() ? "true" : "false")
              << ",\"v72_proto_b_allowed\":" << (hf::dit_v6x::sparse_norm_proto_b_allowed() ? "true" : "false")
              << ",\"v6x_nf4_supported\":" << (ctx.backend.supports_v6x_nf4_vlut32() ? "true" : "false")
              << ",\"htr_ffn_op23_mode\":\"" << hf::dit_v6x::htr_ffn_op23_mode_name(hf::dit_v6x::resolve_htr_ffn_op23_mode()) << "\""
                        << ",\"rail1b_peer_mask\":" << mesh.rail1b_peer_mask()
                        << ",\"world_size\":" << world_size
                        << ",\"final_rank\":" << ucuts.final_rank()
                        << ",\"compiled_mesh_max_ranks\":" << spd09_bridge::compiled_mesh_max_ranks()
                        << ",\"header_supports_5phone_runtime\":" << (spd09_bridge::header_supports_5phone_runtime() ? "true" : "false")
                        << ",\"dit_runner\":\"HfDitBlockRunnerV6\""
                        << ",\"dit_workspace\":\"HfDitWorkspaceV6\""
                        << ",\"hf_max_batch_ops\":" << static_cast<unsigned>(HF_MAX_BATCH_OPS)
                        << ",\"default_skel_so\":\"" << ctx.backend.loaded_so() << "\""
                        << ",\"v6x_megatile_enabled\":" << (hf::dit_v6x::is_v6x_active(&ctx.backend) ? "true" : "false")
                        << ",\"v6x_res_mode\":\"" << hf::dit_v6x::v6x_res_mode_name(hf::dit_v6x::resolve_v6x_res_mode()) << "\""
                        << ",\"v6x_f32_res_supported\":" << (ctx.backend.supports_v6x_f32_residual() ? "true" : "false")
                        << ",\"v6_bubble_crush_enabled\":" << (hf::v6_bubble_crush_enabled() ? "true" : "false")
                        << ",\"spd5_03_tx_direct_inplace\":" << (hf::tx_direct_inplace_enabled() ? "true" : "false")
                        << ",\"spd5_03_step_consistent_chunks\":true"
                        << ",\"spd5_03_inbatch_dx_discard\":true"
                        << ",\"zero_so_busy_poll\":true"
                        << ",\"async_final_layer_enabled\":" << (hf::v6_async_final_layer_enabled() ? "true" : "false")
                        << ",\"latent_wire_encoding\":\"" << hf::wire_encoding_name(hf::v6_latent_wire_encoding()) << "\""
                        << ",\"b4_default_strips\":" << hf::resolve_w2c04_multi_strip_mode(0u)
                        << ",\"exp5_affinity_fix\":" << (hf::cpu_aff::exp5_affinity_fix_enabled() ? "true" : "false")
                        << ",\"exp5_wire_pool_threads\":" << hf::wire_fast::FastWirePool::active_threads()
                        << ",\"exp5_bf16_qkv_strip\":" << (hf::dit_v6x::bf16_qkv_strip_enabled() ? "true" : "false")
                        << ",\"exp5_async_tx_b4\":" << (hf::async_tx_b4_enabled() ? "true" : "false")
                        << ",\"exp5_os2_fast_guard\":" << (hf::os2_fast_guard_enabled() ? "true" : "false")
                        << ",\"exp5_steal_tune\":" << (hf::exp5_steal_tune_enabled() ? "true" : "false")
                        << ",\"exp5_ack_window\":" << hf::exp5_ack_window_size()
                        << ",\"exp5_latent_dual_rail\":" << (hf::HfDualRailTcpMesh::latent_dual_rail_enabled() ? "true" : "false")
                        << ",\"dual_rail_v2\":" << (mesh.dual_rail_v2_active() ? "true" : "false")
                        << ",\"ring_1hop\":" << (mesh.ring_1hop_active() ? "true" : "false")
                        << ",\"max_cluster_nodes\":" << mesh.max_cluster_nodes()
                        << ",\"dr2_eth0_bytes\":" << mesh.dr2_eth0_bytes()
                        << ",\"dr2_wifi_bytes\":" << mesh.dr2_wifi_bytes()
                        << ",\"dr2_band0_preempts\":" << mesh.dr2_band0_preempts()
                        << ",\"dr2_waterfill_splits\":" << mesh.dr2_waterfill_splits()
                        << ",\"k6_op81_thr_12oct\":" << (hf::dit_v6x::op81_thr_12oct_enabled() ? "true" : "false")
                        << ",\"k6_dsp_gov_ds\":" << static_cast<unsigned>(dsp_gov_ds)
                        << ",\"k6_op_breakdown\":" << (hf::op_breakdown_enabled() ? "true" : "false")
                        << ",\"k6_vae_tail_fix\":" << (hf::vae_tail_fix_enabled() ? "true" : "false")
                        << ",\"w2_blk2_bf16_chain\":" << (hf::dit_v6x::blk2_bf16_chain_enabled() ? "true" : "false")
                        << ",\"w2_vae_pipelined_gather\":" << (hf::vae_tail_fix_enabled() ? "true" : "false")
                        << ",\"default_rail0_pct\":" << rail0_pct
                        << ",\"hub_rank\":" << hub_rank
                        << ",\"hub_rank2\":" << topo.hub_rank2
                        << ",\"dual_v81_hub\":" << (topo.dual_v81_active ? "true" : "false")
                        << ",\"forward_1hop_pct\":" << topo.forward_1hop_pct
                        << ",\"zero_forward_relay\":" << (topo.zero_forward_relay ? "true" : "false")
                        << ",\"te_rank\":" << te_rank
                        << ",\"cuts\":" << ucuts.format_json_array()
                        << ",\"cluster_spec\":" << cspec.format_summary_json()
                        << ",\"dual_rail\":" << (mesh.dual_rail_active() ? "true" : "false")
                        << ",\"tri_rail\":" << (mesh.tri_rail_active() ? "true" : "false")
                        << ",\"rail1_peer_mask\":" << mesh.rail1_peer_mask()
                        << ",\"rail1_relayed_mask\":" << mesh.rail1_relayed_mask()
                        << ",\"rail2_peer_mask\":" << mesh.rail2_peer_mask()
                        << ",\"bytes_rail2_tx\":" << mesh.bytes_rail2_tx()
                        << ",\"bytes_rail2_rx\":" << mesh.bytes_rail2_rx()
                        << ",\"rail1_reconnect_attempts\":" << mesh.rail1_reconnect_attempts()
                        << ",\"rail1_reconnect_success\":" << mesh.rail1_reconnect_success()
                        << ",\"rail2_reconnect_attempts\":" << mesh.rail2_reconnect_attempts()
                        << ",\"rail2_reconnect_success\":" << mesh.rail2_reconnect_success()
                        << ",\"vae_dual_rail\":" << (vdr ? "true" : "false")
                        << ",\"requests_served\":" << ctx.requests_served
                        << ",\"cold_weights_load_ms\":" << ctx.cold_weights_load_ms
                        << ",\"cold_mesh_init_ms\":" << ctx.cold_mesh_init_ms
                        << ",\"cdsp_va_gib\":" << ctx.va_budget.total_gib()
                        << ",\"gpu_vae_mib\":" << gpu_vae_mib
                        << ",\"te_ready\":" << ((te_rank == 0u ? te_enc.is_loaded() : (!te_st.empty())) ? "true" : "false")<< ",\"prefetch_te_supported\":true"
                        << ",\"prefetch_te_stats\":" << prefetch_coord.format_status_json()
                        << ",\"thermal_alert_level\":\"" << th_snap.alert_level << "\""
                        << ",\"bottleneck_rank\":" << th_snap.bottleneck_rank
                        << ",\"cluster_imbalance_pct\":" << th_snap.cluster_imbalance_pct
                        << ",\"cpu_affinity\":" << hf::cpu_aff::AffinityManager::instance().summary_json()
                        << ",\"cr_host_cpu\":" << (ctx.cr_on_host_cpu ? "true" : "false")
                        << ",\"v7_overlapped_vae_engine\":true"
                        << ",\"v7_vae_mode\":\"" << hf::v7_tail::v7_vae_mode_name(v7_vae_mode) << "\""
                        << ",\"v7_vae_schedule\":\"" << hf::v7_tail::v7_vae_schedule_name(hf::v7_tail::parse_v7_vae_schedule_env()) << "\""
                        << ",\"v7_vae_drain_trigger\":\"" << hf::v7_tail::v7_vae_drain_trigger_name(hf::v7_tail::parse_v7_vae_drain_trigger_env()) << "\""
                        << ",\"v7_r0_local_hybrid_ready\":" << (r0_local_hybrid_ready ? "true" : "false")
                        << ",\"cluster_ready_barrier\":true"
                        << prewarm_sm.format_ping_json_fragment()
                        << ",\"vae_tile_mode\":" << (hf::vae_tile_v6::vae_tile_mode_enabled() ? "true" : "false")
                        << ",\"vae_backend\":\"" << hf::vae_tile_v6::vae_backend_name(hf::vae_tile_v6::resolve_vae_backend()) << "\""
                        << ",\"vae_htp_ready\":" << (vae_htp_ready ? "true" : "false")
                        << ",\"vae_htp_w8a8\":" << (vae_htp_w8a8 ? "true" : "false")
#if defined(__ANDROID__)
                        << ",\"vae_tile_images\":" << vae_svc.tile_images_decoded()
                        << ",\"vae_tile_wire_saved_bytes\":" << vae_svc.tile_wire_bytes_saved()
                        << ",\"vae_htp_tiles\":" << vae_svc.htp_tiles_decoded()
#endif
                        << hf::stream::ping_capability_json_fragment()
                        << "}";
                    write_ctrl_reply(cfd, oss.str());
                } else if (line == "PREWARM" || line.rfind("PREWARM ", 0u) == 0u) {
                    const bool force_pw = (line.find("force=1") != std::string::npos) ||
                                          (line.find("refresh=1") != std::string::npos);
                    const bool was_warm = (!force_pw) && prewarm_sm.is_done();
                    const auto snap = prewarm_sm.execute(run_cluster_prewarm_rank0, force_pw);
                    write_ctrl_reply(cfd, hf::prewarm_v6::PrewarmStateMachine::format_cmd_reply_json(snap, was_warm));
                } else if (line == "PREFETCH_STATUS") {
                    write_ctrl_reply(cfd, prefetch_coord.format_status_json());
                } else if (line == "THERMAL_STATUS") {
                    write_ctrl_reply(cfd, thermal_tracker.format_status_json());
                } else if (line == "FAULT_SEVER_RAIL1") {
                    const uint32_t sev = mesh.fault_inject_sever_all_rail1_raw();
                    std::ostringstream foss;
                    foss << "{\"ok\":true,\"fault\":\"sever_rail1\",\"severed\":" << sev
                         << ",\"rail1_peer_mask\":" << mesh.rail1_peer_mask()
                         << ",\"rail2_peer_mask\":" << mesh.rail2_peer_mask() << "}";
                    write_ctrl_reply(cfd, foss.str());
                } else if (line == "FAULT_SEVER_RAIL2") {
                    uint32_t sev = 0u;
                    for (uint16_t p = 1u; p < world_size; ++p) {
                        if (mesh.fault_inject_sever_rail2_raw(p)) ++sev;
                    }
                    std::ostringstream foss;
                    foss << "{\"ok\":true,\"fault\":\"sever_rail2\",\"severed\":" << sev
                         << ",\"rail1_peer_mask\":" << mesh.rail1_peer_mask()
                         << ",\"rail2_peer_mask\":" << mesh.rail2_peer_mask() << "}";
                    write_ctrl_reply(cfd, foss.str());
                } else if (line.rfind("PREFETCH_TE", 0u) == 0u) {
                    auto pcmd = parse_prefetch_te_cmd(line);
                    if (!pcmd.valid) {
                        write_ctrl_reply(cfd, "{\"ok\":false,\"prefetch\":true,\"error\":\"bad_prefetch_te_syntax\"}");
                        continue;
                    }
                    if (pcmd.prompt.empty() && !pcmd.prompt_file.empty()) {
                        std::ifstream pf(pcmd.prompt_file);
                        if (!pf) {
                            write_ctrl_reply(cfd, "{\"ok\":false,\"prefetch\":true,\"error\":\"cannot_open_prompt_file\"}");
                            continue;
                        }
                        std::ostringstream pss;
                        pss << pf.rdbuf();
                        pcmd.prompt = pss.str();
                        while (!pcmd.prompt.empty() && (pcmd.prompt.back() == '\n' || pcmd.prompt.back() == '\r')) {
                            pcmd.prompt.pop_back();
                        }
                        if (pcmd.prompt.empty()) {
                            write_ctrl_reply(cfd, "{\"ok\":false,\"prefetch\":true,\"error\":\"empty_prompt\"}");
                            continue;
                        }
                    }
                    bool already_cached = false;
                    uint32_t seq_l = 0u;
                    double ems = 0.0;
                    bool sub_ok = true;
                    const bool queued = prefetch_coord.submit(
                        pcmd.prompt, pcmd.sync_wait, already_cached, seq_l, ems, sub_ok);
                    std::ostringstream poss;
                    poss << std::fixed << std::setprecision(3)
                         << "{\"ok\":" << (sub_ok ? "true" : "false")
                         << ",\"prefetch\":true"
                         << ",\"te_rank\":" << te_rank
                         << ",\"status\":\"" << (already_cached ? "already_cached" : (pcmd.sync_wait ? "completed" : "queued")) << "\""
                         << ",\"queued\":" << (queued ? "true" : "false")
                         << ",\"cache_hit\":" << (already_cached ? "true" : "false")
                         << ",\"seq_len\":" << seq_l
                         << ",\"te_encode_ms\":" << ems
                         << "}";
                    write_ctrl_reply(cfd, poss.str());
                } else if (line == "SHUTDOWN") {

                    prefetch_coord.stop();
                    v7_vae_engine.stop();
                    noise_pool.stop();
                    async_dump.flush_and_stop();
                    ctx.async_vae.stop();
                    uint64_t shut_os_udp = 0u;
                    uint64_t shut_os_fb  = 0u;
                    uint64_t shut_crc    = mesh.stats().crc_errors;
#if defined(__ANDROID__)
                    if (vae_collab) {
                        shut_os_udp = vae_svc.vae_oneshot_gn32_rounds();
                        shut_os_fb  = vae_svc.vae_oneshot_tcp_fallbacks();
                        shut_crc    = mesh.stats().crc_errors + vae_svc.vae_wire_stats().crc_errors;
                    }
                    vae_svc.shutdown();
#endif
                    te_enc.unload();
                    r0_te_l0_cache.clear();

                    mesh.clear_job_abort();
                    for (uint16_t r = 1u; r < world_size; ++r) {
                        (void)mesh.send_shutdown(r);
                    }
                    std::atomic<uint32_t> acked{0u};
                    std::vector<std::thread> ack_thrs;
                    ack_thrs.reserve(world_size > 1u ? static_cast<size_t>(world_size - 1u) : 0u);
                    for (uint16_t r = 1u; r < world_size; ++r) {
                        ack_thrs.emplace_back([&, r]() {
                            if (mesh.recv_shutdown_ack(r, 12000u) == hf::HF_WIRE_OK) {
                                acked.fetch_add(1u, std::memory_order_relaxed);
                            }
                        });
                    }
                    for (auto &t : ack_thrs) {
                        if (t.joinable()) t.join();
                    }
                    ctx.release_all();
                    std::fprintf(stderr,
                                 "[DAEMON-V73-TELEM-R%u] oneshot_udp_rounds=%llu tcp_fb=%llu latent_dr=%llu crc_err=%llu\n",
                                 rank,
                                 static_cast<unsigned long long>(shut_os_udp),
                                 static_cast<unsigned long long>(shut_os_fb),
                                 static_cast<unsigned long long>(mesh.latent_dual_rail_frames()),
                                 static_cast<unsigned long long>(shut_crc));
                    {
                        const auto ts = mesh.timing_stats();
                        std::fprintf(stderr,
                                     "[DAEMON-V75-TELEM-R%u] tri_rail=%u r1_mask=%u r2_mask=%u b_r0_tx=%llu b_r1_tx=%llu b_r2_tx=%llu b_r2_rx=%llu r1_drop=%llu r1_heal=%llu/%llu r2_drop=%llu r2_heal=%llu/%llu\n",
                                     rank,
                                     ts.tri_rail_active,
                                     ts.rail1_peer_mask,
                                     ts.rail2_peer_mask,
                                     static_cast<unsigned long long>(ts.bytes_rail0_tx),
                                     static_cast<unsigned long long>(ts.bytes_rail1_tx),
                                     static_cast<unsigned long long>(ts.bytes_rail2_tx),
                                     static_cast<unsigned long long>(ts.bytes_rail2_rx),
                                     static_cast<unsigned long long>(ts.rail1_drops_detected),
                                     static_cast<unsigned long long>(ts.rail1_reconnect_success),
                                     static_cast<unsigned long long>(ts.rail1_reconnect_attempts),
                                     static_cast<unsigned long long>(ts.rail2_drops_detected),
                                     static_cast<unsigned long long>(ts.rail2_reconnect_success),
                                     static_cast<unsigned long long>(ts.rail2_reconnect_attempts));
                    }
                    std::ostringstream soss;
                    soss << "{\"ok\":true,\"shutdown\":true,\"clean_teardown\":true"
                         << ",\"world_size\":" << world_size
                         << ",\"acked_workers\":" << acked.load()
                         << ",\"expected_workers\":" << (world_size - 1u)
                         << ",\"vae_oneshot_udp_rounds\":" << shut_os_udp
                         << ",\"vae_oneshot_tcp_fallback\":" << shut_os_fb
                         << ",\"latent_dual_rail_frames\":" << mesh.latent_dual_rail_frames()
                         << ",\"mesh_crc_errors\":" << shut_crc
                         << ",\"rail0_buf_promoted_16m\":" << mesh.rail0_buf_promoted_16m() << "}";
                    write_ctrl_reply(cfd, soss.str());
                    running = false;
                } else if (line.rfind("INFER", 0u) == 0u) {
                    const auto t_infer0 = std::chrono::steady_clock::now();
                    hf::JobSpecWire job{};
                    std::string req_out = default_out, cond_p, noise_p, prompt_file, inline_prompt;
                    bool live_te = false;
                    bool write_files = true;
                    hf::stream::InferStreamOpts stream_opts{};
                    if (!parse_infer_cmd(line, next_job_id++, job, req_out,
                                         cond_p, noise_p, live_te, prompt_file, inline_prompt, write_files,
                                         &stream_opts)) {
                        write_ctrl_reply(cfd, "{\"ok\":false,\"error\":\"bad_infer_syntax_or_non5_steps\"}");
                        continue;
                    }
                    if (job.w_lat == 0u || job.h_lat == 0u || (job.w_lat & 1u) != 0u || (job.h_lat & 1u) != 0u ||
                        static_cast<uint64_t>(job.w_lat) * job.h_lat > 16384u) {
                        write_ctrl_reply(cfd, "{\"ok\":false,\"error\":\"invalid_latent_dims\"}");
                        continue;
                    }
                    if (vae_collab && ((job.flags & hf::kJobFlagSkipVae) == 0u)) {
                        bool vae_dims_ok = false;
                        if (vae_5phone) {
                            const auto vae_chk = plan_vae_5strips_balanced(
                                static_cast<int>(job.h_lat), static_cast<int>(job.w_lat),
                                8, static_cast<int>(hub_rank), topo.hub_rank2);
                            vae_dims_ok = vae_chk.valid;
                        } else {
                            const auto vae_chk = hf::zb::plan_vae_4strips_balanced(
                                static_cast<int>(job.h_lat), static_cast<int>(job.w_lat),
                                8, static_cast<int>(hub_rank % 4u));
                            vae_dims_ok = vae_chk.valid;
                        }
                        if (!vae_dims_ok) {
                            write_ctrl_reply(cfd, "{\"ok\":false,\"error\":\"invalid_collab_vae_dims\"}");
                            continue;
                        }
                    }

                    struct ScopedPrefetchPause {
                        R0TePrefetchCoordinator &c;
                        bool active = false;
                        ~ScopedPrefetchPause() { if (active) c.resume_after_infer(); }
                    } pf_guard{prefetch_coord, false};

                    std::vector<float> cond_raw;
                    double te_encode_ms   = 0.0;
                    double te_rpc_wire_ms = 0.0;
                    uint32_t te_seq_len   = 0u;
                    bool live_te_used     = false;
                    bool te_cache_hit     = false;
                    bool te_prefetch_hit  = false;

                    const size_t lat_el = static_cast<size_t>(16u) * job.h_lat * job.w_lat;
                    const uint32_t total_imgs = std::max<uint32_t>(1u, job.batch_size) *
                                                std::max<uint32_t>(1u, static_cast<uint32_t>(job.queue_batches));
                    std::vector<std::vector<float>> init_lats(total_imgs);
                    bool noises_ready    = false;
                    bool noise_file_fail = false;

                    auto load_noise_file_if_needed = [&]() -> bool {
                        if (noise_p.empty()) return true;
                        if (!r0_noise_ram_cache.load_or_get(noise_p, lat_el, init_lats[0]) ||
                            init_lats[0].size() != lat_el) {
                            std::ostringstream eoss;
                            eoss << "{\"ok\":false,\"error\":\"init_noise_load_or_shape_mismatch\""
                                 << ",\"expected_elems\":" << lat_el
                                 << ",\"actual_elems\":" << init_lats[0].size()
                                 << ",\"h_lat\":" << job.h_lat
                                 << ",\"w_lat\":" << job.w_lat << "}";
                            write_ctrl_reply(cfd, eoss.str());
                            noise_file_fail = true;
                            return false;
                        }
                        return true;
                    };

                    auto prepare_init_noises_sync = [&]() -> bool {
                        if (noises_ready) return true;
                        if (!load_noise_file_if_needed()) return false;
                        noise_pool.run_sync(job.seed, total_imgs, lat_el, !noise_p.empty(), init_lats);
                        noises_ready = true;
                        return true;
                    };

                    prefetch_coord.quiesce_for_infer([&]() {
                        if (noise_p.empty()) {
                            noise_pool.run_sync(job.seed, total_imgs, lat_el, false, init_lats);
                            noises_ready = true;
                        }
                    });
                    pf_guard.active = true;

                    {
                        if (live_te) {
                            std::string prompt = "A candid portrait photo of a person in a sunlit cozy cafe, soft window light, 35mm film";
                            if (!inline_prompt.empty()) {
                                prompt = inline_prompt;
                            } else if (!prompt_file.empty()) {
                                std::ifstream pf(prompt_file);
                                if (!pf) {
                                    write_ctrl_reply(cfd, "{\"ok\":false,\"error\":\"cannot_open_prompt_file\"}");
                                    continue;
                                }
                                std::ostringstream pss;
                                pss << pf.rdbuf();
                                prompt = pss.str();
                                while (!prompt.empty() && (prompt.back() == '\n' || prompt.back() == '\r')) prompt.pop_back();
                            }

                            if (r0_te_l0_cache.lookup(prompt, cond_raw, &te_seq_len) && !cond_raw.empty()) {
                                te_encode_ms    = 0.0;
                                te_cache_hit    = true;
                                te_prefetch_hit = prefetch_coord.consume_prefetched_hit(prompt);
                            } else if (te_rank == 0u) {
                                if (!run_local_te(prompt, cond_raw, te_seq_len, te_encode_ms, te_cache_hit)) {
                                    write_ctrl_reply(cfd, "{\"ok\":false,\"error\":\"live_te_encode_failed\"}");
                                    continue;
                                }
                                r0_te_l0_cache.insert(prompt, te_seq_len, cond_raw);
                            } else {

                                const auto t_te_rpc0 = std::chrono::steady_clock::now();
                                if (mesh.send_te_req(te_rank, job.job_id, prompt) != hf::HF_WIRE_OK) {
                                    write_ctrl_reply(cfd, "{\"ok\":false,\"error\":\"remote_te_encode_failed\"}");
                                    continue;
                                }
                                const bool noise_ok = prepare_init_noises_sync();
                                hf::TeRespWireHdr thdr{};
                                const auto trc = mesh.recv_te_resp(te_rank, thdr, cond_raw);
                                mesh.arm_peer_quickack(te_rank);
                                const double te_rpc_total_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t_te_rpc0).count();
                                if (!noise_ok) continue;
                                if (trc != hf::HF_WIRE_OK || thdr.ok == 0u || cond_raw.empty()) {
                                    write_ctrl_reply(cfd, "{\"ok\":false,\"error\":\"remote_te_encode_failed\"}");
                                    continue;
                                }
                                te_seq_len     = thdr.seq_len;
                                te_encode_ms   = thdr.encode_ms;
                                te_rpc_wire_ms = std::max(0.0, te_rpc_total_ms - thdr.encode_ms);
                                te_cache_hit   = (thdr.cache_hit != 0u);
                                r0_te_l0_cache.insert(prompt, te_seq_len, cond_raw);
                            }
                            job.n_txt_raw = te_seq_len;
                            live_te_used  = true;
                        } else {
                            if (cond_p.empty() || !read_cond_f32_cached(cond_p, r0_cond_file_cache, cond_raw)) {
                                write_ctrl_reply(cfd, "{\"ok\":false,\"error\":\"missing_or_invalid_cond_f32\"}");
                                continue;
                            }
                            te_seq_len    = static_cast<uint32_t>(cond_raw.size() / 2560u);
                            job.n_txt_raw = te_seq_len;
                        }
                    }

                    bool noise_launched_async = false;
                    if (!noises_ready) {
                        if (!load_noise_file_if_needed()) continue;
                        noise_pool.launch_async(job.seed, total_imgs, lat_el, !noise_p.empty(), &init_lats);
                        noise_launched_async = true;
                    }
                    if (write_files && !req_out.empty() && req_out != last_ensured_out_dir) {
                        ensure_dir(req_out);
                        last_ensured_out_dir = req_out;
                    }

                    bool bcast_ok = true;
                    for (uint16_t r = 1u; r < world_size; ++r) {
                        if (mesh.send_job_spec(r, job) != hf::HF_WIRE_OK) bcast_ok = false;
                    }
                    if (noise_launched_async) {
                        noise_pool.wait();
                        noises_ready = true;
                    }
                    if (!bcast_ok) {
                        mesh.abort_io();
                        write_ctrl_reply(cfd, "{\"ok\":false,\"error\":\"broadcast_failed\"}");
                        running = false;
                        break;
                    }

                    std::unique_ptr<hf::stream::CtrlStreamWriter> stream_writer;
                    std::unique_ptr<hf::stream::AsyncStreamImagePipeline> stream_pipe;
                    hf::stream::JobStreamCallbacks stream_cb{};
                    const uint32_t loc_jid   = job.job_id;
                    const uint32_t loc_seed  = job.seed;
                    const uint32_t loc_wpx   = static_cast<uint32_t>(job.w_lat) * 8u;
                    const uint32_t loc_hpx   = static_cast<uint32_t>(job.h_lat) * 8u;
                    const bool use_v7_overlapped_vae =
                        stream_opts.stream_events && !write_files && ((job.flags & hf::kJobFlagSkipVae) == 0u);
                    hf::v7_tail::V7TailTelemetry v7_tel{};
                    bool v7_tel_valid = false;
                    if (stream_opts.stream_events) {
                        stream_writer = std::make_unique<hf::stream::CtrlStreamWriter>(cfd);
                        if (live_te_used) {
                            stream_writer->send_te_event(loc_jid, te_seq_len, te_encode_ms, te_cache_hit);
                        }
                        stream_cb.on_step = [&stream_writer, loc_jid](uint32_t done, uint32_t total,
                                                                      uint32_t img_id, uint32_t fd_c, uint32_t ft_c) {
                            stream_writer->send_step_event(loc_jid, done, total, img_id, fd_c, ft_c);
                        };
                        if (use_v7_overlapped_vae) {

                            v7_vae_engine.set_stream_all_png_in_tile_mode(hf::vae_tile_v6::vae_tile_mode_enabled());
                            const auto fast_codec = hf::stream::AsyncStreamImagePipeline::map_fast_codec(stream_opts.format);
                            v7_vae_engine.begin_job(cfd, &stream_writer->write_mutex(), loc_jid, loc_seed,
                                                    loc_wpx, loc_hpx, total_imgs, fast_codec);
                            stream_cb.on_final_latent = [&v7_vae_engine](uint32_t img_id, uint32_t hl, uint32_t wl,
                                                                         std::vector<float> &&lat) {
                                v7_vae_engine.submit_final_latent_immediate(img_id, hl, wl, std::move(lat));
                            };
                            stream_cb.on_vae_drain_ready = [&v7_vae_engine]() {
                                v7_vae_engine.release_drain_window();
                            };
                            stream_cb.on_dit_complete = [&v7_vae_engine]() {
                                hf::vae_cdsp_window().notify_dit_tail_burst();
                                v7_vae_engine.notify_dit_complete();
                            };
                            stream_cb.wait_final_vae = [&v7_vae_engine, &v7_tel, &v7_tel_valid, total_imgs](
                                                           double &vae_tail_out, double &vae_sum_out,
                                                           double &vae_hidden_out, uint32_t &nans_out) -> bool {
                                v7_tel = v7_vae_engine.wait_job_complete();
                                v7_tel_valid   = true;
                                vae_tail_out   = v7_tel.vae_exposed_tail_ms;
                                vae_sum_out    = v7_tel.vae_sum_ms;
                                vae_hidden_out = v7_tel.vae_hidden_ms;
                                nans_out       = v7_tel.nonfinite_count;
                                return v7_tel.all_ok && v7_tel.images_decoded == total_imgs;
                            };
                            stream_cb.on_job_abort = [&v7_vae_engine]() {
                                v7_vae_engine.abort_job();
                            };
                        } else {
                            stream_pipe = std::make_unique<hf::stream::AsyncStreamImagePipeline>(
                                *stream_writer, loc_jid, loc_seed, loc_wpx, loc_hpx, stream_opts);
                            ctx.async_vae.set_prefer_u8_mode(!write_files);
                            ctx.async_vae.set_on_decoded([&stream_pipe](hf::AsyncGpuVaeQueue::DecodeResult &&dr) {
                                if (dr.ok) {
                                    if (dr.is_u8 && !dr.rgb_chw_u8.empty()) {
                                        stream_pipe->enqueue_u8(dr.image_id, dr.wall_ms, std::move(dr.rgb_chw_u8));
                                    } else if (!dr.rgb_chw.empty()) {
                                        stream_pipe->enqueue(dr.image_id, dr.wall_ms, std::move(dr.rgb_chw));
                                    }
                                }
                            });
                        }
                    }

                    struct ScopedDitBusyGuard {
                        hf::V81TextEncoder *enc = nullptr;
                        explicit ScopedDitBusyGuard(hf::V81TextEncoder *e) : enc(e) {
                            if (enc && enc->is_loaded()) enc->set_dit_busy(true);
                        }
                        ~ScopedDitBusyGuard() {
                            if (enc && enc->is_loaded()) enc->set_dit_busy(false);
                        }
                    } dit_busy_guard(&te_enc);

                    hf::JobRunOutcome outcome{};
                    const bool ok = hf::execute_resident_job(
                        ctx, mesh, job, init_lats, cond_raw, outcome,
                        stream_opts.stream_events ? &stream_cb : nullptr);
                    if (stream_opts.stream_events) {
                        if (use_v7_overlapped_vae && !v7_tel_valid) {
                            v7_vae_engine.abort_job();
                        }
                        if (!use_v7_overlapped_vae) {
                            ctx.async_vae.set_on_decoded(nullptr);
                            ctx.async_vae.set_prefer_u8_mode(false);
                        }
                    }
                    bool fatal_mesh_break = false;
                    if (!ok) {
                        fatal_mesh_break = !mesh.last_resync_ok();
                        mesh.clear_job_abort();
                    }
                    bool vdr = false; uint64_t vb0 = 0u, vb1 = 0u;
                    get_vae_mesh_info(vdr, vb0, vb1);

                    double   rank_comp[hf::kClusterMaxRanks] = {};
                    uint32_t rank_blks[hf::kClusterMaxRanks] = {};
                    for (uint32_t r = 0u; r < static_cast<uint32_t>(world_size) && r < hf::kClusterMaxRanks; ++r) {
                        const auto rt = spd09_bridge::get_outcome_tel(outcome, r);
                        rank_comp[r] = rt.dit_compute_ms;
                        rank_blks[r] = rt.blocks_executed;
                    }
                    const auto therm_rep = thermal_tracker.update(
                        world_size, hub_rank, ucuts, model_profile,
                        job.w_lat, job.h_lat, rank_comp, rank_blks);

                    hf::stream::StreamPipelineStats sp_st{};
                    double extra_stream_tail_ms = 0.0;
                    if (stream_opts.stream_events && stream_writer) {
                        if (use_v7_overlapped_vae) {
                            sp_st.images_sent     = v7_tel.images_streamed;
                            sp_st.nonfinite_count = v7_tel.nonfinite_count;
                            sp_st.total_bytes     = v7_tel.total_wire_bytes;
                            sp_st.encode_sum_ms   = v7_tel.encode_sum_ms;
                            sp_st.send_sum_ms     = v7_tel.send_sum_ms;
                            sp_st.first_image_ms  = v7_tel.first_image_sent_ms;
                            sp_st.tail_wait_ms    = v7_tel.stream_exposed_tail_ms;
                            sp_st.all_ok          = v7_tel.all_ok && v7_tel_valid;

                            extra_stream_tail_ms  = 0.0;
                        } else if (stream_pipe) {
                            stream_pipe->finish_and_stats(sp_st);
                            extra_stream_tail_ms = sp_st.tail_wait_ms;
                        }
                    }

                    const double pre_reply_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_infer0).count();
                    const double r0_ctrl_ov_ms = std::max(
                        0.0, pre_reply_ms - spd09_bridge::get_outcome_tel(outcome, 0u).total_req_wall_ms -
                                 te_encode_ms - te_rpc_wire_ms - extra_stream_tail_ms);

                    const std::string rep = format_job_outcome_json(
                        ctx, ucuts, topo, therm_rep, mesh, job, outcome,
                        live_te_used, te_encode_ms, te_seq_len, te_cache_hit, te_prefetch_hit,
                        r0_ctrl_ov_ms, vdr, vb0, vb1, te_rpc_wire_ms, extra_stream_tail_ms,
                        hf::v7_tail::v7_vae_mode_name(v7_vae_mode), use_v7_overlapped_vae);
                    if (stream_opts.stream_events && stream_writer) {
                        stream_writer->send_json_line(
                            hf::stream::wrap_outcome_json_as_done_event(rep, stream_opts, sp_st));
                    } else {

                        write_ctrl_reply(cfd, rep);
                    }

                    pf_guard.active = false;
                    if (!fatal_mesh_break) {
                        prefetch_coord.resume_after_infer();
                    } else {
                        std::fprintf(stderr,
                                     "[DAEMON-SPD5_01-R0] Job %u fatal mesh break (resync failed) -> clean exit so 8812 unlocks busy=false\n",
                                     job.job_id);
                        std::fflush(stderr);
                        running = false;
                    }

                    if (ok && write_files && !stream_opts.stream_events && !req_out.empty()) {

                        for (uint32_t img = 0u; img < outcome.final_rgbs.size(); ++img) {
                            async_dump.enqueue_f32(
                                req_out + "/job" + std::to_string(job.job_id) + "_img" +
                                    std::to_string(img) + "_rgb.f32",
                                std::move(outcome.final_rgbs[img]));
                        }
                        for (uint32_t img = 0u; img < outcome.final_latents.size(); ++img) {
                            async_dump.enqueue_f32(
                                req_out + "/job" + std::to_string(job.job_id) + "_img" +
                                    std::to_string(img) + "_latent.f32",
                                std::move(outcome.final_latents[img]));
                        }
                        if (!outcome.step0_vpred.empty()) {
                            async_dump.enqueue_f32(
                                req_out + "/job" + std::to_string(job.job_id) + "_step0_vpred.f32",
                                std::move(outcome.step0_vpred));
                        }
                        async_dump.enqueue_text(
                            req_out + "/job" + std::to_string(job.job_id) + "_telemetry.json", rep);
                    } else {

                        if (!outcome.final_rgbs.empty()) {
                            async_dump.enqueue_deferred_free(std::move(outcome.final_rgbs));
                        }
                        if (!outcome.final_latents.empty()) {
                            async_dump.enqueue_deferred_free(std::move(outcome.final_latents));
                        }
                    }
                    if (!init_lats.empty()) {
                        async_dump.enqueue_deferred_free(std::move(init_lats));
                    }
                    if (!cond_raw.empty()) {
                        async_dump.enqueue_deferred_free_vec(std::move(cond_raw));
                    }
                    (void)noise_file_fail;
                } else {
                    write_ctrl_reply(cfd, "{\"ok\":false,\"error\":\"unknown_cmd\"}");
                }
            }
            ::close(cfd);
        }
        ::close(ctrl_fd);
    } else {

        for (;;) {
            hf::HfWireMsgType mt = hf::HF_WIRE_MSG_CTRL_JOB;
            hf::JobSpecWire job{};
            std::string te_prompt;
            uint32_t msg_jid = 0u;
            hf::PrewarmReqWire pw_req{};
            if (mesh.recv_ctrl_msg(0u, mt, job, te_prompt, msg_jid, &pw_req) != hf::HF_WIRE_OK) {
                std::fprintf(stderr, "[DAEMON-V5-R%u] Control link closed/error\n", rank);
                ctx.release_all();
                return 7;
            }
            if (mt == hf::HF_WIRE_MSG_CTRL_SHUTDOWN) break;
            if (mt == hf::HF_WIRE_MSG_CTRL_PREWARM_REQ) {
                mesh.arm_peer_quickack(0u);
                const auto wack = hf::prewarm_v6::execute_worker_prewarm(rank, pw_req, local_pw_cbs);
                if (mesh.send_prewarm_ack(0u, wack) != hf::HF_WIRE_OK) break;
                continue;
            }
            if (mt == hf::HF_WIRE_MSG_TE_REQ) {
                mesh.arm_peer_quickack(0u);
                std::vector<float> cond_raw;
                hf::TeRespWireHdr thdr{};
                uint32_t seq_l = 0u;
                double ems = 0.0;
                bool chit = false;
                const bool ok = run_local_te(te_prompt, cond_raw, seq_l, ems, chit);
                thdr.seq_len   = seq_l;
                thdr.hidden    = 2560u;
                thdr.cache_hit = chit ? 1u : 0u;
                thdr.ok        = ok ? 1u : 0u;
                thdr.encode_ms = ems;
                if (mesh.send_te_resp(0u, msg_jid, thdr, cond_raw) != hf::HF_WIRE_OK) break;
                continue;
            }
            struct WorkerDitBusyGuard {
                hf::V81TextEncoder *enc = nullptr;
                explicit WorkerDitBusyGuard(hf::V81TextEncoder *e) : enc(e) {
                    if (enc && enc->is_loaded()) enc->set_dit_busy(true);
                }
                ~WorkerDitBusyGuard() {
                    if (enc && enc->is_loaded()) enc->set_dit_busy(false);
                }
            } w_dit_busy(&te_enc);
            hf::JobRunOutcome outcome{};
            if (!hf::execute_resident_job(ctx, mesh, job, {}, {}, outcome)) {

                const bool clean_resync = mesh.last_resync_ok();
                std::fprintf(stderr,
                             "[DAEMON-V5-R%u] Job %u execution failed (cluster_resync=%s, keeping_resident=%s)\n",
                             rank, job.job_id, clean_resync ? "OK" : "FATAL_BREAK", clean_resync ? "YES" : "NO");
                std::fflush(stderr);
                mesh.clear_job_abort();
                if (!clean_resync) break;
                continue;
            }
        }

        ctx.async_vae.stop();
        uint64_t w_os_udp = 0u;
        uint64_t w_os_fb  = 0u;
        uint64_t w_crc    = mesh.stats().crc_errors;
#if defined(__ANDROID__)
        if (vae_collab) {
            w_os_udp = vae_svc.vae_oneshot_gn32_rounds();
            w_os_fb  = vae_svc.vae_oneshot_tcp_fallbacks();
            w_crc    = mesh.stats().crc_errors + vae_svc.vae_wire_stats().crc_errors;
        }
        vae_svc.shutdown();
#endif
        std::fprintf(stderr,
                     "[DAEMON-V73-TELEM-R%u] oneshot_udp_rounds=%llu tcp_fb=%llu latent_dr=%llu crc_err=%llu\n",
                     rank,
                     static_cast<unsigned long long>(w_os_udp),
                     static_cast<unsigned long long>(w_os_fb),
                     static_cast<unsigned long long>(mesh.latent_dual_rail_frames()),
                     static_cast<unsigned long long>(w_crc));
        {
            const auto ts = mesh.timing_stats();
            std::fprintf(stderr,
                         "[DAEMON-V75-TELEM-R%u] tri_rail=%u r1_mask=%u r2_mask=%u b_r0_tx=%llu b_r1_tx=%llu b_r2_tx=%llu b_r2_rx=%llu r1_drop=%llu r1_heal=%llu/%llu r2_drop=%llu r2_heal=%llu/%llu\n",
                         rank,
                         ts.tri_rail_active,
                         ts.rail1_peer_mask,
                         ts.rail2_peer_mask,
                         static_cast<unsigned long long>(ts.bytes_rail0_tx),
                         static_cast<unsigned long long>(ts.bytes_rail1_tx),
                         static_cast<unsigned long long>(ts.bytes_rail2_tx),
                         static_cast<unsigned long long>(ts.bytes_rail2_rx),
                         static_cast<unsigned long long>(ts.rail1_drops_detected),
                         static_cast<unsigned long long>(ts.rail1_reconnect_success),
                         static_cast<unsigned long long>(ts.rail1_reconnect_attempts),
                         static_cast<unsigned long long>(ts.rail2_drops_detected),
                         static_cast<unsigned long long>(ts.rail2_reconnect_success),
                         static_cast<unsigned long long>(ts.rail2_reconnect_attempts));
        }
        te_enc.unload();
        ctx.release_all();
        mesh.clear_job_abort();
        (void)mesh.send_shutdown_ack(0u);
        mesh.graceful_drain_peer_prio(0u, 250);
    }

    mesh.abort_io();
    mesh.close_all();
    std::fprintf(stderr, "[DAEMON-V5-R%u] CLEAN SHUTDOWN\n", rank);
    std::fflush(stderr);
    return 0;
}

#endif

}

int main(int argc, char **argv) {
    if (argc < 2) {
        return 1;
    }
    if (std::strcmp(argv[1], "--zb-plan") == 0) {
        return cmd_zb_plan(argc, argv);
    }
#if !defined(_WIN32)
    if (std::strcmp(argv[1], "--daemon") == 0) {
        return cmd_daemon(argc, argv);
    }
#endif
    std::fprintf(stderr,
                 "Usage: %s [--zb-plan | --daemon ...]\n",
                 argv[0]);
    return 1;
}
