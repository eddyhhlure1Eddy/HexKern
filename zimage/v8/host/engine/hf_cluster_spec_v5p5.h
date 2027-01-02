#ifndef HF_CLUSTER_SPEC_V5P5_H
#define HF_CLUSTER_SPEC_V5P5_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace hf {

static constexpr uint32_t kClusterMinRanks    = 2u;
static constexpr uint32_t kClusterMaxRanks    = 16u;
static constexpr uint32_t kClusterTotalBlocks = 34u;

struct ClusterSpec {
    uint16_t                                     world_size   = 4u;
    uint16_t                                     hub_rank     = 1u;
    int                                          hub_rank2    = -1;
    uint16_t                                     te_rank      = 1u;
    uint32_t                                     total_blocks = kClusterTotalBlocks;
    std::array<uint32_t, kClusterMaxRanks - 1u>  cuts         = {
        9u, 19u, 26u, 34u, 34u, 34u, 34u, 34u, 34u, 34u, 34u, 34u, 34u, 34u, 34u
    };

    uint16_t num_cuts() const {
        return (world_size > 1u) ? static_cast<uint16_t>(world_size - 1u) : 0u;
    }

    uint16_t final_rank() const {
        return (world_size > 0u) ? static_cast<uint16_t>(world_size - 1u) : 0u;
    }

    uint32_t rank_bitmask() const {
        const uint32_t ws = std::clamp<uint32_t>(world_size, kClusterMinRanks, kClusterMaxRanks);
        return (ws >= 32u) ? 0xFFFFFFFFu : ((1u << ws) - 1u);
    }

    bool dual_v81_active() const {
        return (hub_rank2 >= 0) &&
               (hub_rank2 < static_cast<int>(world_size)) &&
               (static_cast<uint16_t>(hub_rank2) != hub_rank);
    }

    bool is_hub_rank(uint32_t r) const {
        if (r >= static_cast<uint32_t>(world_size)) return false;
        if (r == static_cast<uint32_t>(hub_rank)) return true;
        return dual_v81_active() && (r == static_cast<uint32_t>(hub_rank2));
    }

    static bool is_forward_adjacent(uint32_t u, uint32_t v) {
        return (u + 1u == v) || (v + 1u == u);
    }

    bool is_forward_hop_1hop_direct(uint32_t src_rank) const {
        if (src_rank + 1u >= static_cast<uint32_t>(world_size)) return false;
        return is_hub_rank(src_rank) || is_hub_rank(src_rank + 1u);
    }

        uint32_t forward_hops_total() const {
        return (world_size > 1u) ? static_cast<uint32_t>(world_size - 1u) : 0u;
    }

    uint32_t forward_direct_1hop_count() const {
        uint32_t cnt = 0u;
        const uint32_t nh = forward_hops_total();
        for (uint32_t h = 0u; h < nh; ++h) {
            if (is_forward_hop_1hop_direct(h)) ++cnt;
        }
        return cnt;
    }

    uint32_t forward_2hop_relayed_count() const {
        return forward_hops_total() - forward_direct_1hop_count();
    }

    double forward_1hop_pct() const {
        const uint32_t nh = forward_hops_total();
        if (nh == 0u) return 0.0;
        return 100.0 * static_cast<double>(forward_direct_1hop_count()) / static_cast<double>(nh);
    }

    bool zero_forward_relay() const {
        return forward_2hop_relayed_count() == 0u;
    }

    uint32_t rank_begin(uint32_t rank) const {
        if (rank == 0u) return 0u;
        if (rank < static_cast<uint32_t>(world_size)) return cuts[rank - 1u];
        return total_blocks;
    }

    uint32_t rank_end(uint32_t rank) const {
        if (rank + 1u < static_cast<uint32_t>(world_size)) return cuts[rank];
        return total_blocks;
    }

    bool valid() const {
        if (world_size < kClusterMinRanks || world_size > kClusterMaxRanks) return false;
        if (total_blocks < static_cast<uint32_t>(world_size)) return false;
        if (hub_rank >= world_size) return false;
        if (hub_rank2 != -1) {
            if (hub_rank2 < 0 || hub_rank2 >= static_cast<int>(world_size)) return false;
            if (static_cast<uint16_t>(hub_rank2) == hub_rank) return false;
        }
        if (te_rank >= world_size) return false;
        const uint16_t nc = num_cuts();
        uint32_t prev = 0u;
        for (uint16_t i = 0u; i < nc; ++i) {
            if (cuts[i] <= prev || cuts[i] >= total_blocks) return false;
            prev = cuts[i];
        }
        return true;
    }

    std::string format_cuts_json() const {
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

    std::string format_summary_json() const {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "{\"world_size\":" << world_size
            << ",\"final_rank\":" << final_rank()
            << ",\"hub_rank\":" << hub_rank
            << ",\"hub_rank2\":" << hub_rank2
            << ",\"te_rank\":" << te_rank
            << ",\"dual_v81_active\":" << (dual_v81_active() ? "true" : "false")
            << ",\"forward_hops_total\":" << forward_hops_total()
            << ",\"forward_direct_1hop\":" << forward_direct_1hop_count()
            << ",\"forward_2hop_relayed\":" << forward_2hop_relayed_count()
            << ",\"forward_1hop_pct\":" << forward_1hop_pct()
            << ",\"zero_forward_relay\":" << (zero_forward_relay() ? "true" : "false")
            << ",\"return_hop_eth0_only\":true"
            << ",\"cuts\":" << format_cuts_json()
            << "}";
        return oss.str();
    }

    static ClusterSpec make_4phone(uint16_t hub = 1u, uint16_t te = 1u,
                                   const std::array<uint32_t, 3> &c = {10u, 19u, 27u},
                                   uint32_t total_blks = kClusterTotalBlocks) {
        ClusterSpec s{};
        s.world_size   = 4u;
        s.hub_rank     = (hub < 4u) ? hub : 1u;
        s.hub_rank2    = -1;
        s.te_rank      = (te < 4u) ? te : s.hub_rank;
        s.total_blocks = total_blks;
        s.cuts.fill(total_blks);
        s.cuts[0] = c[0];
        s.cuts[1] = c[1];
        s.cuts[2] = c[2];
        return s;
    }

    static ClusterSpec make_5phone_dualv81(bool warm = false, uint16_t te = 3u,
                                           uint32_t total_blks = kClusterTotalBlocks) {
        ClusterSpec s{};
        s.world_size   = 5u;
        s.hub_rank     = 1u;
        s.hub_rank2    = 3;
        s.te_rank      = (te < 5u) ? te : 3u;
        s.total_blocks = total_blks;
        s.cuts.fill(total_blks);
        const std::array<uint32_t, 4> c5 = warm ? std::array<uint32_t, 4>{8u, 16u, 22u, 29u}
                                                : std::array<uint32_t, 4>{7u, 15u, 20u, 27u};
        for (size_t i = 0u; i < c5.size(); ++i) s.cuts[i] = c5[i];
        return s;
    }

    static ClusterSpec make_dynamic(uint16_t ws, uint16_t hub = 1u, int hub2 = -2,
                                    int te = -1, bool warm = false,
                                    uint32_t total_blks = kClusterTotalBlocks) {
        ClusterSpec s{};
        s.world_size   = static_cast<uint16_t>(std::clamp<uint32_t>(ws, kClusterMinRanks, kClusterMaxRanks));
        s.total_blocks = total_blks;
        s.hub_rank     = (hub < s.world_size) ? hub : static_cast<uint16_t>(s.world_size > 1u ? 1u : 0u);
        if (hub2 == -2) {
            s.hub_rank2 = (s.world_size == 5u) ? ((s.hub_rank == 3u) ? 1 : 3) : -1;
        } else if (hub2 >= 0 && hub2 < static_cast<int>(s.world_size) &&
                   static_cast<uint16_t>(hub2) != s.hub_rank) {
            s.hub_rank2 = hub2;
        } else {
            s.hub_rank2 = -1;
        }
        if (te >= 0 && te < static_cast<int>(s.world_size)) {
            s.te_rank = static_cast<uint16_t>(te);
        } else if (s.world_size == 5u && s.hub_rank2 >= 0) {

            s.te_rank = static_cast<uint16_t>(s.hub_rank2);
        } else {
            s.te_rank = s.hub_rank;
        }
        s.cuts.fill(total_blks);
        if (s.world_size == 5u) {
            const std::array<uint32_t, 4> c5 = warm ? std::array<uint32_t, 4>{8u, 16u, 22u, 29u}
                                                    : std::array<uint32_t, 4>{7u, 15u, 20u, 27u};
            for (size_t i = 0u; i < c5.size(); ++i) s.cuts[i] = c5[i];
        } else if (s.world_size == 4u) {
            const std::array<uint32_t, 3> c4 = warm ? std::array<uint32_t, 3>{10u, 19u, 27u}
                                                    : std::array<uint32_t, 3>{9u, 19u, 26u};
            for (size_t i = 0u; i < c4.size(); ++i) s.cuts[i] = c4[i];
        } else if (s.world_size == 8u && total_blks == kClusterTotalBlocks) {
            const std::array<uint32_t, 7> c8 = {4u, 10u, 14u, 18u, 22u, 27u, 31u};
            for (size_t i = 0u; i < c8.size(); ++i) s.cuts[i] = c8[i];
        } else if (s.world_size == 9u && total_blks == kClusterTotalBlocks) {
            const std::array<uint32_t, 8> c9 = {3u, 8u, 12u, 16u, 20u, 25u, 28u, 31u};
            for (size_t i = 0u; i < c9.size(); ++i) s.cuts[i] = c9[i];
        } else {
            for (uint16_t i = 0u; i + 1u < s.world_size; ++i) {
                s.cuts[i] = (total_blks * static_cast<uint32_t>(i + 1u)) / static_cast<uint32_t>(s.world_size);
            }
        }
        return s;
    }
};

inline bool parse_cluster_cuts_csv(const std::string &csv, uint16_t world_size,
                                   std::array<uint32_t, kClusterMaxRanks - 1u> &cuts_out,
                                   uint32_t total_blocks = kClusterTotalBlocks) {
    if (world_size < kClusterMinRanks || world_size > kClusterMaxRanks) return false;
    const uint16_t expected = static_cast<uint16_t>(world_size - 1u);
    std::vector<uint32_t> vals;
    size_t pos = 0u;
    while (pos <= csv.size()) {
        size_t comma = csv.find(',', pos);
        if (comma == std::string::npos) comma = csv.size();
        const std::string tok = csv.substr(pos, comma - pos);
        if (tok.empty()) return false;
        char *endp = nullptr;
        const unsigned long v = std::strtoul(tok.c_str(), &endp, 10);
        if (endp == nullptr || *endp != '\0') return false;
        vals.push_back(static_cast<uint32_t>(v));
        if (comma == csv.size()) break;
        pos = comma + 1u;
    }
    if (vals.size() != static_cast<size_t>(expected)) return false;
    cuts_out.fill(total_blocks);
    uint32_t prev = 0u;
    for (uint16_t i = 0u; i < expected; ++i) {
        if (vals[i] <= prev || vals[i] >= total_blocks) return false;
        cuts_out[i] = vals[i];
        prev = vals[i];
    }
    return true;
}

}

#endif
