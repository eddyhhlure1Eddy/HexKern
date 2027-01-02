#ifndef HF_ZERO_BUBBLE_PLANNER_V5_H
#define HF_ZERO_BUBBLE_PLANNER_V5_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace hf {
namespace zb {

struct ImgGenResSpec {
    const char *name;
    const char *category;
    uint32_t    width_px;
    uint32_t    height_px;
    uint32_t    w_lat;
    uint32_t    h_lat;
    uint32_t    l_img;
    uint32_t    m_full_32txt;
};

static constexpr std::array<ImgGenResSpec, 7> kImgGen7Resolutions = {{
    {"512x512",   "small",      512u,  512u,  64u,  64u, 1024u, 1056u},
    {"512x768",   "portrait",   512u,  768u,  64u,  96u, 1536u, 1568u},
    {"768x512",   "landscape",  768u,  512u,  96u,  64u, 1536u, 1568u},
    {"768x1024",  "portrait",   768u, 1024u,  96u, 128u, 3072u, 3104u},
    {"1024x768",  "landscape", 1024u,  768u, 128u,  96u, 3072u, 3104u},
    {"1024x576",  "landscape", 1024u,  576u, 128u,  72u, 2304u, 2336u},
    {"1024x1024", "large",     1024u, 1024u, 128u, 128u, 4096u, 4128u},
}};

struct TokenStrip32 {
    uint32_t strip_idx  = 0u;
    uint32_t num_strips = 1u;
    uint32_t row_begin  = 0u;
    uint32_t row_end    = 0u;
    uint32_t rows() const { return row_end - row_begin; }
};

inline uint32_t choose_optimal_strips_32(uint32_t M_full) {

    if (M_full >= 4000u) return 8u;
    const uint32_t blocks32 = (M_full + 31u) / 32u;
    if (blocks32 >= 8u)  return 4u;
    if (blocks32 >= 4u)  return 2u;
    return 1u;
}

inline uint32_t choose_optimal_strips_for_batch(uint32_t M_full, uint32_t batch_size) {
    if (batch_size >= 4u) return 1u;
    return choose_optimal_strips_32(M_full);
}

inline uint32_t choose_optimal_strips_32(uint32_t M_full, uint32_t batch_size) {
    return choose_optimal_strips_for_batch(M_full, batch_size);
}

inline std::vector<TokenStrip32> plan_token_strips_32(uint32_t M_full, uint32_t requested_strips) {
    const uint32_t req = (requested_strips == 0u) ? choose_optimal_strips_32(M_full)
                                                  : std::clamp<uint32_t>(requested_strips, 1u, 16u);
    if (req <= 1u || M_full < 64u) {
        return {TokenStrip32{0u, 1u, 0u, M_full}};
    }
    const uint32_t blocks32 = (M_full + 31u) / 32u;
    const uint32_t eff_S    = std::min<uint32_t>(req, blocks32);
    std::vector<TokenStrip32> out;
    out.reserve(eff_S);
    uint32_t cur = 0u;
    for (uint32_t s = 0u; s < eff_S; ++s) {
        const uint32_t b_end = (blocks32 * (s + 1u)) / eff_S;
        const uint32_t r_end = (s + 1u == eff_S) ? M_full : std::min<uint32_t>(M_full, b_end * 32u);
        if (r_end > cur) {
            out.push_back(TokenStrip32{static_cast<uint32_t>(out.size()), 0u, cur, r_end});
            cur = r_end;
        }
    }
    for (auto &sr : out) sr.num_strips = static_cast<uint32_t>(out.size());
    return out;
}

inline bool validate_token_strips_32(const std::vector<TokenStrip32> &strips, uint32_t M_full) {
    if (strips.empty()) return false;
    uint32_t cur = 0u;
    const bool m_is_32 = ((M_full % 32u) == 0u);
    for (size_t i = 0u; i < strips.size(); ++i) {
        const auto &sr = strips[i];
        if (sr.strip_idx != static_cast<uint32_t>(i)) return false;
        if (sr.num_strips != static_cast<uint32_t>(strips.size())) return false;
        if (sr.row_begin != cur || sr.row_end <= sr.row_begin || sr.row_end > M_full) return false;
        if ((sr.row_begin % 32u) != 0u) return false;
        if (m_is_32 && (sr.rows() % 32u) != 0u) return false;
        cur = sr.row_end;
    }
    return cur == M_full;
}

struct VaeBalancedStrip {
    int y0     = 0;
    int y1     = 0;
    int cy0    = 0;
    int cy1    = 0;
    int core_h = 0;
    int h_strip() const { return y1 - y0; }
};

struct Vae4StripPlan {
    int                                H_lat        = 0;
    int                                W_lat        = 0;
    int                                eff_ov_lat   = 8;
    std::array<VaeBalancedStrip, 4>    strips{};
    int                                max_strip_px = 0;
    int                                max_core_px  = 0;
    bool                               valid        = false;
};

inline Vae4StripPlan plan_vae_4strips_balanced(int H_lat, int W_lat, int req_ov_lat = 8, int hub_rank = 1) {
    Vae4StripPlan plan{};
    plan.H_lat = H_lat;
    plan.W_lat = W_lat;
    if (H_lat < 8 || W_lat < 2 || (H_lat & 1) != 0 || (W_lat & 1) != 0 || H_lat * W_lat > 16384) {
        return plan;
    }

    int ov = std::max(0, req_ov_lat) & ~1;

    if (ov > (H_lat / 2)) ov = (H_lat / 2) & ~1;
    plan.eff_ov_lat = ov;

    const int base_h = (H_lat / 4) & ~1;
    int rem_pairs = (H_lat - 4 * base_h) / 2;
    std::array<int, 4> core_h = {base_h, base_h, base_h, base_h};

    const int hr = (hub_rank >= 0 && hub_rank < 4) ? hub_rank : 1;
    std::array<int, 4> order{};
    order[0] = hr;
    int oi = 1;
    for (int r = 0; r < 4; ++r) {
        if (r != hr) order[static_cast<size_t>(oi++)] = r;
    }
    for (int i = 0; i < 4 && rem_pairs > 0; ++i) {
        core_h[static_cast<size_t>(order[static_cast<size_t>(i)])] += 2;
        --rem_pairs;
    }

    int cur = 0;
    int max_sp = 0;
    int max_cp = 0;
    bool ok = true;
    for (int r = 0; r < 4; ++r) {
        const int ch   = core_h[static_cast<size_t>(r)];
        const int next = cur + ch;
        const int y0   = std::max(0, cur - ov);
        const int y1   = std::min(H_lat, next + ov);
        const int hs   = y1 - y0;
        const int cy0  = cur - y0;
        const int cy1  = next - y0;
        plan.strips[static_cast<size_t>(r)] = VaeBalancedStrip{y0, y1, cy0, cy1, ch};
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

struct HardwareTimingProfile {
    const char *name                  = "opt1_target_60_80";

    double v81_lin_1k_ms              = 43.0;
    double v81_attn_1k_ms             = 10.3;
    double v81_fixed_ms               = 4.3;
    double v79_lin_1k_ms              = 61.5;
    double v79_attn_1k_ms             = 13.3;
    double v79_fixed_ms               = 5.2;
    double v79_r3_tail_scale          = 0.88;
    double embed_1k_exposed_ms        = 2.5;
    double final_1k_ms                = 18.0;

    double hop_bw_mbs[4]              = {130.0, 130.0, 120.0, 120.0};
    double wire_codec_1k_ms           = 15.0;
    double vae_1k_4phone_ms           = 950.0;
    double te_cold_ms                 = 250.0;
    bool   async_embed_prep           = true;
    bool   pipelined_codec            = true;
};

inline HardwareTimingProfile make_opt1_target_profile() {
    return HardwareTimingProfile{};
}

inline HardwareTimingProfile make_v4_tier2a_profile() {
    HardwareTimingProfile p{};
    p.name                = "v4_tier2a_103_143";
    p.v81_lin_1k_ms       = 87.7;
    p.v81_attn_1k_ms      = 10.3;
    p.v81_fixed_ms        = 5.0;
    p.v79_lin_1k_ms       = 124.2;
    p.v79_attn_1k_ms      = 13.3;
    p.v79_fixed_ms        = 5.5;
    p.v79_r3_tail_scale   = 0.916;
    p.embed_1k_exposed_ms = 2.5;
    p.final_1k_ms         = 18.0;
    p.vae_1k_4phone_ms    = 980.0;
    return p;
}

static constexpr std::array<double, 34> kProdBlockWeightMib = {
    183.23, 169.21, 180.79, 160.18, 160.18, 160.18, 105.17, 105.17,
    105.17, 105.17, 105.17, 122.75, 122.75, 105.17, 122.75, 122.75,
    129.34, 166.77, 221.70, 164.49, 201.92, 221.70, 129.34, 201.92,
    129.34, 129.34, 129.34, 105.17, 105.17, 105.17, 105.17, 105.17,
    129.34, 129.34
};

enum class ModelWeightProfile : uint32_t {
    PROD_V2_SAFE        = 0u,
    PROD_V2P1_HQ        = 1u,
    PROD_V2P1_HQ_CR_HOST = 2u,
};

enum class ThermalState : uint32_t {
    COLD = 0u,
    WARM = 1u,
    HOT  = 2u,
};

static constexpr double kHqWorkspace1kMib        = 529.27;
static constexpr double kHqTeRealMib             = 204.51;
static constexpr double kHqTeConservativeMib     = 218.00;
static constexpr double kHqRpcGuardMib           = 32.00;
static constexpr double kProdV2p1HqCr01SavedMib  = 675.00;
static constexpr double kCdspSafeTargetStrictGib = 2.38;
static constexpr double kCdspSafeTargetGib       = 2.50;

static constexpr std::array<double, 34> kProdV2SafeBlockWeightMib = {
    170.00, 170.00, 170.00, 170.00, 130.00, 120.00,  97.91,  97.91,
     97.91, 105.00, 105.00, 118.00, 118.00, 105.00, 118.00, 118.00,
    122.00, 132.26, 132.26, 155.00, 170.00, 175.00, 135.00, 170.00,
    133.74, 133.74,  99.15,  99.15,  99.15,  99.15,  99.15,  99.15,
     99.15,  99.18
};

static constexpr std::array<double, 34> kProdV2p1HqBlockWeightMib = {
    337.500, 337.500, 220.601, 206.582, 206.582, 206.582, 169.150, 169.150,
    169.150, 169.150, 169.150, 169.150, 169.150, 169.150, 169.150, 169.150,
    169.150, 206.582, 206.582, 169.150, 206.582, 206.582, 169.150, 206.582,
    169.150, 169.150, 169.150, 169.150, 169.150, 169.150, 169.150, 169.150,
    169.150, 169.150
};

static constexpr std::array<uint8_t, 34> kProdV2p1HqBlockFp16Mats = {
    5u, 5u, 2u, 1u, 1u, 1u, 0u, 0u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 1u, 1u, 0u, 1u, 1u, 0u, 1u,
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u
};

static constexpr std::array<uint8_t, 34> kProdV2p1HqBlockW8x2Mats = {
    0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u, 0u, 1u, 1u, 0u, 1u, 1u,
    1u, 0u, 2u, 1u, 0u, 2u, 1u, 0u,
    1u, 1u, 1u, 0u, 0u, 0u, 0u, 0u,
    0u, 0u
};

struct Diag09ThermalMultipliers {
    std::array<double, 4> rank_scale = {1.0, 1.0, 1.0, 1.0};
};

inline Diag09ThermalMultipliers diag09_thermal_multipliers(ThermalState thermal) {
    Diag09ThermalMultipliers tm{};
    if (thermal == ThermalState::WARM) {

        tm.rank_scale = {1.000, 1.090, 1.035, 1.453};
    } else if (thermal == ThermalState::HOT) {

        tm.rank_scale = {1.000, 1.087, 1.031, 1.555};
    }
    return tm;
}

inline bool is_hq_profile(ModelWeightProfile model) {
    return (model == ModelWeightProfile::PROD_V2P1_HQ) ||
           (model == ModelWeightProfile::PROD_V2P1_HQ_CR_HOST);
}

struct RankVaLedger {
    uint32_t rank              = 0u;
    uint32_t blk_begin         = 0u;
    uint32_t blk_end           = 0u;
    uint32_t active_blocks     = 0u;
    bool     cr_host_cpu       = false;
    double   dit_weights_mib   = 0.0;
    double   cr_saved_mib      = 0.0;
    double   workspace_mib     = 0.0;
    double   te_mib            = 0.0;
    double   rpc_guard_mib     = kHqRpcGuardMib;
    double   total_va_mib      = 0.0;
    double   total_va_gib      = 0.0;
    bool     within_2p38_gib   = false;
    bool     within_2p50_gib   = false;
};

inline RankVaLedger compute_rank_va_ledger(uint32_t rank, uint32_t b0, uint32_t b1,
                                           uint32_t te_rank, ModelWeightProfile model,
                                           bool cr_host_cpu = false,
                                           uint32_t max_M_workspace = 4128u,
                                           double te_mib_override = -1.0) {
    RankVaLedger lg{};
    lg.rank        = rank;
    lg.blk_begin   = b0;
    lg.blk_end     = std::min<uint32_t>(b1, 34u);
    lg.cr_host_cpu = cr_host_cpu || (model == ModelWeightProfile::PROD_V2P1_HQ_CR_HOST);

    const auto &tbl = is_hq_profile(model) ? kProdV2p1HqBlockWeightMib : kProdV2SafeBlockWeightMib;
    for (uint32_t b = lg.blk_begin; b < lg.blk_end; ++b) {
        if (b >= 2u) ++lg.active_blocks;
        if (lg.cr_host_cpu && b < 2u) {
            lg.cr_saved_mib += tbl[b];
        } else {
            lg.dit_weights_mib += tbl[b];
        }
    }
    lg.workspace_mib = kHqWorkspace1kMib * (static_cast<double>(max_M_workspace) / 4128.0);
    const double default_te = is_hq_profile(model) ? kHqTeConservativeMib : 193.0;
    lg.te_mib        = (rank == te_rank) ? ((te_mib_override >= 0.0) ? te_mib_override : default_te) : 0.0;
    lg.rpc_guard_mib = kHqRpcGuardMib;
    lg.total_va_mib  = lg.dit_weights_mib + lg.workspace_mib + lg.te_mib + lg.rpc_guard_mib;
    lg.total_va_gib  = lg.total_va_mib / 1024.0;
    lg.within_2p38_gib = (lg.total_va_gib <= kCdspSafeTargetStrictGib);
    lg.within_2p50_gib = (lg.total_va_gib < kCdspSafeTargetGib);
    return lg;
}

inline double estimate_rank_va_gib_for_model(uint32_t rank, uint32_t b0, uint32_t b1,
                                             uint32_t te_rank, ModelWeightProfile model,
                                             uint32_t max_M_workspace = 4128u,
                                             bool cr_host_cpu = false,
                                             double te_mib_override = -1.0) {
    return compute_rank_va_ledger(rank, b0, b1, te_rank, model, cr_host_cpu,
                                  max_M_workspace, te_mib_override).total_va_gib;
}

inline const char *model_weight_profile_name(ModelWeightProfile m) {
    if (m == ModelWeightProfile::PROD_V2P1_HQ_CR_HOST) return "prod_v2p1_hq_cr_host";
    if (m == ModelWeightProfile::PROD_V2P1_HQ)         return "prod_v2p1_hq";
    return "prod_v2_safe";
}

inline const char *thermal_state_name(ThermalState th) {
    if (th == ThermalState::HOT)  return "hot";
    if (th == ThermalState::WARM) return "warm";
    return "cold";
}

inline double predict_hq_block_ms(uint32_t block_id, bool is_v81, uint32_t M_full,
                                  double thermal_scale = 1.0,
                                  ModelWeightProfile model = ModelWeightProfile::PROD_V2P1_HQ) {
    if (block_id < 2u || block_id >= 34u) return 0.0;
    const double r_lin  = static_cast<double>(M_full) / 4128.0;
    const double r_attn = r_lin * r_lin;
    const double res_mul = 0.06 + 0.77 * r_lin + 0.17 * r_attn;

    double base_1k = 0.0;
    if (is_hq_profile(model)) {
        const double n_fp16 = static_cast<double>(kProdV2p1HqBlockFp16Mats[block_id]);
        const double n_w8x2 = static_cast<double>(kProdV2p1HqBlockW8x2Mats[block_id]);
        base_1k = is_v81 ? (89.0 + 5.0 * n_w8x2 + 14.0 * n_fp16)
                         : (103.5 + 6.0 * n_w8x2 + 18.0 * n_fp16);
    } else {

        const double rel = (block_id >= 26u) ? 0.92 : ((block_id >= 17u && block_id <= 23u) ? 1.06 : 1.00);
        base_1k = (is_v81 ? 94.0 : 120.0) * rel;
    }
    return base_1k * res_mul * thermal_scale;
}

inline double prod_block_rel_cost(uint32_t b, double r3_tail_scale) {
    if (b < 2u) return 0.0;
    if (b >= 26u) return r3_tail_scale;
    if (b >= 17u && b <= 23u) return 1.04;
    if (b >= 6u && b <= 13u)  return 0.97;
    return 1.00;
}

inline double predict_block_ms(uint32_t rank, uint32_t block_id, uint32_t M_full,
                               uint32_t v81_rank, const HardwareTimingProfile &prof) {
    if (block_id < 2u) return 0.0;
    const double r_lin  = static_cast<double>(M_full) / 4128.0;
    const double r_attn = r_lin * r_lin;
    const double rel    = prod_block_rel_cost(block_id, prof.v79_r3_tail_scale);
    if (rank == v81_rank) {
        return prof.v81_fixed_ms + (prof.v81_lin_1k_ms * r_lin + prof.v81_attn_1k_ms * r_attn) * (rel > 0.95 ? rel : 1.0);
    }
    return prof.v79_fixed_ms + (prof.v79_lin_1k_ms * r_lin + prof.v79_attn_1k_ms * r_attn) * rel;
}

inline void compute_imggen_5step_tflops(uint32_t M_full, uint32_t steps,
                                        double &lin_tflops, double &attn_tflops, double &tot_tflops) {
    const double m = static_cast<double>(M_full);

    const double blk_lin  = 353894400.0 * m;

    const double blk_attn = 15360.0 * m * m;
    const double tot_blks = 32.0 * static_cast<double>(steps);
    lin_tflops  = (blk_lin  * tot_blks) / 1e12;
    attn_tflops = (blk_attn * tot_blks) / 1e12;
    tot_tflops  = lin_tflops + attn_tflops;
}

inline double estimate_rank_va_gib(uint32_t rank, uint32_t b0, uint32_t b1,
                                   uint32_t te_rank, uint32_t max_M_workspace = 4128u) {
    double w_mib = 0.0;
    for (uint32_t b = b0; b < std::min<uint32_t>(b1, 34u); ++b) w_mib += kProdBlockWeightMib[b];
    const double ws_mib = 528.35 * (static_cast<double>(max_M_workspace) / 4128.0);
    const double te_mib = (rank == te_rank) ? 193.0 : 0.0;
    const double rpc_mib = 32.0;
    return (w_mib + ws_mib + te_mib + rpc_mib) / 1024.0;
}

struct AutoCutsResult {
    uint32_t              width_px       = 1024u;
    uint32_t              height_px      = 1024u;
    uint32_t              w_lat          = 128u;
    uint32_t              h_lat          = 128u;
    uint32_t              m_full         = 4128u;
    uint32_t              v81_rank       = 1u;
    std::array<uint32_t, 3> cuts         = {9u, 19u, 26u};
    std::array<uint32_t, 4> heavy_blocks = {7u, 10u, 7u, 8u};
    std::array<double, 4>   stage_ms     = {};
    std::array<double, 4>   va_gib       = {};
    double                max_stage_ms   = 0.0;
    double                avg_stage_ms   = 0.0;
    double                imbalance_pct  = 0.0;
    double                attn_share_pct = 0.0;
    uint32_t              recommended_strips = 8u;
    bool                  v81_va_safe    = false;
    bool                  all_va_safe    = false;
};

inline AutoCutsResult auto_cuts(uint32_t width_px, uint32_t height_px,
                                uint32_t v81_rank = 1u,
                                const HardwareTimingProfile &prof = make_opt1_target_profile(),
                                uint32_t n_txt_pad = 32u) {
    AutoCutsResult best{};
    best.width_px  = width_px;
    best.height_px = height_px;
    best.w_lat     = width_px / 8u;
    best.h_lat     = height_px / 8u;
    const uint32_t n_img = (best.h_lat / 2u) * (best.w_lat / 2u);
    const uint32_t n_img_pad = n_img + ((32u - (n_img % 32u)) % 32u);
    best.m_full    = n_txt_pad + n_img_pad;
    best.v81_rank  = v81_rank;
    best.recommended_strips = choose_optimal_strips_32(best.m_full);

    double ltf = 0.0, atf = 0.0, ttf = 0.0;
    compute_imggen_5step_tflops(best.m_full, 5u, ltf, atf, ttf);
    best.attn_share_pct = (ttf > 1e-9) ? (100.0 * atf / ttf) : 0.0;

    const double r_img  = static_cast<double>(n_img) / 4096.0;
    const double r0_bnd = (prof.async_embed_prep ? prof.embed_1k_exposed_ms : 22.0) * r_img;
    const double r3_bnd = prof.final_1k_ms * r_img;

    double best_score = 1e18;
    bool found = false;

    for (uint32_t c0 = 7u; c0 <= 16u; ++c0) {
        for (uint32_t c1 = c0 + 4u; c1 <= 24u; ++c1) {
            for (uint32_t c2 = c1 + 4u; c2 <= 30u; ++c2) {
                const uint32_t b_beg[4] = {0u, c0, c1, c2};
                const uint32_t b_end[4] = {c0, c1, c2, 34u};

                std::array<double, 4> va{};
                bool va_ok = true;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    va[r] = estimate_rank_va_gib(r, b_beg[r], b_end[r], v81_rank, 4128u);
                    if (va[r] >= 2.50) va_ok = false;
                }
                if (!va_ok) continue;

                std::array<double, 4> st{};
                std::array<uint32_t, 4> hb{};
                for (uint32_t r = 0u; r < 4u; ++r) {
                    double t = (r == 0u) ? r0_bnd : ((r == 3u) ? r3_bnd : 0.0);
                    uint32_t cnt = 0u;
                    for (uint32_t b = b_beg[r]; b < b_end[r]; ++b) {
                        if (b >= 2u) {
                            ++cnt;
                            t += predict_block_ms(r, b, best.m_full, v81_rank, prof);
                        }
                    }
                    st[r] = t;
                    hb[r] = cnt;
                }

                const double mx  = std::max({st[0], st[1], st[2], st[3]});
                const double avg = 0.25 * (st[0] + st[1] + st[2] + st[3]);
                const double imb = (avg > 1e-6) ? (100.0 * (mx - avg) / avg) : 0.0;

                const double score = mx + 0.5 * imb + 2.0 * va[v81_rank];
                if (score < best_score) {
                    best_score       = score;
                    found            = true;
                    best.cuts        = {c0, c1, c2};
                    best.heavy_blocks= hb;
                    best.stage_ms    = st;
                    best.va_gib      = va;
                    best.max_stage_ms  = mx;
                    best.avg_stage_ms  = avg;
                    best.imbalance_pct = imb;
                    best.v81_va_safe   = (va[v81_rank] < 2.50);
                    best.all_va_safe   = true;
                }
            }
        }
    }
    if (!found) {
        best.v81_va_safe = false;
        best.all_va_safe = false;
    }
    return best;
}

inline AutoCutsResult evaluate_4phone_cuts(uint32_t width_px, uint32_t height_px,
                                           const std::array<uint32_t, 3> &cuts,
                                           ModelWeightProfile model,
                                           const std::array<double, 4> &rank_thermal_scale,
                                           bool cr_host_cpu = true,
                                           uint32_t v81_rank = 1u,
                                           uint32_t batch_size = 4u,
                                           uint32_t n_txt_pad = 32u,
                                           double te_mib_override = -1.0) {
    AutoCutsResult res{};
    res.width_px  = width_px;
    res.height_px = height_px;
    res.w_lat     = width_px / 8u;
    res.h_lat     = height_px / 8u;
    const uint32_t n_img     = (res.h_lat / 2u) * (res.w_lat / 2u);
    const uint32_t n_img_pad = n_img + ((32u - (n_img % 32u)) % 32u);
    res.m_full    = n_txt_pad + n_img_pad;
    res.v81_rank  = v81_rank;
    res.cuts      = cuts;
    res.recommended_strips = choose_optimal_strips_for_batch(res.m_full, batch_size);

    double ltf = 0.0, atf = 0.0, ttf = 0.0;
    compute_imggen_5step_tflops(res.m_full, 5u, ltf, atf, ttf);
    res.attn_share_pct = (ttf > 1e-9) ? (100.0 * atf / ttf) : 0.0;

    const double r_img  = static_cast<double>(n_img) / 4096.0;
    const double r0_bnd = 2.5 * r_img;
    const double r3_bnd = 18.0 * r_img;
    const uint32_t b_beg[4] = {0u, cuts[0], cuts[1], cuts[2]};
    const uint32_t b_end[4] = {cuts[0], cuts[1], cuts[2], 34u};

    bool all_safe = true;
    for (uint32_t r = 0u; r < 4u; ++r) {
        const auto lg = compute_rank_va_ledger(r, b_beg[r], b_end[r], v81_rank, model,
                                               cr_host_cpu, 4128u, te_mib_override);
        res.va_gib[r] = lg.total_va_gib;
        if (!lg.within_2p50_gib) all_safe = false;

        double step_ms = (r == 0u) ? r0_bnd : ((r == 3u) ? r3_bnd : 0.0);
        uint32_t cnt = 0u;
        for (uint32_t b = b_beg[r]; b < b_end[r]; ++b) {
            if (b >= 2u) {
                ++cnt;
                step_ms += predict_hq_block_ms(b, (r == v81_rank), res.m_full, rank_thermal_scale[r], model);
            }
        }
        res.heavy_blocks[r] = cnt;
        res.stage_ms[r]     = 5.0 * step_ms;
    }
    res.max_stage_ms  = std::max({res.stage_ms[0], res.stage_ms[1], res.stage_ms[2], res.stage_ms[3]});
    res.avg_stage_ms  = 0.25 * (res.stage_ms[0] + res.stage_ms[1] + res.stage_ms[2] + res.stage_ms[3]);
    res.imbalance_pct = (res.avg_stage_ms > 1e-6)
                            ? (100.0 * (res.max_stage_ms - res.avg_stage_ms) / res.avg_stage_ms)
                            : 0.0;
    res.v81_va_safe   = (v81_rank < 4u) && (res.va_gib[v81_rank] < kCdspSafeTargetGib);
    res.all_va_safe   = all_safe;
    return res;
}

inline AutoCutsResult auto_cuts_hq_cr_free(uint32_t width_px, uint32_t height_px,
                                           ThermalState thermal = ThermalState::COLD,
                                           uint32_t v81_rank = 1u,
                                           uint32_t batch_size = 4u,
                                           uint32_t n_txt_pad = 32u,
                                           double max_va_gib = kCdspSafeTargetStrictGib,
                                           double te_mib_override = kHqTeConservativeMib) {

    std::array<double, 4> tscales = {1.000, 1.047, 1.015, 1.330};
    if (thermal == ThermalState::WARM) {
        tscales = {1.000, 1.090, 1.035, 1.453};
    } else if (thermal == ThermalState::HOT) {
        tscales = {1.000, 1.087, 1.031, 1.555};
    }

    AutoCutsResult best{};
    double best_score = 1e18;
    bool found = false;
    for (uint32_t c0 = 7u; c0 <= 15u; ++c0) {
        for (uint32_t c1 = c0 + 5u; c1 <= 24u; ++c1) {
            for (uint32_t c2 = c1 + 5u; c2 <= 30u; ++c2) {
                const auto cand = evaluate_4phone_cuts(
                    width_px, height_px, {c0, c1, c2},
                    ModelWeightProfile::PROD_V2P1_HQ_CR_HOST, tscales,
                    true, v81_rank, batch_size, n_txt_pad, te_mib_override);
                const double mx_va = std::max({cand.va_gib[0], cand.va_gib[1], cand.va_gib[2], cand.va_gib[3]});
                if (mx_va > max_va_gib) continue;

                const double score = cand.max_stage_ms + 2.0 * cand.imbalance_pct + 10.0 * mx_va;
                if (score < best_score) {
                    best_score = score;
                    best       = cand;
                    found      = true;
                }
            }
        }
    }
    if (!found) {
        best = evaluate_4phone_cuts(width_px, height_px, {10u, 19u, 27u},
                                    ModelWeightProfile::PROD_V2P1_HQ_CR_HOST, tscales,
                                    true, v81_rank, batch_size, n_txt_pad, te_mib_override);
    }
    return best;
}

inline AutoCutsResult auto_cuts_for_profile(uint32_t width_px, uint32_t height_px,
                                            ModelWeightProfile model,
                                            ThermalState thermal = ThermalState::COLD,
                                            uint32_t v81_rank = 1u,
                                            uint32_t batch_size = 1u,
                                            uint32_t n_txt_pad = 32u,
                                            bool cr_host_cpu = false,
                                            double max_va_gib = kCdspSafeTargetStrictGib) {
    if ((model == ModelWeightProfile::PROD_V2P1_HQ_CR_HOST) ||
        (model == ModelWeightProfile::PROD_V2P1_HQ && cr_host_cpu)) {
        return auto_cuts_hq_cr_free(width_px, height_px, thermal, v81_rank, batch_size,
                                    n_txt_pad, max_va_gib, kHqTeConservativeMib);
    }

    AutoCutsResult res{};
    res.width_px  = width_px;
    res.height_px = height_px;
    res.w_lat     = width_px / 8u;
    res.h_lat     = height_px / 8u;
    const uint32_t n_img     = (res.h_lat / 2u) * (res.w_lat / 2u);
    const uint32_t n_img_pad = n_img + ((32u - (n_img % 32u)) % 32u);
    res.m_full    = n_txt_pad + n_img_pad;
    res.v81_rank  = v81_rank;
    res.recommended_strips = choose_optimal_strips_for_batch(res.m_full, batch_size);

    double ltf = 0.0, atf = 0.0, ttf = 0.0;
    compute_imggen_5step_tflops(res.m_full, 5u, ltf, atf, ttf);
    res.attn_share_pct = (ttf > 1e-9) ? (100.0 * atf / ttf) : 0.0;

    if (v81_rank == 1u) {
        const double r_lin = static_cast<double>(res.m_full) / 4128.0;
        if (model == ModelWeightProfile::PROD_V2_SAFE && thermal == ThermalState::COLD) {
            res.cuts         = {9u, 19u, 26u};
            res.heavy_blocks = {7u, 10u, 7u, 8u};
            res.stage_ms     = {4537.10 * r_lin, 4625.14 * r_lin, 4307.56 * r_lin, 4167.92 * r_lin};
            res.va_gib       = {1.7275, 1.8914, 1.5798, 1.3071};
        } else if (model == ModelWeightProfile::PROD_V2_SAFE && (thermal == ThermalState::WARM || thermal == ThermalState::HOT)) {
            res.cuts         = {10u, 19u, 27u};
            res.heavy_blocks = {8u, 9u, 8u, 7u};
            res.stage_ms     = {5002.10 * r_lin, 4968.10 * r_lin, 4955.70 * r_lin, 5303.60 * r_lin};
            res.va_gib       = {1.8150, 1.8030, 1.6910, 1.1960};
        } else if (model == ModelWeightProfile::PROD_V2P1_HQ && thermal == ThermalState::COLD) {
            res.cuts         = {8u, 18u, 25u};
            res.heavy_blocks = {6u, 10u, 7u, 9u};
            res.stage_ms     = {4004.60 * r_lin, 4495.10 * r_lin, 4454.10 * r_lin, 4665.90 * r_lin};
            res.va_gib       = {2.3583, 2.4362, 1.8506, 2.0348};
        } else {

            res.cuts         = {8u, 18u, 27u};
            res.heavy_blocks = {6u, 10u, 9u, 7u};
            res.stage_ms     = {4004.60 * r_lin, 5292.00 * r_lin, 5679.80 * r_lin, 5203.70 * r_lin};
            res.va_gib       = {2.3583, 2.4362, 2.1810, 1.7044};
        }
        res.max_stage_ms  = std::max({res.stage_ms[0], res.stage_ms[1], res.stage_ms[2], res.stage_ms[3]});
        res.avg_stage_ms  = 0.25 * (res.stage_ms[0] + res.stage_ms[1] + res.stage_ms[2] + res.stage_ms[3]);
        res.imbalance_pct = (res.avg_stage_ms > 1e-6)
                                ? (100.0 * (res.max_stage_ms - res.avg_stage_ms) / res.avg_stage_ms)
                                : 0.0;
        res.v81_va_safe   = (res.va_gib[v81_rank] < 2.50);
        res.all_va_safe   = (res.va_gib[0] < 2.50) && (res.va_gib[1] < 2.50) &&
                            (res.va_gib[2] < 2.50) && (res.va_gib[3] < 2.50);
        return res;
    }

    const auto tm = diag09_thermal_multipliers(thermal);
    double best_score = 1e18;
    bool found = false;
    for (uint32_t c0 = 7u; c0 <= 16u; ++c0) {
        for (uint32_t c1 = c0 + 4u; c1 <= 24u; ++c1) {
            for (uint32_t c2 = c1 + 4u; c2 <= 30u; ++c2) {
                const auto cand = evaluate_4phone_cuts(
                    width_px, height_px, {c0, c1, c2}, model, tm.rank_scale,
                    cr_host_cpu, v81_rank, batch_size, n_txt_pad, -1.0);
                if (!cand.all_va_safe) continue;
                const double score = cand.max_stage_ms + 0.5 * cand.imbalance_pct + 2.0 * cand.va_gib[v81_rank];
                if (score < best_score) {
                    best_score = score;
                    res        = cand;
                    found      = true;
                }
            }
        }
    }
    if (!found) {
        res.v81_va_safe = false;
        res.all_va_safe = false;
    }
    return res;
}

inline AutoCutsResult auto_cuts(uint32_t width_px, uint32_t height_px,
                                ModelWeightProfile model,
                                ThermalState thermal = ThermalState::COLD,
                                uint32_t v81_rank = 1u,
                                uint32_t batch_size = 1u,
                                uint32_t n_txt_pad = 32u,
                                bool cr_host_cpu = false) {
    return auto_cuts_for_profile(width_px, height_px, model, thermal, v81_rank, batch_size, n_txt_pad, cr_host_cpu);
}

struct VaCheck5Result {
    std::array<uint32_t, 4>     cuts            = {8u, 15u, 21u, 28u};
    std::array<RankVaLedger, 5> ranks{};
    double                      max_va_gib      = 0.0;
    bool                        valid_cuts      = false;
    bool                        all_under_2p38  = false;
    bool                        all_under_2p50  = false;
};

inline VaCheck5Result validate_cuts_va_5phone(const std::array<uint32_t, 4> &cuts,
                                              ModelWeightProfile model = ModelWeightProfile::PROD_V2P1_HQ_CR_HOST,
                                              bool cr_host_cpu = true,
                                              uint32_t te_rank = 1u,
                                              double te_mib_override = -1.0,
                                              uint32_t max_M_workspace = 4128u) {
    VaCheck5Result out{};
    out.cuts = cuts;
    if (!(cuts[0] >= 4u && cuts[1] > cuts[0] && cuts[2] > cuts[1] && cuts[3] > cuts[2] && cuts[3] < 34u)) {
        return out;
    }
    out.valid_cuts     = true;
    out.all_under_2p38 = true;
    out.all_under_2p50 = true;
    const uint32_t beg[5] = {0u, cuts[0], cuts[1], cuts[2], cuts[3]};
    const uint32_t end[5] = {cuts[0], cuts[1], cuts[2], cuts[3], 34u};
    for (uint32_t r = 0u; r < 5u; ++r) {
        out.ranks[r] = compute_rank_va_ledger(r, beg[r], end[r], te_rank, model,
                                              cr_host_cpu, max_M_workspace, te_mib_override);
        if (out.ranks[r].total_va_gib > out.max_va_gib) out.max_va_gib = out.ranks[r].total_va_gib;
        if (!out.ranks[r].within_2p38_gib) out.all_under_2p38 = false;
        if (!out.ranks[r].within_2p50_gib) out.all_under_2p50 = false;
    }
    return out;
}

struct AutoCuts5Result {
    uint32_t                width_px              = 1024u;
    uint32_t                height_px             = 1024u;
    uint32_t                w_lat                 = 128u;
    uint32_t                h_lat                 = 128u;
    uint32_t                m_full                = 4128u;
    uint32_t                v81_rank_a            = 1u;
    uint32_t                v81_rank_b            = 3u;
    uint32_t                te_rank               = 1u;
    bool                    cr_host_cpu           = true;
    std::array<uint32_t, 4> cuts                  = {8u, 15u, 21u, 28u};
    std::array<uint32_t, 5> heavy_blocks          = {6u, 7u, 6u, 7u, 6u};
    std::array<double, 5>   stage_ms              = {};
    std::array<double, 5>   va_gib                = {};
    double                  max_stage_ms          = 0.0;
    double                  avg_stage_ms          = 0.0;
    double                  min_stage_ms          = 0.0;
    double                  imbalance_pct         = 0.0;
    double                  max_min_imbalance_pct = 0.0;
    double                  max_va_gib            = 0.0;
    uint32_t                recommended_batch_min = 5u;
    bool                    all_va_under_2p38     = false;
    bool                    all_va_safe           = false;
    bool                    zero_two_hop_relay    = false;
};

inline AutoCuts5Result evaluate_5phone_cuts(uint32_t width_px, uint32_t height_px,
                                            const std::array<uint32_t, 4> &cuts,
                                            ModelWeightProfile model,
                                            const std::array<double, 5> &rank_thermal_scale,
                                            bool cr_host_cpu = true,
                                            uint32_t v81_rank_a = 1u,
                                            uint32_t v81_rank_b = 3u,
                                            uint32_t te_rank = 1u,
                                            uint32_t n_txt_pad = 32u,
                                            double te_mib_override = -1.0) {
    AutoCuts5Result res{};
    res.width_px    = width_px;
    res.height_px   = height_px;
    res.w_lat       = width_px / 8u;
    res.h_lat       = height_px / 8u;
    const uint32_t n_img     = (res.h_lat / 2u) * (res.w_lat / 2u);
    const uint32_t n_img_pad = n_img + ((32u - (n_img % 32u)) % 32u);
    res.m_full      = n_txt_pad + n_img_pad;
    res.v81_rank_a  = v81_rank_a;
    res.v81_rank_b  = v81_rank_b;
    res.te_rank     = te_rank;
    res.cr_host_cpu = cr_host_cpu || (model == ModelWeightProfile::PROD_V2P1_HQ_CR_HOST);
    res.cuts        = cuts;
    res.zero_two_hop_relay = ((v81_rank_a == 1u && v81_rank_b == 3u) ||
                              (v81_rank_a == 3u && v81_rank_b == 1u));

    const auto vchk = validate_cuts_va_5phone(cuts, model, res.cr_host_cpu, te_rank, te_mib_override, 4128u);
    res.all_va_under_2p38 = vchk.valid_cuts && vchk.all_under_2p38;
    res.all_va_safe       = vchk.valid_cuts && vchk.all_under_2p50;
    res.max_va_gib        = vchk.max_va_gib;

    const double r_img  = static_cast<double>(n_img) / 4096.0;
    const double r0_bnd = 2.5 * r_img;
    const double r4_bnd = 18.0 * r_img;
    const uint32_t beg[5] = {0u, cuts[0], cuts[1], cuts[2], cuts[3]};
    const uint32_t end[5] = {cuts[0], cuts[1], cuts[2], cuts[3], 34u};

    double sum_s = 0.0;
    double mn_s  = 1e18;
    double mx_s  = 0.0;
    for (uint32_t r = 0u; r < 5u; ++r) {
        res.va_gib[r] = vchk.ranks[r].total_va_gib;
        const bool is_v81 = (r == v81_rank_a || r == v81_rank_b);
        double step_ms = (r == 0u) ? r0_bnd : ((r == 4u) ? r4_bnd : 0.0);
        uint32_t cnt = 0u;
        for (uint32_t b = beg[r]; b < end[r]; ++b) {
            if (b >= 2u) {
                ++cnt;
                step_ms += predict_hq_block_ms(b, is_v81, res.m_full, rank_thermal_scale[r], model);
            }
        }
        res.heavy_blocks[r] = cnt;
        res.stage_ms[r]     = 5.0 * step_ms;
        sum_s += res.stage_ms[r];
        if (res.stage_ms[r] > mx_s) mx_s = res.stage_ms[r];
        if (res.stage_ms[r] < mn_s) mn_s = res.stage_ms[r];
    }
    res.max_stage_ms          = mx_s;
    res.min_stage_ms          = mn_s;
    res.avg_stage_ms          = 0.20 * sum_s;
    res.imbalance_pct         = (res.avg_stage_ms > 1e-6) ? (100.0 * (mx_s - res.avg_stage_ms) / res.avg_stage_ms) : 0.0;
    res.max_min_imbalance_pct = (mn_s > 1e-6) ? (100.0 * (mx_s - mn_s) / mn_s) : 0.0;
    return res;
}

inline AutoCuts5Result auto_cuts_5phone(uint32_t width_px, uint32_t height_px,
                                        ModelWeightProfile model = ModelWeightProfile::PROD_V2P1_HQ_CR_HOST,
                                        ThermalState thermal = ThermalState::COLD,
                                        bool cr_host_cpu = true,
                                        uint32_t v81_rank_a = 1u,
                                        uint32_t v81_rank_b = 3u,
                                        uint32_t te_rank = 1u,
                                        double max_va_gib = kCdspSafeTargetStrictGib,
                                        double te_mib_override = -1.0,
                                        uint32_t n_txt_pad = 32u) {

    std::array<double, 5> tscales = {1.000, 1.000, 1.000, 1.000, 1.050};
    if (thermal == ThermalState::WARM) {
        tscales = {1.000, 1.090, 1.035, 1.090, 1.453};
    } else if (thermal == ThermalState::HOT) {
        tscales = {1.000, 1.087, 1.031, 1.087, 1.555};
    }

    AutoCuts5Result best{};
    double best_score = 1e18;
    bool found = false;
    for (uint32_t c0 = 6u; c0 <= 12u; ++c0) {
        for (uint32_t c1 = c0 + 4u; c1 <= 20u; ++c1) {
            for (uint32_t c2 = c1 + 4u; c2 <= 26u; ++c2) {
                for (uint32_t c3 = c2 + 4u; c3 <= 31u; ++c3) {
                    const auto cand = evaluate_5phone_cuts(
                        width_px, height_px, {c0, c1, c2, c3}, model, tscales,
                        cr_host_cpu, v81_rank_a, v81_rank_b, te_rank, n_txt_pad, te_mib_override);
                    if (!cand.all_va_safe || cand.max_va_gib > max_va_gib) continue;
                    const double score = cand.max_stage_ms + 2.0 * cand.imbalance_pct + 10.0 * cand.max_va_gib;
                    if (score < best_score) {
                        best_score = score;
                        best       = cand;
                        found      = true;
                    }
                }
            }
        }
    }
    if (!found) {
        best = evaluate_5phone_cuts(width_px, height_px, {8u, 16u, 22u, 29u}, model, tscales,
                                    cr_host_cpu, v81_rank_a, v81_rank_b, te_rank, n_txt_pad, te_mib_override);
    }
    return best;
}

struct Vae5StripPlan {
    int                             H_lat        = 0;
    int                             W_lat        = 0;
    int                             eff_ov_lat   = 8;
    std::array<VaeBalancedStrip, 5> strips{};
    int                             max_strip_px = 0;
    int                             max_core_px  = 0;
    bool                            valid        = false;
};

inline Vae5StripPlan plan_vae_5strips_balanced(int H_lat, int W_lat, int req_ov_lat = 8,
                                               int hub_a = 1, int hub_b = 3) {
    Vae5StripPlan plan{};
    plan.H_lat = H_lat;
    plan.W_lat = W_lat;
    if (H_lat < 10 || W_lat < 2 || (H_lat & 1) != 0 || (W_lat & 1) != 0 || H_lat * W_lat > 16384) {
        return plan;
    }
    int ov = std::max(0, req_ov_lat) & ~1;
    if (ov > (H_lat / 2)) ov = (H_lat / 2) & ~1;
    plan.eff_ov_lat = ov;

    const int base_h = (H_lat / 5) & ~1;
    int rem_pairs = (H_lat - 5 * base_h) / 2;
    std::array<int, 5> core_h = {base_h, base_h, base_h, base_h, base_h};

    const int ha = (hub_a >= 0 && hub_a < 5) ? hub_a : 1;
    const int hb = (hub_b >= 0 && hub_b < 5 && hub_b != ha) ? hub_b : ((ha == 3) ? 1 : 3);
    std::array<int, 5> order{};
    order[0] = ha;
    order[1] = hb;
    int oi = 2;
    for (int r = 0; r < 5; ++r) {
        if (r != ha && r != hb) order[static_cast<size_t>(oi++)] = r;
    }
    for (int pass = 0; pass < 2 && rem_pairs > 0; ++pass) {
        for (int i = 0; i < 5 && rem_pairs > 0; ++i) {
            core_h[static_cast<size_t>(order[static_cast<size_t>(i)])] += 2;
            --rem_pairs;
        }
    }

    int cur = 0, max_sp = 0, max_cp = 0;
    bool ok = true;
    for (int r = 0; r < 5; ++r) {
        const int ch   = core_h[static_cast<size_t>(r)];
        const int next = cur + ch;
        const int y0   = std::max(0, cur - ov);
        const int y1   = std::min(H_lat, next + ov);
        const int hs   = y1 - y0;
        plan.strips[static_cast<size_t>(r)] = VaeBalancedStrip{y0, y1, cur - y0, next - y0, ch};
        cur = next;
        const int sp = hs * W_lat;
        const int cp = ch * W_lat;
        if (sp > max_sp) max_sp = sp;
        if (cp > max_cp) max_cp = cp;
        if (ch <= 0 || (ch & 1) != 0 || hs <= 0 || (hs & 1) != 0) ok = false;
        if (y0 < 0 || y1 > H_lat || sp > 6144 || cp > 6144) ok = false;
    }
    if (cur != H_lat) ok = false;
    plan.max_strip_px = max_sp;
    plan.max_core_px  = max_cp;
    plan.valid        = ok;
    return plan;
}

struct RankObservedTelemetry {
    uint32_t rank            = 0u;
    uint32_t blocks_executed = 0u;
    double   dit_compute_ms  = 0.0;

    double observed_ms_per_blk() const {
        return (blocks_executed > 0u) ? (dit_compute_ms / static_cast<double>(blocks_executed)) : 0.0;
    }
};

struct DriftRebalanceAdvice4P {
    std::array<uint32_t, 3> current_cuts                = {8u, 18u, 25u};
    std::array<uint32_t, 3> recommended_cuts            = {10u, 19u, 27u};
    std::array<double, 4>   observed_ms_per_blk         = {};
    std::array<double, 4>   expected_cold_ms_per_blk    = {};
    std::array<double, 4>   inferred_thermal_drift      = {1.0, 1.0, 1.0, 1.0};
    std::array<double, 4>   current_stage_ms_per_img    = {};
    std::array<double, 4>   recommended_stage_ms_per_img = {};
    std::array<double, 4>   recommended_va_gib          = {};
    uint32_t                throttled_rank_mask         = 0u;
    double                  current_imb_max_avg_pct     = 0.0;
    double                  current_imb_max_min_pct     = 0.0;
    double                  recommended_imb_max_avg_pct = 0.0;
    double                  recommended_imb_max_min_pct = 0.0;
    double                  estimated_b1_saving_ms      = 0.0;
    double                  estimated_b4_saving_ms      = 0.0;
    double                  estimated_b5_saving_ms      = 0.0;
    bool                    all_va_safe                 = false;
    bool                    rebalance_recommended       = false;
};

inline DriftRebalanceAdvice4P recommend_cuts_from_telemetry_4p(
    const std::array<RankObservedTelemetry, 4> &obs,
    const std::array<uint32_t, 3> &cur_cuts,
    uint32_t width_px = 1024u, uint32_t height_px = 1024u,
    ModelWeightProfile model = ModelWeightProfile::PROD_V2P1_HQ_CR_HOST,
    bool cr_host_cpu = true,
    uint32_t v81_rank = 1u,
    double max_va_gib = kCdspSafeTargetStrictGib,
    double te_mib_override = kHqTeConservativeMib,
    uint32_t n_txt_pad = 32u) {
    DriftRebalanceAdvice4P adv{};
    adv.current_cuts = cur_cuts;

    const std::array<double, 4> unit_scale = {1.0, 1.0, 1.0, 1.0};
    const auto cur_cold = evaluate_4phone_cuts(
        width_px, height_px, cur_cuts, model, unit_scale, cr_host_cpu, v81_rank, 4u, n_txt_pad, te_mib_override);

    double cur_mx = 0.0, cur_mn = 1e18, cur_sum = 0.0;
    for (uint32_t r = 0u; r < 4u; ++r) {
        const double obs_b = obs[r].observed_ms_per_blk();
        adv.observed_ms_per_blk[r] = obs_b;
        const double act_b = static_cast<double>(std::max<uint32_t>(1u, cur_cold.heavy_blocks[r]));
        const double exp_b = (cur_cold.stage_ms[r] / 5.0) / act_b;
        adv.expected_cold_ms_per_blk[r] = exp_b;
        const double dr = (obs_b > 1e-6 && exp_b > 1e-6) ? std::clamp(obs_b / exp_b, 0.50, 3.00) : 1.0;
        adv.inferred_thermal_drift[r] = dr;
        if (dr >= 1.15) adv.throttled_rank_mask |= (1u << r);

        const double st_img = (obs_b > 1e-6) ? (5.0 * act_b * obs_b) : cur_cold.stage_ms[r];
        adv.current_stage_ms_per_img[r] = st_img;
        if (st_img > cur_mx) cur_mx = st_img;
        if (st_img < cur_mn) cur_mn = st_img;
        cur_sum += st_img;
    }
    const double cur_avg = 0.25 * cur_sum;
    adv.current_imb_max_avg_pct = (cur_avg > 1e-6) ? (100.0 * (cur_mx - cur_avg) / cur_avg) : 0.0;
    adv.current_imb_max_min_pct = (cur_mn  > 1e-6) ? (100.0 * (cur_mx - cur_mn)  / cur_mn)  : 0.0;

    AutoCutsResult best{};
    double best_score = 1e18;
    bool found = false;
    for (uint32_t c0 = 7u; c0 <= 15u; ++c0) {
        for (uint32_t c1 = c0 + 5u; c1 <= 24u; ++c1) {
            for (uint32_t c2 = c1 + 5u; c2 <= 30u; ++c2) {
                const auto cand = evaluate_4phone_cuts(
                    width_px, height_px, {c0, c1, c2}, model, adv.inferred_thermal_drift,
                    cr_host_cpu, v81_rank, 4u, n_txt_pad, te_mib_override);
                const double mx_va = std::max({cand.va_gib[0], cand.va_gib[1], cand.va_gib[2], cand.va_gib[3]});
                if (!cand.all_va_safe || mx_va > max_va_gib) continue;
                const double score = cand.max_stage_ms + 2.0 * cand.imbalance_pct + 10.0 * mx_va;
                if (score < best_score) {
                    best_score = score;
                    best       = cand;
                    found      = true;
                }
            }
        }
    }
    if (!found) {
        best = evaluate_4phone_cuts(width_px, height_px, cur_cuts, model, adv.inferred_thermal_drift,
                                    cr_host_cpu, v81_rank, 4u, n_txt_pad, te_mib_override);
    }

    adv.recommended_cuts             = best.cuts;
    adv.recommended_stage_ms_per_img = best.stage_ms;
    adv.recommended_va_gib           = best.va_gib;
    adv.recommended_imb_max_avg_pct  = best.imbalance_pct;
    const double rec_mn = std::min({best.stage_ms[0], best.stage_ms[1], best.stage_ms[2], best.stage_ms[3]});
    adv.recommended_imb_max_min_pct  = (rec_mn > 1e-6) ? (100.0 * (best.max_stage_ms - rec_mn) / rec_mn) : 0.0;
    const double rec_sum = best.stage_ms[0] + best.stage_ms[1] + best.stage_ms[2] + best.stage_ms[3];

    adv.estimated_b1_saving_ms = std::max(0.0, cur_sum - rec_sum);
    adv.estimated_b4_saving_ms = std::max(0.0, 4.0 * (cur_mx - best.max_stage_ms));
    adv.estimated_b5_saving_ms = std::max(0.0, 5.0 * (cur_mx - best.max_stage_ms));
    adv.all_va_safe            = best.all_va_safe;
    adv.rebalance_recommended  = (adv.recommended_cuts != adv.current_cuts) &&
                                 ((adv.current_imb_max_avg_pct > 8.0) ||
                                  (adv.estimated_b4_saving_ms > 500.0) ||
                                  (adv.throttled_rank_mask != 0u));
    return adv;
}

struct DriftRebalanceAdvice5P {
    std::array<uint32_t, 4> current_cuts                 = {7u, 15u, 20u, 27u};
    std::array<uint32_t, 4> recommended_cuts             = {8u, 16u, 22u, 29u};
    std::array<double, 5>   observed_ms_per_blk          = {};
    std::array<double, 5>   expected_cold_ms_per_blk     = {};
    std::array<double, 5>   inferred_thermal_drift       = {1.0, 1.0, 1.0, 1.0, 1.0};
    std::array<double, 5>   current_stage_ms_per_img     = {};
    std::array<double, 5>   recommended_stage_ms_per_img = {};
    std::array<double, 5>   recommended_va_gib           = {};
    uint32_t                throttled_rank_mask          = 0u;
    double                  current_imb_max_avg_pct      = 0.0;
    double                  current_imb_max_min_pct      = 0.0;
    double                  recommended_imb_max_avg_pct  = 0.0;
    double                  recommended_imb_max_min_pct  = 0.0;
    double                  estimated_b1_saving_ms       = 0.0;
    double                  estimated_b5_saving_ms       = 0.0;
    bool                    all_va_safe                  = false;
    bool                    rebalance_recommended        = false;
};

inline DriftRebalanceAdvice5P recommend_cuts_from_telemetry_5p(
    const std::array<RankObservedTelemetry, 5> &obs,
    const std::array<uint32_t, 4> &cur_cuts,
    uint32_t width_px = 1024u, uint32_t height_px = 1024u,
    ModelWeightProfile model = ModelWeightProfile::PROD_V2P1_HQ_CR_HOST,
    bool cr_host_cpu = true,
    uint32_t v81_rank_a = 1u, uint32_t v81_rank_b = 3u, uint32_t te_rank = 1u,
    double max_va_gib = kCdspSafeTargetStrictGib,
    double te_mib_override = kHqTeConservativeMib,
    uint32_t n_txt_pad = 32u) {
    DriftRebalanceAdvice5P adv{};
    adv.current_cuts = cur_cuts;

    const std::array<double, 5> unit_scale = {1.0, 1.0, 1.0, 1.0, 1.0};
    const auto cur_cold = evaluate_5phone_cuts(
        width_px, height_px, cur_cuts, model, unit_scale, cr_host_cpu,
        v81_rank_a, v81_rank_b, te_rank, n_txt_pad, te_mib_override);

    double cur_mx = 0.0, cur_mn = 1e18, cur_sum = 0.0;
    for (uint32_t r = 0u; r < 5u; ++r) {
        const double obs_b = obs[r].observed_ms_per_blk();
        adv.observed_ms_per_blk[r] = obs_b;
        const double act_b = static_cast<double>(std::max<uint32_t>(1u, cur_cold.heavy_blocks[r]));
        const double exp_b = (cur_cold.stage_ms[r] / 5.0) / act_b;
        adv.expected_cold_ms_per_blk[r] = exp_b;
        const double dr = (obs_b > 1e-6 && exp_b > 1e-6) ? std::clamp(obs_b / exp_b, 0.50, 3.00) : 1.0;
        adv.inferred_thermal_drift[r] = dr;
        if (dr >= 1.15) adv.throttled_rank_mask |= (1u << r);

        const double st_img = (obs_b > 1e-6) ? (5.0 * act_b * obs_b) : cur_cold.stage_ms[r];
        adv.current_stage_ms_per_img[r] = st_img;
        if (st_img > cur_mx) cur_mx = st_img;
        if (st_img < cur_mn) cur_mn = st_img;
        cur_sum += st_img;
    }
    const double cur_avg = 0.20 * cur_sum;
    adv.current_imb_max_avg_pct = (cur_avg > 1e-6) ? (100.0 * (cur_mx - cur_avg) / cur_avg) : 0.0;
    adv.current_imb_max_min_pct = (cur_mn  > 1e-6) ? (100.0 * (cur_mx - cur_mn)  / cur_mn)  : 0.0;

    AutoCuts5Result best{};
    double best_score = 1e18;
    bool found = false;
    for (uint32_t c0 = 6u; c0 <= 12u; ++c0) {
        for (uint32_t c1 = c0 + 4u; c1 <= 20u; ++c1) {
            for (uint32_t c2 = c1 + 4u; c2 <= 26u; ++c2) {
                for (uint32_t c3 = c2 + 4u; c3 <= 31u; ++c3) {
                    const auto cand = evaluate_5phone_cuts(
                        width_px, height_px, {c0, c1, c2, c3}, model, adv.inferred_thermal_drift,
                        cr_host_cpu, v81_rank_a, v81_rank_b, te_rank, n_txt_pad, te_mib_override);
                    if (!cand.all_va_safe || cand.max_va_gib > max_va_gib) continue;
                    const double score = cand.max_stage_ms + 2.0 * cand.imbalance_pct + 10.0 * cand.max_va_gib;
                    if (score < best_score) {
                        best_score = score;
                        best       = cand;
                        found      = true;
                    }
                }
            }
        }
    }
    if (!found) {
        best = evaluate_5phone_cuts(width_px, height_px, cur_cuts, model, adv.inferred_thermal_drift,
                                    cr_host_cpu, v81_rank_a, v81_rank_b, te_rank, n_txt_pad, te_mib_override);
    }

    adv.recommended_cuts             = best.cuts;
    adv.recommended_stage_ms_per_img = best.stage_ms;
    adv.recommended_va_gib           = best.va_gib;
    adv.recommended_imb_max_avg_pct  = best.imbalance_pct;
    adv.recommended_imb_max_min_pct  = best.max_min_imbalance_pct;
    const double rec_sum = best.stage_ms[0] + best.stage_ms[1] + best.stage_ms[2] + best.stage_ms[3] + best.stage_ms[4];
    adv.estimated_b1_saving_ms = std::max(0.0, cur_sum - rec_sum);
    adv.estimated_b5_saving_ms = std::max(0.0, 5.0 * (cur_mx - best.max_stage_ms));
    adv.all_va_safe            = best.all_va_safe;
    adv.rebalance_recommended  = (adv.recommended_cuts != adv.current_cuts) &&
                                 ((adv.current_imb_max_avg_pct > 8.0) ||
                                  (adv.estimated_b5_saving_ms > 500.0) ||
                                  (adv.throttled_rank_mask != 0u));
    return adv;
}

struct HopLatencyModel {
    double wire_mb_step0  = 31.70;
    double wire_mb_step14 = 16.48;
    double raw_wire_ms    = 0.0;
    double codec_ms       = 0.0;
    double ffn_ms         = 0.0;
    double qkv_ms         = 0.0;
    double exposed_s1_ms  = 0.0;
    double exposed_s_ms   = 0.0;
    double ttfs_ms        = 0.0;
};

inline HopLatencyModel compute_hop_overlap(uint32_t M_full, uint32_t S,
                                           double up_blk_ms, double dn_blk_ms,
                                           double bw_mbs, bool pipelined_codec,
                                           double codec_1k_ms = 15.0) {
    HopLatencyModel h{};
    const double r_m  = static_cast<double>(M_full) / 4128.0;
    h.wire_mb_step0   = 31.703 * r_m;
    h.wire_mb_step14  = 16.482 * r_m;
    const double avg_mb = (h.wire_mb_step0 + 4.0 * h.wire_mb_step14) / 5.0;
    h.raw_wire_ms     = (avg_mb / std::max(1.0, bw_mbs)) * 1000.0;
    const double c_tot = codec_1k_ms * r_m;
    const double eff_S = static_cast<double>(std::max<uint32_t>(1u, S));

    const double rpc_overhead_ms = (S > 1u) ? (0.35 * (eff_S - 1.0)) : 0.0;
    const double wire_plus_codec = pipelined_codec
        ? (h.raw_wire_ms + c_tot / eff_S + rpc_overhead_ms)
        : (h.raw_wire_ms + c_tot + rpc_overhead_ms);
    h.codec_ms = pipelined_codec ? (c_tot / eff_S) : c_tot;

    h.ffn_ms = 0.55 * up_blk_ms;
    h.qkv_ms = 0.20 * dn_blk_ms;

    const double mx3 = std::max({h.ffn_ms, wire_plus_codec, h.qkv_ms});
    const double makespan_s = (1.0 - 1.0 / eff_S) * mx3 + (h.ffn_ms + wire_plus_codec + h.qkv_ms) / eff_S;
    h.exposed_s1_ms = h.raw_wire_ms + c_tot;
    h.exposed_s_ms  = std::max(0.0, makespan_s - (h.ffn_ms + h.qkv_ms));
    h.ttfs_ms       = (h.ffn_ms + wire_plus_codec) / eff_S;
    return h;
}

struct VirtualStageEval {
    std::string res_name;
    uint32_t    batch_size               = 4u;
    uint32_t    steps                    = 5u;
    double      v1_dit_wall_ms           = 0.0;
    double      v1_util_pct              = 0.0;
    double      v1_ring_closure_step_ms  = 0.0;
    double      v1_ramp_ms               = 0.0;
    double      v2_ideal_dit_wall_ms     = 0.0;
    double      v2_ideal_util_pct        = 0.0;
    double      v2_real_dit_wall_ms      = 0.0;
    double      v2_real_util_pct         = 0.0;
    double      v2_ring_closure_step_ms  = 0.0;
    double      v2_extra_wire_mb_per_img = 0.0;
    double      v2_net_gain_ideal_ms     = 0.0;
    double      v2_net_gain_real_ms      = 0.0;
    double      crossover_bw_mbs         = 0.0;
    bool        v2_recommended           = false;
};

inline VirtualStageEval evaluate_v2_vs_v1(const ImgGenResSpec &res,
                                          uint32_t B = 4u, uint32_t steps = 5u, uint32_t S = 8u,
                                          const HardwareTimingProfile &prof = make_opt1_target_profile()) {
    VirtualStageEval ev{};
    ev.res_name   = res.name;
    ev.batch_size = B;
    ev.steps      = steps;

    const auto ac = auto_cuts(res.width_px, res.height_px, 1u, prof);
    const double sum_stage = ac.stage_ms[0] + ac.stage_ms[1] + ac.stage_ms[2] + ac.stage_ms[3];
    const double max_stage = ac.max_stage_ms;
    const double ret_ms    = (1.048576 * (static_cast<double>(res.l_img) / 4096.0) / prof.hop_bw_mbs[3]) * 1000.0 + 2.0;

    const double b_r0 = predict_block_ms(0u, ac.cuts[0] - 1u, res.m_full_32txt, 1u, prof);
    const double b_r1 = predict_block_ms(1u, ac.cuts[0],      res.m_full_32txt, 1u, prof);
    const double b_r2 = predict_block_ms(2u, ac.cuts[1],      res.m_full_32txt, 1u, prof);
    const double b_r3 = predict_block_ms(3u, ac.cuts[2],      res.m_full_32txt, 1u, prof);

    const auto h0 = compute_hop_overlap(res.m_full_32txt, S, b_r0, b_r1, prof.hop_bw_mbs[0], prof.pipelined_codec, prof.wire_codec_1k_ms);
    const auto h1 = compute_hop_overlap(res.m_full_32txt, S, b_r1, b_r2, prof.hop_bw_mbs[1], prof.pipelined_codec, prof.wire_codec_1k_ms);
    const auto h2 = compute_hop_overlap(res.m_full_32txt, S, b_r2, b_r3, prof.hop_bw_mbs[2], prof.pipelined_codec, prof.wire_codec_1k_ms);

    const double v1_wire_ring = h0.exposed_s_ms + h1.exposed_s_ms + h2.exposed_s_ms + ret_ms;
    const double v1_t_ring    = sum_stage + v1_wire_ring;
    const double v1_cycle     = std::max(static_cast<double>(B) * max_stage, v1_t_ring);
    const double v1_ramp      = (ac.stage_ms[1] + ac.stage_ms[2] + ac.stage_ms[3]) + v1_wire_ring;
    ev.v1_ring_closure_step_ms = std::max(0.0, v1_t_ring - static_cast<double>(B) * max_stage);
    ev.v1_ramp_ms              = v1_ramp;
    ev.v1_dit_wall_ms          = static_cast<double>(steps - 1u) * v1_cycle + static_cast<double>(B - 1u) * max_stage + v1_t_ring;
    const double total_comp    = static_cast<double>(B * steps) * sum_stage;
    ev.v1_util_pct             = 100.0 * total_comp / (4.0 * ev.v1_dit_wall_ms);

    auto eval_v2_with_bw_scale = [&](double bw_scale, double &wall_out, double &util_out, double &rc_step_out) {
        const auto v2h0 = compute_hop_overlap(res.m_full_32txt, S, b_r0, b_r1, prof.hop_bw_mbs[0] * bw_scale, prof.pipelined_codec, prof.wire_codec_1k_ms);
        const auto v2h1 = compute_hop_overlap(res.m_full_32txt, S, b_r1, b_r2, prof.hop_bw_mbs[1] * bw_scale, prof.pipelined_codec, prof.wire_codec_1k_ms);
        const auto v2h2 = compute_hop_overlap(res.m_full_32txt, S, b_r2, b_r3, prof.hop_bw_mbs[2] * bw_scale, prof.pipelined_codec, prof.wire_codec_1k_ms);

        const auto v2h3 = compute_hop_overlap(res.m_full_32txt, S, b_r3, b_r0, prof.hop_bw_mbs[2] * bw_scale, prof.pipelined_codec, prof.wire_codec_1k_ms);

        const double half_comp = 0.5 * sum_stage;
        const double half_max  = 0.5 * max_stage;
        const double t_loop0   = half_comp + v2h0.exposed_s_ms + v2h1.exposed_s_ms + v2h2.exposed_s_ms + v2h3.exposed_s_ms;
        const double t_loop1   = half_comp + v2h0.exposed_s_ms + v2h1.exposed_s_ms + v2h2.exposed_s_ms + (ret_ms / bw_scale);
        const double cyc0      = std::max(static_cast<double>(B) * half_max, t_loop0);
        const double cyc1      = std::max(static_cast<double>(B) * half_max, t_loop1);
        rc_step_out = std::max(0.0, t_loop0 - static_cast<double>(B) * half_max) +
                      std::max(0.0, t_loop1 - static_cast<double>(B) * half_max);

        wall_out = static_cast<double>(steps - 1u) * (cyc0 + cyc1) + cyc0 + static_cast<double>(B - 1u) * half_max + t_loop1;
        util_out = 100.0 * total_comp / (4.0 * wall_out);
    };

    double rc_ideal = 0.0;
    eval_v2_with_bw_scale(1.00, ev.v2_ideal_dit_wall_ms, ev.v2_ideal_util_pct, rc_ideal);

    eval_v2_with_bw_scale(0.65, ev.v2_real_dit_wall_ms, ev.v2_real_util_pct, ev.v2_ring_closure_step_ms);

    const double avg_mb = (h0.wire_mb_step0 + 4.0 * h0.wire_mb_step14) / 5.0;
    ev.v2_extra_wire_mb_per_img = 4.0 * static_cast<double>(steps) * avg_mb;
    ev.v2_net_gain_ideal_ms     = ev.v1_dit_wall_ms - ev.v2_ideal_dit_wall_ms;
    ev.v2_net_gain_real_ms      = ev.v1_dit_wall_ms - ev.v2_real_dit_wall_ms;

    double lo = 130.0, hi = 2000.0;
    for (int it = 0; it < 30; ++it) {
        const double mid = 0.5 * (lo + hi);
        HardwareTimingProfile pt = prof;
        pt.hop_bw_mbs[0] = pt.hop_bw_mbs[1] = pt.hop_bw_mbs[2] = pt.hop_bw_mbs[3] = mid;
        const auto m0 = compute_hop_overlap(res.m_full_32txt, S, b_r0, b_r1, mid, true, prof.wire_codec_1k_ms);
        const auto m1 = compute_hop_overlap(res.m_full_32txt, S, b_r1, b_r2, mid, true, prof.wire_codec_1k_ms);
        const auto m2 = compute_hop_overlap(res.m_full_32txt, S, b_r2, b_r3, mid, true, prof.wire_codec_1k_ms);
        const auto m3 = compute_hop_overlap(res.m_full_32txt, S, b_r3, b_r0, mid, true, prof.wire_codec_1k_ms);
        const double t1w = m0.exposed_s_ms + m1.exposed_s_ms + m2.exposed_s_ms + ret_ms;
        const double w1  = static_cast<double>(steps - 1u) * std::max(static_cast<double>(B) * max_stage, sum_stage + t1w)
                           + static_cast<double>(B - 1u) * max_stage + sum_stage + t1w;
        const double l0  = 0.5 * sum_stage + m0.exposed_s_ms + m1.exposed_s_ms + m2.exposed_s_ms + m3.exposed_s_ms;
        const double l1  = 0.5 * sum_stage + m0.exposed_s_ms + m1.exposed_s_ms + m2.exposed_s_ms + ret_ms;
        const double c0  = std::max(static_cast<double>(B) * 0.5 * max_stage, l0);
        const double c1  = std::max(static_cast<double>(B) * 0.5 * max_stage, l1);
        const double w2  = static_cast<double>(steps - 1u) * (c0 + c1) + c0 + static_cast<double>(B - 1u) * 0.5 * max_stage + l1;
        if (w2 < w1) hi = mid;
        else lo = mid;
    }
    ev.crossover_bw_mbs = hi;
    ev.v2_recommended   = (ev.v2_net_gain_real_ms > 50.0);
    return ev;
}

}
}

#endif
