#ifndef HF_DIT_STRIP_RUNNER_V5P1_H
#define HF_DIT_STRIP_RUNNER_V5P1_H
#ifndef HF_DIT_STRIP_RUNNER_V5_H
#  define HF_DIT_STRIP_RUNNER_V5_H
#endif
#ifndef HF_DIT_STRIP_RUNNER_V4_H
#  define HF_DIT_STRIP_RUNNER_V4_H
#endif

#include "hf_zero_bubble_planner_v5.h"

#if !defined(HF_USE_DIT_V5) && !defined(HF_USE_DIT_V4) && !defined(HF_USE_DIT_V3)
#  define HF_USE_DIT_V5 1
#endif

#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
#  include "hf_dit_block_runner_v5.h"
#elif defined(HF_USE_DIT_V4) && HF_USE_DIT_V4
#  include "hf_dit_block_runner_v4.h"
#elif !defined(HF_USE_DIT_V3) || HF_USE_DIT_V3
#  ifndef HF_USE_DIT_V3
#    define HF_USE_DIT_V3 1
#  endif
#  include "hf_dit_block_runner_v3.h"
#else
#  include "hf_dit_block_runner.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace hf {

struct StripRange {
    uint32_t strip_idx  = 0u;
    uint32_t num_strips = 1u;
    uint32_t row_begin  = 0u;
    uint32_t row_end    = 0u;
    uint32_t rows() const { return row_end - row_begin; }
};

inline std::vector<StripRange> plan_token_strips(uint32_t M, uint32_t requested_strips) {
    const auto zstrips = zb::plan_token_strips_32(M, requested_strips);
    std::vector<StripRange> out;
    out.reserve(zstrips.size());
    for (const auto &z : zstrips) {
        out.push_back(StripRange{z.strip_idx, z.num_strips, z.row_begin, z.row_end});
    }
    return out;
}

inline std::vector<StripRange> plan_b1_edge5(uint32_t M) {
    const uint32_t edge = (M / 256u) * 32u;
    if (M < 3072u || M % 32u != 0u) return plan_token_strips(M, 5u);
    std::vector<StripRange> out{{0u, 5u, 0u, edge}};
    for (const auto &sr : plan_token_strips(M - 2u * edge, 3u)) {
        out.push_back(StripRange{sr.strip_idx + 1u, 5u, edge + sr.row_begin, edge + sr.row_end});
    }
    out.push_back(StripRange{4u, 5u, M - edge, M});
    return out;
}

inline size_t bundle_dma_bytes(const HeteroMatrixBundle &b) {
    size_t s = 0u;
    if (b.w.valid())           s += b.w.size();
    if (b.scale.valid())       s += b.scale.size();
    if (b.wsum.valid())        s += b.wsum.size();
    if (b.lut.valid())         s += b.lut.size();
    if (b.inv_fold.valid())    s += b.inv_fold.size();
    if (b.s0_w.valid())        s += b.s0_w.size();
    if (b.s0_scale.valid())    s += b.s0_scale.size();
    if (b.s0_wsum.valid())     s += b.s0_wsum.size();
    if (b.s0_lut.valid())      s += b.s0_lut.size();
    if (b.s0_inv_fold.valid()) s += b.s0_inv_fold.size();
    return s;
}

#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
using ActiveDitRunner    = HfDitBlockRunnerV5;
using ActiveDitWorkspace = HfDitWorkspaceV5;
using ActiveDitStats     = DitBlockV5Stats;
#elif defined(HF_USE_DIT_V4) && HF_USE_DIT_V4
#  ifdef HF_DIT_V4_RUNNER_TYPE
using ActiveDitRunner    = HF_DIT_V4_RUNNER_TYPE;
#  else
using ActiveDitRunner    = HfDitBlockRunnerV4;
#  endif
#  ifdef HF_DIT_V4_WORKSPACE_TYPE
using ActiveDitWorkspace = HF_DIT_V4_WORKSPACE_TYPE;
#  else
using ActiveDitWorkspace = HfDitWorkspaceV3;
#  endif
#  ifdef HF_DIT_V4_STATS_TYPE
using ActiveDitStats     = HF_DIT_V4_STATS_TYPE;
#  else
using ActiveDitStats     = DitBlockV3Stats;
#  endif
#elif HF_USE_DIT_V3
using ActiveDitRunner    = HfDitBlockRunnerV3;
using ActiveDitWorkspace = HfDitWorkspaceV3;
using ActiveDitStats     = DitBlockV3Stats;
#else
using ActiveDitRunner    = HfDitBlockRunner;
using ActiveDitWorkspace = HfDitWorkspace;
using ActiveDitStats     = DitBlockRunStats;
#endif

namespace strip_traits {
template <typename T, typename = void>
struct has_true_2phase : std::false_type {};
template <typename T>
struct has_true_2phase<T, std::void_t<
    decltype(&T::forward_phase1_attn),
    decltype(&T::forward_phase2_ffn_strip),
    decltype(&T::forward_phase1_qkv_strip),
    decltype(&T::forward_phase2_global_attn_and_ffn)>> : std::true_type {};

template <typename T, typename = void>
struct has_forward_ext : std::false_type {};
template <typename T>
struct has_forward_ext<T, std::void_t<decltype(&T::forward_ext)>> : std::true_type {};

template <typename T, typename = void>
struct has_precompute_adaln : std::false_type {};
template <typename T>
struct has_precompute_adaln<T, std::void_t<decltype(&T::precompute_adaln)>> : std::true_type {};

template <typename T, typename = void>
struct has_multi_block_chained : std::false_type {};
template <typename T>
struct has_multi_block_chained<T, std::void_t<decltype(&T::forward_multi_block_chained)>> : std::true_type {};
}

#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
static_assert(std::is_same<ActiveDitRunner, HfDitBlockRunnerV5>::value,
              "ActiveDitRunner must be HfDitBlockRunnerV5");
static_assert(std::is_same<ActiveDitWorkspace, HfDitWorkspaceV5>::value,
              "ActiveDitWorkspace must be HfDitWorkspaceV5");
static_assert(HF_MAX_BATCH_OPS == 128u,
              "HF_MAX_BATCH_OPS must be 128 for BUB-2 chained interior blocks");
static_assert(strip_traits::has_true_2phase<ActiveDitRunner>::value,
              "ActiveDitRunner must satisfy has_true_2phase");
static_assert(strip_traits::has_forward_ext<ActiveDitRunner>::value,
              "ActiveDitRunner must satisfy has_forward_ext");
static_assert(strip_traits::has_precompute_adaln<ActiveDitRunner>::value,
              "ActiveDitRunner must satisfy has_precompute_adaln");
static_assert(strip_traits::has_multi_block_chained<ActiveDitRunner>::value,
              "ActiveDitRunner must provide forward_multi_block_chained");
#endif

class HfResidentBlockV5 {
public:
    static constexpr uint32_t kDim = ActiveDitRunner::kDim;

    static constexpr bool supports_true_microstrip() {
        return strip_traits::has_true_2phase<ActiveDitRunner>::value;
    }

    static constexpr bool supports_multi_block_chained() {
        return strip_traits::has_multi_block_chained<ActiveDitRunner>::value;
    }

    bool load_audit(HfFastRpcBackend &bk, int block_id, const std::string &pfx,
                    hf_policy_fmt_t qkv_pol = HF_POLICY_VLUT4_2L_G16,
                    hf_policy_fmt_t out_pol = HF_POLICY_SAFE_FP16,
                    hf_policy_fmt_t ffn_pol = HF_POLICY_VLUT4_2L_G16,
                    hf_policy_fmt_t w2_pol  = HF_POLICY_VLUT4_2L_G16,
                    bool with_inv_fold = true, bool two_lvl_64 = false) {
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
        if (!runner_.load_audit_block(bk, block_id, pfx, qkv_pol, out_pol, ffn_pol, w2_pol,
                                      with_inv_fold, two_lvl_64)) return false;
        est_dma_bytes_ = 0u;
        loaded_ = true;
        return true;
#else
        (void)bk; (void)block_id; (void)pfx;
        (void)qkv_pol; (void)out_pol; (void)ffn_pol; (void)w2_pol;
        (void)with_inv_fold; (void)two_lvl_64;
        return false;
#endif
    }

    bool load_real(HfFastRpcBackend &bk, const std::string &st_path,
                   const std::string &pfx, std::string *err_out = nullptr) {
        if (!runner_.load_block(bk, st_path, pfx, err_out)) return false;
        SafetensorsFile sf;
        if (sf.open(st_path, nullptr)) {
            est_dma_bytes_ = 0u;
            for (const auto &kv : sf.tensors()) {
                if (kv.first.find(".hf_") != std::string::npos ||
                    kv.first.find(".scale") != std::string::npos ||
                    kv.first.find(".wsum") != std::string::npos ||
                    kv.first.find(".lut128") != std::string::npos ||
                    kv.first.find(".lut16") != std::string::npos ||
                    kv.first.find(".cb16") != std::string::npos ||
                    kv.first.find(".nf4_cb16") != std::string::npos ||
                    kv.first.find(".inv_fold") != std::string::npos) {
                    est_dma_bytes_ += static_cast<size_t>(kv.second.nbytes());
                }
            }
            if (est_dma_bytes_ == 0u) est_dma_bytes_ = sf.file_size();
        }
        loaded_ = true;
        return true;
    }

    void precompute_adaln(const std::vector<float> *t_emb, float *dst_4xD) const {
        if constexpr (strip_traits::has_precompute_adaln<ActiveDitRunner>::value) {
            runner_.precompute_adaln(t_emb, dst_4xD);
        } else {
            (void)t_emb;
            (void)dst_4xD;
        }
    }

    void precompute_adaln_st(const std::vector<float> *t_emb, float *dst_4xD) const {
        runner_.precompute_adaln_st(t_emb, dst_4xD);
    }

    bool forward_full(const std::vector<float> *x_in, uint32_t M,
                      const float *pe_cs, const std::vector<float> *t_emb,
                      std::vector<float> *x_out, ActiveDitStats *st_out,
                      int step_idx, ActiveDitWorkspace *ws,
                      uint32_t trim_start = 0u, uint32_t trim_end = 0u,
                      bool x_already_on_dsp = false, bool keep_x_on_dsp = false,
                      uint32_t exact_txt = 32u,
                      const float *precomp_mod = nullptr,
                      uint32_t row_offset = 0u,
                      uint32_t inv_prefix_rows = 0u) {
        if constexpr (strip_traits::has_forward_ext<ActiveDitRunner>::value) {
            return runner_.forward_ext(x_already_on_dsp ? nullptr : x_in, M, pe_cs, t_emb,
                                       keep_x_on_dsp ? nullptr : x_out, st_out, step_idx, ws,
                                       trim_start, trim_end, x_already_on_dsp, keep_x_on_dsp,
                                       false, exact_txt,
                                       false, 0u, 0u,
                                       precomp_mod, row_offset, inv_prefix_rows);
        } else {
            (void)precomp_mod; (void)row_offset; (void)inv_prefix_rows;
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
            return runner_.forward(x_already_on_dsp ? nullptr : x_in, M, pe_cs, t_emb,
                                   keep_x_on_dsp ? nullptr : x_out, st_out, step_idx, ws,
                                   trim_start, trim_end, x_already_on_dsp, keep_x_on_dsp,
                                   F23MidMode::AUTO_V5, exact_txt);
#elif (defined(HF_USE_DIT_V4) && HF_USE_DIT_V4) || (defined(HF_USE_DIT_V3) && HF_USE_DIT_V3)
            return runner_.forward(x_already_on_dsp ? nullptr : x_in, M, pe_cs, t_emb,
                                   keep_x_on_dsp ? nullptr : x_out, st_out, step_idx, ws,
                                   trim_start, trim_end, x_already_on_dsp, keep_x_on_dsp,
                                   false, exact_txt);
#else
            std::vector<float> dummy_out;
            return runner_.forward(*x_in, M, pe_cs, t_emb, x_out ? *x_out : dummy_out,
                                   st_out, step_idx, ws, trim_start, trim_end);
#endif
        }
    }

    bool forward_full(const std::vector<float> &x_in, uint32_t M,
                      const float *pe_cs, const std::vector<float> *t_emb,
                      std::vector<float> &x_out, ActiveDitStats *st_out,
                      int step_idx, ActiveDitWorkspace *ws,
                      uint32_t trim_start = 0u, uint32_t trim_end = 0u,
                      bool x_already_on_dsp = false, bool keep_x_on_dsp = false,
                      uint32_t exact_txt = 32u,
                      const float *precomp_mod = nullptr) {
        return forward_full(&x_in, M, pe_cs, t_emb, &x_out, st_out, step_idx, ws,
                            trim_start, trim_end, x_already_on_dsp, keep_x_on_dsp,
                            exact_txt, precomp_mod, 0u, 0u);
    }

    bool forward_and_emit_strips(const std::vector<float> &x_in, uint32_t M,
                                 const float *pe_cs, const std::vector<float> *t_emb,
                                 uint32_t num_strips, int step_idx, ActiveDitWorkspace *ws,
                                 const std::function<bool(const StripRange &, const float *)> &emit_cb,
                                 ActiveDitStats *st_out = nullptr,
                                 bool x_already_on_dsp = false, uint32_t exact_txt = 32u,
                                 const float *precomp_mod = nullptr,
                                 bool skip_norm1_in = false) {
        const auto strips = plan_token_strips(M, num_strips);
        if constexpr (strip_traits::has_true_2phase<ActiveDitRunner>::value) {
            if (strips.size() > 1u) {
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
                if (!runner_.forward_phase1_attn(x_already_on_dsp ? nullptr : &x_in, M, pe_cs, t_emb,
                                                 step_idx, ws, x_already_on_dsp, exact_txt,
                                                 precomp_mod, st_out, true,
                                                 skip_norm1_in)) {
                    return false;
                }
#else
                (void)skip_norm1_in;
                if (!runner_.forward_phase1_attn(x_already_on_dsp ? nullptr : &x_in, M, pe_cs, t_emb,
                                                 step_idx, ws, x_already_on_dsp, exact_txt,
                                                 precomp_mod, st_out)) {
                    return false;
                }
#endif
                return emit_ffn_strips_from_dsp(strips, step_idx, ws, emit_cb, st_out);
            }
        }

#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
        if (ws != nullptr) {
            if (!runner_.forward_ext(x_already_on_dsp ? nullptr : &x_in, M, pe_cs, t_emb,
                                     nullptr, st_out, step_idx, ws, 0u, 0u,
                                     x_already_on_dsp, false,
                                     false, exact_txt,
                                     false, 0u, 0u,
                                     precomp_mod, 0u, 0u, F23MidMode::AUTO_V5, true,
                                     skip_norm1_in, nullptr)) {
                return false;
            }
            const auto ts0 = std::chrono::steady_clock::now();
            ws->d_x.sync_from_device();
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->counters.add_sync_from_dev(ws->d_x.size(), sms);
            const float *base_ptr = nullptr;
            if (ws->d_x_is_bf16) {
                const size_t n_el = static_cast<size_t>(M) * kDim;
                ws->strip_f32_scratch.resize(n_el);
                dit_v5_math::parallel_convert_bf16_to_f32_neon(
                    ws->strip_f32_scratch.data(), static_cast<const uint16_t *>(ws->d_x.ptr()), n_el);
                base_ptr = ws->strip_f32_scratch.data();
            } else if (ws->d_x_is_f16) {
                const size_t n_el = static_cast<size_t>(M) * kDim;
                ws->strip_f32_scratch.resize(n_el);
                dit_v5_math::parallel_convert_f16_to_f32_neon(
                    ws->strip_f32_scratch.data(), static_cast<const uint16_t *>(ws->d_x.ptr()), n_el);
                base_ptr = ws->strip_f32_scratch.data();
            } else {
                base_ptr = static_cast<const float *>(ws->d_x.ptr());
            }
            for (const auto &sr : strips) {
                const float *ptr = base_ptr + static_cast<size_t>(sr.row_begin) * kDim;
                if (!emit_cb(sr, ptr)) return false;
            }
            return true;
        }
#endif
        (void)skip_norm1_in;

        std::vector<float> x_out;
        if (!forward_full(&x_in, M, pe_cs, t_emb, &x_out, st_out, step_idx, ws, 0u, 0u,
                          x_already_on_dsp, false, exact_txt, precomp_mod)) {
            return false;
        }
        for (const auto &sr : strips) {
            const float *ptr = x_out.data() + static_cast<size_t>(sr.row_begin) * kDim;
            if (!emit_cb(sr, ptr)) return false;
        }
        return true;
    }

    bool emit_ffn_strips_from_dsp(const std::vector<StripRange> &strips,
                                  int step_idx, ActiveDitWorkspace *ws,
                                  const std::function<bool(const StripRange &, const float *)> &emit_cb,
                                  ActiveDitStats *st_out = nullptr) {
        if constexpr (strip_traits::has_true_2phase<ActiveDitRunner>::value) {
            for (const auto &sr : strips) {
                const float *view_ptr = nullptr;
                if (!runner_.forward_phase2_ffn_strip_view(sr.row_begin, sr.row_end,
                                                           sr.strip_idx, sr.num_strips,
                                                           step_idx, ws, &view_ptr, st_out,
                                                           false)) {
                    return false;
                }
                if (!emit_cb(sr, view_ptr)) return false;
            }
            return true;
        } else {
            (void)strips; (void)step_idx; (void)ws; (void)emit_cb; (void)st_out;
            return false;
        }
    }

    bool emit_ffn_strips_from_dsp_x16(
        const std::vector<StripRange> &strips,
        int step_idx, ActiveDitWorkspace *ws,
        const std::function<bool(const StripRange &, const float *, const uint16_t *, bool)> &emit_cb,
        ActiveDitStats *st_out = nullptr) {
        if constexpr (strip_traits::has_true_2phase<ActiveDitRunner>::value) {
            for (const auto &sr : strips) {
                const float    *view_f32     = nullptr;
                const uint16_t *view_u16     = nullptr;
                bool            view_is_bf16 = false;
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
                if (!runner_.forward_phase2_ffn_strip_view(sr.row_begin, sr.row_end,
                                                           sr.strip_idx, sr.num_strips,
                                                           step_idx, ws, &view_f32, st_out,
                                                           false, F23MidMode::AUTO_V5,
                                                           &view_u16, &view_is_bf16)) {
                    return false;
                }
#else
                if (!runner_.forward_phase2_ffn_strip_view(sr.row_begin, sr.row_end,
                                                           sr.strip_idx, sr.num_strips,
                                                           step_idx, ws, &view_f32, st_out,
                                                           false)) {
                    return false;
                }
#endif
                if (!emit_cb(sr, view_f32, view_u16, view_is_bf16)) return false;
            }
            return true;
        } else {
            (void)strips; (void)step_idx; (void)ws; (void)emit_cb; (void)st_out;
            return false;
        }
    }

    bool forward_and_emit_strips_x16(
        const std::vector<float> &x_in, uint32_t M,
        const float *pe_cs, const std::vector<float> *t_emb,
        uint32_t num_strips, int step_idx, ActiveDitWorkspace *ws,
        const std::function<bool(const StripRange &, const float *, const uint16_t *, bool)> &emit_cb,
        ActiveDitStats *st_out = nullptr,
        bool x_already_on_dsp = false, uint32_t exact_txt = 32u,
        const float *precomp_mod = nullptr,
        bool skip_norm1_in = false, bool edge5 = false) {
        const auto strips = edge5 ? plan_b1_edge5(M) : plan_token_strips(M, num_strips);
        if constexpr (strip_traits::has_true_2phase<ActiveDitRunner>::value) {
            if (strips.size() > 1u) {
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
                if (!runner_.forward_phase1_attn(x_already_on_dsp ? nullptr : &x_in, M, pe_cs, t_emb,
                                                 step_idx, ws, x_already_on_dsp, exact_txt,
                                                 precomp_mod, st_out, true,
                                                 skip_norm1_in)) {
                    return false;
                }
#else
                (void)skip_norm1_in;
                if (!runner_.forward_phase1_attn(x_already_on_dsp ? nullptr : &x_in, M, pe_cs, t_emb,
                                                 step_idx, ws, x_already_on_dsp, exact_txt,
                                                 precomp_mod, st_out)) {
                    return false;
                }
#endif
                return emit_ffn_strips_from_dsp_x16(strips, step_idx, ws, emit_cb, st_out);
            }
        }
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
        if (ws != nullptr) {
            if (!runner_.forward_ext(x_already_on_dsp ? nullptr : &x_in, M, pe_cs, t_emb,
                                     nullptr, st_out, step_idx, ws, 0u, 0u,
                                     x_already_on_dsp, false,
                                     false, exact_txt,
                                     false, 0u, 0u,
                                     precomp_mod, 0u, 0u, F23MidMode::AUTO_V5, true,
                                     skip_norm1_in, nullptr)) {
                return false;
            }
            const auto ts0 = std::chrono::steady_clock::now();
            ws->d_x.sync_from_device();
            const double sms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            ws->counters.add_sync_from_dev(ws->d_x.size(), sms);
            if (ws->d_x_is_x16()) {
                const uint16_t *u16_base = static_cast<const uint16_t *>(ws->d_x.ptr());
                for (const auto &sr : strips) {
                    const uint16_t *ptr = u16_base + static_cast<size_t>(sr.row_begin) * kDim;
                    if (!emit_cb(sr, nullptr, ptr, ws->d_x_is_bf16)) return false;
                }
            } else {
                const float *f32_base = static_cast<const float *>(ws->d_x.ptr());
                for (const auto &sr : strips) {
                    const float *ptr = f32_base + static_cast<size_t>(sr.row_begin) * kDim;
                    if (!emit_cb(sr, ptr, nullptr, false)) return false;
                }
            }
            return true;
        }
#endif
        (void)skip_norm1_in;
        std::vector<float> x_out;
        if (!forward_full(&x_in, M, pe_cs, t_emb, &x_out, st_out, step_idx, ws, 0u, 0u,
                          x_already_on_dsp, false, exact_txt, precomp_mod)) {
            return false;
        }
        for (const auto &sr : strips) {
            const float *ptr = x_out.data() + static_cast<size_t>(sr.row_begin) * kDim;
            if (!emit_cb(sr, ptr, nullptr, false)) return false;
        }
        return true;
    }

    bool ingest_qkv_strip(const StripRange &sr, const float *x_strip_f32,
                          uint32_t M_full, const std::vector<float> *t_emb,
                          int step_idx, ActiveDitWorkspace *ws,
                          const float *precomp_mod = nullptr,
                          ActiveDitStats *st_out = nullptr,
                          const float *pe_cs = nullptr,
                          uint32_t exact_txt = 32u,
                          const uint16_t *x_strip_bf16 = nullptr) {
        if constexpr (strip_traits::has_true_2phase<ActiveDitRunner>::value) {
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
            return runner_.forward_phase1_qkv_strip(sr.row_begin, sr.row_end, sr.strip_idx,
                                                    x_strip_f32, M_full, t_emb, step_idx, ws,
                                                    precomp_mod, st_out, true,
                                                    pe_cs, exact_txt, x_strip_bf16);
#else
            (void)pe_cs; (void)exact_txt; (void)x_strip_bf16;
            return runner_.forward_phase1_qkv_strip(sr.row_begin, sr.row_end, sr.strip_idx,
                                                    x_strip_f32, M_full, t_emb, step_idx, ws,
                                                    precomp_mod, st_out);
#endif
        } else {
            (void)sr; (void)x_strip_f32; (void)M_full; (void)t_emb;
            (void)step_idx; (void)ws; (void)precomp_mod; (void)st_out;
            (void)pe_cs; (void)exact_txt; (void)x_strip_bf16;
            return false;
        }
    }

    bool finish_global_attn_and_ffn(uint32_t M_full, const float *pe_cs,
                                    int step_idx, ActiveDitWorkspace *ws,
                                    std::vector<float> *x_out,
                                    ActiveDitStats *st_out = nullptr,
                                    uint32_t trim_start = 0u, uint32_t trim_end = 0u,
                                    bool keep_x_on_dsp = false,
                                    uint32_t exact_txt = 32u,
                                    bool stop_before_ffn = false,
                                    const float *next_blk_eff_an1 = nullptr) {
        if constexpr (strip_traits::has_true_2phase<ActiveDitRunner>::value) {
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
            return runner_.forward_phase2_global_attn_and_ffn(
                M_full, pe_cs, step_idx, ws, x_out, st_out,
                trim_start, trim_end, keep_x_on_dsp, false,
                exact_txt, stop_before_ffn, true,
                F23MidMode::AUTO_V5, next_blk_eff_an1);
#else
            (void)next_blk_eff_an1;
            return runner_.forward_phase2_global_attn_and_ffn(
                M_full, pe_cs, step_idx, ws, x_out, st_out,
                trim_start, trim_end, keep_x_on_dsp, false,
                exact_txt, stop_before_ffn);
#endif
        } else {
            (void)M_full; (void)pe_cs; (void)step_idx; (void)ws; (void)x_out;
            (void)st_out; (void)trim_start; (void)trim_end; (void)keep_x_on_dsp;
            (void)exact_txt; (void)stop_before_ffn; (void)next_blk_eff_an1;
            return false;
        }
    }

    struct ResidentChainedEntry {
        HfResidentBlockV5 *block           = nullptr;
        const float       *precomp_mod     = nullptr;
        const float       *pe_cs           = nullptr;
        uint32_t           M               = 0u;
        uint32_t           row_offset      = 0u;
        uint32_t           exact_txt       = 32u;
        uint32_t           inv_prefix_rows = 0u;
        uint32_t           trim_start      = 0u;
        uint32_t           trim_end        = 0u;
    };

    static bool entries_use_v6x_fp16_x(const std::vector<ResidentChainedEntry> &entries, int step_idx) {
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
        std::vector<ActiveDitRunner::ChainedBlockEntry> raw;
        raw.reserve(entries.size());
        for (const auto &e : entries) {
            if (!e.block) return false;
            ActiveDitRunner::ChainedBlockEntry ce{};
            ce.block = &e.block->raw_mut();
            raw.push_back(ce);
        }
        return ActiveDitRunner::entries_can_use_v6x_fp16_x(raw, step_idx);
#else
        (void)entries; (void)step_idx;
        return false;
#endif
    }

    static bool entries_use_v6x_bf16_x(const std::vector<ResidentChainedEntry> &entries, int step_idx) {
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
        std::vector<ActiveDitRunner::ChainedBlockEntry> raw;
        raw.reserve(entries.size());
        for (const auto &e : entries) {
            if (!e.block) return false;
            ActiveDitRunner::ChainedBlockEntry ce{};
            ce.block = &e.block->raw_mut();
            raw.push_back(ce);
        }
        return ActiveDitRunner::entries_can_use_v6x_bf16_x(raw, step_idx);
#else
        (void)entries; (void)step_idx;
        return false;
#endif
    }

    static bool forward_multi_block_chained_entries(
        const std::vector<ResidentChainedEntry> &entries,
        const std::vector<float> *x_in, uint32_t M_default,
        const float *pe_cs_default, const std::vector<float> *t_emb,
        std::vector<float> *x_out,
        std::vector<ActiveDitStats> *stats_vec = nullptr,
        int step_idx = 0, ActiveDitWorkspace *ws = nullptr,
        bool x_already_on_dsp = false, bool keep_final_on_dsp = false,
        bool first_skip_norm1_in = false,
        const float *next_after_chain_eff_an1 = nullptr,
        uint32_t *out_fastrpc_calls = nullptr
    ) {
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
        std::vector<ActiveDitRunner::ChainedBlockEntry> raw;
        raw.reserve(entries.size());
        for (const auto &e : entries) {
            if (!e.block) return false;
            ActiveDitRunner::ChainedBlockEntry ce{};
            ce.block           = &e.block->raw_mut();
            ce.precomp_mod     = e.precomp_mod;
            ce.pe_cs           = e.pe_cs;
            ce.M               = e.M;
            ce.row_offset      = e.row_offset;
            ce.exact_txt       = e.exact_txt;
            ce.inv_prefix_rows = e.inv_prefix_rows;
            ce.trim_start      = e.trim_start;
            ce.trim_end        = e.trim_end;
            raw.push_back(ce);
        }
        return ActiveDitRunner::forward_multi_block_chained_entries(
            raw, x_in, M_default, pe_cs_default, t_emb, x_out, stats_vec, step_idx, ws,
            x_already_on_dsp, keep_final_on_dsp, F23MidMode::AUTO_V5,
            false, 0u, 0u,
            true, first_skip_norm1_in, next_after_chain_eff_an1,
            out_fastrpc_calls);
#else
        (void)entries; (void)x_in; (void)M_default; (void)pe_cs_default; (void)t_emb;
        (void)x_out; (void)stats_vec; (void)step_idx; (void)ws;
        (void)x_already_on_dsp; (void)keep_final_on_dsp; (void)first_skip_norm1_in;
        (void)next_after_chain_eff_an1; (void)out_fastrpc_calls;
        return false;
#endif
    }

    static bool forward_multi_block_chained(
        const std::vector<HfResidentBlockV5 *> &blocks,
        const std::vector<float> *x_in, uint32_t M,
        const float *pe_cs, const std::vector<float> *t_emb,
        std::vector<float> *x_out,
        std::vector<ActiveDitStats> *stats_vec = nullptr,
        int step_idx = 0, ActiveDitWorkspace *ws = nullptr,
        uint32_t last_trim_start = 0u, uint32_t last_trim_end = 0u,
        bool x_already_on_dsp = false, bool keep_final_on_dsp = false,
        uint32_t exact_txt = 32u,
        const float * const *precomp_mods = nullptr,
        bool first_skip_norm1_in = false,
        const float *next_after_chain_eff_an1 = nullptr,
        uint32_t *out_fastrpc_calls = nullptr
    ) {
#if defined(HF_USE_DIT_V5) && HF_USE_DIT_V5
        std::vector<ActiveDitRunner *> raw_blks;
        raw_blks.reserve(blocks.size());
        for (auto *b : blocks) {
            if (!b) return false;
            raw_blks.push_back(&b->raw_mut());
        }
        return ActiveDitRunner::forward_multi_block_chained(
            raw_blks, x_in, M, pe_cs, t_emb, x_out, stats_vec, step_idx, ws,
            last_trim_start, last_trim_end, x_already_on_dsp, keep_final_on_dsp,
            F23MidMode::AUTO_V5, exact_txt, false,
            0u, 0u, true,
            precomp_mods, first_skip_norm1_in, next_after_chain_eff_an1,
            out_fastrpc_calls);
#else
        (void)blocks; (void)x_in; (void)M; (void)pe_cs; (void)t_emb; (void)x_out;
        (void)stats_vec; (void)step_idx; (void)ws; (void)last_trim_start; (void)last_trim_end;
        (void)x_already_on_dsp; (void)keep_final_on_dsp; (void)exact_txt; (void)precomp_mods;
        (void)first_skip_norm1_in; (void)next_after_chain_eff_an1; (void)out_fastrpc_calls;
        return false;
#endif
    }

    bool is_two_lvl_64(ActiveDitRunner::MatSlot slot) const {
#if (defined(HF_USE_DIT_V5) && HF_USE_DIT_V5) || (defined(HF_USE_DIT_V4) && HF_USE_DIT_V4) || (defined(HF_USE_DIT_V3) && HF_USE_DIT_V3)
        return runner_.is_two_lvl_64(slot);
#else
        (void)slot; return false;
#endif
    }
    bool has_step_shadow(ActiveDitRunner::MatSlot slot) const {
#if (defined(HF_USE_DIT_V5) && HF_USE_DIT_V5) || (defined(HF_USE_DIT_V4) && HF_USE_DIT_V4) || (defined(HF_USE_DIT_V3) && HF_USE_DIT_V3)
        return runner_.has_step_shadow(slot);
#else
        (void)slot; return false;
#endif
    }

    size_t dma_va_bytes() const { return est_dma_bytes_; }
    bool is_loaded() const { return loaded_; }
    const ActiveDitRunner &raw() const { return runner_; }
    ActiveDitRunner &raw_mut() { return runner_; }

    void unload() {
        runner_.unload();
        est_dma_bytes_ = 0u;
        loaded_ = false;
    }

private:
    ActiveDitRunner runner_;
    size_t          est_dma_bytes_ = 0u;
    bool            loaded_        = false;
};

using HfResidentBlockV4 = HfResidentBlockV5;

namespace syn_dit_v4 {

inline void busy_or_sleep_ms(double ms) {
    if (ms <= 0.0) return;
    const auto target = std::chrono::steady_clock::now() +
                        std::chrono::microseconds(static_cast<int64_t>(ms * 1000.0));
    if (ms >= 4.0) {
        std::this_thread::sleep_until(target - std::chrono::microseconds(2000));
    }
    while (std::chrono::steady_clock::now() < target) {
        std::this_thread::yield();
    }
}

}

}

#endif
