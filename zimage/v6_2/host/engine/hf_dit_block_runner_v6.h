#ifndef HF_DIT_BLOCK_RUNNER_V6_CORE_H
#define HF_DIT_BLOCK_RUNNER_V6_CORE_H

#include "hf_hetero_dispatch.h"
#include "hf_model_loader.h"
#include "hf_v6x_abi_ext.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__ARM_NEON)
#  include <arm_neon.h>
#endif

namespace hf {
namespace dit_v6x {

inline std::atomic<int> &v6x_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline int get_v6x_megatile_override() {
    return v6x_override_slot().load(std::memory_order_acquire);
}

inline bool v6x_env_requested() {
    const int ov = get_v6x_megatile_override();
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_V6X_MEGATILE");
    if (!e || !e[0]) return true;
    return (e[0] != '0');
}

inline bool is_v6x_active(const HfFastRpcBackend *bk) {
    if (!bk || !v6x_env_requested()) return false;
    return bk->supports_v6x_megatile();
}

inline bool allow_v6x_int4_env() {
    const char *e = std::getenv("HF_V6X_ALLOW_INT4");
    return (e && e[0] == '1');
}

inline std::atomic<int> &htr_w2_op20_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline int get_htr_w2_op20_override() {
    return htr_w2_op20_override_slot().load(std::memory_order_acquire);
}

inline bool htr_w2_op20_requested() {
    const int ov = get_htr_w2_op20_override();
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_HEXTRITON_W2_OP20");
    return (e && e[0] == '1');
}

enum class HtrFfnOp23Mode : uint32_t {
    OFF          = 0u,
    ALL          = 1u,
    V79_I8_SMART = 2u,
};

inline std::atomic<int> &htr_ffn_op23_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline int get_htr_ffn_op23_override() {
    return htr_ffn_op23_override_slot().load(std::memory_order_acquire);
}

inline HtrFfnOp23Mode resolve_htr_ffn_op23_mode() {
    const int ov = get_htr_ffn_op23_override();
    if (ov == 0) return HtrFfnOp23Mode::OFF;
    if (ov == 1) return HtrFfnOp23Mode::ALL;
    if (ov == 2) return HtrFfnOp23Mode::V79_I8_SMART;
    const char *e = std::getenv("HF_HEXTRITON_FFN_OP23");

    if (!e || !e[0]) return HtrFfnOp23Mode::OFF;
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "OFF") == 0) {
        return HtrFfnOp23Mode::OFF;
    }
    if (std::strcmp(e, "1") == 0 || std::strcmp(e, "all") == 0 || std::strcmp(e, "ALL") == 0) {
        return HtrFfnOp23Mode::ALL;
    }
    if (std::strcmp(e, "v79") == 0 || std::strcmp(e, "V79") == 0) {
        return HtrFfnOp23Mode::V79_I8_SMART;
    }
    return HtrFfnOp23Mode::OFF;
}

inline const char *htr_ffn_op23_mode_name(HtrFfnOp23Mode m) {
    switch (m) {
        case HtrFfnOp23Mode::OFF:          return "0";
        case HtrFfnOp23Mode::ALL:          return "1";
        case HtrFfnOp23Mode::V79_I8_SMART: return "v79";
        default:                           return "v79";
    }
}

inline std::atomic<int> &op23_nf4_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void set_op23_nf4_override(int mode) {
    op23_nf4_override_slot().store(mode, std::memory_order_release);
}

inline int get_op23_nf4_override() {
    return op23_nf4_override_slot().load(std::memory_order_acquire);
}

inline bool op23_nf4_requested() {
    const int ov = get_op23_nf4_override();
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_OP23_NF4");
    if (!e || !e[0]) return false;
    return (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0 || std::strcmp(e, "ON") == 0 ||
            std::strcmp(e, "true") == 0 || std::strcmp(e, "TRUE") == 0);
}

inline std::atomic<int> &attn_v8b_enable_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void set_attn_v8b_enable_override(int mode) {
    attn_v8b_enable_override_slot().store(mode, std::memory_order_release);
}

inline int get_attn_v8b_enable_override() {
    return attn_v8b_enable_override_slot().load(std::memory_order_acquire);
}

inline bool attn_v8b_enable_requested() {
    const int ov = get_attn_v8b_enable_override();
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_ATTN_V8B_ENABLE");
    if (!e || !e[0]) return false;
    return (e[0] == '1' || e[0] == 't' || e[0] == 'T');
}

inline int resolve_attn_v9s_mode() {
    const char *e = std::getenv("HF_ATTN_V9S_MODE");
    if (!e || !e[0]) return 0;
    const int v = std::atoi(e);
    return (v >= 1 && v <= 6) ? v : 0;
}

inline uint32_t resolve_attn_v9s_min_m() {
    const char *e = std::getenv("HF_ATTN_V9S_MIN_M");
    if (!e || !e[0]) return 2048u;
    const int v = std::atoi(e);
    return (v >= 64) ? static_cast<uint32_t>(v) : 2048u;
}

inline bool attn_v9s_should_use(const HfFastRpcBackend *bk, uint32_t M, int step_idx) {
    if (!bk || !bk->supports_attn_v9_sparse()) return false;
    const int mode = resolve_attn_v9s_mode();
    if (mode == 0) return false;
    if (step_idx == 0 && (mode == 5 || mode == 6)) return false;
    return (M >= resolve_attn_v9s_min_m() && (M % 32u) == 0u);
}

inline uint32_t attn_v9s_param3_for_step(int step_idx) {
    const int mode = resolve_attn_v9s_mode();
    constexpr uint32_t kF_I8_PV      = (1u << 0);
    constexpr uint32_t kF_NO_ZSKIP   = (1u << 10);
    constexpr uint32_t kF_SPARSE_E2E = (1u << 16);
    constexpr uint32_t kMODE_SHIFT   = 18u;
    if (mode == 4) return kF_NO_ZSKIP | kF_I8_PV;
    uint32_t m_code = 1u;
    if (mode == 2 || mode == 5) {
        m_code = (step_idx == 0) ? 1u : 2u;
    } else if (mode == 3 || mode == 6) {
        m_code = (step_idx == 0) ? 1u : 3u;
    }
    return kF_SPARSE_E2E | kF_I8_PV | (m_code << kMODE_SHIFT);
}

inline std::atomic<int> &sparse_norm_w2_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline int get_sparse_norm_w2_override() {
    return sparse_norm_w2_override_slot().load(std::memory_order_acquire);
}

inline bool sparse_norm_w2_requested() {
    const int ov = get_sparse_norm_w2_override();
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_SPARSE_NORM_W2");
    return (e && e[0] == '1');
}

inline bool sparse_norm_proto_b_allowed() {
    const int ov = get_sparse_norm_w2_override();
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_SPARSE_NORM_W2");
    if (!e || !e[0]) return true;
    return (e[0] != '0');
}

inline bool is_sparse_norm_w2_active(const HfFastRpcBackend *bk) {
    return bk && sparse_norm_w2_requested() && bk->supports_sparse_norm_hvx();
}

inline bool is_proto_b_sparse_norm_active(const HfFastRpcBackend *bk, bool w2_has_hot_fp16) {
    return w2_has_hot_fp16 && bk && bk->supports_sparse_norm_hvx() && sparse_norm_proto_b_allowed();
}

inline bool sparse_norm_w2_f16_out_requested() {
    const char *e = std::getenv("HF_SPARSE_NORM_W2_F16_OUT");
    return (e && e[0] == '1');
}

inline std::atomic<int> &sparse_norm_inline_op20_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline int get_sparse_norm_inline_op20_override() {
    return sparse_norm_inline_op20_override_slot().load(std::memory_order_acquire);
}

inline bool sparse_norm_inline_op20_requested() {
    const int ov = get_sparse_norm_inline_op20_override();
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_SPARSE_NORM_INLINE_OP20");
    if (!e || !e[0]) return true;
    return (e[0] != '0');
}

inline bool is_sparse_norm_inline_op20_active(const HfFastRpcBackend *bk) {
    return bk && sparse_norm_inline_op20_requested() && bk->supports_op20_inline_spnorm_hot();
}

enum class V6xResMode : uint32_t {
    F32     = 0u,
    F16     = 1u,
    AUTO    = 2u,
    COMPACT = 3u,
    BF16    = 4u,
};

inline std::atomic<int> &v6x_res_mode_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline int get_v6x_res_mode_override() {
    return v6x_res_mode_override_slot().load(std::memory_order_acquire);
}

inline V6xResMode resolve_v6x_res_mode() {
    const int ov = get_v6x_res_mode_override();
    if (ov == 0) return V6xResMode::F32;
    if (ov == 1) return V6xResMode::F16;
    if (ov == 2) return V6xResMode::AUTO;
    if (ov == 3) return V6xResMode::COMPACT;
    if (ov == 4) return V6xResMode::BF16;
    const char *e = std::getenv("HF_V6X_RES_MODE");

    if (!e || !e[0]) return V6xResMode::COMPACT;
    if (std::strcmp(e, "f32") == 0 || std::strcmp(e, "F32") == 0) return V6xResMode::F32;
    if (std::strcmp(e, "f16") == 0 || std::strcmp(e, "F16") == 0) return V6xResMode::F16;
    if (std::strcmp(e, "auto") == 0 || std::strcmp(e, "AUTO") == 0) return V6xResMode::AUTO;
    if (std::strcmp(e, "bf16") == 0 || std::strcmp(e, "BF16") == 0 ||
        std::strcmp(e, "bf16_x16") == 0 || std::strcmp(e, "BF16_X16") == 0) {
        return V6xResMode::BF16;
    }
    if (std::strcmp(e, "compact") == 0 || std::strcmp(e, "COMPACT") == 0 ||
        std::strcmp(e, "x16") == 0 || std::strcmp(e, "X16") == 0) {
        return V6xResMode::COMPACT;
    }
    return V6xResMode::COMPACT;
}

inline const char *v6x_res_mode_name(V6xResMode m) {
    switch (m) {
        case V6xResMode::F32:     return "f32";
        case V6xResMode::F16:     return "f16";
        case V6xResMode::AUTO:    return "auto";
        case V6xResMode::COMPACT: return "compact";
        case V6xResMode::BF16:    return "bf16";
        default:                  return "f32";
    }
}

inline std::atomic<int> &bf16_qkv_strip_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void set_bf16_qkv_strip_override(int mode) {
    bf16_qkv_strip_override_slot().store(mode, std::memory_order_release);
}

inline bool bf16_qkv_strip_enabled() {
    const int ov = bf16_qkv_strip_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_EXP5_BF16_QKV_STRIP");
    return !(e && e[0] == '0');
}

static constexpr uint32_t kHfOp81Thr12OctBit = (1u << 6);

inline std::atomic<int> &op81_thr_12oct_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void set_op81_thr_12oct_override(int mode) {
    op81_thr_12oct_override_slot().store(mode, std::memory_order_release);
}

inline bool op81_thr_12oct_enabled() {
    const int ov = op81_thr_12oct_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_OP81_THR_12OCT");
    return (e && (e[0] == '1' || e[0] == 't' || e[0] == 'T'));
}

inline std::atomic<int> &blk2_bf16_chain_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void set_blk2_bf16_chain_override(int mode) {
    blk2_bf16_chain_override_slot().store(mode, std::memory_order_release);
}

inline bool blk2_bf16_chain_enabled() {
    const int ov = blk2_bf16_chain_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *e = std::getenv("HF_BLK2_BF16_CHAIN");
    return (e && (e[0] == '1' || e[0] == 't' || e[0] == 'T'));
}

inline bool is_block_compact_x16_safe(int block_id) {
    static const int min_blk = []() -> int {
        const char *e = std::getenv("HF_V6X_COMPACT_MIN_BLK");
        if (!e || !e[0]) return 6;
        const int v = std::atoi(e);
        return (v < 0) ? 0 : v;
    }();
    if (block_id < 0) return true;
    return (block_id >= min_blk);
}

static constexpr float kCompactF16SafeAbsMax = 32768.0f;

inline bool has_f16_unsafe_spike(const float *src, size_t n, float safe_abs_max = kCompactF16SafeAbsMax) {
    if (!src || n == 0u) return false;
    size_t i = 0u;
#if defined(__ARM_NEON)
    const float32x4_t vlim = vdupq_n_f32(safe_abs_max);
    for (; i + 16u <= n; i += 16u) {
        const float32x4_t a0 = vabsq_f32(vld1q_f32(src + i +  0u));
        const float32x4_t a1 = vabsq_f32(vld1q_f32(src + i +  4u));
        const float32x4_t a2 = vabsq_f32(vld1q_f32(src + i +  8u));
        const float32x4_t a3 = vabsq_f32(vld1q_f32(src + i + 12u));

        const uint32x4_t ok0 = vcleq_f32(a0, vlim);
        const uint32x4_t ok1 = vcleq_f32(a1, vlim);
        const uint32x4_t ok2 = vcleq_f32(a2, vlim);
        const uint32x4_t ok3 = vcleq_f32(a3, vlim);
        const uint32x4_t ok_all = vandq_u32(vandq_u32(ok0, ok1), vandq_u32(ok2, ok3));
        if (vminvq_u32(ok_all) == 0u) return true;
    }
#endif
    for (; i < n; ++i) {
        const float v = std::fabs(src[i]);
        if (!(v <= safe_abs_max)) return true;
    }
    return false;
}

inline bool is_v6x_supported_policy(hf_policy_fmt_t pol, const HfFastRpcBackend *bk = nullptr) {
    if (pol == HF_POLICY_KH32_I8PC_FOLD) return true;

    if (pol == HF_POLICY_NF4_VLUT32)     return (bk != nullptr) && bk->supports_v6x_nf4_vlut32();
    if (pol == HF_POLICY_KH32_Q4X2_PC && allow_v6x_int4_env()) return true;
    return false;
}

inline bool is_v6x_supported_ext_fmt(uint32_t ext_fmt, uint32_t op_slot, const HfFastRpcBackend *bk) {
    if (ext_fmt == 0u || !bk || !bk->supports_hwdec_fp4()) return false;
    if (ext_fmt == HF_FMT_NF4_2L_KH32 || ext_fmt == HF_FMT_NF4_2L_PROTOB ||
        (ext_fmt >= HF_FMT_HWDEC_FREE128_G32 && ext_fmt <= HF_FMT_HWDEC_MULSCALE4_G8)) {
        return true;
    }
    if (ext_fmt == HF_FMT_HWDEC_WEIGHTN_1X_2L || ext_fmt == HF_FMT_HWDEC_WEIGHTN_2X_2L) {
        return (op_slot <= 3u);
    }
    if (ext_fmt == HF_FMT_HWDEC_DUALU8_CVT2X1) {
        return (op_slot == 1u || op_slot == 3u);
    }
    return false;
}

inline uint32_t default_v6x_extra_flags() {
    uint32_t fl = HF_FLAG_V6X_FP32_H32;
    const char *e_h32 = std::getenv("HF_V6X_FP32_H32");
    if (e_h32 && e_h32[0] == '0') fl &= ~HF_FLAG_V6X_FP32_H32;
    return fl;
}

inline uint32_t default_v6x_plan_flags() {
    uint32_t pf = 0u;
    const char *e_vy = std::getenv("HF_V6X_FORCE_VY_VTCM");
    if (e_vy && e_vy[0] == '1') pf |= HF_V6X_PLAN_FORCE_VY_VTCM;
    const char *e_ns = std::getenv("HF_V6X_NO_STAGGER");
    if (e_ns && e_ns[0] == '1') pf |= HF_V6X_PLAN_NO_STAGGER;
    const char *e_cp = std::getenv("HF_V6X_FORCE_COOP");
    if (e_cp && e_cp[0] == '1') pf |= HF_V6X_PLAN_FORCE_COOP;
    return pf;
}

struct BlockV6xRoute {
    bool v6x_qkv             = false;
    bool v6x_out             = false;
    bool v6x_ffn             = false;
    bool v6x_w2              = false;
    bool full_5op_fp16       = false;
    bool full_5op_bf16       = false;
    bool v6x_qkv_f32         = false;
    bool v6x_out_f32         = false;
    bool v6x_ffn_f32_bf16    = false;
    bool v6x_w2_f32          = false;
    bool full_5op_f32        = false;
    bool hybrid_qkv_f32      = false;
    bool hybrid_ffn_f32_bf16 = false;
    bool proto_b_w2          = false;
    bool proto_b_v6x_hot64   = false;
};

inline BlockV6xRoute classify_block_route(const HfFastRpcBackend *bk,
                                          hf_policy_fmt_t pqkv, hf_policy_fmt_t pout,
                                          hf_policy_fmt_t pw1, hf_policy_fmt_t pw3,
                                          hf_policy_fmt_t pw2, bool w13_fold_shared,
                                          bool w2_supports_bf16_rot,
                                          bool w2_proto_b = false,
                                          bool w13_lut_shared = true,
                                          int block_id = -1,
                                          bool w2_proto_b_hot64 = false,
                                          uint32_t ext_qkv = 0u, uint32_t ext_out = 0u,
                                          uint32_t ext_w1 = 0u, uint32_t ext_w3 = 0u,
                                          uint32_t ext_w2 = 0u) {
    BlockV6xRoute r{};
    r.proto_b_w2 = is_proto_b_sparse_norm_active(bk, w2_proto_b);
    if (!is_v6x_active(bk)) return r;
    const bool any_hwdec_ext = (ext_qkv | ext_out | ext_w1 | ext_w3 | ext_w2) != 0u;
    r.v6x_qkv = is_v6x_supported_policy(pqkv, bk) || is_v6x_supported_ext_fmt(ext_qkv, 0u, bk);
    r.v6x_out = is_v6x_supported_policy(pout, bk) || is_v6x_supported_ext_fmt(ext_out, 1u, bk);
    const bool w1_ok = is_v6x_supported_policy(pw1, bk) || is_v6x_supported_ext_fmt(ext_w1, 2u, bk);
    const bool w3_ok = is_v6x_supported_policy(pw3, bk) || is_v6x_supported_ext_fmt(ext_w3, 2u, bk);
    r.v6x_ffn = w1_ok && w3_ok && (pw1 == pw3) && (ext_w1 == ext_w3) && w13_fold_shared &&
                ((pw1 != HF_POLICY_NF4_VLUT32 && ext_w1 == 0u) || w13_lut_shared);

    const bool pb_w2_pol_ok = (pw2 == HF_POLICY_KH32_I8PC_FOLD || pw2 == HF_POLICY_KH32_W8A8X2);
    const bool pb_w13_ok    = ((ext_w1 == 0u && ext_w3 == 0u) ||
                               (ext_w1 == HF_FMT_HWDEC_MULSCALE4_G8 && ext_w3 == HF_FMT_HWDEC_MULSCALE4_G8));
    r.proto_b_v6x_hot64 = (ext_w2 == 0u) && pb_w13_ok && r.proto_b_w2 && w2_proto_b_hot64 &&
                          bk->supports_v6x_protob_hot64() && pb_w2_pol_ok && r.v6x_ffn;
    const bool pb_legacy_split = r.proto_b_w2 && (!r.proto_b_v6x_hot64);
    r.v6x_w2  = r.proto_b_v6x_hot64 ||
                ((!r.proto_b_w2) && (is_v6x_supported_policy(pw2, bk) || is_v6x_supported_ext_fmt(ext_w2, 3u, bk)));

    const HtrFfnOp23Mode ffn_mode = resolve_htr_ffn_op23_mode();
    const bool is_v79        = (bk != nullptr) && (!bk->is_v81());
    const bool is_nf4_ffn    = (pw1 == HF_POLICY_NF4_VLUT32 && pw3 == HF_POLICY_NF4_VLUT32);
    const bool op23_nf4_en   = op23_nf4_requested();
    const bool nf4_to_op23   = is_nf4_ffn && op23_nf4_en && (ffn_mode != HtrFfnOp23Mode::OFF);
    const bool htr_ffn_op23  =
        nf4_to_op23 ||
        (ffn_mode == HtrFfnOp23Mode::ALL && (!is_nf4_ffn || op23_nf4_en)) ||
        (ffn_mode == HtrFfnOp23Mode::V79_I8_SMART && is_v79 &&
         pw1 == HF_POLICY_KH32_I8PC_FOLD && pw3 == HF_POLICY_KH32_I8PC_FOLD);

    const bool out_bf16_safe_fp16 = blk2_bf16_chain_enabled() && (pout == HF_POLICY_SAFE_FP16) && (ext_out == 0u);
    const bool all4_v6x_bf16      = (!pb_legacy_split) && (!nf4_to_op23) && r.v6x_qkv &&
                                    (r.v6x_out || out_bf16_safe_fp16) && r.v6x_ffn && r.v6x_w2;
    const bool all4_v6x_fp16      = (!any_hwdec_ext) && (!r.proto_b_w2) && (!nf4_to_op23) && r.v6x_qkv && r.v6x_out && r.v6x_ffn && r.v6x_w2;
    const bool has_f32_res        = bk->supports_v6x_f32_residual();
    const V6xResMode rmode        = resolve_v6x_res_mode();

    if (rmode == V6xResMode::BF16) {

        r.full_5op_bf16 = all4_v6x_bf16 && bk->supports_v6x_bf16_residual();
        r.full_5op_fp16 = false;
    } else if (rmode == V6xResMode::F16) {
        r.full_5op_fp16 = all4_v6x_fp16 && bk->supports_v6x_fp16_residual();
    } else if (rmode == V6xResMode::COMPACT) {
        r.full_5op_fp16 = all4_v6x_fp16 && bk->supports_v6x_fp16_residual() && is_block_compact_x16_safe(block_id);
    } else if (rmode == V6xResMode::AUTO) {
        r.full_5op_fp16 = all4_v6x_fp16 && (!has_f32_res) && bk->supports_v6x_fp16_residual();
    } else {
        r.full_5op_fp16 = false;
    }

    r.v6x_qkv_f32         = r.v6x_qkv;
    r.v6x_out_f32         = r.v6x_out && has_f32_res;
    r.v6x_ffn_f32_bf16    = (!pb_legacy_split) && (!htr_ffn_op23) && r.v6x_ffn &&
                            (r.proto_b_v6x_hot64 || w2_supports_bf16_rot);
    const bool htr_w2_op20 = htr_w2_op20_requested();
    r.v6x_w2_f32          = (!pb_legacy_split) && (!htr_w2_op20) && r.v6x_w2 && has_f32_res && r.v6x_ffn_f32_bf16;
    r.full_5op_f32        = r.v6x_qkv_f32 && r.v6x_out_f32 && r.v6x_ffn_f32_bf16 && r.v6x_w2_f32;
    r.hybrid_qkv_f32      = (!r.full_5op_fp16) && (!r.full_5op_bf16) && r.v6x_qkv_f32;
    r.hybrid_ffn_f32_bf16 = (!r.full_5op_fp16) && (!r.full_5op_bf16) && r.v6x_ffn_f32_bf16;
    return r;
}

inline size_t max_y_stage_bytes(uint32_t M, uint32_t dim) {
    const uint32_t mt = (M + 63u) / 64u;
    const uint32_t max_slots = std::min<uint32_t>(32u, std::max<uint32_t>(1u, mt));
    return static_cast<size_t>(max_slots) * 64u * static_cast<size_t>(dim) * 2u;
}

inline float clamp_f16_finite(float x) {
    if (x >  65504.0f) return  65504.0f;
    if (x < -65504.0f) return -65504.0f;
    return x;
}

inline void fuse_eff_w_with_inv_fold(float *dst, const float *eff_w,
                                     const float *inv_fold, uint32_t dim) {
    if (!dst || !eff_w || dim == 0u) return;
    if (!inv_fold) {
        if (dst != eff_w) std::memcpy(dst, eff_w, static_cast<size_t>(dim) * sizeof(float));
        return;
    }
    uint32_t k = 0u;
#if defined(__ARM_NEON)
    for (; k + 16u <= dim; k += 16u) {
        vst1q_f32(dst + k +  0u, vmulq_f32(vld1q_f32(eff_w + k +  0u), vld1q_f32(inv_fold + k +  0u)));
        vst1q_f32(dst + k +  4u, vmulq_f32(vld1q_f32(eff_w + k +  4u), vld1q_f32(inv_fold + k +  4u)));
        vst1q_f32(dst + k +  8u, vmulq_f32(vld1q_f32(eff_w + k +  8u), vld1q_f32(inv_fold + k +  8u)));
        vst1q_f32(dst + k + 12u, vmulq_f32(vld1q_f32(eff_w + k + 12u), vld1q_f32(inv_fold + k + 12u)));
    }
    for (; k + 4u <= dim; k += 4u) {
        vst1q_f32(dst + k, vmulq_f32(vld1q_f32(eff_w + k), vld1q_f32(inv_fold + k)));
    }
#endif
    for (; k < dim; ++k) dst[k] = eff_w[k] * inv_fold[k];
}

inline void convert_f32_to_f16(uint16_t *dst, const float *src, size_t n) {
    if (!dst || !src || n == 0u) return;
    size_t i = 0u;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const float32x4_t vmax_f16 = vdupq_n_f32( 65504.0f);
    const float32x4_t vmin_f16 = vdupq_n_f32(-65504.0f);
    for (; i + 16u <= n; i += 16u) {
        float32x4_t f0 = vmaxq_f32(vminq_f32(vld1q_f32(src + i +  0u), vmax_f16), vmin_f16);
        float32x4_t f1 = vmaxq_f32(vminq_f32(vld1q_f32(src + i +  4u), vmax_f16), vmin_f16);
        float32x4_t f2 = vmaxq_f32(vminq_f32(vld1q_f32(src + i +  8u), vmax_f16), vmin_f16);
        float32x4_t f3 = vmaxq_f32(vminq_f32(vld1q_f32(src + i + 12u), vmax_f16), vmin_f16);
        vst1_u16(dst + i +  0u, vreinterpret_u16_f16(vcvt_f16_f32(f0)));
        vst1_u16(dst + i +  4u, vreinterpret_u16_f16(vcvt_f16_f32(f1)));
        vst1_u16(dst + i +  8u, vreinterpret_u16_f16(vcvt_f16_f32(f2)));
        vst1_u16(dst + i + 12u, vreinterpret_u16_f16(vcvt_f16_f32(f3)));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_f16(clamp_f16_finite(src[i]));
}

inline void convert_f16_to_f32(float *dst, const uint16_t *src, size_t n) {
    if (!dst || !src || n == 0u) return;
    size_t i = 0u;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (; i + 16u <= n; i += 16u) {
        uint16x4_t h0 = vld1_u16(src + i +  0u);
        uint16x4_t h1 = vld1_u16(src + i +  4u);
        uint16x4_t h2 = vld1_u16(src + i +  8u);
        uint16x4_t h3 = vld1_u16(src + i + 12u);
        vst1q_f32(dst + i +  0u, vcvt_f32_f16(vreinterpret_f16_u16(h0)));
        vst1q_f32(dst + i +  4u, vcvt_f32_f16(vreinterpret_f16_u16(h1)));
        vst1q_f32(dst + i +  8u, vcvt_f32_f16(vreinterpret_f16_u16(h2)));
        vst1q_f32(dst + i + 12u, vcvt_f32_f16(vreinterpret_f16_u16(h3)));
    }
#endif
    for (; i < n; ++i) dst[i] = f16_to_f32(src[i]);
}

inline void convert_f32_to_f16_inplace(void *buf, size_t n) {
    if (!buf || n == 0u) return;
    const float *src = static_cast<const float *>(buf);
    uint16_t    *dst = static_cast<uint16_t *>(buf);
    size_t i = 0u;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const float32x4_t vmax_f16 = vdupq_n_f32( 65504.0f);
    const float32x4_t vmin_f16 = vdupq_n_f32(-65504.0f);
    for (; i + 16u <= n; i += 16u) {
        float32x4_t f0 = vmaxq_f32(vminq_f32(vld1q_f32(src + i +  0u), vmax_f16), vmin_f16);
        float32x4_t f1 = vmaxq_f32(vminq_f32(vld1q_f32(src + i +  4u), vmax_f16), vmin_f16);
        float32x4_t f2 = vmaxq_f32(vminq_f32(vld1q_f32(src + i +  8u), vmax_f16), vmin_f16);
        float32x4_t f3 = vmaxq_f32(vminq_f32(vld1q_f32(src + i + 12u), vmax_f16), vmin_f16);
        uint16x4_t  h0 = vreinterpret_u16_f16(vcvt_f16_f32(f0));
        uint16x4_t  h1 = vreinterpret_u16_f16(vcvt_f16_f32(f1));
        uint16x4_t  h2 = vreinterpret_u16_f16(vcvt_f16_f32(f2));
        uint16x4_t  h3 = vreinterpret_u16_f16(vcvt_f16_f32(f3));
        vst1_u16(dst + i +  0u, h0);
        vst1_u16(dst + i +  4u, h1);
        vst1_u16(dst + i +  8u, h2);
        vst1_u16(dst + i + 12u, h3);
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_f16(clamp_f16_finite(src[i]));
}

inline void convert_f16_to_f32_inplace(void *buf, size_t n) {
    if (!buf || n == 0u) return;
    const uint16_t *src = static_cast<const uint16_t *>(buf);
    float          *dst = static_cast<float *>(buf);
    size_t i = n;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    while (i >= 32u) {
        i -= 16u;
        uint16x4_t h0 = vld1_u16(src + i +  0u);
        uint16x4_t h1 = vld1_u16(src + i +  4u);
        uint16x4_t h2 = vld1_u16(src + i +  8u);
        uint16x4_t h3 = vld1_u16(src + i + 12u);
        vst1q_f32(dst + i +  0u, vcvt_f32_f16(vreinterpret_f16_u16(h0)));
        vst1q_f32(dst + i +  4u, vcvt_f32_f16(vreinterpret_f16_u16(h1)));
        vst1q_f32(dst + i +  8u, vcvt_f32_f16(vreinterpret_f16_u16(h2)));
        vst1q_f32(dst + i + 12u, vcvt_f32_f16(vreinterpret_f16_u16(h3)));
    }
#endif
    while (i > 0u) {
        --i;
        dst[i] = f16_to_f32(src[i]);
    }
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline void convert_f32_to_bf16(uint16_t *dst, const float *src, size_t n) {
    if (!dst || !src || n == 0u) return;
    size_t i = 0u;
#if defined(__ARM_NEON)
    const uint32x4_t v_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v_one  = vdupq_n_u32(1u);
    for (; i + 16u <= n; i += 16u) {
        uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(src + i +  0u));
        uint32x4_t u1 = vreinterpretq_u32_f32(vld1q_f32(src + i +  4u));
        uint32x4_t u2 = vreinterpretq_u32_f32(vld1q_f32(src + i +  8u));
        uint32x4_t u3 = vreinterpretq_u32_f32(vld1q_f32(src + i + 12u));
        u0 = vaddq_u32(u0, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u0, 16), v_one)));
        u1 = vaddq_u32(u1, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u1, 16), v_one)));
        u2 = vaddq_u32(u2, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u2, 16), v_one)));
        u3 = vaddq_u32(u3, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u3, 16), v_one)));
        vst1_u16(dst + i +  0u, vshrn_n_u32(u0, 16));
        vst1_u16(dst + i +  4u, vshrn_n_u32(u1, 16));
        vst1_u16(dst + i +  8u, vshrn_n_u32(u2, 16));
        vst1_u16(dst + i + 12u, vshrn_n_u32(u3, 16));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16_rne(src[i]);
}

inline void convert_bf16_to_f32(float *dst, const uint16_t *src, size_t n) {
    if (!dst || !src || n == 0u) return;
    size_t i = 0u;
#if defined(__ARM_NEON)
    for (; i + 16u <= n; i += 16u) {
        uint16x4_t b0 = vld1_u16(src + i +  0u);
        uint16x4_t b1 = vld1_u16(src + i +  4u);
        uint16x4_t b2 = vld1_u16(src + i +  8u);
        uint16x4_t b3 = vld1_u16(src + i + 12u);
        vst1q_f32(dst + i +  0u, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(b0), 16)));
        vst1q_f32(dst + i +  4u, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(b1), 16)));
        vst1q_f32(dst + i +  8u, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(b2), 16)));
        vst1q_f32(dst + i + 12u, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(b3), 16)));
    }
#endif
    for (; i < n; ++i) dst[i] = bf16_to_f32(src[i]);
}

inline void convert_f32_to_bf16_inplace(void *buf, size_t n) {
    if (!buf || n == 0u) return;
    const float *src = static_cast<const float *>(buf);
    uint16_t    *dst = static_cast<uint16_t *>(buf);
    size_t i = 0u;
#if defined(__ARM_NEON)
    const uint32x4_t v_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v_one  = vdupq_n_u32(1u);
    for (; i + 16u <= n; i += 16u) {
        uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(src + i +  0u));
        uint32x4_t u1 = vreinterpretq_u32_f32(vld1q_f32(src + i +  4u));
        uint32x4_t u2 = vreinterpretq_u32_f32(vld1q_f32(src + i +  8u));
        uint32x4_t u3 = vreinterpretq_u32_f32(vld1q_f32(src + i + 12u));
        u0 = vaddq_u32(u0, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u0, 16), v_one)));
        u1 = vaddq_u32(u1, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u1, 16), v_one)));
        u2 = vaddq_u32(u2, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u2, 16), v_one)));
        u3 = vaddq_u32(u3, vaddq_u32(v_7fff, vandq_u32(vshrq_n_u32(u3, 16), v_one)));
        uint16x4_t b0 = vshrn_n_u32(u0, 16);
        uint16x4_t b1 = vshrn_n_u32(u1, 16);
        uint16x4_t b2 = vshrn_n_u32(u2, 16);
        uint16x4_t b3 = vshrn_n_u32(u3, 16);
        vst1_u16(dst + i +  0u, b0);
        vst1_u16(dst + i +  4u, b1);
        vst1_u16(dst + i +  8u, b2);
        vst1_u16(dst + i + 12u, b3);
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_bf16_rne(src[i]);
}

inline void convert_bf16_to_f32_inplace(void *buf, size_t n) {
    if (!buf || n == 0u) return;
    const uint16_t *src = static_cast<const uint16_t *>(buf);
    float          *dst = static_cast<float *>(buf);
    size_t i = n;
#if defined(__ARM_NEON)
    while (i >= 32u) {
        i -= 16u;
        uint16x4_t b0 = vld1_u16(src + i +  0u);
        uint16x4_t b1 = vld1_u16(src + i +  4u);
        uint16x4_t b2 = vld1_u16(src + i +  8u);
        uint16x4_t b3 = vld1_u16(src + i + 12u);
        vst1q_f32(dst + i +  0u, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(b0), 16)));
        vst1q_f32(dst + i +  4u, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(b1), 16)));
        vst1q_f32(dst + i +  8u, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(b2), 16)));
        vst1q_f32(dst + i + 12u, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(b3), 16)));
    }
#endif
    while (i > 0u) {
        --i;
        dst[i] = bf16_to_f32(src[i]);
    }
}

inline hf_op_desc_t build_op90_qkv_fused(
    const HeteroMatrixBundle &b_qkv, int step_idx, const HfFastRpcBackend &bk, hf_policy_fmt_t pqkv,
    uint32_t M, uint32_t n_heads, uint32_t head_dim, uint32_t dim,
    uint64_t va_x, bool x_is_f16, bool x_already_on_dsp,
    uint64_t va_mod0_fused, uint32_t sz_mod1, bool mod_prefused_with_fold,
    uint64_t va_qn, uint32_t sz_qn, uint64_t va_kn, uint32_t sz_kn,
    uint64_t va_pe, uint32_t sz_pe, bool pe_updated,
    uint64_t va_q, uint64_t va_k, uint64_t va_v, uint32_t slice_f16_bytes,
    float op70_eps, float q_mul, float qk_eps,
    uint32_t extra_flags = 0u, uint32_t plan_flags = 0u,
    uint32_t qkv_m_stride = 0u, uint32_t qkv_row_offset = 0u,
    bool x_is_bf16 = false
) {
    const bool x_is_16b = x_is_f16 || x_is_bf16;
    hf_op_desc_t d{};
    d.op_id  = HF_OP_V6X_QKV_FUSED;
    d.m      = M;
    d.va_a   = va_x;
    d.size_a = static_cast<uint32_t>(static_cast<size_t>(M) * dim * (x_is_16b ? 2u : 4u));
    d.va_c   = va_q; d.size_c  = slice_f16_bytes;
    d.va_b2  = va_k; d.size_b2 = slice_f16_bytes;
    d.va_b3  = va_v; d.size_b3 = slice_f16_bytes;
    d.flags  = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
               (x_is_16b ? 0u : HF_FLAG_A_IS_F32) |
               (x_is_bf16 ? HF_FLAG_V6X_X_IS_BF16 : 0u) |
               (x_already_on_dsp ? HF_FLAG_EXT_A_ON_DSP : 0u) |
               HF_FLAG_EXT_C_ON_DSP |
               (extra_flags & HF_FLAG_V6X_FP32_H32);
    b_qkv.bind_to_desc(d, step_idx, bk, pqkv);
    d.op_id  = HF_OP_V6X_QKV_FUSED;
    if (d.weight_fmt == HF_FMT_HWDEC_WEIGHTN_1X_2L || d.weight_fmt == HF_FMT_HWDEC_WEIGHTN_2X_2L) {
        d.flags &= ~HF_FLAG_USE_SWAPACC;
    }
    if (mod_prefused_with_fold) {

        d.va_fold   = 0u;
        d.size_fold = 0u;
        d.flags    &= ~HF_FLAG_HAS_FOLD;
    }
    if (pe_updated) {
        bk.invalidate_warmed_va(va_pe);
    }
    d.va_scale2   = va_qn; d.size_scale2 = sz_qn;
    d.va_scale3   = va_kn; d.size_scale3 = sz_kn;
    d.va_fold2    = va_pe; d.size_fold2  = sz_pe;
    d.h_mid       = qkv_m_stride;
    d.param[0]    = n_heads;
    d.param[1]    = head_dim;
    d.param[2]    = hf_v6x_f32_to_u32(q_mul);
    d.param[3]    = hf_v6x_f32_to_u32(qk_eps);
    d.reserved[5] = qkv_row_offset;
    d.reserved[6] = hf_v6x_f32_to_u32(op70_eps);
    hf_desc_set_aux_va0(&d, va_mod0_fused, sz_mod1);
    if (plan_flags != 0u) hf_v6x_set_plan_override(&d, 0u, 0u, plan_flags);
    return d;
}

inline hf_op_desc_t build_op81_attn_v7(
    uint32_t M, uint32_t n_heads, uint32_t head_dim, uint32_t exact_txt,
    uint64_t va_q, uint64_t va_k, uint64_t va_v, uint64_t va_o, uint32_t slice_f16_bytes,
    uint32_t attn_extra_flags, uint32_t v7_param3, bool do_prepack_v,
    int step_idx = 0, const HfFastRpcBackend *bk = nullptr
) {
    const bool use_v7  = (M >= 64u && (M % 32u) == 0u && exact_txt < M);
    const bool use_v9s = use_v7 && (!do_prepack_v) && attn_v9s_should_use(bk, M, step_idx);
    const float attn_sc = 1.0f / std::sqrt(static_cast<float>(head_dim));
    hf_op_desc_t d{};
    d.magic       = HF_ABI_MAGIC;
    d.abi_version = HF_ABI_VERSION;
    d.op_id       = use_v9s ? HF_OP_ATTN_V9_SPARSE
                            : (use_v7 ? HF_OP_ATTN_V7_LOSSLESS : HF_OP_ATTN_FP16_EXACT);
    d.m           = M;
    d.n           = M;
    d.param[0]    = n_heads;
    d.param[1]    = head_dim;
    if (use_v9s) {
        const uint32_t packed_txt = (exact_txt == 0u) ? HF_ATTN_EXACT_TXT_NONE : exact_txt;
        d.param[2] = HF_ATTN_PACK_PARAM2(n_heads, packed_txt);
        d.param[3] = attn_v9s_param3_for_step(step_idx);
    } else if (use_v7) {
        const uint32_t packed_txt = (exact_txt == 0u) ? HF_ATTN_EXACT_TXT_NONE : exact_txt;
        d.param[2] = HF_ATTN_PACK_PARAM2(n_heads, packed_txt);
        d.param[3] = v7_param3 | (op81_thr_12oct_enabled() ? kHfOp81Thr12OctBit : 0u);
    } else {
        d.param[2] = n_heads;
        d.param[3] = hf_v6x_f32_to_u32(attn_sc);
    }
    d.va_a  = va_q; d.size_a  = slice_f16_bytes;
    d.va_b  = va_k; d.size_b  = slice_f16_bytes;
    d.va_b2 = va_v; d.size_b2 = slice_f16_bytes;
    d.va_c  = va_o; d.size_c  = slice_f16_bytes;
    d.flags = HF_FLAG_EXT_SKIP_CACHE_IO | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
              (use_v9s ? HF_FLAG_EXT_ATTN_EXACT_TXT
                       : (use_v7 ? (HF_FLAG_EXT_ATTN_EXACT_TXT | attn_extra_flags |
                                    (do_prepack_v ? HF_FLAG_EXT_ATTN_PREPACKED_V : 0u))
                                 : 0u));
    return d;
}

inline hf_op_desc_t build_op91_out_res_fused(
    const HeteroMatrixBundle &b_out, int step_idx, const HfFastRpcBackend &bk, hf_policy_fmt_t pout,
    uint32_t M, uint32_t dim,
    uint64_t va_o, uint32_t slice_f16_bytes,
    uint64_t va_x_res, uint64_t va_x_out,
    uint64_t va_y_stage, uint32_t sz_y_stage,
    uint64_t va_mod1, uint32_t sz_mod1,
    float post_eps,
    uint32_t extra_flags = 0u, uint32_t plan_flags = 0u, bool gate_only = false,
    bool x_is_f32 = false, bool x_is_bf16 = false
) {
    const uint32_t sz_x = static_cast<uint32_t>(static_cast<size_t>(M) * dim * (x_is_f32 ? 4u : 2u));
    hf_op_desc_t d{};
    d.op_id  = HF_OP_V6X_OUT_RES_FUSED;
    d.m      = M;
    d.va_a   = va_o;       d.size_a  = slice_f16_bytes;

    d.va_b2  = va_y_stage; d.size_b2 = sz_y_stage;
    d.va_b3  = va_x_res;   d.size_b3 = sz_x;
    d.va_c   = va_x_out;   d.size_c  = sz_x;
    d.flags  = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
               HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
               (extra_flags & HF_FLAG_V6X_FP32_H32) |
               (gate_only ? HF_FLAG_V6X_GATE_RES_ONLY : 0u) |
               (x_is_f32 ? HF_FLAG_V6X_X_IS_F32 : (x_is_bf16 ? HF_FLAG_V6X_X_IS_BF16 : 0u));
    b_out.bind_to_desc(d, step_idx, bk, pout);
    d.op_id    = HF_OP_V6X_OUT_RES_FUSED;
    if (d.weight_fmt == HF_FMT_HWDEC_WEIGHTN_1X_2L || d.weight_fmt == HF_FMT_HWDEC_WEIGHTN_2X_2L) {
        d.flags &= ~HF_FLAG_USE_SWAPACC;
    }
    d.h_mid    = 0u;
    d.param[0] = hf_v6x_f32_to_u32(post_eps);
    hf_desc_set_aux_va0(&d, va_mod1, sz_mod1);
    if (plan_flags != 0u) hf_v6x_set_plan_override(&d, 0u, 0u, plan_flags);
    return d;
}

inline hf_op_desc_t build_op92_ffn_swiglu_fused(
    const HeteroMatrixBundle &b_w1, const HeteroMatrixBundle &b_w3, const HeteroMatrixBundle &b_w2,
    int step_idx, const HfFastRpcBackend &bk, hf_policy_fmt_t pw1, hf_policy_fmt_t pw3, hf_policy_fmt_t pw2,
    uint32_t M_ffn, uint32_t dim, uint32_t ffn_h,
    uint64_t va_x_in, bool x_is_f16,
    uint64_t va_mod2_fused, uint32_t sz_mod1, bool mod_prefused_with_fold,
    uint64_t va_mid_out, uint64_t va_row_meta, uint32_t sz_rmeta,
    bool out_bf16_rot, float op70_eps,
    uint32_t extra_flags = 0u, uint32_t plan_flags = 0u,
    bool x_is_bf16 = false, uint64_t va_hot_act = 0u, uint32_t sz_hot_act = 0u
) {
    const bool x_is_16b     = x_is_f16 || x_is_bf16;
    const uint32_t sz_x_in  = static_cast<uint32_t>(static_cast<size_t>(M_ffn) * dim * (x_is_16b ? 2u : 4u));
    const uint32_t sz_mid16 = static_cast<uint32_t>(static_cast<size_t>(M_ffn) * ffn_h * 2u);
    hf_op_desc_t d{};
    d.op_id  = HF_OP_V6X_FFN_SWIGLU_FUSED;
    d.m      = M_ffn;
    d.va_a   = va_x_in;    d.size_a = sz_x_in;
    d.va_c   = va_mid_out; d.size_c = sz_mid16;
    d.flags  = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
               (x_is_16b ? 0u : HF_FLAG_A_IS_F32) |
               (x_is_bf16 ? HF_FLAG_V6X_X_IS_BF16 : 0u) |
               HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP | HF_FLAG_EXT_F23_SHARED_ACT |
               (extra_flags & HF_FLAG_V6X_FP32_H32);
    b_w1.bind_to_desc(d, step_idx, bk, pw1);
    d.op_id  = HF_OP_V6X_FFN_SWIGLU_FUSED;
    if (d.weight_fmt == HF_FMT_HWDEC_WEIGHTN_1X_2L || d.weight_fmt == HF_FMT_HWDEC_WEIGHTN_2X_2L) {
        d.flags &= ~HF_FLAG_USE_SWAPACC;
    }
    if (mod_prefused_with_fold) {
        d.va_fold   = 0u;
        d.size_fold = 0u;
        d.flags    &= ~HF_FLAG_HAS_FOLD;
    }

    const bool u3s = b_w3.uses_shadow(step_idx, pw3);
    const HfDmaBuffer &w3_w  = u3s ? b_w3.s0_w     : b_w3.w;
    const HfDmaBuffer &w3_s  = u3s ? b_w3.s0_scale : b_w3.scale;
    const HfDmaBuffer &w3_ws = u3s ? b_w3.s0_wsum  : b_w3.wsum;
    d.va_b3 = w3_w.dsp_va(); d.size_b3 = static_cast<uint32_t>(w3_w.size());
    if (w3_s.valid())  { d.va_scale3 = w3_s.dsp_va();  d.size_scale3 = static_cast<uint32_t>(w3_s.size()); }
    if (w3_ws.valid()) { d.va_b2     = w3_ws.dsp_va(); d.size_b2     = static_cast<uint32_t>(w3_ws.size()); }

    if (out_bf16_rot) {
        const bool u2s = b_w2.uses_shadow(step_idx, pw2);
        const HfDmaBuffer &w2_fl = u2s ? b_w2.s0_inv_fold : b_w2.inv_fold;
        if (w2_fl.valid()) {
            d.va_fold2   = w2_fl.dsp_va();
            d.size_fold2 = static_cast<uint32_t>(w2_fl.size());
        }
        d.flags |= HF_FLAG_EXT_F23_OUT_BF16_ROT;
        d.flags &= ~HF_FLAG_EXT_C_IS_F16;
        hf_desc_set_aux_va1(&d, va_row_meta, sz_rmeta);
    } else {

        d.flags &= ~HF_FLAG_EXT_F23_OUT_BF16_ROT;
        d.flags |= HF_FLAG_EXT_C_IS_F16;
    }

    d.h_mid    = ffn_h;
    d.param[0] = hf_v6x_f32_to_u32(op70_eps);
    if (va_hot_act != 0u) {
        d.flags      |= HF_FLAG_V6X_PROTOB_HOT64;
        d.va_scale2   = va_hot_act;
        d.size_scale2 = sz_hot_act;
        d.param[1]    = 64u;
    }
    hf_desc_set_aux_va0(&d, va_mod2_fused, sz_mod1);
    if (plan_flags != 0u) hf_v6x_set_plan_override(&d, 0u, 0u, plan_flags);
    return d;
}

inline hf_op_desc_t build_op93_w2_postnorm_fused(
    const HeteroMatrixBundle &b_w2, int step_idx, const HfFastRpcBackend &bk, hf_policy_fmt_t pw2,
    uint32_t M_ffn, uint32_t dim, uint32_t ffn_h,
    uint64_t va_mid_in, bool in_bf16_rot,
    uint64_t va_row_meta, uint32_t sz_rmeta,
    uint64_t va_x_res, uint64_t va_x_out,
    uint64_t va_y_stage, uint32_t sz_y_stage,
    uint64_t va_mod3, uint32_t sz_mod1,
    bool keep_x_on_dsp, float post_eps,
    uint32_t extra_flags = 0u, uint32_t plan_flags = 0u, bool gate_only = false,
    bool x_is_f32 = false, bool x_is_bf16 = false,
    uint64_t va_hot_act = 0u, uint32_t sz_hot_act = 0u,
    uint64_t va_w2_hot = 0u, uint32_t sz_w2_hot = 0u
) {
    const uint32_t sz_mid16 = static_cast<uint32_t>(static_cast<size_t>(M_ffn) * ffn_h * 2u);
    const uint32_t sz_x     = static_cast<uint32_t>(static_cast<size_t>(M_ffn) * dim * (x_is_f32 ? 4u : 2u));
    hf_op_desc_t d{};
    d.op_id  = HF_OP_V6X_W2_POSTNORM_FUSED;
    d.m      = M_ffn;
    d.va_a   = va_mid_in;  d.size_a  = sz_mid16;

    d.va_b2  = va_y_stage; d.size_b2 = sz_y_stage;
    d.va_b3  = va_x_res;   d.size_b3 = sz_x;
    d.va_c   = va_x_out;   d.size_c  = sz_x;
    d.flags  = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC |
               HF_FLAG_EXT_A_ON_DSP |
               (keep_x_on_dsp ? HF_FLAG_EXT_C_ON_DSP : 0u) |
               (extra_flags & HF_FLAG_V6X_FP32_H32) |
               (gate_only ? HF_FLAG_V6X_GATE_RES_ONLY : 0u) |
               (x_is_f32 ? HF_FLAG_V6X_X_IS_F32 : (x_is_bf16 ? HF_FLAG_V6X_X_IS_BF16 : 0u));
    b_w2.bind_to_desc(d, step_idx, bk, pw2);
    d.op_id  = HF_OP_V6X_W2_POSTNORM_FUSED;
    if (d.weight_fmt == HF_FMT_HWDEC_WEIGHTN_1X_2L || d.weight_fmt == HF_FMT_HWDEC_WEIGHTN_2X_2L) {
        d.flags &= ~HF_FLAG_USE_SWAPACC;
    }
    if (in_bf16_rot) {

        d.rot_mode  = HF_ROT_NONE;
        d.va_fold   = 0u;
        d.size_fold = 0u;
        d.flags    &= ~(HF_FLAG_HAS_FOLD | HF_FLAG_A_IS_F32 | HF_FLAG_A_IS_F16_EXPLICIT);
        d.flags    |= HF_FLAG_A_IS_BF16_ROT;
        hf_desc_set_aux_va1(&d, va_row_meta, sz_rmeta);
    } else {
        d.flags &= ~(HF_FLAG_A_IS_BF16_ROT | HF_FLAG_A_IS_F32);
        d.flags |= HF_FLAG_A_IS_F16_EXPLICIT;
    }
    d.h_mid    = 0u;
    d.param[0] = hf_v6x_f32_to_u32(post_eps);
    if (va_hot_act != 0u && va_w2_hot != 0u) {
        d.flags      |= HF_FLAG_V6X_PROTOB_HOT64;
        d.va_scale2   = va_hot_act;
        d.size_scale2 = sz_hot_act;
        d.va_scale3   = va_w2_hot;
        d.size_scale3 = sz_w2_hot;
        d.param[1]    = 64u;
    }
    hf_desc_set_aux_va0(&d, va_mod3, sz_mod1);
    if (plan_flags != 0u) hf_v6x_set_plan_override(&d, 0u, 0u, plan_flags);
    return d;
}

}
}

#endif

#if !defined(HF_DIT_BLOCK_RUNNER_V6_H) && !defined(HF_DIT_BLOCK_RUNNER_V5_INCLUDING_V6)
#define HF_DIT_BLOCK_RUNNER_V6_H
#include "hf_dit_block_runner_v5.h"
#endif
