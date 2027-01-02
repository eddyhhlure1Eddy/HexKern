#ifndef HEXTRITON_DISPATCH_H
#define HEXTRITON_DISPATCH_H

#include "hf_hetero_abi.h"

#if defined(__has_include)
#  if __has_include("hf_engine_abi_ext.h")
#    include "hf_engine_abi_ext.h"
#  endif
#endif

#ifndef HEXTRITON_SKIP_FROZEN_TABLE_INCLUDE
#  include "hextriton_frozen_table.h"
#endif

#include <cstddef>
#include <cstdint>

#ifndef HF_MAX_BATCH_OPS
#  define HF_MAX_BATCH_OPS                128u
#endif
#ifndef HF_OP_ATTN_V6_LOSSLESS
#  define HF_OP_ATTN_V6_LOSSLESS          64u
#endif
#ifndef HF_OP_ATTN_FP16_EXACT
#  define HF_OP_ATTN_FP16_EXACT           65u
#endif
#ifndef HF_OP_DIT_RMSNORM_MOD
#  define HF_OP_DIT_RMSNORM_MOD           70u
#endif
#ifndef HF_OP_DIT_QKV_NORM_ROPE_F16
#  define HF_OP_DIT_QKV_NORM_ROPE_F16     71u
#endif
#ifndef HF_OP_DIT_POSTNORM_RES_ADD
#  define HF_OP_DIT_POSTNORM_RES_ADD      72u
#endif
#ifndef HF_OP_ATTN_V7_LOSSLESS
#  define HF_OP_ATTN_V7_LOSSLESS          81u
#endif
#ifndef HTR_OP_ATTN_V7_CONTRACT
#  define HTR_OP_ATTN_V7_CONTRACT         73u
#endif

#ifndef HF_FLAG_EXT_QKV_BF16
#  define HF_FLAG_EXT_QKV_BF16            (1u << 13)
#endif
#ifndef HF_FLAG_EXT_A_ON_DSP
#  define HF_FLAG_EXT_A_ON_DSP            (1u << 23)
#endif
#ifndef HF_FLAG_EXT_C_ON_DSP
#  define HF_FLAG_EXT_C_ON_DSP            (1u << 24)
#endif
#ifndef HF_FLAG_EXT_FUSE_NEXT_NORM
#  define HF_FLAG_EXT_FUSE_NEXT_NORM      (1u << 25)
#endif
#ifndef HF_FLAG_EXT_ATTN_PREPACKED_V
#  define HF_FLAG_EXT_ATTN_PREPACKED_V    (1u << 26)
#endif
#ifndef HF_FLAG_EXT_ATTN_FORCE_V6
#  define HF_FLAG_EXT_ATTN_FORCE_V6       (1u << 27)
#endif
#ifndef HF_FLAG_EXT_F23_OUT_BF16_ROT
#  define HF_FLAG_EXT_F23_OUT_BF16_ROT    (1u << 28)
#endif
#ifndef HF_FLAG_EXT_F23_OUT_SCALED_FP16
#  define HF_FLAG_EXT_F23_OUT_SCALED_FP16 (1u << 29)
#endif
#ifndef HF_FLAG_EXT_F23_SHARED_ACT
#  define HF_FLAG_EXT_F23_SHARED_ACT      (1u << 30)
#endif
#ifndef HF_FLAG_EXT_C_IS_F16
#  define HF_FLAG_EXT_C_IS_F16            (1u << 31)
#endif

#ifndef HTR_CAP_BATCH128
#  define HTR_CAP_BATCH128                (1u << 0)
#  define HTR_CAP_ACT_F16                 (1u << 1)
#  define HTR_CAP_BF16_OUT                (1u << 2)
#  define HTR_CAP_V81_VCVT                (1u << 3)
#  define HTR_CAP_MEGATILE_5OP            (1u << 4)
#  define HTR_CAP_V79_OS20_SAFE           (1u << 5)
#  define HTR_CAP_QKV_F16                 (1u << 6)
#  define HTR_CAP_QKV_BF16                (1u << 7)
#  define HTR_CAP_SCALED_FP16_MID         (1u << 8)
#  define HTR_CAP_OP23_SHARED_ACT         (1u << 9)
#  define HTR_CAP_PREPACK_V               (1u << 10)
#endif

#ifndef HTR_HINT_MAGIC_TAG
#  define HTR_HINT_MAGIC_TAG              0x4854u
#endif

static_assert(sizeof(hf_arch_profile_t) == 80u,
              "hf_arch_profile_t must remain exactly 80 bytes");
static_assert(sizeof(hf_op_desc_t) == 248u,
              "hf_op_desc_t must remain exactly 248 bytes");
static_assert(sizeof(hf_op_stats_t) == 72u,
              "hf_op_stats_t must remain exactly 72 bytes");
static_assert(HF_MAX_BATCH_OPS == 128u,
              "HF_MAX_BATCH_OPS must remain 128");
static_assert(HF_FMT_MULSCALE_M8 == 8u,
              "HF_FMT_MULSCALE_M8 must remain 8");
static_assert(HF_OP_GEMM_HETERO == 20u,
              "HF_OP_GEMM_HETERO must remain 20");
static_assert(HF_OP_FFN_GATE_UP_FUSED == 23u,
              "HF_OP_FFN_GATE_UP_FUSED must remain 23");
static_assert(offsetof(hf_op_desc_t, va_a) == 56u,
              "hf_op_desc_t::va_a offset must be 56 (8-byte aligned)");
static_assert(offsetof(hf_op_desc_t, size_a) == 152u,
              "hf_op_desc_t::size_a offset must be 152");
static_assert(offsetof(hf_op_desc_t, param) == 200u,
              "hf_op_desc_t::param offset must be 200");
static_assert(offsetof(hf_op_desc_t, reserved) == 216u,
              "hf_op_desc_t::reserved offset must be 216");

namespace hextriton {

struct HtrTileHint {
    uint16_t bm             = 0u;
    uint16_t bn             = 0u;
    uint16_t bk             = 0u;
    uint16_t dma_chunk_kb   = 0u;
    uint8_t  nhvx           = 0u;
    uint8_t  ndma           = 0u;
    uint8_t  db_a           = 0u;
    uint8_t  db_b           = 0u;
    uint8_t  mid_mode       = 0u;
    uint8_t  vmm_in_vtcm    = 0u;
    uint8_t  use_v81_vcvt   = 0u;
    uint8_t  tile_order     = 0u;
    uint8_t  force_bf16_out = 0u;
    uint8_t  prepack_v      = 0u;
    uint8_t  shared_act     = 0u;
};

inline constexpr void encode_hint_into_desc(hf_op_desc_t &desc, const HtrTileHint &h) noexcept {
    desc.reserved[6] =
        ((static_cast<uint32_t>(HTR_HINT_MAGIC_TAG) & 0xFFFFu) << 16) |
        ((static_cast<uint32_t>(h.bm) & 0x3Fu) << 10) |
        ((static_cast<uint32_t>(h.bn) & 0x1Fu) << 5) |
        ((static_cast<uint32_t>(h.ndma) & 0x7u) << 2) |
        ((h.db_a ? 1u : 0u) << 1) |
        (h.db_b ? 1u : 0u);
    desc.reserved[7] =
        ((static_cast<uint32_t>(h.bk) & 0xFFu) << 24) |
        ((static_cast<uint32_t>(h.dma_chunk_kb) & 0x3FFu) << 14) |
        ((static_cast<uint32_t>(h.nhvx) & 0xFu) << 10) |
        ((static_cast<uint32_t>(h.mid_mode) & 0x7u) << 7) |
        ((h.vmm_in_vtcm ? 1u : 0u) << 6) |
        ((h.use_v81_vcvt ? 1u : 0u) << 5) |
        ((static_cast<uint32_t>(h.tile_order) & 0x3u) << 3) |
        ((h.force_bf16_out ? 1u : 0u) << 2) |
        ((h.prepack_v ? 1u : 0u) << 1) |
        (h.shared_act ? 1u : 0u);
}

inline constexpr bool decode_hint_from_desc(const hf_op_desc_t &desc, HtrTileHint &out) noexcept {
    const uint32_t r6 = desc.reserved[6];
    const uint32_t r7 = desc.reserved[7];
    if (((r6 >> 16) & 0xFFFFu) != HTR_HINT_MAGIC_TAG) {
        return false;
    }
    out.bm             = static_cast<uint16_t>((r6 >> 10) & 0x3Fu);
    out.bn             = static_cast<uint16_t>((r6 >> 5) & 0x1Fu);
    out.ndma           = static_cast<uint8_t>((r6 >> 2) & 0x7u);
    out.db_a           = static_cast<uint8_t>((r6 >> 1) & 1u);
    out.db_b           = static_cast<uint8_t>(r6 & 1u);
    out.bk             = static_cast<uint16_t>((r7 >> 24) & 0xFFu);
    out.dma_chunk_kb   = static_cast<uint16_t>((r7 >> 14) & 0x3FFu);
    out.nhvx           = static_cast<uint8_t>((r7 >> 10) & 0xFu);
    out.mid_mode       = static_cast<uint8_t>((r7 >> 7) & 0x7u);
    out.vmm_in_vtcm    = static_cast<uint8_t>((r7 >> 6) & 1u);
    out.use_v81_vcvt   = static_cast<uint8_t>((r7 >> 5) & 1u);
    out.tile_order     = static_cast<uint8_t>((r7 >> 3) & 0x3u);
    out.force_bf16_out = static_cast<uint8_t>((r7 >> 2) & 1u);
    out.prepack_v      = static_cast<uint8_t>((r7 >> 1) & 1u);
    out.shared_act     = static_cast<uint8_t>(r7 & 1u);
    return true;
}

#ifndef HEXTRITON_SKIP_FROZEN_TABLE_INCLUDE

inline constexpr uint32_t capabilities_mask() noexcept {
    return kHtrCapabilitiesMask;
}

inline constexpr bool has_capability(uint32_t cap_bit) noexcept {
    return (kHtrCapabilitiesMask & cap_bit) != 0u;
}

inline constexpr size_t effective_max_batch_ops() noexcept {
    return has_capability(HTR_CAP_BATCH128)
        ? static_cast<size_t>(HF_MAX_BATCH_OPS)
        : 64u;
}

inline constexpr bool supports_act_f16() noexcept {
    return has_capability(HTR_CAP_ACT_F16);
}

inline constexpr bool supports_bf16_out() noexcept {
    return has_capability(HTR_CAP_BF16_OUT);
}

inline constexpr bool supports_v81_vcvt() noexcept {
    return has_capability(HTR_CAP_V81_VCVT);
}

inline constexpr bool supports_megatile_5op() noexcept {
    return has_capability(HTR_CAP_MEGATILE_5OP);
}

inline constexpr bool is_v79_os20_safe() noexcept {
    return has_capability(HTR_CAP_V79_OS20_SAFE);
}

inline constexpr uint32_t frozen_target_arch() noexcept {
    return kHtrTargetArch;
}

inline constexpr const char *frozen_bundle_id() noexcept {
    return kHtrBundleId;
}

inline constexpr const char *frozen_abi_fingerprint() noexcept {
    return kHtrAbiFingerprint;
}

inline constexpr const char *frozen_bundle_sha256() noexcept {
    return kHtrBundleSha256;
}

inline constexpr const char *frozen_skel_so_name() noexcept {
    return kHtrSkelSoFilename;
}

inline bool verify_profile_compatibility(const hf_arch_profile_t &prof) noexcept {
    if (prof.magic != HF_ABI_MAGIC || prof.abi_version != HF_ABI_VERSION) {
        return false;
    }
    if (prof.target_arch != kHtrTargetArch) {
        return false;
    }
    if (prof.target_arch == HF_TARGET_HEXAGON_V79) {
        if (!is_v79_os20_safe() || supports_v81_vcvt()) {
            return false;
        }
    }
    return true;
}

inline constexpr const HtrFrozenKernelEntry *lookup_frozen(
    uint32_t op_code, uint32_t M, uint32_t N, uint32_t K, uint32_t w_fmt) noexcept {
    return htr_lookup_frozen_table(op_code, M, N, K, w_fmt);
}

inline constexpr const HtrFrozenKernelEntry *lookup_frozen_compat(
    uint32_t op_code, uint32_t M, uint32_t N, uint32_t K, uint32_t w_fmt) noexcept {
    const HtrFrozenKernelEntry *e = htr_lookup_frozen_table(op_code, M, N, K, w_fmt);
    if (e != nullptr) {
        return e;
    }
    if (op_code == HF_OP_ATTN_V7_LOSSLESS || op_code == HF_OP_ATTN_V6_LOSSLESS) {
        return htr_lookup_frozen_table(HTR_OP_ATTN_V7_CONTRACT, M, N, K, w_fmt);
    }
    if (op_code == HTR_OP_ATTN_V7_CONTRACT) {
        e = htr_lookup_frozen_table(HF_OP_ATTN_V7_LOSSLESS, M, N, K, w_fmt);
        if (e != nullptr) return e;
        return htr_lookup_frozen_table(HF_OP_ATTN_V6_LOSSLESS, M, N, K, w_fmt);
    }
    return nullptr;
}

struct DispatchPlan {
    bool                        frozen_hit            = false;
    const HtrFrozenKernelEntry *entry                 = nullptr;
    uint32_t                    capabilities          = kHtrCapabilitiesMask;
    uint32_t                    effective_batch_limit = static_cast<uint32_t>(effective_max_batch_ops());
    bool                        use_act_f16           = supports_act_f16();
    bool                        use_bf16_out          = false;
    bool                        use_scaled_fp16_mid   = false;
    bool                        use_prepack_v         = false;
    bool                        use_v81_vcvt          = supports_v81_vcvt();
    HtrTileHint                 hint{};
};

inline void apply_production_defaults(hf_op_desc_t &desc,
                                      const hf_arch_profile_t *prof,
                                      uint32_t op_code,
                                      uint32_t M,
                                      uint32_t N,
                                      uint32_t K,
                                      uint32_t w_fmt,
                                      DispatchPlan &plan) noexcept {
    desc.magic       = HF_ABI_MAGIC;
    desc.abi_version = HF_ABI_VERSION;
    desc.op_id       = op_code;
    desc.m           = M;
    desc.n           = N;
    desc.k           = K;
    desc.weight_fmt  = w_fmt;
    desc.target_hint = HF_TARGET_AUTO;
    desc.reserved[6] = 0u;
    desc.reserved[7] = 0u;

    const uint32_t arch = (prof != nullptr && prof->target_arch != 0u)
        ? prof->target_arch
        : kHtrTargetArch;
    const bool is_v81 = (arch >= HF_TARGET_HEXAGON_V81);

    if (w_fmt == HF_FMT_SAFE_FP16) {
        desc.rot_mode = HF_ROT_NONE;
        desc.act_mode = HF_ACT_FP16_SAFE;
    } else if (w_fmt == HF_FMT_FP8_E4M3_HMX) {
        desc.rot_mode = HF_ROT_NONE;
        desc.act_mode = HF_ACT_FP8_DIRECT;
    } else if (w_fmt == HF_FMT_INT8_HMX ||
               w_fmt == HF_FMT_INT4_1X_HMX ||
               w_fmt == HF_FMT_VLUT4_SINGLE ||
               w_fmt == HF_FMT_VLUT4_TWO_LEVEL ||
               w_fmt == HF_FMT_INT4_2X_HMX ||
               w_fmt == HF_FMT_MULSCALE_M8) {
        desc.rot_mode = HF_ROT_FWHT32;
        if (desc.act_mode != HF_ACT_U8_DUAL_RES) {
            desc.act_mode = HF_ACT_U8_SINGLE;
        }
        desc.flags |= HF_FLAG_HAS_FOLD;
        if (w_fmt == HF_FMT_VLUT4_TWO_LEVEL && desc.group_size == 0u) {
            desc.group_size = 16u;
        } else if (w_fmt == HF_FMT_MULSCALE_M8 && desc.group_size == 0u) {
            desc.group_size = 32u;
        }
    }

    if (prof != nullptr && ((prof->feat_mask & HF_FEAT_HMX_SWAPACC) != 0u)) {
        desc.flags |= HF_FLAG_USE_SWAPACC;
    }

    plan.frozen_hit            = false;
    plan.entry                 = nullptr;
    plan.capabilities          = kHtrCapabilitiesMask;
    plan.effective_batch_limit = static_cast<uint32_t>(effective_max_batch_ops());
    plan.use_act_f16           = is_v81 && supports_act_f16();
    plan.use_prepack_v         = false;
    plan.use_v81_vcvt          = is_v81 && supports_v81_vcvt();

    plan.hint.bm           = is_v81 ? 13u : 8u;
    plan.hint.bn           = is_v81 ? 4u : 4u;
    plan.hint.bk           = 32u;
    plan.hint.dma_chunk_kb = is_v81 ? 128u : 64u;
    plan.hint.nhvx         = is_v81 ? 8u : 6u;
    plan.hint.ndma         = is_v81 ? 2u : 1u;
    plan.hint.db_a         = 0u;
    plan.hint.db_b         = 1u;
    plan.hint.vmm_in_vtcm  = 1u;
    plan.hint.use_v81_vcvt = plan.use_v81_vcvt ? 1u : 0u;
    plan.hint.tile_order   = HTR_ORDER_TILE_FIRST_4CHUNK;

    if (op_code == HF_OP_FFN_GATE_UP_FUSED) {
        if (is_v81 && has_capability(HTR_CAP_SCALED_FP16_MID)) {
            desc.flags &= ~(HF_FLAG_C_IS_F32 | HF_FLAG_EXT_F23_OUT_BF16_ROT);
            desc.flags |= HF_FLAG_EXT_F23_OUT_SCALED_FP16;
            plan.hint.mid_mode       = HTR_MID_SCALED_FP16;
            plan.use_scaled_fp16_mid = true;
            plan.use_bf16_out        = false;
        } else if (supports_bf16_out() && w_fmt != HF_FMT_SAFE_FP16) {
            desc.flags &= ~(HF_FLAG_C_IS_F32 | HF_FLAG_EXT_F23_OUT_SCALED_FP16);
            desc.flags |= HF_FLAG_EXT_F23_OUT_BF16_ROT;
            plan.hint.mid_mode       = HTR_MID_BF16_ROT;
            plan.use_bf16_out        = true;
            plan.use_scaled_fp16_mid = false;
        } else {
            desc.flags &= ~(HF_FLAG_EXT_F23_OUT_BF16_ROT | HF_FLAG_EXT_F23_OUT_SCALED_FP16);
            desc.flags |= HF_FLAG_C_IS_F32;
            plan.hint.mid_mode       = HTR_MID_FP32;
            plan.use_bf16_out        = false;
            plan.use_scaled_fp16_mid = false;
        }
    }
}

inline DispatchPlan fill_op_desc(hf_op_desc_t &desc,
                                 const hf_arch_profile_t *prof,
                                 uint32_t op_code,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 uint32_t w_fmt) noexcept {
    DispatchPlan plan{};
    const HtrFrozenKernelEntry *entry = lookup_frozen_compat(op_code, M, N, K, w_fmt);
    if (entry == nullptr) {
        apply_production_defaults(desc, prof, op_code, M, N, K, w_fmt, plan);
        return plan;
    }

    desc.magic       = HF_ABI_MAGIC;
    desc.abi_version = HF_ABI_VERSION;
    desc.op_id       = op_code;
    desc.m           = M;
    desc.n           = N;
    desc.k           = K;
    desc.weight_fmt  = w_fmt;
    desc.act_mode    = entry->act_mode;
    desc.rot_mode    = entry->rot_mode;
    if (entry->group_size > 0u) {
        desc.group_size = entry->group_size;
    }
    desc.target_hint = kHtrTargetArch;

    desc.flags &= ~entry->clear_flags;
    desc.flags |= entry->extra_flags;
    if (prof != nullptr && ((prof->feat_mask & HF_FEAT_HMX_SWAPACC) != 0u)) {
        desc.flags |= HF_FLAG_USE_SWAPACC;
    }

    if (op_code == HF_OP_FFN_GATE_UP_FUSED) {
        if (entry->shared_act != 0u && has_capability(HTR_CAP_OP23_SHARED_ACT)) {
            desc.flags |= HF_FLAG_EXT_F23_SHARED_ACT;
        }
        if (entry->mid_mode == HTR_MID_BF16_ROT || entry->mid_mode == HTR_MID_BF16_RNE) {
            desc.flags &= ~(HF_FLAG_C_IS_F32 | HF_FLAG_EXT_F23_OUT_SCALED_FP16);
            desc.flags |= HF_FLAG_EXT_F23_OUT_BF16_ROT;
            plan.use_bf16_out        = true;
            plan.use_scaled_fp16_mid = false;
        } else if (entry->mid_mode == HTR_MID_SCALED_FP16 && entry->force_bf16_out == 0u) {
            desc.flags &= ~(HF_FLAG_C_IS_F32 | HF_FLAG_EXT_F23_OUT_BF16_ROT);
            desc.flags |= HF_FLAG_EXT_F23_OUT_SCALED_FP16;
            plan.use_scaled_fp16_mid = true;
            plan.use_bf16_out        = false;
        } else {
            desc.flags &= ~(HF_FLAG_EXT_F23_OUT_BF16_ROT | HF_FLAG_EXT_F23_OUT_SCALED_FP16);
            desc.flags |= HF_FLAG_C_IS_F32;
            plan.use_bf16_out        = false;
            plan.use_scaled_fp16_mid = false;
        }
    } else if (op_code == HF_OP_GEMM_HETERO) {
        if (entry->force_bf16_out != 0u) {

            desc.flags &= ~HF_FLAG_EXT_C_IS_F16;
            if (has_capability(HTR_CAP_QKV_BF16) &&
                (entry->mid_mode == HTR_MID_BF16_RNE || entry->mid_mode == HTR_MID_BF16_ROT)) {
                desc.flags |= HF_FLAG_EXT_QKV_BF16;
                desc.flags &= ~HF_FLAG_C_IS_F32;
                plan.use_bf16_out = true;
            } else {
                desc.flags |= HF_FLAG_C_IS_F32;
                plan.use_bf16_out = false;
            }
        }
    } else if (op_code == HF_OP_DIT_QKV_NORM_ROPE_F16 ||
               op_code == HF_OP_ATTN_V6_LOSSLESS ||
               op_code == HF_OP_ATTN_V7_LOSSLESS ||
               op_code == HTR_OP_ATTN_V7_CONTRACT) {
        if (entry->prepack_v != 0u && has_capability(HTR_CAP_PREPACK_V)) {
            desc.flags |= HF_FLAG_EXT_ATTN_PREPACKED_V;
            plan.use_prepack_v = true;
        } else {
            desc.flags &= ~HF_FLAG_EXT_ATTN_PREPACKED_V;
            plan.use_prepack_v = false;
        }
    }

    plan.frozen_hit            = true;
    plan.entry                 = entry;
    plan.capabilities          = kHtrCapabilitiesMask;
    plan.effective_batch_limit = static_cast<uint32_t>(effective_max_batch_ops());
    plan.use_act_f16           = supports_act_f16();
    plan.use_v81_vcvt          = (entry->use_v81_vcvt != 0u) && supports_v81_vcvt();
    plan.hint.bm               = entry->bm;
    plan.hint.bn               = entry->bn;
    plan.hint.bk               = entry->bk;
    plan.hint.dma_chunk_kb     = entry->dma_chunk_kb;
    plan.hint.nhvx             = entry->nhvx;
    plan.hint.ndma             = entry->ndma;
    plan.hint.db_a             = entry->db_a;
    plan.hint.db_b             = entry->db_b;
    plan.hint.mid_mode         = entry->mid_mode;
    plan.hint.vmm_in_vtcm      = entry->vmm_in_vtcm;
    plan.hint.use_v81_vcvt     = plan.use_v81_vcvt ? 1u : 0u;
    plan.hint.tile_order       = entry->tile_order;
    plan.hint.force_bf16_out   = entry->force_bf16_out;
    plan.hint.prepack_v        = plan.use_prepack_v ? 1u : 0u;
    plan.hint.shared_act       = entry->shared_act;

    encode_hint_into_desc(desc, plan.hint);
    return plan;
}

#endif

}

#endif
