#ifndef HEXTRITON_FROZEN_TABLE_H
#define HEXTRITON_FROZEN_TABLE_H

#include <cstddef>
#include <cstdint>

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

#ifndef HTR_MID_MODES_DEFINED
#  define HTR_MID_MODES_DEFINED           1
#  define HTR_MID_FP32                    0u
#  define HTR_MID_SCALED_FP16             1u
#  define HTR_MID_BF16_ROT                2u
#  define HTR_MID_BF16_RNE                3u
#  define HTR_ORDER_ROW_MAJOR             0u
#  define HTR_ORDER_TILE_FIRST_4CHUNK     1u
#endif

namespace hextriton {

struct HtrFrozenKernelEntry {
    uint32_t    op_code;
    uint32_t    M;
    uint32_t    N;
    uint32_t    K;
    uint32_t    w_fmt;
    uint32_t    extra_flags;
    uint32_t    clear_flags;
    uint32_t    act_mode;
    uint32_t    rot_mode;
    uint32_t    group_size;
    uint16_t    bm;
    uint16_t    bn;
    uint16_t    bk;
    uint16_t    dma_chunk_kb;
    uint16_t    vtcm_kb;
    uint8_t     nhvx;
    uint8_t     ndma;
    uint8_t     db_a;
    uint8_t     db_b;
    uint8_t     mid_mode;
    uint8_t     prepack_v;
    uint8_t     vmm_in_vtcm;
    uint8_t     use_v81_vcvt;
    uint8_t     tile_order;
    uint8_t     shared_act;
    uint8_t     force_bf16_out;
    uint8_t     reserved_pad;
    float       bench_dsp_ms;
    float       bench_cos;
    uint64_t    bench_sim_cycles;
    uint64_t    config_hash64;
    const char *graph_id;
};

inline constexpr char     kHtrBundleId[]        = "imggen_v81_tuned_v1";
inline constexpr char     kHtrTargetArchName[]  = "v81";
inline constexpr uint32_t kHtrTargetArch        = 81u;
inline constexpr char     kHtrSkelSoFilename[]  = "libhf_htr_imggen_v81_tuned_v1_v81_skel.so";
inline constexpr char     kHtrAbiFingerprint[]  = "edd1714c43d54bf344e0f6678f9d75c9bee6c0bec9cd8a66f1d56152230a3fb6";
inline constexpr uint64_t kHtrAbiFingerprint64  = 0xedd1714c43d54bf3ULL;
inline constexpr char     kHtrBundleSha256[]    = "a4c323008e80cfe700d190694b87be94b00fed207032a292bba28101718b3aec";
inline constexpr uint32_t kHtrCapabilitiesMask  = 0x000003cfu;
inline constexpr uint32_t kHtrMaxBatchOps       = 128u;
inline constexpr size_t   kHtrFrozenEntryCount  = 6u;
inline constexpr size_t   kHtrHashSlots         = 32u;
inline constexpr uint32_t kHtrHashMaxProbes     = 0u;

inline constexpr uint64_t htr_mix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline constexpr uint64_t htr_key_hash(
    uint32_t op_code, uint32_t M, uint32_t N, uint32_t K, uint32_t w_fmt) noexcept {
    uint64_t h = htr_mix64((static_cast<uint64_t>(op_code) << 32) | static_cast<uint64_t>(w_fmt));
    h ^= htr_mix64((static_cast<uint64_t>(M) << 32) | static_cast<uint64_t>(N));
    h = htr_mix64(h ^ static_cast<uint64_t>(K));
    return h;
}

inline constexpr HtrFrozenKernelEntry kHtrFrozenEntries[6] = {
    {23u, 4128u, 10240u, 3840u, 3u, 0x00000010u, 0x00000000u, 0u, 1u, 0u, 13u, 4u, 32u, 128u, 7124u, 8u, 2u, 0u, 1u, 2u, 0u, 1u, 1u, 1u, 1u, 1u, 0u, 23.255000f, 1.0000000f, 0ULL, 0x7153745cd4979264ULL, "imggen_blk08_op23_swiglu_1k"},
    {20u, 4128u, 3840u, 10240u, 3u, 0x00000010u, 0x00000000u, 0u, 1u, 0u, 13u, 4u, 32u, 128u, 8176u, 8u, 2u, 0u, 1u, 2u, 0u, 1u, 1u, 1u, 0u, 1u, 0u, 9.895000f, 1.0000000f, 0ULL, 0x19a4cf6f4c0d5c01ULL, "imggen_blk08_w2_i8pc_1k"},
    {20u, 4128u, 3840u, 10240u, 1u, 0x00000000u, 0x00000000u, 3u, 0u, 0u, 13u, 4u, 32u, 128u, 8176u, 8u, 2u, 0u, 1u, 1u, 0u, 1u, 1u, 1u, 0u, 0u, 0u, 27.140000f, 1.0000000f, 0ULL, 0xeb0ead0594a43ae3ULL, "imggen_blk05_w2_safe_fp16_1k"},
    {20u, 4128u, 11520u, 3840u, 3u, 0x00000010u, 0x00000000u, 0u, 1u, 0u, 13u, 4u, 32u, 128u, 4916u, 8u, 2u, 0u, 1u, 2u, 0u, 1u, 1u, 1u, 0u, 0u, 0u, 9.505000f, 1.0000000f, 0ULL, 0xb06ac9b08a6e99c1ULL, "imggen_blk08_qkv_i8pc_1k"},
    {71u, 4128u, 3840u, 128u, 3u, 0x00000010u, 0x00000000u, 0u, 1u, 0u, 13u, 4u, 32u, 128u, 972u, 8u, 2u, 0u, 1u, 2u, 0u, 1u, 1u, 1u, 0u, 0u, 0u, 5.110000f, 1.0000000f, 0ULL, 0x73f6a6cc3ec3cf9bULL, "imggen_blk08_op71_qkv_norm_rope_1k"},
    {73u, 4128u, 4128u, 128u, 3u, 0x00000010u, 0x00000000u, 0u, 1u, 0u, 13u, 4u, 32u, 128u, 972u, 8u, 2u, 0u, 1u, 2u, 0u, 1u, 1u, 1u, 0u, 0u, 0u, 10.790000f, 1.0000000f, 0ULL, 0x4346d371d4ad00d1ULL, "imggen_blk08_op73_attn_v7_1k"},
};

inline constexpr int32_t kHtrHashTable[32] = {
    1, -1, -1, -1, -1, -1, 0, 5, -1, 4, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, 3, -1, 2, -1, -1, -1, -1, -1, -1,
};

inline constexpr const HtrFrozenKernelEntry *htr_lookup_frozen_table(
    uint32_t op_code, uint32_t M, uint32_t N, uint32_t K, uint32_t w_fmt) noexcept {
    const uint32_t mask = static_cast<uint32_t>(kHtrHashSlots - 1u);
    const uint32_t base = static_cast<uint32_t>(htr_key_hash(op_code, M, N, K, w_fmt)) & mask;
    for (uint32_t probe = 0u; probe <= kHtrHashMaxProbes; ++probe) {
        const int32_t idx = kHtrHashTable[(base + probe) & mask];
        if (idx < 0) {
            return nullptr;
        }
        const HtrFrozenKernelEntry &e = kHtrFrozenEntries[static_cast<size_t>(idx)];
        if (e.op_code == op_code && e.M == M && e.N == N && e.K == K && e.w_fmt == w_fmt) {
            return &e;
        }
    }
    return nullptr;
}

}

#endif
