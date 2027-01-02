#ifndef HF_VAE_TILE_V6_H
#define HF_VAE_TILE_V6_H

#include "hf_hetero_dispatch.h"
#include "vae_overlap_fast_stream.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#if HF_STREAM_USE_ZLIB
#  include <zlib.h>
#endif

namespace hf {
namespace vae_tile_v6 {

static constexpr uint32_t kVaeLatentTileF16Tag = 0x56543136u;
static constexpr uint32_t kVaeSubTileVpngTag   = 0x56505354u;
static constexpr uint32_t kVaeSubTileU8Tag     = 0x56555354u;
static constexpr uint32_t kVaeSubTileAbortTag  = 0x56414254u;
static constexpr uint32_t kVaeMaxTileRanks     = 8u;
static constexpr uint32_t kVaeMaxSubTilesPerRk = 16u;

static constexpr uint32_t kTileFlagTailBurst   = (1u << 0);
static constexpr uint32_t kTileFlagDitActive   = (1u << 1);
static constexpr uint32_t kTileFlagStreamVpng  = (1u << 2);
static constexpr uint32_t kTileFlagStreamU8    = (1u << 3);
static constexpr uint32_t kTileFlagWireF32     = (1u << 4);
static constexpr uint32_t kTileFlagPreferHtp   = (1u << 5);

enum class VaeBackendKind : uint32_t {
    OCL  = 0u,
    HTP  = 1u,
    AUTO = 2u,
};

inline const char *vae_backend_name(VaeBackendKind k) {
    switch (k) {
        case VaeBackendKind::OCL:  return "ocl";
        case VaeBackendKind::HTP:  return "htp";
        case VaeBackendKind::AUTO: return "auto";
        default:                   return "ocl";
    }
}

inline std::atomic<int> &vae_tile_mode_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void set_vae_tile_mode_override(int mode) {
    vae_tile_mode_override_slot().store(mode, std::memory_order_release);
}

inline bool vae_tile_mode_enabled() {
    const int ov = vae_tile_mode_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return true;
    const char *ev = std::getenv("HF_VAE_TILE_MODE");
    return (ev != nullptr) && (ev[0] == '1' || ev[0] == 't' || ev[0] == 'T' || ev[0] == 'y' || ev[0] == 'Y');
}

inline std::atomic<int> &vae_backend_override_slot() {
    static std::atomic<int> ov{-1};
    return ov;
}

inline void set_vae_backend_override(int kind) {
    vae_backend_override_slot().store(kind, std::memory_order_release);
}

inline VaeBackendKind parse_vae_backend_str(const char *s) {
    if (!s || s[0] == '\0') return VaeBackendKind::OCL;
    if (std::strcmp(s, "htp") == 0 || std::strcmp(s, "HTP") == 0 ||
        std::strcmp(s, "dsp") == 0 || std::strcmp(s, "DSP") == 0) {
        return VaeBackendKind::HTP;
    }
    if (std::strcmp(s, "auto") == 0 || std::strcmp(s, "AUTO") == 0) {
        return VaeBackendKind::AUTO;
    }
    return VaeBackendKind::OCL;
}

inline VaeBackendKind resolve_vae_backend() {
    const int ov = vae_backend_override_slot().load(std::memory_order_acquire);
    if (ov == 0) return VaeBackendKind::OCL;
    if (ov == 1) return VaeBackendKind::HTP;
    if (ov == 2) return VaeBackendKind::AUTO;
    return parse_vae_backend_str(std::getenv("HF_VAE_BACKEND"));
}

inline bool should_route_tile_to_htp(VaeBackendKind cfg_kind, bool htp_ready, bool dit_still_active) {
    if (!htp_ready) return false;
    if (cfg_kind == VaeBackendKind::HTP) return true;
    if (cfg_kind == VaeBackendKind::AUTO) return !dit_still_active;
    return false;
}

inline int configured_vae_tile_halo_lat() {
    const char *ev = std::getenv("HF_VAE_TILE_HALO");
    if (!ev || ev[0] == '\0') return 8;
    const int v = std::atoi(ev);
    return std::clamp(v & ~1, 2, 32);
}

inline uint32_t configured_vae_subtile_rows_px() {
    const char *ev = std::getenv("HF_VAE_SUBTILE_ROWS");
    if (!ev || ev[0] == '\0') return 64u;
    const int v = std::atoi(ev);
    return static_cast<uint32_t>(std::clamp((v / 8) * 8, 16, 512));
}

struct __attribute__((packed, aligned(8))) VaeLatentTilePktHdr {
    uint32_t magic      = kVaeLatentTileF16Tag;
    uint32_t image_id   = 0u;
    uint32_t tile_id    = 0u;
    uint32_t num_tiles  = 4u;
    uint32_t full_h_lat = 128u;
    uint32_t full_w_lat = 128u;
    uint32_t y0_lat     = 0u;
    uint32_t y1_lat     = 32u;
    uint32_t halo_top   = 0u;
    uint32_t halo_bot   = 8u;
    uint32_t flags      = 0u;
    uint32_t sub_rows   = 64u;
};
static_assert(sizeof(VaeLatentTilePktHdr) == 48u, "VaeLatentTilePktHdr must remain 48 bytes");

struct __attribute__((packed, aligned(8))) VaeSubTileVpngHdr {
    uint32_t magic             = kVaeSubTileVpngTag;
    uint32_t image_id          = 0u;
    uint16_t rank              = 0u;
    uint16_t sub_idx           = 0u;
    uint16_t num_subs          = 1u;
    uint16_t is_final_img_sub  = 0u;
    uint32_t y0_px             = 0u;
    uint32_t rows_px           = 64u;
    uint32_t width_px          = 1024u;
    uint32_t adler32_part      = 1u;
    uint32_t crc32_payload     = 0u;
    float    gpu_strip_ms      = 0.0f;
};
static_assert(sizeof(VaeSubTileVpngHdr) == 40u, "VaeSubTileVpngHdr must remain 40 bytes");

struct VaeTileDesc {
    uint32_t tile_id    = 0u;
    uint32_t y0_lat     = 0u;
    uint32_t y1_lat     = 0u;
    uint32_t halo_top   = 0u;
    uint32_t halo_bot   = 0u;
    uint32_t slice_y0   = 0u;
    uint32_t slice_y1   = 0u;
    uint32_t h_tile_lat = 0u;
    uint32_t core_h_lat = 0u;
    uint32_t local_cy0  = 0u;
    uint32_t local_cy1  = 0u;
};

struct VaeTilePlan {
    bool                                        valid                 = false;
    uint32_t                                    num_tiles             = 4u;
    uint32_t                                    full_h_lat            = 0u;
    uint32_t                                    full_w_lat            = 0u;
    uint32_t                                    req_halo_lat          = 8u;
    std::array<VaeTileDesc, kVaeMaxTileRanks>   tiles{};
    size_t                                      peer_tile_f16_bytes   = 0u;
    size_t                                      peer_bcast_f16_bytes  = 0u;
    double                                      wire_saving_pct       = 0.0;
};

inline VaeTilePlan build_vae_tile_plan_from_cores(uint32_t num_tiles,
                                                  uint32_t full_h_lat,
                                                  uint32_t full_w_lat,
                                                  uint32_t req_halo_lat,
                                                  const int *core_rows_opt = nullptr) {
    VaeTilePlan p{};
    if (num_tiles == 0u || num_tiles > kVaeMaxTileRanks ||
        full_h_lat < 2u * num_tiles || full_w_lat < 2u ||
        (full_h_lat & 1u) != 0u || (full_w_lat & 1u) != 0u) {
        return p;
    }
    const uint32_t halo = std::min<uint32_t>(req_halo_lat & ~1u, full_h_lat / 2u) & ~1u;
    p.num_tiles    = num_tiles;
    p.full_h_lat   = full_h_lat;
    p.full_w_lat   = full_w_lat;
    p.req_halo_lat = halo;

    std::array<uint32_t, kVaeMaxTileRanks> cores{};
    if (core_rows_opt != nullptr) {
        uint32_t sum = 0u;
        for (uint32_t r = 0u; r < num_tiles; ++r) {
            if (core_rows_opt[r] <= 0 || (core_rows_opt[r] & 1) != 0) return p;
            cores[r] = static_cast<uint32_t>(core_rows_opt[r]);
            sum += cores[r];
        }
        if (sum != full_h_lat) return p;
    } else {
        const uint32_t pairs = full_h_lat / 2u;
        const uint32_t base_p = pairs / num_tiles;
        const uint32_t rem_p  = pairs % num_tiles;
        for (uint32_t r = 0u; r < num_tiles; ++r) {
            cores[r] = 2u * (base_p + ((r < rem_p) ? 1u : 0u));
        }
    }

    uint32_t cur_y = 0u;
    size_t peer_bytes = 0u;
    for (uint32_t r = 0u; r < num_tiles; ++r) {
        VaeTileDesc td{};
        td.tile_id    = r;
        td.y0_lat     = cur_y;
        td.y1_lat     = cur_y + cores[r];
        td.core_h_lat = cores[r];
        td.halo_top   = std::min<uint32_t>(td.y0_lat, halo);
        td.halo_bot   = std::min<uint32_t>(full_h_lat - td.y1_lat, halo);
        td.slice_y0   = td.y0_lat - td.halo_top;
        td.slice_y1   = td.y1_lat + td.halo_bot;
        td.h_tile_lat = td.slice_y1 - td.slice_y0;
        td.local_cy0  = td.halo_top;
        td.local_cy1  = td.halo_top + td.core_h_lat;
        p.tiles[r]    = td;
        cur_y         = td.y1_lat;
        if (r > 0u) {
            peer_bytes += static_cast<size_t>(td.h_tile_lat) * static_cast<size_t>(full_w_lat) * 32u;
        }
    }
    if (cur_y != full_h_lat) return p;

    const size_t full_f16 = static_cast<size_t>(full_h_lat) * static_cast<size_t>(full_w_lat) * 32u;
    p.peer_tile_f16_bytes  = peer_bytes;
    p.peer_bcast_f16_bytes = (num_tiles > 1u) ? (static_cast<size_t>(num_tiles - 1u) * full_f16) : 0u;
    p.wire_saving_pct      = (p.peer_bcast_f16_bytes > 0u)
        ? (100.0 * (1.0 - static_cast<double>(p.peer_tile_f16_bytes) / static_cast<double>(p.peer_bcast_f16_bytes)))
        : 0.0;
    p.valid = true;
    return p;
}

inline VaeLatentTilePktHdr make_tile_packet_header(const VaeTilePlan &plan,
                                                   uint32_t tile_id,
                                                   uint32_t image_id,
                                                   uint32_t flags,
                                                   uint32_t sub_rows_px) {
    const auto &td = plan.tiles[tile_id];
    VaeLatentTilePktHdr h{};
    h.magic      = kVaeLatentTileF16Tag;
    h.image_id   = image_id;
    h.tile_id    = tile_id;
    h.num_tiles  = plan.num_tiles;
    h.full_h_lat = plan.full_h_lat;
    h.full_w_lat = plan.full_w_lat;
    h.y0_lat     = td.y0_lat;
    h.y1_lat     = td.y1_lat;
    h.halo_top   = td.halo_top;
    h.halo_bot   = td.halo_bot;
    h.flags      = flags;
    h.sub_rows   = sub_rows_px;
    return h;
}

inline const uint16_t *tile_nhwc_f16_view(const uint16_t *full_nhwc_f16,
                                          const VaeTilePlan &plan,
                                          uint32_t tile_id,
                                          size_t &tile_bytes_out) {
    const auto &td = plan.tiles[tile_id];
    tile_bytes_out = static_cast<size_t>(td.h_tile_lat) * static_cast<size_t>(plan.full_w_lat) * 16u * sizeof(uint16_t);
    return full_nhwc_f16 + static_cast<size_t>(td.slice_y0) * static_cast<size_t>(plan.full_w_lat) * 16u;
}

inline void extract_tile_nchw_f32(const float *full_nchw_f32,
                                  uint32_t full_h_lat, uint32_t full_w_lat,
                                  const VaeTileDesc &td,
                                  std::vector<float> &tile_nchw_out) {
    const size_t full_plane = static_cast<size_t>(full_h_lat) * static_cast<size_t>(full_w_lat);
    const size_t tile_plane = static_cast<size_t>(td.h_tile_lat) * static_cast<size_t>(full_w_lat);
    tile_nchw_out.resize(16u * tile_plane);
    for (size_t c = 0u; c < 16u; ++c) {
        const float *src = full_nchw_f32 + c * full_plane + static_cast<size_t>(td.slice_y0) * full_w_lat;
        std::memcpy(tile_nchw_out.data() + c * tile_plane, src, tile_plane * sizeof(float));
    }
}

inline uint32_t count_rank_subtiles(uint32_t core_rows_px, uint32_t target_sub_rows_px) {
    if (core_rows_px == 0u) return 0u;
    const uint32_t step = std::max<uint32_t>(8u, target_sub_rows_px);
    const uint32_t raw_n = (core_rows_px + step - 1u) / step;
    return std::clamp<uint32_t>(raw_n, 1u, kVaeMaxSubTilesPerRk);
}

inline void subtile_row_range(uint32_t core_rows_px, uint32_t num_subs, uint32_t sub_idx,
                              uint32_t &local_y0_out, uint32_t &rows_out) {
    const uint32_t y0 = (core_rows_px * sub_idx) / num_subs;
    const uint32_t y1 = (core_rows_px * (sub_idx + 1u)) / num_subs;
    local_y0_out = y0;
    rows_out     = y1 - y0;
}

inline void png_sub_filter_chw_u8_slice(const uint8_t *strip_chw_u8,
                                        uint32_t strip_w, uint32_t strip_h,
                                        uint32_t sub_y0, uint32_t sub_rows,
                                        std::vector<uint8_t> &filt_out) {
    const size_t plane  = static_cast<size_t>(strip_w) * static_cast<size_t>(strip_h);
    const size_t stride = static_cast<size_t>(strip_w) * 3u + 1u;
    filt_out.resize(static_cast<size_t>(sub_rows) * stride);
    const uint8_t *pr0 = strip_chw_u8;
    const uint8_t *pg0 = strip_chw_u8 + plane;
    const uint8_t *pb0 = strip_chw_u8 + 2u * plane;
    for (uint32_t r = 0u; r < sub_rows; ++r) {
        const size_t off = static_cast<size_t>(sub_y0 + r) * static_cast<size_t>(strip_w);
        const uint8_t *pr = pr0 + off;
        const uint8_t *pg = pg0 + off;
        const uint8_t *pb = pb0 + off;
        uint8_t *dst = filt_out.data() + static_cast<size_t>(r) * stride;
        dst[0] = 1u;
        if (strip_w == 0u) continue;
        dst[1] = pr[0];
        dst[2] = pg[0];
        dst[3] = pb[0];
        uint32_t x = 1u;
#if defined(__aarch64__) || defined(__ARM_NEON)
        for (; x + 16u <= strip_w; x += 16u) {
            uint8x16x3_t v;
            v.val[0] = vsubq_u8(vld1q_u8(pr + x), vld1q_u8(pr + x - 1u));
            v.val[1] = vsubq_u8(vld1q_u8(pg + x), vld1q_u8(pg + x - 1u));
            v.val[2] = vsubq_u8(vld1q_u8(pb + x), vld1q_u8(pb + x - 1u));
            vst3q_u8(dst + 1u + static_cast<size_t>(x) * 3u, v);
        }
#endif
        for (; x < strip_w; ++x) {
            dst[1u + static_cast<size_t>(x) * 3u + 0u] = static_cast<uint8_t>(pr[x] - pr[x - 1u]);
            dst[1u + static_cast<size_t>(x) * 3u + 1u] = static_cast<uint8_t>(pg[x] - pg[x - 1u]);
            dst[1u + static_cast<size_t>(x) * 3u + 2u] = static_cast<uint8_t>(pb[x] - pb[x - 1u]);
        }
    }
}

inline bool compress_subtile_raw_deflate(const uint8_t *filt_data, size_t filt_len,
                                         bool is_final_image_sub,
                                         std::vector<uint8_t> &deflate_out,
                                         uint32_t &adler_out,
                                         uint32_t &crc_out) {
    if (!filt_data || filt_len == 0u) return false;
    adler_out = v7_tail::fast_adler32(filt_data, filt_len);
#if HF_STREAM_USE_ZLIB
    z_stream zs{};
    if (::deflateInit2(&zs, 1, Z_DEFLATED, -15, 8, Z_RLE) != Z_OK) {
        return false;
    }
    const size_t bound = static_cast<size_t>(::deflateBound(&zs, static_cast<uLong>(filt_len))) + 32u;
    deflate_out.resize(bound);
    zs.next_in   = const_cast<Bytef *>(reinterpret_cast<const Bytef *>(filt_data));
    zs.avail_in  = static_cast<uInt>(filt_len);
    zs.next_out  = reinterpret_cast<Bytef *>(deflate_out.data());
    zs.avail_out = static_cast<uInt>(deflate_out.size());
    const int rc = ::deflate(&zs, is_final_image_sub ? Z_FINISH : Z_SYNC_FLUSH);
    const size_t produced = static_cast<size_t>(zs.total_out);
    ::deflateEnd(&zs);
    if (zs.avail_in != 0u ||
        (is_final_image_sub ? (rc != Z_STREAM_END) : (rc != Z_OK || produced == 0u))) {
        return false;
    }
    deflate_out.resize(produced);
#else

    deflate_out.clear();
    deflate_out.reserve(filt_len + (filt_len / 65535u + 2u) * 5u);
    size_t pos = 0u;
    while (pos < filt_len) {
        const size_t blk = std::min<size_t>(65535u, filt_len - pos);
        const bool last_blk = is_final_image_sub && (pos + blk == filt_len);
        deflate_out.push_back(last_blk ? 0x01u : 0x00u);
        const uint16_t l16 = static_cast<uint16_t>(blk);
        const uint16_t n16 = static_cast<uint16_t>(~l16);
        deflate_out.push_back(static_cast<uint8_t>(l16 & 0xFFu));
        deflate_out.push_back(static_cast<uint8_t>((l16 >> 8) & 0xFFu));
        deflate_out.push_back(static_cast<uint8_t>(n16 & 0xFFu));
        deflate_out.push_back(static_cast<uint8_t>((n16 >> 8) & 0xFFu));
        deflate_out.insert(deflate_out.end(), filt_data + pos, filt_data + pos + blk);
        pos += blk;
    }
#endif
    crc_out = v7_tail::fast_crc32(deflate_out.data(), deflate_out.size(), 0u);
    return true;
}

#if HF_STREAM_USE_ZLIB

inline bool compress_subtile_raw_deflate_reuse(z_stream &zs,
                                               const uint8_t *filt_data, size_t filt_len,
                                               bool is_final_image_sub,
                                               std::vector<uint8_t> &deflate_out,
                                               uint32_t &adler_out,
                                               uint32_t &crc_out) {
    if (!filt_data || filt_len == 0u) return false;
    if (::deflateReset(&zs) != Z_OK) return false;
    adler_out = v7_tail::fast_adler32(filt_data, filt_len);
    const size_t bound = static_cast<size_t>(::deflateBound(&zs, static_cast<uLong>(filt_len))) + 32u;
    deflate_out.resize(bound);
    zs.next_in   = const_cast<Bytef *>(reinterpret_cast<const Bytef *>(filt_data));
    zs.avail_in  = static_cast<uInt>(filt_len);
    zs.next_out  = reinterpret_cast<Bytef *>(deflate_out.data());
    zs.avail_out = static_cast<uInt>(deflate_out.size());
    const int rc = ::deflate(&zs, is_final_image_sub ? Z_FINISH : Z_SYNC_FLUSH);
    const size_t produced = static_cast<size_t>(zs.total_out);
    if (zs.avail_in != 0u ||
        (is_final_image_sub ? (rc != Z_STREAM_END) : (rc != Z_OK || produced == 0u))) {
        return false;
    }
    deflate_out.resize(produced);
    crc_out = v7_tail::fast_crc32(deflate_out.data(), deflate_out.size(), 0u);
    return true;
}
#endif

using EmitSubTilePacketFn = std::function<bool(const VaeSubTileVpngHdr &hdr,
                                               const uint8_t *payload,
                                               size_t payload_len)>;

inline bool stream_encode_rank_subtiles_vpng(uint32_t image_id,
                                             uint16_t rank,
                                             uint16_t num_ranks,
                                             uint32_t global_y0_px,
                                             uint32_t core_rows_px,
                                             uint32_t width_px,
                                             uint32_t target_sub_rows_px,
                                             float gpu_strip_ms,
                                             const uint8_t *core_chw_u8,
                                             const EmitSubTilePacketFn &emit_cb) {
    if (!core_chw_u8 || core_rows_px == 0u || width_px == 0u || !emit_cb) return false;
    const uint32_t n_subs = count_rank_subtiles(core_rows_px, target_sub_rows_px);
    std::vector<uint8_t> filt_buf;
    std::vector<uint8_t> def_buf;

#if HF_STREAM_USE_ZLIB
    z_stream zs{};
    if (::deflateInit2(&zs, 1, Z_DEFLATED, -15, 8, Z_RLE) != Z_OK) {
        return false;
    }
    struct ScopedZEnd {
        z_stream *p;
        ~ScopedZEnd() { if (p) ::deflateEnd(p); }
    } z_guard{&zs};
#endif

    for (uint32_t s = 0u; s < n_subs; ++s) {
        uint32_t ly0 = 0u, rows = 0u;
        subtile_row_range(core_rows_px, n_subs, s, ly0, rows);
        if (rows == 0u) continue;
        const bool is_final = (rank + 1u == num_ranks) && (s + 1u == n_subs);

        png_sub_filter_chw_u8_slice(core_chw_u8, width_px, core_rows_px, ly0, rows, filt_buf);
        uint32_t adl = 1u, crc = 0u;
#if HF_STREAM_USE_ZLIB
        if (!compress_subtile_raw_deflate_reuse(zs, filt_buf.data(), filt_buf.size(), is_final, def_buf, adl, crc)) {
            return false;
        }
#else
        if (!compress_subtile_raw_deflate(filt_buf.data(), filt_buf.size(), is_final, def_buf, adl, crc)) {
            return false;
        }
#endif

        VaeSubTileVpngHdr hdr{};
        hdr.magic            = kVaeSubTileVpngTag;
        hdr.image_id         = image_id;
        hdr.rank             = rank;
        hdr.sub_idx          = static_cast<uint16_t>(s);
        hdr.num_subs         = static_cast<uint16_t>(n_subs);
        hdr.is_final_img_sub = is_final ? 1u : 0u;
        hdr.y0_px            = global_y0_px + ly0;
        hdr.rows_px          = rows;
        hdr.width_px         = width_px;
        hdr.adler32_part     = adl;
        hdr.crc32_payload    = crc;
        hdr.gpu_strip_ms     = (s == 0u) ? gpu_strip_ms : 0.0f;

        if (!emit_cb(hdr, def_buf.data(), def_buf.size())) {
            return false;
        }
    }
    return true;
}

inline bool stream_encode_rank_subtiles_u8(uint32_t image_id,
                                           uint16_t rank,
                                           uint16_t num_ranks,
                                           uint32_t global_y0_px,
                                           uint32_t core_rows_px,
                                           uint32_t width_px,
                                           uint32_t target_sub_rows_px,
                                           float gpu_strip_ms,
                                           const uint8_t *core_chw_u8,
                                           const EmitSubTilePacketFn &emit_cb) {
    if (!core_chw_u8 || core_rows_px == 0u || width_px == 0u || !emit_cb) return false;
    const uint32_t n_subs = count_rank_subtiles(core_rows_px, target_sub_rows_px);
    const size_t strip_plane = static_cast<size_t>(core_rows_px) * static_cast<size_t>(width_px);
    std::vector<uint8_t> pkt_u8;

    for (uint32_t s = 0u; s < n_subs; ++s) {
        uint32_t ly0 = 0u, rows = 0u;
        subtile_row_range(core_rows_px, n_subs, s, ly0, rows);
        if (rows == 0u) continue;
        const bool is_final = (rank + 1u == num_ranks) && (s + 1u == n_subs);
        const size_t sub_plane = static_cast<size_t>(rows) * static_cast<size_t>(width_px);
        pkt_u8.resize(3u * sub_plane);
        for (size_t c = 0u; c < 3u; ++c) {
            std::memcpy(pkt_u8.data() + c * sub_plane,
                        core_chw_u8 + c * strip_plane + static_cast<size_t>(ly0) * width_px,
                        sub_plane);
        }

        VaeSubTileVpngHdr hdr{};
        hdr.magic            = kVaeSubTileU8Tag;
        hdr.image_id         = image_id;
        hdr.rank             = rank;
        hdr.sub_idx          = static_cast<uint16_t>(s);
        hdr.num_subs         = static_cast<uint16_t>(n_subs);
        hdr.is_final_img_sub = is_final ? 1u : 0u;
        hdr.y0_px            = global_y0_px + ly0;
        hdr.rows_px          = rows;
        hdr.width_px         = width_px;
        hdr.adler32_part     = v7_tail::fast_adler32(pkt_u8.data(), pkt_u8.size());
        hdr.crc32_payload    = v7_tail::fast_crc32(pkt_u8.data(), pkt_u8.size(), 0u);
        hdr.gpu_strip_ms     = (s == 0u) ? gpu_strip_ms : 0.0f;

        if (!emit_cb(hdr, pkt_u8.data(), pkt_u8.size())) {
            return false;
        }
    }
    return true;
}

class VaeSubTileStreamAssembler {
public:
    void begin(uint32_t image_id, uint32_t full_w_px, uint32_t full_h_px,
               const VaeTilePlan &plan, uint32_t target_sub_rows_px) {
        image_id_  = image_id;
        full_w_px_ = full_w_px;
        full_h_px_ = full_h_px;
        num_ranks_ = plan.num_tiles;
        for (uint32_t r = 0u; r < kVaeMaxTileRanks; ++r) {
            rank_gpu_ms_[r] = 0.0f;
            const uint32_t core_px = (r < num_ranks_) ? (plan.tiles[r].core_h_lat * 8u) : 0u;
            expected_subs_[r] = (r < num_ranks_) ? count_rank_subtiles(core_px, target_sub_rows_px) : 0u;
            expected_y0_[r]   = (r < num_ranks_) ? (plan.tiles[r].y0_lat * 8u) : 0u;
            expected_rows_[r] = core_px;
            for (uint32_t s = 0u; s < kVaeMaxSubTilesPerRk; ++s) {
                slots_[r][s].ready = false;
                slots_[r][s].raw.clear();
            }
        }
    }

    bool ingest_packet(const VaeSubTileVpngHdr &hdr, const uint8_t *payload, size_t payload_len) {
        if (!payload || payload_len == 0u) return false;
        if (hdr.magic != kVaeSubTileVpngTag && hdr.magic != kVaeSubTileU8Tag) return false;
        if (hdr.image_id != image_id_ || hdr.rank >= num_ranks_ || hdr.width_px != full_w_px_) return false;
        if (hdr.num_subs != expected_subs_[hdr.rank] || hdr.sub_idx >= hdr.num_subs) return false;

        uint32_t exp_ly0 = 0u, exp_rows = 0u;
        subtile_row_range(expected_rows_[hdr.rank], expected_subs_[hdr.rank], hdr.sub_idx, exp_ly0, exp_rows);
        if (hdr.rows_px != exp_rows || hdr.y0_px != expected_y0_[hdr.rank] + exp_ly0) return false;

        const uint32_t actual_crc = v7_tail::fast_crc32(payload, payload_len, 0u);
        if (actual_crc != hdr.crc32_payload) return false;

        Slot &sl       = slots_[hdr.rank][hdr.sub_idx];
        sl.magic       = hdr.magic;
        sl.y0_px       = hdr.y0_px;
        sl.rows_px     = hdr.rows_px;
        sl.adler32     = hdr.adler32_part;
        sl.crc32       = actual_crc;
        sl.uncomp_len  = (hdr.magic == kVaeSubTileVpngTag)
            ? ((static_cast<size_t>(full_w_px_) * 3u + 1u) * static_cast<size_t>(hdr.rows_px))
            : (3u * static_cast<size_t>(full_w_px_) * static_cast<size_t>(hdr.rows_px));
        sl.raw.assign(payload, payload + payload_len);
        sl.ready       = true;
        if (hdr.sub_idx == 0u) {
            rank_gpu_ms_[hdr.rank] = hdr.gpu_strip_ms;
        }
        return true;
    }

    bool all_received() const {
        for (uint32_t r = 0u; r < num_ranks_; ++r) {
            if (expected_subs_[r] == 0u) return false;
            for (uint32_t s = 0u; s < expected_subs_[r]; ++s) {
                if (!slots_[r][s].ready) return false;
            }
        }
        return true;
    }

    const float *measured_rank_gpu_ms() const { return rank_gpu_ms_.data(); }

    bool assemble_png(v7_tail::TailPng &png_out) const {
        if (!all_received() || full_w_px_ == 0u || full_h_px_ == 0u) return false;
        const size_t stride = static_cast<size_t>(full_w_px_) * 3u + 1u;
        size_t total_uncomp = 0u;
        size_t total_raw    = 0u;
        uint32_t expect_y   = 0u;
        bool first_blk      = true;
        uint32_t comb_adler = 1u;

        static constexpr uint8_t kIdatHdr[6] = {'I', 'D', 'A', 'T', 0x78u, 0x01u};
        uint32_t idat_crc = v7_tail::fast_crc32(kIdatHdr, 6u, 0u);

        for (uint32_t r = 0u; r < num_ranks_; ++r) {
            for (uint32_t s = 0u; s < expected_subs_[r]; ++s) {
                const Slot &sl = slots_[r][s];
                if (!sl.ready || sl.magic != kVaeSubTileVpngTag || sl.y0_px != expect_y) return false;
                expect_y     += sl.rows_px;
                total_uncomp += sl.uncomp_len;
                total_raw    += sl.raw.size();
                if (first_blk) {
                    comb_adler = sl.adler32;
                    first_blk  = false;
                } else {
                    comb_adler = v7_tail::fast_adler32_combine(comb_adler, sl.adler32, sl.uncomp_len);
                }
                idat_crc = v7_tail::fast_crc32_combine(idat_crc, sl.crc32, sl.raw.size());
            }
        }
        if (expect_y != full_h_px_ || total_uncomp != stride * static_cast<size_t>(full_h_px_)) {
            return false;
        }

        const uint8_t adl_be[4] = {
            static_cast<uint8_t>((comb_adler >> 24) & 0xFFu),
            static_cast<uint8_t>((comb_adler >> 16) & 0xFFu),
            static_cast<uint8_t>((comb_adler >>  8) & 0xFFu),
            static_cast<uint8_t>(comb_adler & 0xFFu)
        };
        idat_crc = v7_tail::fast_crc32(adl_be, 4u, idat_crc);

        const size_t zlen = 2u + total_raw + 4u;
        static constexpr uint8_t kSig[8]  = {137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u};
        static constexpr uint8_t kIend[12]= {0u, 0u, 0u, 0u, 'I', 'E', 'N', 'D', 0xAEu, 0x42u, 0x60u, 0x82u};

        auto &out = png_out.bytes;
        out.clear();
        out.reserve(57u + zlen);
        out.insert(out.end(), kSig, kSig + 8u);

        const uint8_t ihdr[13] = {
            static_cast<uint8_t>((full_w_px_ >> 24) & 0xFFu),
            static_cast<uint8_t>((full_w_px_ >> 16) & 0xFFu),
            static_cast<uint8_t>((full_w_px_ >>  8) & 0xFFu),
            static_cast<uint8_t>(full_w_px_ & 0xFFu),
            static_cast<uint8_t>((full_h_px_ >> 24) & 0xFFu),
            static_cast<uint8_t>((full_h_px_ >> 16) & 0xFFu),
            static_cast<uint8_t>((full_h_px_ >>  8) & 0xFFu),
            static_cast<uint8_t>(full_h_px_ & 0xFFu),
            8u, 2u, 0u, 0u, 0u
        };
        v7_tail::put_be32(out, 13u);
        const size_t ihdr_tpos = out.size();
        out.push_back('I'); out.push_back('H'); out.push_back('D'); out.push_back('R');
        out.insert(out.end(), ihdr, ihdr + 13u);
        v7_tail::put_be32(out, v7_tail::fast_crc32(out.data() + ihdr_tpos, 17u, 0u));

        v7_tail::put_be32(out, static_cast<uint32_t>(zlen));
        out.insert(out.end(), kIdatHdr, kIdatHdr + 6u);
        for (uint32_t r = 0u; r < num_ranks_; ++r) {
            for (uint32_t s = 0u; s < expected_subs_[r]; ++s) {
                const auto &raw = slots_[r][s].raw;
                out.insert(out.end(), raw.begin(), raw.end());
            }
        }
        out.insert(out.end(), adl_be, adl_be + 4u);
        v7_tail::put_be32(out, idat_crc);
        out.insert(out.end(), kIend, kIend + 12u);

        uint32_t fcrc = v7_tail::fast_crc32(out.data(), 43u, 0u);
        for (uint32_t r = 0u; r < num_ranks_; ++r) {
            for (uint32_t s = 0u; s < expected_subs_[r]; ++s) {
                fcrc = v7_tail::fast_crc32_combine(fcrc, slots_[r][s].crc32, slots_[r][s].raw.size());
            }
        }
        fcrc = v7_tail::fast_crc32(out.data() + (out.size() - 20u), 20u, fcrc);
        png_out.crc = fcrc;
        return true;
    }

    bool assemble_chw_u8(std::vector<uint8_t> &chw_u8_out) const {
        if (!all_received() || full_w_px_ == 0u || full_h_px_ == 0u) return false;
        const size_t full_plane = static_cast<size_t>(full_h_px_) * static_cast<size_t>(full_w_px_);
        chw_u8_out.resize(3u * full_plane);
        uint32_t expect_y = 0u;
        for (uint32_t r = 0u; r < num_ranks_; ++r) {
            for (uint32_t s = 0u; s < expected_subs_[r]; ++s) {
                const Slot &sl = slots_[r][s];
                if (!sl.ready || sl.y0_px != expect_y) return false;
                if (sl.magic == kVaeSubTileU8Tag) {
                    const size_t sub_plane = static_cast<size_t>(sl.rows_px) * static_cast<size_t>(full_w_px_);
                    if (sl.raw.size() != 3u * sub_plane) return false;
                    for (size_t c = 0u; c < 3u; ++c) {
                        std::memcpy(chw_u8_out.data() + c * full_plane + static_cast<size_t>(sl.y0_px) * full_w_px_,
                                    sl.raw.data() + c * sub_plane, sub_plane);
                    }
                    expect_y += sl.rows_px;
                } else {

                    v7_tail::TailPng png{};
                    return assemble_png(png) &&
                           decode_png_to_chw_u8_verified(png.bytes.data(), png.bytes.size(),
                                                         full_w_px_, full_h_px_, chw_u8_out);
                }
            }
        }
        return expect_y == full_h_px_;
    }

    static bool decode_png_to_chw_u8_verified(const uint8_t *png_bytes, size_t png_len,
                                              uint32_t exp_w, uint32_t exp_h,
                                              std::vector<uint8_t> &chw_u8_out) {
        if (!png_bytes || png_len < 57u) return false;
        static constexpr uint8_t kSig[8] = {137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u};
        if (std::memcmp(png_bytes, kSig, 8u) != 0) return false;

        auto rd_be32 = [](const uint8_t *p) -> uint32_t {
            return (static_cast<uint32_t>(p[0]) << 24) |
                   (static_cast<uint32_t>(p[1]) << 16) |
                   (static_cast<uint32_t>(p[2]) <<  8) |
                    static_cast<uint32_t>(p[3]);
        };

        size_t pos = 8u;
        bool got_ihdr = false, got_iend = false;
        std::vector<uint8_t> zdat;
        while (pos + 12u <= png_len) {
            const uint32_t clen = rd_be32(png_bytes + pos);
            if (pos + 12u + static_cast<size_t>(clen) > png_len) return false;
            const uint8_t *ctype = png_bytes + pos + 4u;
            const uint8_t *cdata = png_bytes + pos + 8u;
            const uint32_t ccrc  = rd_be32(png_bytes + pos + 8u + clen);
            if (v7_tail::fast_crc32(ctype, 4u + static_cast<size_t>(clen), 0u) != ccrc) {
                return false;
            }
            if (std::memcmp(ctype, "IHDR", 4u) == 0) {
                if (clen != 13u) return false;
                const uint32_t w = rd_be32(cdata);
                const uint32_t h = rd_be32(cdata + 4u);
                if (w != exp_w || h != exp_h || cdata[8] != 8u || cdata[9] != 2u) return false;
                got_ihdr = true;
            } else if (std::memcmp(ctype, "IDAT", 4u) == 0) {
                zdat.insert(zdat.end(), cdata, cdata + clen);
            } else if (std::memcmp(ctype, "IEND", 4u) == 0) {
                if (clen != 0u) return false;
                got_iend = true;
                pos += 12u;
                break;
            }
            pos += 12u + static_cast<size_t>(clen);
        }
        if (!got_ihdr || !got_iend || zdat.size() < 6u) return false;

        const size_t stride   = static_cast<size_t>(exp_w) * 3u + 1u;
        const size_t exp_ulen = stride * static_cast<size_t>(exp_h);
        std::vector<uint8_t> filt(exp_ulen);

#if HF_STREAM_USE_ZLIB
        uLongf dest_len = static_cast<uLongf>(exp_ulen);
        if (::uncompress(reinterpret_cast<Bytef *>(filt.data()), &dest_len,
                         reinterpret_cast<const Bytef *>(zdat.data()),
                         static_cast<uLong>(zdat.size())) != Z_OK ||
            static_cast<size_t>(dest_len) != exp_ulen) {
            return false;
        }
#else

        if (zdat[0] != 0x78u) return false;
        size_t zpos = 2u;
        size_t out_pos = 0u;
        const size_t zend = zdat.size() - 4u;
        while (zpos < zend) {
            const uint8_t hdr_b = zdat[zpos++];
            if ((hdr_b & 0x06u) != 0u || zpos + 4u > zend) return false;
            const uint16_t l16 = static_cast<uint16_t>(zdat[zpos]) |
                                 (static_cast<uint16_t>(zdat[zpos + 1u]) << 8);
            const uint16_t n16 = static_cast<uint16_t>(zdat[zpos + 2u]) |
                                 (static_cast<uint16_t>(zdat[zpos + 3u]) << 8);
            zpos += 4u;
            if (static_cast<uint16_t>(~l16) != n16 || zpos + l16 > zend || out_pos + l16 > exp_ulen) {
                return false;
            }
            std::memcpy(filt.data() + out_pos, zdat.data() + zpos, l16);
            zpos += l16;
            out_pos += l16;
            if ((hdr_b & 0x01u) != 0u) break;
        }
        if (out_pos != exp_ulen || zpos != zend) return false;
        const uint32_t exp_adl = rd_be32(zdat.data() + zend);
        if (v7_tail::fast_adler32(filt.data(), filt.size()) != exp_adl) return false;
#endif

        const size_t plane = static_cast<size_t>(exp_w) * static_cast<size_t>(exp_h);
        chw_u8_out.resize(3u * plane);
        uint8_t *pr0 = chw_u8_out.data();
        uint8_t *pg0 = chw_u8_out.data() + plane;
        uint8_t *pb0 = chw_u8_out.data() + 2u * plane;
        for (uint32_t y = 0u; y < exp_h; ++y) {
            const uint8_t *src = filt.data() + static_cast<size_t>(y) * stride;
            const uint8_t ftype = src[0];
            if (ftype != 0u && ftype != 1u) return false;
            const size_t roff = static_cast<size_t>(y) * static_cast<size_t>(exp_w);
            uint8_t prev_r = 0u, prev_g = 0u, prev_b = 0u;
            for (uint32_t x = 0u; x < exp_w; ++x) {
                const uint8_t dr = src[1u + static_cast<size_t>(x) * 3u + 0u];
                const uint8_t dg = src[1u + static_cast<size_t>(x) * 3u + 1u];
                const uint8_t db = src[1u + static_cast<size_t>(x) * 3u + 2u];
                const uint8_t r  = (ftype == 1u) ? static_cast<uint8_t>(dr + prev_r) : dr;
                const uint8_t g  = (ftype == 1u) ? static_cast<uint8_t>(dg + prev_g) : dg;
                const uint8_t b  = (ftype == 1u) ? static_cast<uint8_t>(db + prev_b) : db;
                pr0[roff + x] = r;
                pg0[roff + x] = g;
                pb0[roff + x] = b;
                prev_r = r; prev_g = g; prev_b = b;
            }
        }
        return true;
    }

private:
    struct Slot {
        bool                 ready      = false;
        uint32_t             magic      = 0u;
        uint32_t             y0_px      = 0u;
        uint32_t             rows_px    = 0u;
        uint32_t             adler32    = 1u;
        uint32_t             crc32      = 0u;
        size_t               uncomp_len = 0u;
        std::vector<uint8_t> raw;
    };

    uint32_t                                                                    image_id_  = 0u;
    uint32_t                                                                    full_w_px_ = 0u;
    uint32_t                                                                    full_h_px_ = 0u;
    uint32_t                                                                    num_ranks_ = 4u;
    std::array<uint32_t, kVaeMaxTileRanks>                                      expected_subs_{};
    std::array<uint32_t, kVaeMaxTileRanks>                                      expected_y0_{};
    std::array<uint32_t, kVaeMaxTileRanks>                                      expected_rows_{};
    std::array<float, kVaeMaxTileRanks>                                         rank_gpu_ms_{};
    std::array<std::array<Slot, kVaeMaxSubTilesPerRk>, kVaeMaxTileRanks>        slots_{};
};

using HtpGnSyncFn = std::function<void(const float local_mean_var[64], float global_mean_rstd[64])>;

struct HtpConvWeight {
    uint32_t    cout       = 0u;
    uint32_t    cin        = 0u;
    uint32_t    kh         = 3u;
    uint32_t    kw         = 3u;
    bool        allow_w8a8 = false;
    bool        has_w8a8   = false;
    HfDmaBuffer w_f32;
    HfDmaBuffer bias_f32;
    HfDmaBuffer w_i8_hmx;
    HfDmaBuffer scale_f32;
    HfDmaBuffer wsum_i32;
};

struct HtpGnWeight {
    uint32_t    c = 0u;
    HfDmaBuffer gamma;
    HfDmaBuffer beta;
};

struct HtpResBlock {
    HtpGnWeight   norm1, norm2;
    HtpConvWeight conv1, conv2;
    bool          has_sc = false;
    HtpConvWeight sc;
};

class HfVaeHtpTileEngine {
public:
    HfVaeHtpTileEngine() = default;
    ~HfVaeHtpTileEngine() { cleanup(); }

    HfVaeHtpTileEngine(const HfVaeHtpTileEngine &) = delete;
    HfVaeHtpTileEngine &operator=(const HfVaeHtpTileEngine &) = delete;

    static void pack_hmx_i8_conv(const float *w_src, uint32_t Cout, uint32_t K,
                                 std::vector<uint8_t> &packed_out,
                                 std::vector<float> &scale_out,
                                 std::vector<int32_t> &wsum_out) {
        const uint32_t nt = (Cout + 31u) / 32u;
        const uint32_t kt = (K + 31u) / 32u;
        packed_out.assign(static_cast<size_t>(nt) * kt * 1024u, 0u);
        scale_out.assign(static_cast<size_t>(nt) * 32u, 0.0f);
        wsum_out.assign(static_cast<size_t>(nt) * 32u, 0);
        for (uint32_t oc = 0u; oc < Cout; ++oc) {
            const float *row = w_src + static_cast<size_t>(oc) * K;
            float amax = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
            const float sw     = (amax > 1e-12f) ? (amax / 127.0f) : (1.0f / 127.0f);
            const float inv_sw = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            scale_out[oc] = sw;
            int32_t qsum = 0;
            const uint32_t nb = oc / 32u, nr = oc % 32u;
            for (uint32_t k = 0u; k < K; ++k) {
                const float fv = row[k] * inv_sw;
                int32_t qi = static_cast<int32_t>((fv >= 0.0f) ? (fv + 0.5f) : (fv - 0.5f));
                qi = std::clamp<int32_t>(qi, -127, 127);
                qsum += qi;
                const uint32_t kb = k / 32u, rem = k % 32u;
                uint8_t *tile = packed_out.data() + (static_cast<size_t>(nb) * kt + kb) * 1024u;
                tile[(rem >> 2) * 128u + nr * 4u + (rem & 3u)] = static_cast<uint8_t>(static_cast<int8_t>(qi));
            }
            wsum_out[oc] = qsum;
        }
    }

    static bool probe_backend_ops(HfHeteroBackend &bk) {
        if (!bk.is_ready()) return false;
        HfDmaBuffer da, db, dc, dg;
        if (!da.alloc(bk, 4096u) || !db.alloc(bk, 4096u) || !dc.alloc(bk, 4096u) || !dg.alloc(bk, 4096u)) {
            return false;
        }
        std::memset(da.ptr(), 0, 4096u);
        std::memset(db.ptr(), 0, 4096u);
        std::memset(dc.ptr(), 0, 4096u);
        std::memset(dg.ptr(), 0, 4096u);
        da.sync_to_device();
        db.sync_to_device();
        dc.sync_to_device();
        dg.sync_to_device();

        hf_op_desc_t d_gn{};
        d_gn.magic       = HF_ABI_MAGIC;
        d_gn.abi_version = HF_ABI_VERSION;
        d_gn.op_id       = HF_OP_ELEM_GROUPNORM_SILU;
        d_gn.m           = 1u;
        d_gn.k           = 32u;
        d_gn.param[0]    = 32u;
        d_gn.param[1]    = 32u;
        d_gn.va_a        = da.dsp_va(); d_gn.size_a  = 2048u;
        d_gn.va_c        = dc.dsp_va(); d_gn.size_c  = 2048u;
        d_gn.va_b2       = dg.dsp_va(); d_gn.size_b2 = 256u;
        d_gn.flags       = HF_FLAG_EXT_GN_STATS_ONLY;

        hf_op_stats_t st{};
        if (bk.exec(d_gn, st) != 0 || st.rc != 0) return false;
        return true;
    }

    void bind_shared_dit_buffers(HfDmaBuffer *big1, HfDmaBuffer *big0, HfDmaBuffer *dx = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        ext_big1_ = big1;
        ext_big0_ = big0;
        ext_dx_   = dx;
    }

    bool has_shared_dit_buffers() const noexcept {
        return (ext_big1_ != nullptr && ext_big1_->valid() &&
                ext_big0_ != nullptr && ext_big0_->valid());
    }

    size_t shared_dit_va_bytes() const noexcept {
        size_t s = 0u;
        if (ext_big1_ && ext_big1_->valid()) s += ext_big1_->size();
        if (ext_big0_ && ext_big0_->valid()) s += ext_big0_->size();
        if (ext_dx_   && ext_dx_->valid())   s += ext_dx_->size();
        return s;
    }

    bool init_from_safetensors(HfHeteroBackend &bk, const std::string &st_path, std::string *err_out = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        cleanup_unlocked( true);
        if (!probe_backend_ops(bk)) {
            if (err_out) *err_out = "Backend does not expose HTP VAE OP 68";
            return false;
        }
        SafetensorsFile st;
        if (!st.open(st_path, err_out)) return false;
        bk_ = &bk;
        use_w8a8_ = bk.supports_vae_htp_w8a8_u8();

        if (!load_conv(st, "decoder.conv_in", w_conv_in_, 3u, 3u, false) ||
            !load_resblock(st, "decoder.mid.block_1", mid_blk1_, true) ||
            !load_gn(st, "decoder.mid.attn_1.norm", mid_attn_norm_) ||
            !load_conv(st, "decoder.mid.attn_1.q", mid_attn_q_, 1u, 1u, false) ||
            !load_conv(st, "decoder.mid.attn_1.k", mid_attn_k_, 1u, 1u, false) ||
            !load_conv(st, "decoder.mid.attn_1.v", mid_attn_v_, 1u, 1u, false) ||
            !load_conv(st, "decoder.mid.attn_1.proj_out", mid_attn_proj_, 1u, 1u, false) ||
            !load_resblock(st, "decoder.mid.block_2", mid_blk2_, true) ||
            !load_gn(st, "decoder.norm_out", w_norm_out_) ||
            !load_conv(st, "decoder.conv_out", w_conv_out_, 3u, 3u, false)) {
            if (err_out) *err_out = "Failed loading HTP VAE mid/out weights";
            cleanup_unlocked( true);
            return false;
        }
        for (int i = 3; i >= 0; --i) {
            for (int j = 0; j < 3; ++j) {
                const std::string pfx = "decoder.up." + std::to_string(i) + ".block." + std::to_string(j);
                if (!load_resblock(st, pfx, up_blk_[i][j], true)) {
                    if (err_out) *err_out = "Failed loading HTP VAE " + pfx;
                    cleanup_unlocked( true);
                    return false;
                }
            }
            if (i != 0) {
                const std::string upfx = "decoder.up." + std::to_string(i) + ".upsample.conv";
                if (!load_conv(st, upfx, up_conv_[i], 3u, 3u, true)) {
                    if (err_out) *err_out = "Failed loading HTP VAE " + upfx;
                    cleanup_unlocked( true);
                    return false;
                }
            }
        }
        if (!d_gn_stats_.alloc(bk, 4096u) || !d_ident_stats_.alloc(bk, 4096u)) {
            cleanup_unlocked( true);
            return false;
        }
        {
            float id_mr[64]{};
            for (int g = 0; g < 32; ++g) {
                id_mr[g]      = 0.0f;
                id_mr[32 + g] = 1.0f;
            }
            std::memcpy(d_ident_stats_.ptr(), id_mr, sizeof(id_mr));
            d_ident_stats_.sync_to_device();
        }
        ready_ = true;
        return true;
    }

    void cleanup() {
        std::lock_guard<std::mutex> lk(mu_);
        cleanup_unlocked( false);
    }

    bool is_ready() const noexcept { return ready_; }
    bool uses_w8a8_hmx() const noexcept { return use_w8a8_; }
    size_t weight_va_bytes() const noexcept { return weight_va_bytes_; }
    size_t private_workspace_va_bytes() const noexcept {
        return d_lat_.size() + d_priv_a_.size() + d_priv_b_.size() +
               d_aux_.size() + d_out_u8_.size() + d_out_f32_.size();
    }

    bool prewarm() {
        if (!ready_ || !bk_) return false;
        std::lock_guard<std::mutex> lk(mu_);
        return probe_backend_ops(*bk_);
    }

    bool decode_tile_nhwc_f16(const uint16_t *tile_nhwc_f16,
                              int H_tile, int W_lat,
                              int cy0_lat, int cy1_lat,
                              std::vector<float> *rgb_chw_f32_opt,
                              std::vector<uint8_t> &rgb_chw_u8_out,
                              const HtpGnSyncFn &gn_sync_cb,
                              uint32_t &gn_calls_out,
                              uint32_t &nan_count_out,
                              double &total_ms_out,
                              bool allow_shared_dit_ws = true) {
        std::lock_guard<std::mutex> lk(mu_);
        gn_calls_out  = 0u;
        nan_count_out = 0u;
        total_ms_out  = 0.0;
        if (!ready_ || !bk_ || !tile_nhwc_f16 || H_tile <= 0 || W_lat <= 0 ||
            (H_tile & 1) != 0 || (W_lat & 1) != 0 ||
            cy0_lat < 0 || cy0_lat >= cy1_lat || cy1_lat > H_tile ||
            (cy0_lat & 1) != 0 || (cy1_lat & 1) != 0) {
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();

        const uint32_t H_mid   = static_cast<uint32_t>(H_tile);
        const uint32_t W_mid   = static_cast<uint32_t>(W_lat);
        const uint32_t cy0_mid = static_cast<uint32_t>(cy0_lat);
        const uint32_t cy1_mid = static_cast<uint32_t>(cy1_lat);

        const uint32_t ky0_mid = (cy0_mid > 8u) ? (cy0_mid - 8u) : 0u;
        const uint32_t ky1_mid = std::min<uint32_t>(H_mid, cy1_mid + 8u);
        const uint32_t H_u3    = ky1_mid - ky0_mid;
        const uint32_t W_u3    = W_mid;
        const uint32_t cy0_u3  = cy0_mid - ky0_mid;
        const uint32_t cy1_u3  = cy1_mid - ky0_mid;

        const uint32_t ky0_u3  = (cy0_u3 > 7u) ? (cy0_u3 - 7u) : 0u;
        const uint32_t ky1_u3  = std::min<uint32_t>(H_u3, cy1_u3 + 7u);
        const uint32_t H_u2    = (ky1_u3 - ky0_u3) * 2u;
        const uint32_t W_u2    = W_u3 * 2u;
        const uint32_t cy0_u2  = (cy0_u3 - ky0_u3) * 2u;
        const uint32_t cy1_u2  = (cy1_u3 - ky0_u3) * 2u;

        const uint32_t ky0_u2  = (cy0_u2 > 6u) ? (cy0_u2 - 6u) : 0u;
        const uint32_t ky1_u2  = std::min<uint32_t>(H_u2, cy1_u2 + 6u);
        const uint32_t H_u1    = (ky1_u2 - ky0_u2) * 2u;
        const uint32_t W_u1    = W_u2 * 2u;
        const uint32_t cy0_u1  = (cy0_u2 - ky0_u2) * 2u;
        const uint32_t cy1_u1  = (cy1_u2 - ky0_u2) * 2u;

        const uint32_t ky0_u1  = (cy0_u1 > 4u) ? (cy0_u1 - 4u) : 0u;
        const uint32_t ky1_u1  = std::min<uint32_t>(H_u1, cy1_u1 + 4u);
        const uint32_t kept_u1 = ky1_u1 - ky0_u1;
        const uint32_t H_u0    = kept_u1 * 2u;
        const uint32_t W_u0    = W_u1 * 2u;
        const uint32_t cy0_u0  = (cy0_u1 - ky0_u1) * 2u;
        const uint32_t cy1_u0  = (cy1_u1 - ky0_u1) * 2u;
        const uint32_t Hc_u0   = cy1_u0 - cy0_u0;
        if (kept_u1 < 2u || Hc_u0 == 0u) return false;

        WsView ws{};
        if (!acquire_tile_workspace(H_mid, W_mid, H_u1, W_u1, kept_u1, H_u0, W_u0, Hc_u0,
                                    rgb_chw_f32_opt != nullptr, allow_shared_dit_ws, ws)) {
            return false;
        }

        const size_t hw0 = static_cast<size_t>(H_mid) * static_cast<size_t>(W_mid);
        float *lat_f32 = static_cast<float *>(d_lat_.ptr());
        for (size_t p = 0u; p < hw0; ++p) {
            const uint16_t *src = tile_nhwc_f16 + p * 16u;
            for (size_t c = 0u; c < 16u; ++c) {
                lat_f32[c * hw0 + p] = f16_to_f32(src[c]);
            }
        }
        d_lat_.sync_to_device();

        if (!exec_conv(w_conv_in_, d_lat_.dsp_va(), d_lat_.size(),
                       ws.va_a, ws.cap_a, H_mid, W_mid,
                       1u, 0u, true, false,
                       0u, 0u)) {
            return false;
        }

        if (!exec_resblock_inplace(mid_blk1_, ws.va_a, ws.cap_a, ws.va_b, ws.cap_b, ws.va_c, ws.cap_c,
                                   ws.va_a, ws.cap_a, H_mid, W_mid, cy0_mid, cy1_mid,
                                   gn_sync_cb, gn_calls_out)) {
            return false;
        }

        if (!exec_gn_silu(mid_attn_norm_, ws.va_a, ws.cap_a, ws.va_c, ws.cap_c,
                          H_mid, W_mid, cy0_mid, cy1_mid, false, gn_sync_cb, gn_calls_out)) {
            return false;
        }
        {
            const uint32_t HW = static_cast<uint32_t>(hw0);
            const size_t qkv_b  = static_cast<size_t>(512u) * HW * sizeof(uint16_t);
            const size_t qkv_st = align4k(qkv_b);
            if (3u * qkv_st > ws.cap_b || (qkv_st + 3u * qkv_st) > std::max(ws.cap_a, ws.cap_c)) {

            }
            const uint64_t va_h  = ws.va_c;
            const uint64_t va_q  = ws.va_b;
            const uint64_t va_k  = va_q + qkv_st;
            const uint64_t va_v  = va_k + qkv_st;
            const bool qt_in_b   = (6u * qkv_st <= ws.cap_b);
            const uint64_t va_qt = qt_in_b ? (ws.va_b + 3u * qkv_st) : (ws.va_c + qkv_st);
            const size_t   cap_qt_rem = qt_in_b ? (ws.cap_b - 3u * qkv_st) : (ws.cap_c - qkv_st);
            if (3u * qkv_st > ws.cap_b || 3u * qkv_st > cap_qt_rem) return false;
            const uint64_t va_kt = va_qt + qkv_st;
            const uint64_t va_vt = va_kt + qkv_st;

            if (!exec_conv(mid_attn_q_, va_h, qkv_b, va_q, qkv_b, H_mid, W_mid, 0u, 0u, false, false, 0u, 0u) ||
                !exec_conv(mid_attn_k_, va_h, qkv_b, va_k, qkv_b, H_mid, W_mid, 0u, 0u, false, false, 0u, 0u) ||
                !exec_conv(mid_attn_v_, va_h, qkv_b, va_v, qkv_b, H_mid, W_mid, 0u, 0u, false, false, 0u, 0u) ||
                !exec_transpose(va_q, va_qt, HW, 512u, 0u) ||
                !exec_transpose(va_k, va_kt, HW, 512u, 0u) ||
                !exec_transpose(va_v, va_vt, HW, 512u, 0u) ||
                !exec_attn_exact(va_qt, va_kt, va_vt, va_q, HW, 512u) ||
                !exec_transpose(va_q, va_h, HW, 512u, 1u) ||
                !exec_conv(mid_attn_proj_, va_h, qkv_b, ws.va_a, ws.cap_a,
                           H_mid, W_mid, 0u, 0u, false, false, ws.va_a, ws.cap_a)) {
                return false;
            }
        }

        if (!exec_resblock_inplace(mid_blk2_, ws.va_a, ws.cap_a, ws.va_b, ws.cap_b, ws.va_c, ws.cap_c,
                                   ws.va_a, ws.cap_a, H_mid, W_mid, cy0_mid, cy1_mid,
                                   gn_sync_cb, gn_calls_out)) {
            return false;
        }

        if (ky0_mid > 0u || ky1_mid < H_mid) {
            const uint64_t row_off = static_cast<uint64_t>(ky0_mid) * W_mid * 512u * sizeof(uint16_t);
            if (!exec_transpose(ws.va_a, ws.va_b, H_mid * W_mid, 512u, 0u) ||
                !exec_transpose(ws.va_b + row_off, ws.va_a, H_u3 * W_u3, 512u, 1u)) {
                return false;
            }
        }

        for (int j = 0; j < 3; ++j) {
            if (!exec_resblock_inplace(up_blk_[3][j], ws.va_a, ws.cap_a, ws.va_b, ws.cap_b, ws.va_c, ws.cap_c,
                                       ws.va_a, ws.cap_a, H_u3, W_u3, cy0_u3, cy1_u3,
                                       gn_sync_cb, gn_calls_out)) {
                return false;
            }
        }
        if (!exec_conv(up_conv_[3], ws.va_a, ws.cap_a, ws.va_b, ws.cap_b,
                       H_u2, W_u2, 1u, 2u, false, false,
                       0u, 0u, H_u3, ky0_u3)) {
            return false;
        }

        for (int j = 0; j < 3; ++j) {
            if (!exec_resblock_inplace(up_blk_[2][j], ws.va_b, ws.cap_b, ws.va_a, ws.cap_a, ws.va_c, ws.cap_c,
                                       ws.va_b, ws.cap_b, H_u2, W_u2, cy0_u2, cy1_u2,
                                       gn_sync_cb, gn_calls_out)) {
                return false;
            }
        }
        if (!exec_conv(up_conv_[2], ws.va_b, ws.cap_b, ws.va_a, ws.cap_a,
                       H_u1, W_u1, 1u, 2u, false, false,
                       0u, 0u, H_u2, ky0_u2)) {
            return false;
        }

        for (int j = 0; j < 3; ++j) {
            const uint64_t dst_va  = (j == 2) ? ws.va_c  : ws.va_a;
            const size_t   dst_cap = (j == 2) ? ws.cap_c : ws.cap_a;
            const uint64_t sc2_va  = (j == 2) ? ws.va_a  : ws.va_c;
            const size_t   sc2_cap = (j == 2) ? ws.cap_a : ws.cap_c;
            if (!exec_resblock_inplace(up_blk_[1][j], ws.va_a, ws.cap_a, ws.va_b, ws.cap_b, sc2_va, sc2_cap,
                                       dst_va, dst_cap, H_u1, W_u1, cy0_u1, cy1_u1,
                                       gn_sync_cb, gn_calls_out)) {
                return false;
            }
        }

        if (!ws.use_2band_u0) {

            if (!exec_conv(up_conv_[1], ws.va_c, ws.cap_c, ws.va_a, ws.cap_a,
                           H_u0, W_u0, 1u, 2u, false, false,
                           0u, 0u, H_u1, ky0_u1)) {
                return false;
            }
            if (!exec_resblock_inplace(up_blk_[0][0], ws.va_a, ws.cap_a, ws.va_b, ws.cap_b, ws.va_c, ws.cap_c,
                                       ws.va_a, ws.cap_a, H_u0, W_u0, cy0_u0, cy1_u0,
                                       gn_sync_cb, gn_calls_out)) {
                return false;
            }
        } else {

            if (!exec_up1_upsample_and_up0_blk0_2band(
                    ws, H_u1, W_u1, ky0_u1, kept_u1, H_u0, W_u0, cy0_u0, cy1_u0,
                    gn_sync_cb, gn_calls_out)) {
                return false;
            }
        }

        for (int j = 1; j < 3; ++j) {
            if (!exec_resblock_inplace(up_blk_[0][j], ws.va_a, ws.cap_a, ws.va_b, ws.cap_b, ws.va_c, ws.cap_c,
                                       ws.va_a, ws.cap_a, H_u0, W_u0, cy0_u0, cy1_u0,
                                       gn_sync_cb, gn_calls_out)) {
                return false;
            }
        }

        if (!exec_fused_norm_conv_out(ws.va_a, ws.cap_a, H_u0, W_u0, cy0_u0, cy1_u0,
                                      rgb_chw_f32_opt != nullptr, gn_sync_cb, gn_calls_out)) {
            return false;
        }

        const size_t core_plane = static_cast<size_t>(Hc_u0) * static_cast<size_t>(W_u0);
        const size_t u8_bytes   = 3u * core_plane;
        d_out_u8_.sync_from_device();
        rgb_chw_u8_out.resize(u8_bytes);
        std::memcpy(rgb_chw_u8_out.data(), d_out_u8_.ptr(), u8_bytes);

        uint32_t nans = 0u;
        if (rgb_chw_f32_opt != nullptr) {
            d_out_f32_.sync_from_device();
            const float *pf = static_cast<const float *>(d_out_f32_.ptr());
            rgb_chw_f32_opt->resize(u8_bytes);
            for (size_t i = 0u; i < u8_bytes; ++i) {
                if (!std::isfinite(pf[i])) {
                    ++nans;
                    (*rgb_chw_f32_opt)[i] = 0.0f;
                } else {
                    (*rgb_chw_f32_opt)[i] = pf[i];
                }
            }
        }
        nan_count_out = nans;
        total_ms_out = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return nans == 0u;
    }

private:
    struct WsView {
        uint64_t va_a         = 0u;
        size_t   cap_a        = 0u;
        uint64_t va_b         = 0u;
        size_t   cap_b        = 0u;
        uint64_t va_c         = 0u;
        size_t   cap_c        = 0u;
        bool     use_2band_u0 = false;
    };

    static constexpr size_t align4k(size_t n) noexcept {
        return (n + 4095u) & ~static_cast<size_t>(4095u);
    }

    void cleanup_unlocked(bool keep_ext_bindings) {
        w_conv_in_ = {}; w_conv_out_ = {}; w_norm_out_ = {};
        mid_blk1_ = {}; mid_blk2_ = {}; mid_attn_norm_ = {};
        mid_attn_q_ = {}; mid_attn_k_ = {}; mid_attn_v_ = {}; mid_attn_proj_ = {};
        for (int i = 0; i < 4; ++i) {
            up_conv_[i] = {};
            for (int j = 0; j < 3; ++j) up_blk_[i][j] = {};
        }
        d_lat_.release();
        d_priv_a_.release();
        d_priv_b_.release();
        d_aux_.release();
        d_out_u8_.release();
        d_out_f32_.release();
        d_gn_stats_.release();
        d_ident_stats_.release();
        if (!keep_ext_bindings) {
            ext_big1_ = nullptr;
            ext_big0_ = nullptr;
            ext_dx_   = nullptr;
        }
        bk_ = nullptr;
        ready_ = false;
        use_w8a8_ = false;
        weight_va_bytes_ = 0u;
    }

    bool load_gn(const SafetensorsFile &st, const std::string &pfx, HtpGnWeight &out) {
        std::vector<float> gw, gb;
        if (!st.read_tensor_f32(pfx + ".weight", gw) || !st.read_tensor_f32(pfx + ".bias", gb)) return false;
        out.c = static_cast<uint32_t>(gw.size());
        if (!out.gamma.alloc(*bk_, gw.size() * sizeof(float)) ||
            !out.beta.alloc(*bk_, gb.size() * sizeof(float))) {
            return false;
        }
        std::memcpy(out.gamma.ptr(), gw.data(), gw.size() * sizeof(float));
        std::memcpy(out.beta.ptr(),  gb.data(), gb.size() * sizeof(float));
        out.gamma.sync_to_device();
        out.beta.sync_to_device();
        weight_va_bytes_ += out.gamma.size() + out.beta.size();
        return true;
    }

    bool load_conv(const SafetensorsFile &st, const std::string &pfx, HtpConvWeight &out,
                   uint32_t exp_kh, uint32_t exp_kw, bool allow_w8a8) {
        const StTensorInfo *wm = st.find(pfx + ".weight");
        if (!wm || wm->shape.size() < 2u) return false;
        std::vector<float> wf, bf;
        if (!st.read_tensor_f32(pfx + ".weight", wf) || !st.read_tensor_f32(pfx + ".bias", bf)) return false;
        out.cout       = static_cast<uint32_t>(wm->shape[0]);
        out.cin        = static_cast<uint32_t>(wm->shape[1]);
        out.kh         = (wm->shape.size() >= 4u) ? static_cast<uint32_t>(wm->shape[2]) : 1u;
        out.kw         = (wm->shape.size() >= 4u) ? static_cast<uint32_t>(wm->shape[3]) : 1u;
        out.allow_w8a8 = allow_w8a8;
        if (out.kh != exp_kh || out.kw != exp_kw) return false;

        if (!out.bias_f32.alloc(*bk_, bf.size() * sizeof(float))) return false;
        std::memcpy(out.bias_f32.ptr(), bf.data(), bf.size() * sizeof(float));
        out.bias_f32.sync_to_device();
        weight_va_bytes_ += out.bias_f32.size();

        const uint32_t K = out.cin * out.kh * out.kw;
        if (use_w8a8_ && allow_w8a8 && (out.cout % 32u) == 0u && (K % 32u) == 0u) {
            std::vector<uint8_t> pk;
            std::vector<float>   sc;
            std::vector<int32_t> ws;
            pack_hmx_i8_conv(wf.data(), out.cout, K, pk, sc, ws);
            if (!out.w_i8_hmx.alloc(*bk_, pk.size()) ||
                !out.scale_f32.alloc(*bk_, sc.size() * sizeof(float)) ||
                !out.wsum_i32.alloc(*bk_, ws.size() * sizeof(int32_t))) {
                return false;
            }
            std::memcpy(out.w_i8_hmx.ptr(),  pk.data(), pk.size());
            std::memcpy(out.scale_f32.ptr(), sc.data(), sc.size() * sizeof(float));
            std::memcpy(out.wsum_i32.ptr(),  ws.data(), ws.size() * sizeof(int32_t));
            out.w_i8_hmx.sync_to_device();
            out.scale_f32.sync_to_device();
            out.wsum_i32.sync_to_device();
            out.has_w8a8 = true;
            weight_va_bytes_ += out.w_i8_hmx.size() + out.scale_f32.size() + out.wsum_i32.size();
            return true;
        }

        if (!out.w_f32.alloc(*bk_, wf.size() * sizeof(float))) return false;
        std::memcpy(out.w_f32.ptr(), wf.data(), wf.size() * sizeof(float));
        out.w_f32.sync_to_device();
        weight_va_bytes_ += out.w_f32.size();
        return true;
    }

    bool load_resblock(const SafetensorsFile &st, const std::string &pfx, HtpResBlock &out, bool allow_w8a8) {
        if (!load_gn(st, pfx + ".norm1", out.norm1) ||
            !load_conv(st, pfx + ".conv1", out.conv1, 3u, 3u, allow_w8a8) ||
            !load_gn(st, pfx + ".norm2", out.norm2) ||
            !load_conv(st, pfx + ".conv2", out.conv2, 3u, 3u, allow_w8a8)) {
            return false;
        }
        out.has_sc = (st.find(pfx + ".nin_shortcut.weight") != nullptr);
        if (out.has_sc && !load_conv(st, pfx + ".nin_shortcut", out.sc, 1u, 1u, false)) {
            return false;
        }
        return true;
    }

    bool grow_buf(HfDmaBuffer &b, size_t need, size_t slack_align = 65536u) {
        if (b.valid() && b.size() >= need) return true;
        const size_t target = (need + slack_align - 1u) & ~(slack_align - 1u);
        b.release();
        return b.alloc(*bk_, target);
    }

    bool acquire_tile_workspace(uint32_t H_mid, uint32_t W_mid,
                                uint32_t H_u1,  uint32_t W_u1,
                                uint32_t kept_u1,
                                uint32_t H_u0,  uint32_t W_u0,
                                uint32_t Hc_u0,
                                bool need_f32_out,
                                bool allow_shared_dit_ws,
                                WsView &ws_out) {
        const size_t lat_b       = static_cast<size_t>(16u) * H_mid * W_mid * sizeof(float);
        const size_t qkv_st      = align4k(static_cast<size_t>(512u) * H_mid * W_mid * sizeof(uint16_t));
        const size_t sz_u1_512   = align4k(static_cast<size_t>(512u) * H_u1 * W_u1 * sizeof(uint16_t));
        const size_t sz_u1_256   = align4k(static_cast<size_t>(256u) * H_u1 * W_u1 * sizeof(uint16_t));
        const size_t sz_u0_256   = align4k(static_cast<size_t>(256u) * H_u0 * W_u0 * sizeof(uint16_t));
        const size_t sz_u0_128   = align4k(static_cast<size_t>(128u) * H_u0 * W_u0 * sizeof(uint16_t));
        const size_t out_u8_b    = align4k(static_cast<size_t>(3u) * Hc_u0 * W_u0);
        const size_t out_f32_b   = align4k(static_cast<size_t>(3u) * Hc_u0 * W_u0 * sizeof(float));

        const uint32_t mid_k     = kept_u1 / 2u;
        const uint32_t bot_k     = kept_u1 - mid_k;
        const uint32_t ov_top_k  = std::min<uint32_t>(2u, bot_k);
        const uint32_t ov_bot_k  = std::min<uint32_t>(2u, mid_k);
        const uint32_t H_top_256 = (mid_k + ov_top_k) * 2u;
        const uint32_t H_bot_256 = (bot_k + ov_bot_k) * 2u;
        const uint32_t max_h128  = std::max(mid_k, bot_k) * 2u + 1u;

        const size_t sz_top_256  = align4k(static_cast<size_t>(256u) * H_top_256 * W_u0 * sizeof(uint16_t));
        const size_t sz_bot_256  = align4k(static_cast<size_t>(256u) * H_bot_256 * W_u0 * sizeof(uint16_t));
        const size_t sz_half_128 = align4k(static_cast<size_t>(128u) * max_h128 * W_u0 * sizeof(uint16_t));

        const size_t need_a_1b   = std::max({sz_u0_256, sz_u1_512, qkv_st});
        const size_t need_b_1b   = std::max({sz_u0_128, sz_u1_256, 3u * qkv_st});
        const size_t need_a_2b   = std::max({sz_top_256 + sz_half_128, sz_u0_128, sz_u1_512, qkv_st});
        const size_t need_b_2b   = std::max({sz_bot_256, sz_u0_128, sz_u1_256, 3u * qkv_st});
        const size_t need_c_min  = std::max({sz_u0_128, sz_u1_256, 4u * qkv_st});

        if (!grow_buf(d_lat_, lat_b, 65536u) || !grow_buf(d_out_u8_, out_u8_b, 65536u)) {
            return false;
        }
        if (need_f32_out && !grow_buf(d_out_f32_, out_f32_b, 65536u)) {
            return false;
        }

        const bool can_ext = allow_shared_dit_ws && has_shared_dit_buffers();
        bool use_2band = true;
        if (can_ext && ext_big1_->size() >= need_a_1b && ext_big0_->size() >= need_b_1b) {
            use_2band = false;
        } else if (!can_ext && d_priv_a_.valid() && d_priv_a_.size() >= need_a_1b &&
                   d_priv_b_.valid() && d_priv_b_.size() >= need_b_1b) {
            use_2band = false;
        } else if (!can_ext && need_a_1b <= (112u * 1024u * 1024u)) {
            use_2band = false;
        }

        const size_t need_a = use_2band ? need_a_2b : need_a_1b;
        const size_t need_b = use_2band ? need_b_2b : need_b_1b;
        const size_t need_c = (can_ext && ext_big0_->size() >= 6u * qkv_st)
            ? std::max({sz_u0_128, sz_u1_256, qkv_st})
            : need_c_min;

        if (can_ext && ext_big1_->size() >= need_a) {
            ws_out.va_a  = ext_big1_->dsp_va();
            ws_out.cap_a = ext_big1_->size();
        } else {
            if (!grow_buf(d_priv_a_, need_a, 4u * 1024u * 1024u)) return false;
            ws_out.va_a  = d_priv_a_.dsp_va();
            ws_out.cap_a = d_priv_a_.size();
        }

        if (can_ext && ext_big0_->size() >= need_b) {
            ws_out.va_b  = ext_big0_->dsp_va();
            ws_out.cap_b = ext_big0_->size();
        } else {
            if (!grow_buf(d_priv_b_, need_b, 4u * 1024u * 1024u)) return false;
            ws_out.va_b  = d_priv_b_.dsp_va();
            ws_out.cap_b = d_priv_b_.size();
        }

        if (can_ext && ext_dx_ != nullptr && ext_dx_->valid() && ext_dx_->size() >= need_c) {
            ws_out.va_c  = ext_dx_->dsp_va();
            ws_out.cap_c = ext_dx_->size();
        } else {

            if (!grow_buf(d_aux_, need_c, 4u * 1024u * 1024u)) return false;
            ws_out.va_c  = d_aux_.dsp_va();
            ws_out.cap_c = d_aux_.size();
        }

        ws_out.use_2band_u0 = use_2band;
        return true;
    }

    bool exec_gn_stats_only(uint32_t C, uint64_t va_in, size_t cap_in,
                            uint32_t H, uint32_t W, uint32_t cy0, uint32_t cy1,
                            float loc_mv_out[64]) {
        const size_t io_b = static_cast<size_t>(C) * H * W * sizeof(uint16_t);
        if (io_b > cap_in || cy0 >= cy1 || cy1 > H) return false;
        float eps = 1e-6f;
        hf_op_desc_t ds{};
        ds.magic       = HF_ABI_MAGIC;
        ds.abi_version = HF_ABI_VERSION;
        ds.op_id       = HF_OP_ELEM_GROUPNORM_SILU;
        ds.m           = H;
        ds.k           = C;
        ds.param[0]    = W;
        ds.param[1]    = 32u;
        std::memcpy(&ds.param[2], &eps, 4u);
        ds.param[3]    = HF_VAE_PACK_CORE_ROWS(cy0, cy1);
        ds.va_a        = va_in;                ds.size_a  = static_cast<uint32_t>(io_b);
        ds.va_b2       = d_gn_stats_.dsp_va(); ds.size_b2 = 256u;
        ds.flags       = HF_FLAG_EXT_GN_STATS_ONLY | HF_FLAG_EXT_A_ON_DSP;
        hf_op_stats_t st{};
        if (bk_->exec(ds, st) != 0 || st.rc != 0) return false;
        d_gn_stats_.sync_from_device();
        std::memcpy(loc_mv_out, d_gn_stats_.ptr(), 256u);
        return true;
    }

    bool exec_gn_apply_uploaded(const HtpGnWeight &gn, uint64_t va_in, size_t cap_in,
                                uint64_t va_out, size_t cap_out,
                                uint32_t H, uint32_t W, bool silu) {
        const size_t io_b = static_cast<size_t>(gn.c) * H * W * sizeof(uint16_t);
        if (io_b > cap_in || io_b > cap_out) return false;
        float eps = 1e-6f;
        hf_op_desc_t da{};
        da.magic       = HF_ABI_MAGIC;
        da.abi_version = HF_ABI_VERSION;
        da.op_id       = HF_OP_ELEM_GROUPNORM_SILU;
        da.m           = H;
        da.k           = gn.c;
        da.param[0]    = W;
        da.param[1]    = 32u;
        std::memcpy(&da.param[2], &eps, 4u);
        da.va_a        = va_in;                da.size_a     = static_cast<uint32_t>(io_b);
        da.va_c        = va_out;               da.size_c     = static_cast<uint32_t>(io_b);
        da.va_b        = gn.gamma.dsp_va();    da.size_b     = static_cast<uint32_t>(gn.gamma.size());
        da.va_scale    = gn.beta.dsp_va();     da.size_scale = static_cast<uint32_t>(gn.beta.size());
        da.va_b2       = d_gn_stats_.dsp_va(); da.size_b2    = 256u;
        da.flags       = HF_FLAG_EXT_GN_USE_STATS | HF_FLAG_B_STATIC |
                         HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                         (silu ? HF_FLAG_EXT_ACT_SILU : 0u);
        hf_op_stats_t st{};
        return bk_->exec(da, st) == 0 && st.rc == 0;
    }

    bool exec_dsp_f16_copy(uint64_t va_src, uint64_t va_dst, uint32_t rows, uint32_t W, uint32_t C) {
        if (rows == 0u) return true;
        const size_t io_b = static_cast<size_t>(C) * rows * W * sizeof(uint16_t);
        hf_op_desc_t dc{};
        dc.magic       = HF_ABI_MAGIC;
        dc.abi_version = HF_ABI_VERSION;
        dc.op_id       = HF_OP_ELEM_GROUPNORM_SILU;
        dc.m           = rows;
        dc.k           = C;
        dc.param[0]    = W;
        dc.param[1]    = 32u;
        dc.va_a        = va_src;                   dc.size_a  = static_cast<uint32_t>(io_b);
        dc.va_c        = va_dst;                   dc.size_c  = static_cast<uint32_t>(io_b);
        dc.va_b2       = d_ident_stats_.dsp_va();  dc.size_b2 = 256u;
        dc.flags       = HF_FLAG_EXT_GN_USE_STATS | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
        hf_op_stats_t st{};
        return bk_->exec(dc, st) == 0 && st.rc == 0;
    }

    bool exec_gn_silu(const HtpGnWeight &gn, uint64_t va_in, size_t cap_in,
                      uint64_t va_out, size_t cap_out,
                      uint32_t H, uint32_t W, uint32_t cy0, uint32_t cy1,
                      bool silu, const HtpGnSyncFn &sync_cb, uint32_t &gn_calls) {
        const size_t io_b = static_cast<size_t>(gn.c) * H * W * sizeof(uint16_t);
        if (io_b > cap_in || io_b > cap_out) return false;
        if (sync_cb || cy0 > 0u || cy1 < H) {
            float loc_mv[64]{}, glob_mr[64]{};
            if (!exec_gn_stats_only(gn.c, va_in, cap_in, H, W, cy0, cy1, loc_mv)) return false;
            if (sync_cb) {
                ++gn_calls;
                sync_cb(loc_mv, glob_mr);
                if (glob_mr[32] < 0.0f || !std::isfinite(glob_mr[32])) return false;
            } else {
                for (int g = 0; g < 32; ++g) {
                    glob_mr[g]      = loc_mv[g];
                    glob_mr[32 + g] = 1.0f / std::sqrt(std::max(0.0f, loc_mv[32 + g]) + 1e-6f);
                }
            }
            std::memcpy(d_gn_stats_.ptr(), glob_mr, 256u);
            d_gn_stats_.sync_to_device();
            return exec_gn_apply_uploaded(gn, va_in, cap_in, va_out, cap_out, H, W, silu);
        }

        float eps = 1e-6f;
        hf_op_desc_t d{};
        d.magic       = HF_ABI_MAGIC;
        d.abi_version = HF_ABI_VERSION;
        d.op_id       = HF_OP_ELEM_GROUPNORM_SILU;
        d.m           = H;
        d.k           = gn.c;
        d.param[0]    = W;
        d.param[1]    = 32u;
        std::memcpy(&d.param[2], &eps, 4u);
        d.va_a        = va_in;             d.size_a     = static_cast<uint32_t>(io_b);
        d.va_c        = va_out;            d.size_c     = static_cast<uint32_t>(io_b);
        d.va_b        = gn.gamma.dsp_va(); d.size_b     = static_cast<uint32_t>(gn.gamma.size());
        d.va_scale    = gn.beta.dsp_va();  d.size_scale = static_cast<uint32_t>(gn.beta.size());
        d.flags       = HF_FLAG_B_STATIC | HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP |
                        (silu ? HF_FLAG_EXT_ACT_SILU : 0u);
        hf_op_stats_t st{};
        return bk_->exec(d, st) == 0 && st.rc == 0;
    }

    bool exec_fused_norm_conv_out(uint64_t va_in_c128, size_t cap_in,
                                  uint32_t H, uint32_t W, uint32_t cy0, uint32_t cy1,
                                  bool emit_f32, const HtpGnSyncFn &sync_cb, uint32_t &gn_calls) {
        const size_t in_b  = static_cast<size_t>(w_norm_out_.c) * H * W * sizeof(uint16_t);
        const uint32_t Hc  = cy1 - cy0;
        const size_t u8_b  = static_cast<size_t>(3u) * Hc * W;
        const size_t f32_b = u8_b * sizeof(float);
        if (in_b > cap_in || u8_b > d_out_u8_.size() || (emit_f32 && f32_b > d_out_f32_.size())) {
            return false;
        }

        float loc_mv[64]{}, glob_mr[64]{};
        if (!exec_gn_stats_only(w_norm_out_.c, va_in_c128, cap_in, H, W, cy0, cy1, loc_mv)) return false;
        if (sync_cb) {
            ++gn_calls;
            sync_cb(loc_mv, glob_mr);
            if (glob_mr[32] < 0.0f || !std::isfinite(glob_mr[32])) return false;
        } else {
            for (int g = 0; g < 32; ++g) {
                glob_mr[g]      = loc_mv[g];
                glob_mr[32 + g] = 1.0f / std::sqrt(std::max(0.0f, loc_mv[32 + g]) + 1e-6f);
            }
        }
        std::memcpy(d_gn_stats_.ptr(), glob_mr, 256u);
        d_gn_stats_.sync_to_device();

        float eps = 1e-6f;
        hf_op_desc_t d{};
        d.magic       = HF_ABI_MAGIC;
        d.abi_version = HF_ABI_VERSION;
        d.op_id       = HF_OP_ELEM_GROUPNORM_SILU;
        d.m           = H;
        d.k           = w_norm_out_.c;
        d.param[0]    = W;
        d.param[1]    = 32u;
        std::memcpy(&d.param[2], &eps, 4u);
        d.param[3]    = HF_VAE_PACK_CORE_ROWS(cy0, cy1);
        d.va_a        = va_in_c128;                 d.size_a     = static_cast<uint32_t>(in_b);
        d.va_b        = w_norm_out_.gamma.dsp_va(); d.size_b     = static_cast<uint32_t>(w_norm_out_.gamma.size());
        d.va_scale    = w_norm_out_.beta.dsp_va();  d.size_scale = static_cast<uint32_t>(w_norm_out_.beta.size());
        d.va_b2       = d_gn_stats_.dsp_va();       d.size_b2    = 256u;
        d.va_c        = d_out_u8_.dsp_va();         d.size_c     = static_cast<uint32_t>(u8_b);
        if (emit_f32) {
            d.va_b3   = d_out_f32_.dsp_va();
            d.size_b3 = static_cast<uint32_t>(f32_b);
        }
        hf_desc_set_aux_va0(&d, w_conv_out_.w_f32.dsp_va(), static_cast<uint32_t>(w_conv_out_.w_f32.size()));
        hf_desc_set_aux_va1(&d, w_conv_out_.bias_f32.dsp_va(), static_cast<uint32_t>(w_conv_out_.bias_f32.size()));
        d.flags       = HF_FLAG_B_STATIC | HF_FLAG_EXT_GN_USE_STATS | HF_FLAG_EXT_ACT_SILU |
                        HF_FLAG_EXT_VAE_OUT_U8 | HF_FLAG_EXT_A_ON_DSP |
                        (emit_f32 ? HF_FLAG_C_IS_F32 : 0u);
        hf_op_stats_t st{};
        return bk_->exec(d, st) == 0 && st.rc == 0;
    }

    bool exec_conv(const HtpConvWeight &cv,
                   uint64_t va_in,  size_t cap_in,
                   uint64_t va_out, size_t cap_out,
                   uint32_t H_out,  uint32_t W_out,
                   uint32_t pad,    uint32_t up2x,
                   bool a_f32,      bool c_f32,
                   uint64_t va_res, size_t cap_res,
                   uint32_t Hin_full_opt = 0u,
                   uint32_t keep_y0_opt  = 0u) {
        if (va_in == va_out) return false;
        const uint32_t Hin      = (up2x == 2u) ? (H_out / 2u) : H_out;
        const uint32_t Win      = (up2x == 2u) ? (W_out / 2u) : W_out;
        const uint32_t Hin_full = (Hin_full_opt != 0u) ? Hin_full_opt : Hin;
        if (keep_y0_opt + Hin > Hin_full) return false;

        const size_t sz_a = static_cast<size_t>(cv.cin) * Hin_full * Win * (a_f32 ? 4u : 2u);
        const size_t sz_c = static_cast<size_t>(cv.cout) * H_out * W_out * (c_f32 ? 4u : 2u);
        if (sz_a > cap_in || sz_c > cap_out) return false;
        const bool res_add = (va_res != 0u);
        if (res_add && sz_c > cap_res) return false;

        hf_op_desc_t d{};
        d.magic       = HF_ABI_MAGIC;
        d.abi_version = HF_ABI_VERSION;
        d.m           = H_out;
        d.n           = cv.cout;
        d.k           = cv.cin;
        d.param[0]    = W_out;
        d.param[1]    = cv.kh;
        d.param[2]    = cv.kw;
        d.param[3]    = pad;
        d.group_size  = up2x;
        d.va_a        = va_in;  d.size_a = static_cast<uint32_t>(sz_a);
        d.va_c        = va_out; d.size_c = static_cast<uint32_t>(sz_c);
        if (res_add && va_res != va_out) {
            d.va_b3   = va_res;
            d.size_b3 = static_cast<uint32_t>(sz_c);
        }
        if (Hin_full_opt != 0u) {
            d.reserved[6] = HF_VAE_PACK_SRC_ROWS(Hin_full, keep_y0_opt);
        }

        const uint32_t dsp_coh_flags =
            (a_f32 ? 0u : HF_FLAG_EXT_A_ON_DSP) |
            (c_f32 ? 0u : HF_FLAG_EXT_C_ON_DSP);

        if (cv.has_w8a8 && !a_f32 && !c_f32) {
            d.op_id      = HF_OP_VAE_CONV2D_W8A8;
            d.weight_fmt = HF_FMT_INT8_HMX;
            d.act_mode   = HF_ACT_U8_SINGLE;
            d.va_b       = cv.w_i8_hmx.dsp_va();  d.size_b     = static_cast<uint32_t>(cv.w_i8_hmx.size());
            d.va_scale   = cv.scale_f32.dsp_va(); d.size_scale = static_cast<uint32_t>(cv.scale_f32.size());
            d.va_wsum    = cv.wsum_i32.dsp_va();  d.size_wsum  = static_cast<uint32_t>(cv.wsum_i32.size());
            hf_desc_set_aux_va0(&d, cv.bias_f32.dsp_va(), static_cast<uint32_t>(cv.bias_f32.size()));
            d.flags      = HF_FLAG_B_STATIC | HF_FLAG_USE_DMA_B | dsp_coh_flags |
                           (bk_->has_feat(HF_FEAT_HMX_SWAPACC) ? HF_FLAG_USE_SWAPACC : 0u) |
                           (res_add ? HF_FLAG_EXT_RESIDUAL_ADD : 0u);
        } else {
            d.op_id      = HF_OP_VAE_CONV2D_FP16;
            d.weight_fmt = HF_FMT_FP32;
            d.va_b       = cv.w_f32.dsp_va();    d.size_b     = static_cast<uint32_t>(cv.w_f32.size());
            d.va_scale   = cv.bias_f32.dsp_va(); d.size_scale = static_cast<uint32_t>(cv.bias_f32.size());
            d.flags      = HF_FLAG_B_STATIC | dsp_coh_flags |
                           (bk_->has_feat(HF_FEAT_HMX_SWAPACC) ? HF_FLAG_USE_SWAPACC : 0u) |
                           (a_f32 ? HF_FLAG_A_IS_F32 : 0u) |
                           (c_f32 ? HF_FLAG_C_IS_F32 : 0u) |
                           (res_add ? HF_FLAG_EXT_RESIDUAL_ADD : 0u);
        }
        hf_op_stats_t st{};
        return bk_->exec(d, st) == 0 && st.rc == 0;
    }

    bool exec_transpose(uint64_t va_src, uint64_t va_dst, uint32_t HW, uint32_t C, uint32_t dir) {
        const uint32_t nb = static_cast<uint32_t>(static_cast<size_t>(HW) * C * sizeof(uint16_t));
        hf_op_desc_t d{};
        d.magic       = HF_ABI_MAGIC;
        d.abi_version = HF_ABI_VERSION;
        d.op_id       = HF_OP_ELEM_NCHW_TRANSPOSE;
        d.m           = HW;
        d.k           = C;
        d.param[0]    = dir;
        d.va_a        = va_src; d.size_a = nb;
        d.va_c        = va_dst; d.size_c = nb;
        d.flags       = HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
        hf_op_stats_t st{};
        return bk_->exec(d, st) == 0 && st.rc == 0;
    }

    bool exec_attn_exact(uint64_t va_q, uint64_t va_k, uint64_t va_v, uint64_t va_o,
                         uint32_t L, uint32_t D) {
        const uint32_t nb = static_cast<uint32_t>(static_cast<size_t>(L) * D * sizeof(uint16_t));
        hf_op_desc_t d{};
        d.magic       = HF_ABI_MAGIC;
        d.abi_version = HF_ABI_VERSION;
        d.op_id       = HF_OP_ATTN_FP16_EXACT;
        d.m           = L;
        d.n           = L;
        d.param[0]    = 1u;
        d.param[1]    = D;
        d.param[2]    = 0u;
        d.va_a        = va_q; d.size_a  = nb;
        d.va_b        = va_k; d.size_b  = nb;
        d.va_b2       = va_v; d.size_b2 = nb;
        d.va_c        = va_o; d.size_c  = nb;
        d.flags       = HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
        hf_op_stats_t st{};
        return bk_->exec(d, st) == 0 && st.rc == 0;
    }

    bool exec_resblock_inplace(const HtpResBlock &blk,
                               uint64_t va_x,   size_t cap_x,
                               uint64_t va_sc1, size_t cap_sc1,
                               uint64_t va_sc2, size_t cap_sc2,
                               uint64_t va_out, size_t cap_out,
                               uint32_t H, uint32_t W, uint32_t cy0, uint32_t cy1,
                               const HtpGnSyncFn &sync_cb, uint32_t &gn_calls) {
        if (blk.has_sc) {

            if (!exec_conv(blk.sc, va_x, cap_x, va_sc1, cap_sc1, H, W, 0u, 0u, false, false, 0u, 0u)) {
                return false;
            }
            if (!exec_gn_silu(blk.norm1, va_x, cap_x, va_x, cap_x, H, W, cy0, cy1, true, sync_cb, gn_calls)) {
                return false;
            }
            if (!exec_conv(blk.conv1, va_x, cap_x, va_sc2, cap_sc2, H, W, 1u, 0u, false, false, 0u, 0u)) {
                return false;
            }
            if (!exec_gn_silu(blk.norm2, va_sc2, cap_sc2, va_sc2, cap_sc2, H, W, cy0, cy1, true, sync_cb, gn_calls)) {
                return false;
            }
            return exec_conv(blk.conv2, va_sc2, cap_sc2, va_out, cap_out, H, W, 1u, 0u, false, false, va_sc1, cap_sc1);
        }

        if (!exec_gn_silu(blk.norm1, va_x, cap_x, va_sc1, cap_sc1, H, W, cy0, cy1, true, sync_cb, gn_calls)) {
            return false;
        }
        if (!exec_conv(blk.conv1, va_sc1, cap_sc1, va_sc2, cap_sc2, H, W, 1u, 0u, false, false, 0u, 0u)) {
            return false;
        }
        if (!exec_gn_silu(blk.norm2, va_sc2, cap_sc2, va_sc2, cap_sc2, H, W, cy0, cy1, true, sync_cb, gn_calls)) {
            return false;
        }
        return exec_conv(blk.conv2, va_sc2, cap_sc2, va_out, cap_out, H, W, 1u, 0u, false, false, va_x, cap_x);
    }

    bool exec_up1_upsample_and_up0_blk0_2band(const WsView &ws,
                                              uint32_t H_u1,   uint32_t W_u1,
                                              uint32_t ky0_u1, uint32_t kept_u1,
                                              uint32_t H_u0,   uint32_t W_u0,
                                              uint32_t cy0_u0, uint32_t cy1_u0,
                                              const HtpGnSyncFn &sync_cb,
                                              uint32_t &gn_calls) {
        const HtpResBlock &blk0 = up_blk_[0][0];
        if (!blk0.has_sc) return false;

        const uint32_t mid_k    = kept_u1 / 2u;
        const uint32_t bot_k    = kept_u1 - mid_k;
        const uint32_t mid_u0   = mid_k * 2u;
        const uint32_t bot_u0   = bot_k * 2u;
        const uint32_t ov_top_k = std::min<uint32_t>(2u, bot_k);
        const uint32_t ov_bot_k = std::min<uint32_t>(2u, mid_k);
        const uint32_t ov_top_u = ov_top_k * 2u;
        const uint32_t ov_bot_u = ov_bot_k * 2u;
        const uint32_t H_top    = mid_u0 + ov_top_u;
        const uint32_t H_bot    = bot_u0 + ov_bot_u;

        const size_t sz_top_256 = align4k(static_cast<size_t>(256u) * H_top * W_u0 * sizeof(uint16_t));
        const size_t sz_bot_256 = align4k(static_cast<size_t>(256u) * H_bot * W_u0 * sizeof(uint16_t));
        if (sz_top_256 >= ws.cap_a || sz_bot_256 > ws.cap_b) return false;
        const uint64_t va_tmp_a  = ws.va_a + sz_top_256;
        const size_t   cap_tmp_a = ws.cap_a - sz_top_256;
        const size_t   row128_b  = static_cast<size_t>(W_u0) * 128u * sizeof(uint16_t);

        if (!exec_conv(up_conv_[1], ws.va_c, ws.cap_c, ws.va_a, sz_top_256,
                       H_top, W_u0, 1u, 2u, false, false,
                       0u, 0u, H_u1, ky0_u1) ||
            !exec_conv(up_conv_[1], ws.va_c, ws.cap_c, ws.va_b, sz_bot_256,
                       H_bot, W_u0, 1u, 2u, false, false,
                       0u, 0u, H_u1, ky0_u1 + mid_k - ov_bot_k)) {
            return false;
        }

        const uint32_t t_cy0 = std::min(cy0_u0, mid_u0);
        const uint32_t t_cy1 = std::min(cy1_u0, mid_u0);
        const uint32_t b_g0  = std::max(cy0_u0, mid_u0);
        const uint32_t b_g1  = std::max(cy1_u0, mid_u0);
        const uint32_t w_top = t_cy1 - t_cy0;
        const uint32_t w_bot = b_g1 - b_g0;
        if (w_top + w_bot == 0u) return false;

        float mv_top[64]{}, mv_bot[64]{}, loc_mv[64]{}, glob_mr[64]{};
        if (w_top > 0u && !exec_gn_stats_only(256u, ws.va_a, sz_top_256, H_top, W_u0, t_cy0, t_cy1, mv_top)) {
            return false;
        }
        if (w_bot > 0u && !exec_gn_stats_only(256u, ws.va_b, sz_bot_256, H_bot, W_u0,
                                              (b_g0 - mid_u0) + ov_bot_u, (b_g1 - mid_u0) + ov_bot_u, mv_bot)) {
            return false;
        }
        {
            const double nt = static_cast<double>(w_top) + static_cast<double>(w_bot);
            for (int g = 0; g < 32; ++g) {
                const double mt = mv_top[g], mb = mv_bot[g];
                const double vt = std::max(0.0, static_cast<double>(mv_top[32 + g]));
                const double vb = std::max(0.0, static_cast<double>(mv_bot[32 + g]));
                const double m  = (static_cast<double>(w_top) * mt + static_cast<double>(w_bot) * mb) / nt;
                const double v  = (static_cast<double>(w_top) * (vt + (mt - m) * (mt - m)) +
                                   static_cast<double>(w_bot) * (vb + (mb - m) * (mb - m))) / nt;
                loc_mv[g]      = static_cast<float>(m);
                loc_mv[32 + g] = static_cast<float>(std::max(0.0, v));
            }
        }
        if (sync_cb) {
            ++gn_calls;
            sync_cb(loc_mv, glob_mr);
            if (glob_mr[32] < 0.0f || !std::isfinite(glob_mr[32])) return false;
        } else {
            for (int g = 0; g < 32; ++g) {
                glob_mr[g]      = loc_mv[g];
                glob_mr[32 + g] = 1.0f / std::sqrt(std::max(0.0f, loc_mv[32 + g]) + 1e-6f);
            }
        }

        if (!exec_conv(blk0.sc, ws.va_a, sz_top_256, va_tmp_a, cap_tmp_a,
                       mid_u0, W_u0, 0u, 0u, false, false, 0u, 0u, H_top, 0u) ||
            !exec_transpose(va_tmp_a, ws.va_c, mid_u0 * W_u0, 128u, 0u) ||
            !exec_conv(blk0.sc, ws.va_b, sz_bot_256, va_tmp_a, cap_tmp_a,
                       bot_u0, W_u0, 0u, 0u, false, false, 0u, 0u, H_bot, ov_bot_u) ||
            !exec_transpose(va_tmp_a, ws.va_c + static_cast<uint64_t>(mid_u0 * row128_b),
                            bot_u0 * W_u0, 128u, 0u)) {
            return false;
        }

        std::memcpy(d_gn_stats_.ptr(), glob_mr, 256u);
        d_gn_stats_.sync_to_device();

        if (!exec_gn_apply_uploaded(blk0.norm1, ws.va_a, sz_top_256, ws.va_a, sz_top_256, H_top, W_u0, true) ||
            !exec_conv(blk0.conv1, ws.va_a, sz_top_256, va_tmp_a, cap_tmp_a,
                       mid_u0 + 1u, W_u0, 1u, 0u, false, false, 0u, 0u, H_top, 0u) ||
            !exec_gn_apply_uploaded(blk0.norm1, ws.va_b, sz_bot_256, ws.va_b, sz_bot_256, H_bot, W_u0, true) ||
            !exec_conv(blk0.conv1, ws.va_b, sz_bot_256, ws.va_a, sz_top_256,
                       bot_u0 + 1u, W_u0, 1u, 0u, false, false, 0u, 0u, H_bot, ov_bot_u - 1u)) {
            return false;
        }

        if (!exec_transpose(va_tmp_a, ws.va_b, (mid_u0 + 1u) * W_u0, 128u, 0u) ||
            !exec_transpose(ws.va_a, va_tmp_a, (bot_u0 + 1u) * W_u0, 128u, 0u) ||
            !exec_dsp_f16_copy(va_tmp_a + static_cast<uint64_t>(row128_b),
                               ws.va_b + static_cast<uint64_t>(mid_u0 * row128_b),
                               bot_u0, W_u0, 128u)) {
            return false;
        }

        if (!exec_transpose(ws.va_c, ws.va_a, H_u0 * W_u0, 128u, 1u) ||
            !exec_transpose(ws.va_b, ws.va_c, H_u0 * W_u0, 128u, 1u) ||
            !exec_gn_silu(blk0.norm2, ws.va_c, ws.cap_c, ws.va_c, ws.cap_c,
                          H_u0, W_u0, cy0_u0, cy1_u0, true, sync_cb, gn_calls)) {
            return false;
        }
        return exec_conv(blk0.conv2, ws.va_c, ws.cap_c, ws.va_a, ws.cap_a,
                         H_u0, W_u0, 1u, 0u, false, false, ws.va_a, ws.cap_a);
    }

    mutable std::mutex mu_;
    HfHeteroBackend   *bk_              = nullptr;
    bool               ready_           = false;
    bool               use_w8a8_        = false;
    size_t             weight_va_bytes_ = 0u;

    HfDmaBuffer       *ext_big1_        = nullptr;
    HfDmaBuffer       *ext_big0_        = nullptr;
    HfDmaBuffer       *ext_dx_          = nullptr;

    HtpConvWeight      w_conv_in_{}, w_conv_out_{};
    HtpGnWeight        w_norm_out_{};
    HtpResBlock        mid_blk1_{}, mid_blk2_{};
    HtpGnWeight        mid_attn_norm_{};
    HtpConvWeight      mid_attn_q_{}, mid_attn_k_{}, mid_attn_v_{}, mid_attn_proj_{};
    HtpResBlock        up_blk_[4][3]{};
    HtpConvWeight      up_conv_[4]{};

    HfDmaBuffer        d_lat_{}, d_priv_a_{}, d_priv_b_{}, d_aux_{};
    HfDmaBuffer        d_out_u8_{}, d_out_f32_{}, d_gn_stats_{}, d_ident_stats_{};
};

}
}

#endif
