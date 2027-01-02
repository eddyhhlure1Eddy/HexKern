#ifndef HF_MODEL_LOADER_H
#define HF_MODEL_LOADER_H

#include "hf_engine_abi_ext.h"
#include "hf_ext_plugin_abi.h"
#include "hf_safetensors.h"
#include "hf_hetero_dispatch.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace hf {

static constexpr uint32_t kImgGenTotalBlocks = 34u;

inline std::string imggen_block_prefix(uint32_t global_blk) {
    if (global_blk < 2u) return "context_refiner." + std::to_string(global_blk);
    if (global_blk < 4u) return "noise_refiner." + std::to_string(global_blk - 2u);
    return "layers." + std::to_string(global_blk - 4u);
}

inline bool is_context_refiner_block(uint32_t global_blk) {
    return global_blk < 2u;
}

inline bool is_context_refiner_stem(const std::string &stem) {
    return stem.rfind("context_refiner.", 0u) == 0u;
}

inline bool default_cr_host_cpu() {
    const char *e = std::getenv("HF_CR_HOST_CPU");
    if (!e || e[0] == '\0') return true;
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "false") == 0 ||
        std::strcmp(e, "FALSE") == 0 || std::strcmp(e, "off") == 0 ||
        std::strcmp(e, "OFF") == 0) {
        return false;
    }
    return true;
}

inline bool unpack_hmx_fp16_raw_u16(const uint8_t *src, size_t src_bytes,
                                    uint32_t N, uint32_t K,
                                    std::vector<uint16_t> &out) {
    if (!src || N == 0u || K == 0u || (N % 32u) != 0u || (K % 32u) != 0u) return false;
    const size_t need = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t);
    if (src_bytes < need) return false;
    out.resize(static_cast<size_t>(N) * static_cast<size_t>(K));
    const uint32_t nt = N / 32u;
    const uint32_t kt = K / 32u;
    for (uint32_t nb = 0u; nb < nt; ++nb) {
        for (uint32_t kb = 0u; kb < kt; ++kb) {
            const uint16_t *tile = reinterpret_cast<const uint16_t *>(
                src + (static_cast<size_t>(nb) * kt + kb) * 2048u);
            for (uint32_t kp = 0u; kp < 16u; ++kp) {
                const uint16_t *vec = tile + static_cast<size_t>(kp) * 64u;
                const uint32_t col0 = kb * 32u + kp * 2u;
                for (uint32_t nr = 0u; nr < 32u; ++nr) {
                    const size_t dst_idx = static_cast<size_t>(nb * 32u + nr) * K + col0;
                    out[dst_idx + 0u] = vec[nr * 2u + 0u];
                    out[dst_idx + 1u] = vec[nr * 2u + 1u];
                }
            }
        }
    }
    return true;
}

inline bool pack_hmx_fp16_raw_u16(const uint16_t *src, uint32_t N, uint32_t K,
                                  bool src_is_kn, uint16_t *dst) {
    if (!src || !dst || N == 0u || K == 0u || (N % 32u) != 0u || (K % 32u) != 0u) return false;
    const uint32_t nt = N / 32u;
    const uint32_t kt = K / 32u;
    for (uint32_t nb = 0u; nb < nt; ++nb) {
        for (uint32_t kb = 0u; kb < kt; ++kb) {
            uint16_t *tile = dst + (static_cast<size_t>(nb) * kt + kb) * 1024u;
            for (uint32_t kp = 0u; kp < 16u; ++kp) {
                uint16_t *vec = tile + static_cast<size_t>(kp) * 64u;
                const uint32_t col0 = kb * 32u + kp * 2u;
                for (uint32_t nr = 0u; nr < 32u; ++nr) {
                    const uint32_t row = nb * 32u + nr;
                    if (!src_is_kn) {
                        const size_t sidx = static_cast<size_t>(row) * K + col0;
                        vec[nr * 2u + 0u] = src[sidx + 0u];
                        vec[nr * 2u + 1u] = src[sidx + 1u];
                    } else {
                        vec[nr * 2u + 0u] = src[static_cast<size_t>(col0 + 0u) * N + row];
                        vec[nr * 2u + 1u] = src[static_cast<size_t>(col0 + 1u) * N + row];
                    }
                }
            }
        }
    }
    return true;
}

struct HostFp16Matrix {
    uint32_t              out_features         = 0u;
    uint32_t              in_features          = 0u;
    hf_policy_fmt_t       source_pol           = HF_POLICY_SAFE_FP16;
    size_t                orig_dma_bytes_saved = 0u;
    std::vector<uint16_t> w_f16;

    bool valid() const {
        return out_features > 0u && in_features > 0u &&
               w_f16.size() == static_cast<size_t>(out_features) * static_cast<size_t>(in_features);
    }
    size_t host_ram_bytes() const { return w_f16.size() * sizeof(uint16_t); }
    size_t cdsp_va_bytes() const { return 0u; }

    void release() {
        out_features         = 0u;
        in_features          = 0u;
        orig_dma_bytes_saved = 0u;
        std::vector<uint16_t>().swap(w_f16);
    }
};

struct CrHostVaSavingsSummary {
    bool     cr_host_cpu_enabled = true;
    uint32_t blocks_offloaded    = 0u;
    uint32_t matrices_offloaded  = 0u;
    size_t   cdsp_va_saved_bytes = 0u;
    size_t   host_ram_bytes      = 0u;

    double cdsp_va_saved_mib() const { return static_cast<double>(cdsp_va_saved_bytes) / 1048576.0; }
    double host_ram_mib() const      { return static_cast<double>(host_ram_bytes) / 1048576.0; }
};

struct MappedTensor {
    std::string          name;
    StDtype              dtype = StDtype::UNKNOWN;
    std::vector<int64_t> shape;
    HfDmaBuffer          buf;

    bool valid() const { return buf.valid(); }
    uint64_t dsp_va() const { return buf.dsp_va(); }
    size_t   nbytes() const { return buf.size(); }
};

struct HeteroMatrixBundle {
    uint32_t        out_features = 0u;
    uint32_t        in_features  = 0u;
    hf_policy_fmt_t default_pol  = HF_POLICY_KH32_I8PC_FOLD;
    HfDmaBuffer     w;
    HfDmaBuffer     scale;
    HfDmaBuffer     wsum;
    HfDmaBuffer     lut;
    HfDmaBuffer     inv_fold;

    bool            has_step0_shadow = false;
    hf_policy_fmt_t step0_pol        = HF_POLICY_SAFE_FP16;
    HfDmaBuffer     s0_w;
    HfDmaBuffer     s0_scale;
    HfDmaBuffer     s0_wsum;
    HfDmaBuffer     s0_lut;
    HfDmaBuffer     s0_inv_fold;

    HfDmaBuffer     hot_fp16;
    HfDmaBuffer     hot_meta;
    uint32_t        sparse_norm_khot = 0u;
    uint32_t        sparse_norm_mode = 2u;

    uint32_t        ext_weight_fmt        = 0u;
    uint32_t        ext_group_size        = 0u;
    HfDmaBuffer     vh;
    HfDmaBuffer     seg_sf16;
    HfDmaBuffer     weff_sum;
    HfDmaBuffer     dualu8_meta;
    uint32_t        a1_nseg               = 0u;
    uint32_t        a1_seg_k              = 0u;
    uint32_t        dualu8_bytes_per_tile = 0u;
    bool            has_npb2_tail         = false;
    uint32_t        npb2_khot             = 0u;
    uint32_t        npb2_flags            = 0u;
    uint32_t        npb2_body_bytes       = 0u;

    bool            host_cpu_only = false;
    HostFp16Matrix  host_f16;

    bool is_host_cpu_only() const { return host_cpu_only && host_f16.valid(); }
    bool is_hwdec_ext_fmt() const { return hf_ext_is_any_ext_fmt(ext_weight_fmt); }
    bool has_a1_two_level_meta() const {
        return !host_cpu_only && (vh.valid() || seg_sf16.valid() || weff_sum.valid());
    }
    bool has_npb2_protob_tail() const {
        return !host_cpu_only && has_npb2_tail && (npb2_khot > 0u);
    }
    bool has_dualu8_meta() const { return !host_cpu_only && dualu8_meta.valid(); }
    bool has_sparse_norm_hot() const {
        if (host_cpu_only || !hot_fp16.valid()) return false;
        if (sparse_norm_khot < 64u || (sparse_norm_khot % 64u) != 0u || sparse_norm_khot > 256u) return false;
        if (sparse_norm_mode < 2u && !hot_meta.valid()) return false;
        return true;
    }

    size_t dma_va_bytes() const {
        if (host_cpu_only) return 0u;
        size_t s = 0u;
        if (w.valid())           s += w.size();
        if (scale.valid())       s += scale.size();
        if (wsum.valid())        s += wsum.size();
        if (lut.valid())         s += lut.size();
        if (inv_fold.valid())    s += inv_fold.size();
        if (hot_fp16.valid())    s += hot_fp16.size();
        if (hot_meta.valid())    s += hot_meta.size();
        if (vh.valid())          s += vh.size();
        if (seg_sf16.valid())    s += seg_sf16.size();
        if (weff_sum.valid())    s += weff_sum.size();
        if (dualu8_meta.valid()) s += dualu8_meta.size();
        if (s0_w.valid())        s += s0_w.size();
        if (s0_scale.valid())    s += s0_scale.size();
        if (s0_wsum.valid())     s += s0_wsum.size();
        if (s0_lut.valid())      s += s0_lut.size();
        if (s0_inv_fold.valid()) s += s0_inv_fold.size();
        return s;
    }

    bool uses_shadow(int32_t step_idx, hf_policy_fmt_t policy_override) const {
        if (host_cpu_only || !has_step0_shadow || policy_override != step0_pol) return false;
        return (step_idx == 0) || (policy_override != default_pol);
    }

    void bind_to_desc(hf_op_desc_t &d, int32_t step_idx, const HfHeteroBackend &backend,
                      hf_policy_fmt_t policy_override) const {
        const bool use_s0 = uses_shadow(step_idx, policy_override);
        const HfDmaBuffer &bw = use_s0 ? s0_w        : w;
        const HfDmaBuffer &bs = use_s0 ? s0_scale    : scale;
        const HfDmaBuffer &ws = use_s0 ? s0_wsum     : wsum;
        const HfDmaBuffer &lt = use_s0 ? s0_lut      : lut;
        const HfDmaBuffer &fl = use_s0 ? s0_inv_fold : inv_fold;

        d.n      = out_features;
        d.k      = in_features;
        d.va_b   = bw.dsp_va(); d.size_b = static_cast<uint32_t>(bw.size());
        if (bs.valid()) { d.va_scale = bs.dsp_va(); d.size_scale = static_cast<uint32_t>(bs.size()); }
        else            { d.va_scale = 0u;          d.size_scale = 0u; }
        if (ws.valid()) { d.va_wsum  = ws.dsp_va(); d.size_wsum  = static_cast<uint32_t>(ws.size()); }
        else            { d.va_wsum  = 0u;          d.size_wsum  = 0u; }
        if (lt.valid()) { d.va_lut   = lt.dsp_va(); d.size_lut   = static_cast<uint32_t>(lt.size()); }
        else            { d.va_lut   = 0u;          d.size_lut   = 0u; }
        if (fl.valid()) {
            d.va_fold   = fl.dsp_va();
            d.size_fold = static_cast<uint32_t>(fl.size());
        } else {
            d.va_fold   = 0u;
            d.size_fold = 0u;
        }

        const hf_policy_fmt_t eff_pol = use_s0 ? step0_pol
                                               : ((ext_weight_fmt != 0u) ? default_pol : policy_override);
        backend.stamp_desc(d, eff_pol);
        if (!use_s0 && ext_weight_fmt != 0u) {
            d.weight_fmt = ext_weight_fmt;
            if (ext_group_size > 0u) d.group_size = ext_group_size;
            if (ext_weight_fmt == HF_FMT_HWDEC_MULSCALE4_G8 && lt.valid() && d.size_lut >= 256u) {
                d.size_lut = 256u;
            }
        }
        if (!fl.valid()) d.flags &= ~HF_FLAG_HAS_FOLD;
    }
};

class HfModelLoader {
public:
    HfModelLoader() = default;

    void set_cr_host_cpu(bool enable) { cr_host_cpu_ = enable; }
    bool cr_host_cpu() const          { return cr_host_cpu_; }

    bool open_shards(const std::vector<std::string> &paths, HfDispatchTable *policy_out = nullptr,
                     std::string *err_out = nullptr) {
        close();
        if (paths.empty()) {
            if (err_out) *err_out = "No safetensors shard paths provided";
            return false;
        }
        shards_.reserve(paths.size());
        for (const auto &p : paths) {
            auto sf = std::make_unique<SafetensorsFile>();
            if (!sf->open(p, err_out)) {
                close();
                return false;
            }
            for (const auto &kv : sf->tensors()) {
                index_[kv.first] = ShardRef{sf.get(), &kv.second};
            }
            for (const auto &mkv : sf->metadata()) {
                merged_meta_[mkv.first] = mkv.second;
            }
            shards_.push_back(std::move(sf));
        }

        if (policy_out) {
            auto it_def = merged_meta_.find("hf_default_policy");
            if (it_def != merged_meta_.end()) {
                policy_out->set_default(parse_policy_name(it_def->second));
            }
            auto it_rules = merged_meta_.find("hf_policy_rules");
            if (it_rules != merged_meta_.end()) {
                policy_out->parse_compact_rules(it_rules->second);
            }
        }
        return true;
    }

    bool open_file(const std::string &path, HfDispatchTable *policy_out = nullptr,
                   std::string *err_out = nullptr) {
        return open_shards(std::vector<std::string>{path}, policy_out, err_out);
    }

    bool open_memory_view(const uint8_t *buf, size_t len, HfDispatchTable *policy_out = nullptr,
                          std::string *err_out = nullptr) {
        close();
        auto sf = std::make_unique<SafetensorsFile>();
        if (!sf->open_memory_view(buf, len, err_out)) return false;
        for (const auto &kv : sf->tensors()) index_[kv.first] = ShardRef{sf.get(), &kv.second};
        for (const auto &mkv : sf->metadata()) merged_meta_[mkv.first] = mkv.second;
        shards_.push_back(std::move(sf));
        if (policy_out) {
            auto it_def = merged_meta_.find("hf_default_policy");
            if (it_def != merged_meta_.end()) policy_out->set_default(parse_policy_name(it_def->second));
            auto it_rules = merged_meta_.find("hf_policy_rules");
            if (it_rules != merged_meta_.end()) policy_out->parse_compact_rules(it_rules->second);
        }
        return true;
    }

    void close() {
        mapped_tensors_.clear();
        index_.clear();
        merged_meta_.clear();
        shards_.clear();
    }

    bool has(const std::string &name) const { return index_.find(name) != index_.end(); }
    size_t tensor_count() const { return index_.size(); }

    const StTensorInfo *find_info(const std::string &name) const {
        auto it = index_.find(name);
        return (it == index_.end()) ? nullptr : it->second.info;
    }

    std::string meta_or(const std::string &k, const std::string &def = "") const {
        auto it = merged_meta_.find(k);
        return (it == merged_meta_.end()) ? def : it->second;
    }

    bool read_f32(const std::string &name, std::vector<float> &out) const {
        auto it = index_.find(name);
        if (it == index_.end()) return false;
        return it->second.file->read_tensor_f32(name, out);
    }

    bool load_matrix_host_fp16(const std::string &stem,
                               uint32_t out_f, uint32_t in_f,
                               hf_policy_fmt_t hint_pol,
                               HostFp16Matrix &dst,
                               std::string *err_out = nullptr) const {
        dst.release();
        if (out_f == 0u || in_f == 0u) {
            if (err_out) *err_out = "Invalid matrix dims for host FP16 load: " + stem;
            return false;
        }
        const std::string wkey = stem + ".weight";
        const size_t total_el = static_cast<size_t>(out_f) * static_cast<size_t>(in_f);

        auto side_dma_bytes = [&](const std::string &k) -> size_t {
            const StTensorInfo *ti = find_info(k);
            return ti ? static_cast<size_t>(ti->nbytes()) : 0u;
        };
        auto read_opt_f32 = [&](const std::vector<std::string> &cands, std::vector<float> &out_v,
                                size_t &bytes_acc) -> bool {
            for (const auto &c : cands) {
                if (has(c)) {
                    bytes_acc += side_dma_bytes(c);
                    return read_f32(c, out_v);
                }
            }
            out_v.clear();
            return true;
        };

        if (const StTensorInfo *ti_f16 = find_info(wkey + ".hf_f16")) {
            if (!unpack_hmx_fp16_raw_u16(ti_f16->data_ptr, static_cast<size_t>(ti_f16->nbytes()),
                                         out_f, in_f, dst.w_f16)) {
                if (err_out) *err_out = "Failed to unpack HMX SAFE_FP16 matrix: " + wkey + ".hf_f16";
                return false;
            }
            dst.out_features         = out_f;
            dst.in_features          = in_f;
            dst.source_pol           = HF_POLICY_SAFE_FP16;
            dst.orig_dma_bytes_saved = static_cast<size_t>(ti_f16->nbytes());
            return true;
        }

        if (const StTensorInfo *ti_i8 = find_info(wkey + ".hf_i8")) {
            size_t saved = static_cast<size_t>(ti_i8->nbytes());
            saved += side_dma_bytes(wkey + ".wsum");
            saved += side_dma_bytes(stem + ".hf_wsum");
            std::vector<float> scale_v, inv_fold_v;
            if (!read_opt_f32({wkey + ".scale", stem + ".hf_scale"}, scale_v, saved) ||
                !read_opt_f32({wkey + ".inv_fold", stem + ".hf_inv_fold"}, inv_fold_v, saved)) {
                if (err_out) *err_out = "Failed reading scale/inv_fold for: " + wkey + ".hf_i8";
                return false;
            }
            if ((out_f % 32u) != 0u || (in_f % 32u) != 0u ||
                static_cast<size_t>(ti_i8->nbytes()) < total_el) {
                if (err_out) *err_out = "Invalid HMX INT8 shape/bytes for: " + wkey + ".hf_i8";
                return false;
            }
            std::vector<int8_t> wq;
            ref_math::unpack_hmx_i8(ti_i8->data_ptr, out_f, in_f, wq);

            const bool has_sc   = (scale_v.size() >= out_f);
            const bool has_fold = (inv_fold_v.size() >= in_f);
            dst.w_f16.resize(total_el);
            std::vector<float> row_f(in_f);
            for (uint32_t n = 0u; n < out_f; ++n) {
                const float sc = has_sc ? scale_v[n] : 1.0f;
                const int8_t *wrow = wq.data() + static_cast<size_t>(n) * in_f;
                for (uint32_t k = 0u; k < in_f; ++k) {
                    row_f[k] = static_cast<float>(wrow[k]) * sc;
                }

                ref_math::fwht32_inplace(row_f.data(), in_f);
                uint16_t *out_row = dst.w_f16.data() + static_cast<size_t>(n) * in_f;
                if (has_fold) {
                    for (uint32_t k = 0u; k < in_f; ++k) {
                        out_row[k] = f32_to_f16(row_f[k] * inv_fold_v[k]);
                    }
                } else {
                    for (uint32_t k = 0u; k < in_f; ++k) {
                        out_row[k] = f32_to_f16(row_f[k]);
                    }
                }
            }
            dst.out_features         = out_f;
            dst.in_features          = in_f;
            dst.source_pol           = (hint_pol == HF_POLICY_KH32_W8A8X2)
                                           ? HF_POLICY_KH32_W8A8X2
                                           : HF_POLICY_KH32_I8PC_FOLD;
            dst.orig_dma_bytes_saved = saved;
            return true;
        }

        if (const StTensorInfo *ti_fp8 = find_info(wkey + ".hf_fp8")) {
            size_t saved = static_cast<size_t>(ti_fp8->nbytes());
            std::vector<float> scale_v;
            if (!read_opt_f32({wkey + ".scale", stem + ".hf_scale"}, scale_v, saved)) {
                if (err_out) *err_out = "Failed reading scale for: " + wkey + ".hf_fp8";
                return false;
            }
            if ((out_f % 32u) != 0u || (in_f % 32u) != 0u ||
                static_cast<size_t>(ti_fp8->nbytes()) < total_el) {
                if (err_out) *err_out = "Invalid HMX FP8 shape/bytes for: " + wkey + ".hf_fp8";
                return false;
            }
            std::vector<float> wf;
            ref_math::unpack_hmx_fp8(ti_fp8->data_ptr, out_f, in_f, wf);
            const bool has_sc = (scale_v.size() >= out_f);
            dst.w_f16.resize(total_el);
            for (uint32_t n = 0u; n < out_f; ++n) {
                const float sc = has_sc ? scale_v[n] : 1.0f;
                const float *src_r = wf.data() + static_cast<size_t>(n) * in_f;
                uint16_t    *dst_r = dst.w_f16.data() + static_cast<size_t>(n) * in_f;
                for (uint32_t k = 0u; k < in_f; ++k) dst_r[k] = f32_to_f16(src_r[k] * sc);
            }
            dst.out_features         = out_f;
            dst.in_features          = in_f;
            dst.source_pol           = HF_POLICY_FFN_FP8_CASCADE;
            dst.orig_dma_bytes_saved = saved;
            return true;
        }

        if (const StTensorInfo *ti_v2 = find_info(wkey + ".hf_vlut2")) {
            size_t saved = static_cast<size_t>(ti_v2->nbytes());
            saved += side_dma_bytes(wkey + ".wsum");
            saved += side_dma_bytes(stem + ".hf_wsum");
            std::vector<float> scale_v, inv_fold_v;
            if (!read_opt_f32({wkey + ".scale", stem + ".hf_scale"}, scale_v, saved) ||
                !read_opt_f32({wkey + ".inv_fold", stem + ".hf_inv_fold"}, inv_fold_v, saved)) {
                if (err_out) *err_out = "Failed reading scale/inv_fold for: " + wkey + ".hf_vlut2";
                return false;
            }
            const StTensorInfo *ti_lut = find_info(wkey + ".lut128");
            if (!ti_lut) ti_lut = find_info(stem + ".hf_lut");
            const int8_t *lut_ptr = nullptr;
            if (ti_lut && ti_lut->nbytes() >= 128u) {
                saved += static_cast<size_t>(ti_lut->nbytes());
                lut_ptr = reinterpret_cast<const int8_t *>(ti_lut->data_ptr);
            }
            if ((out_f % 32u) != 0u || (in_f % 32u) != 0u) {
                if (err_out) *err_out = "Invalid VLUT4 shape for: " + wkey + ".hf_vlut2";
                return false;
            }

            bool two_segs_64 = false;
            const size_t dot_pos = stem.find('.');
            if (dot_pos != std::string::npos) {
                const size_t dot2 = stem.find('.', dot_pos + 1u);
                if (dot2 != std::string::npos) {
                    const std::string ms = stem.substr(dot2 + 1u);
                    const std::string fs = meta_or("hf_mat_flags_" + ms, "");
                    if (!fs.empty()) {
                        const unsigned long fl = std::strtoul(fs.c_str(), nullptr, 0);
                        if ((fl & HF_FLAG_TWO_LVL_64) != 0ul) two_segs_64 = true;
                    }
                    if (meta_or("hf_mat_policy_v2_" + ms, "") == "VLUT4_2L_FREE4_2OP") two_segs_64 = true;
                }
            }
            std::vector<int8_t> wq;
            ref_math::unpack_vlut4_two_level(ti_v2->data_ptr, lut_ptr, out_f, in_f, two_segs_64, wq);
            const bool has_sc   = (scale_v.size() >= out_f);
            const bool has_fold = (inv_fold_v.size() >= in_f);
            dst.w_f16.resize(total_el);
            std::vector<float> row_f(in_f);
            for (uint32_t n = 0u; n < out_f; ++n) {
                const float sc = has_sc ? scale_v[n] : 1.0f;
                const int8_t *wrow = wq.data() + static_cast<size_t>(n) * in_f;
                for (uint32_t k = 0u; k < in_f; ++k) row_f[k] = static_cast<float>(wrow[k]) * sc;
                ref_math::fwht32_inplace(row_f.data(), in_f);
                uint16_t *out_row = dst.w_f16.data() + static_cast<size_t>(n) * in_f;
                for (uint32_t k = 0u; k < in_f; ++k) {
                    out_row[k] = f32_to_f16(has_fold ? (row_f[k] * inv_fold_v[k]) : row_f[k]);
                }
            }
            dst.out_features         = out_f;
            dst.in_features          = in_f;
            dst.source_pol           = HF_POLICY_VLUT4_2L_G16;
            dst.orig_dma_bytes_saved = saved;
            return true;
        }

        {
            const StTensorInfo *ti_nf4 = find_info(wkey + ".hf_nf4");
            if (!ti_nf4) ti_nf4 = find_info(wkey + ".hf_vlut1");
            if (!ti_nf4) ti_nf4 = find_info(wkey + ".hf_vlut4");
            if (!ti_nf4) ti_nf4 = find_info(wkey + ".hf_vlut");
            if (ti_nf4) {
                size_t saved = static_cast<size_t>(ti_nf4->nbytes());
                saved += side_dma_bytes(wkey + ".wsum");
                saved += side_dma_bytes(stem + ".hf_wsum");
                std::vector<float> scale_v, inv_fold_v;
                if (!read_opt_f32({wkey + ".scale", stem + ".hf_scale"}, scale_v, saved) ||
                    !read_opt_f32({wkey + ".inv_fold", stem + ".hf_inv_fold"}, inv_fold_v, saved)) {
                    if (err_out) *err_out = "Failed reading scale/inv_fold for NF4: " + wkey;
                    return false;
                }
                const StTensorInfo *ti_lut = find_info(wkey + ".lut16");
                if (!ti_lut) ti_lut = find_info(wkey + ".cb16");
                if (!ti_lut) ti_lut = find_info(wkey + ".nf4_cb16");
                if (!ti_lut) ti_lut = find_info(stem + ".hf_lut");
                const int8_t *lut_ptr = nullptr;
                if (ti_lut && ti_lut->nbytes() >= 16u) {
                    saved += static_cast<size_t>(ti_lut->nbytes());
                    lut_ptr = reinterpret_cast<const int8_t *>(ti_lut->data_ptr);
                }
                const size_t need_512b = (static_cast<size_t>(out_f) / 32u) * (static_cast<size_t>(in_f) / 32u) * 512u;
                if ((out_f % 32u) != 0u || (in_f % 32u) != 0u || static_cast<size_t>(ti_nf4->nbytes()) < need_512b) {
                    if (err_out) *err_out = "Invalid NF4_VLUT32 512B/tile shape for: " + wkey;
                    return false;
                }
                std::vector<int8_t> wq;
                ref_math::unpack_vlut4_single(ti_nf4->data_ptr, lut_ptr, out_f, in_f, wq);
                const bool has_sc   = (scale_v.size() >= out_f);
                const bool has_fold = (inv_fold_v.size() >= in_f);
                dst.w_f16.resize(total_el);
                std::vector<float> row_f(in_f);
                for (uint32_t n = 0u; n < out_f; ++n) {
                    const float sc = has_sc ? scale_v[n] : 1.0f;
                    const int8_t *wrow = wq.data() + static_cast<size_t>(n) * in_f;
                    for (uint32_t k = 0u; k < in_f; ++k) row_f[k] = static_cast<float>(wrow[k]) * sc;
                    ref_math::fwht32_inplace(row_f.data(), in_f);
                    uint16_t *out_row = dst.w_f16.data() + static_cast<size_t>(n) * in_f;
                    for (uint32_t k = 0u; k < in_f; ++k) {
                        out_row[k] = f32_to_f16(has_fold ? (row_f[k] * inv_fold_v[k]) : row_f[k]);
                    }
                }
                dst.out_features         = out_f;
                dst.in_features          = in_f;
                dst.source_pol           = HF_POLICY_NF4_VLUT32;
                dst.orig_dma_bytes_saved = saved;
                return true;
            }
        }

        {
            const StTensorInfo *ti_m8 = find_info(wkey + ".hf_m8");
            if (!ti_m8) ti_m8 = find_info(wkey + ".hf_mulscale_m8");
            if (ti_m8) {
                size_t saved = static_cast<size_t>(ti_m8->nbytes());
                saved += side_dma_bytes(wkey + ".wsum");
                saved += side_dma_bytes(stem + ".hf_wsum");
                std::vector<float> scale_v, inv_fold_v;
                if (!read_opt_f32({wkey + ".scale", stem + ".hf_scale"}, scale_v, saved) ||
                    !read_opt_f32({wkey + ".inv_fold", stem + ".hf_inv_fold"}, inv_fold_v, saved)) {
                    if (err_out) *err_out = "Failed reading scale/inv_fold for MULSCALE_M8: " + wkey;
                    return false;
                }
                const StTensorInfo *ti_lut = find_info(wkey + ".lut16");
                if (!ti_lut) ti_lut = find_info(wkey + ".cb16");
                if (!ti_lut) ti_lut = find_info(wkey + ".nf4_cb16");
                if (!ti_lut) ti_lut = find_info(stem + ".hf_lut");
                const int8_t *lut_ptr = nullptr;
                if (ti_lut && ti_lut->nbytes() >= 16u) {
                    saved += static_cast<size_t>(ti_lut->nbytes());
                    lut_ptr = reinterpret_cast<const int8_t *>(ti_lut->data_ptr);
                }
                const size_t need_544b = (static_cast<size_t>(out_f) / 32u) * (static_cast<size_t>(in_f) / 32u) * 544u;
                if ((out_f % 32u) != 0u || (in_f % 128u) != 0u || static_cast<size_t>(ti_m8->nbytes()) < need_544b) {
                    if (err_out) *err_out = "Invalid MULSCALE_M8 544B/tile shape for: " + wkey;
                    return false;
                }
                std::vector<int8_t> wq;
                ref_math::unpack_mulscale_m8(ti_m8->data_ptr, lut_ptr, out_f, in_f, wq);
                const bool has_sc   = (scale_v.size() >= out_f);
                const bool has_fold = (inv_fold_v.size() >= in_f);
                dst.w_f16.resize(total_el);
                std::vector<float> row_f(in_f);
                for (uint32_t n = 0u; n < out_f; ++n) {
                    const float sc = has_sc ? scale_v[n] : 1.0f;
                    const int8_t *wrow = wq.data() + static_cast<size_t>(n) * in_f;
                    for (uint32_t k = 0u; k < in_f; ++k) row_f[k] = static_cast<float>(wrow[k]) * sc;
                    ref_math::fwht32_inplace(row_f.data(), in_f);
                    uint16_t *out_row = dst.w_f16.data() + static_cast<size_t>(n) * in_f;
                    for (uint32_t k = 0u; k < in_f; ++k) {
                        out_row[k] = f32_to_f16(has_fold ? (row_f[k] * inv_fold_v[k]) : row_f[k]);
                    }
                }
                dst.out_features         = out_f;
                dst.in_features          = in_f;
                dst.source_pol           = HF_POLICY_MULSCALE_M8_G32;
                dst.orig_dma_bytes_saved = saved;
                return true;
            }
        }

        if (const StTensorInfo *ti_raw = find_info(wkey)) {
            if (ti_raw->numel() < total_el) {
                if (err_out) *err_out = "Raw weight tensor too small: " + wkey;
                return false;
            }
            dst.w_f16.resize(total_el);
            if (ti_raw->dtype == StDtype::F16) {
                std::memcpy(dst.w_f16.data(), ti_raw->data_ptr, total_el * sizeof(uint16_t));
            } else if (ti_raw->dtype == StDtype::BF16) {
                const uint16_t *src = reinterpret_cast<const uint16_t *>(ti_raw->data_ptr);
                for (size_t i = 0u; i < total_el; ++i) dst.w_f16[i] = f32_to_f16(bf16_to_f32(src[i]));
            } else if (ti_raw->dtype == StDtype::F32) {
                const float *src = reinterpret_cast<const float *>(ti_raw->data_ptr);
                for (size_t i = 0u; i < total_el; ++i) dst.w_f16[i] = f32_to_f16(src[i]);
            } else {
                if (err_out) *err_out = "Unsupported raw dtype for host FP16 load: " + wkey;
                return false;
            }
            dst.out_features         = out_f;
            dst.in_features          = in_f;
            dst.source_pol           = (ti_raw->dtype == StDtype::F32) ? HF_POLICY_FP32_EXACT : HF_POLICY_SAFE_FP16;
            dst.orig_dma_bytes_saved = static_cast<size_t>(ti_raw->nbytes());
            return true;
        }

        if (err_out) *err_out = "Missing matrix payload for host FP16 stem: " + stem;
        return false;
    }

    const MappedTensor *map_raw_to_dma(HfHeteroBackend &backend, const std::string &name,
                                       bool convert_to_f32 = false) {
        auto mit = mapped_tensors_.find(name);
        if (mit != mapped_tensors_.end()) return &mit->second;

        const StTensorInfo *ti = find_info(name);
        if (!ti) return nullptr;

        MappedTensor mt{};
        mt.name  = name;
        mt.shape = ti->shape;
        if (convert_to_f32 && ti->dtype != StDtype::F32) {
            std::vector<float> tmp;
            if (!read_f32(name, tmp)) return nullptr;
            mt.dtype = StDtype::F32;
            if (!mt.buf.alloc(backend, tmp.size() * sizeof(float))) return nullptr;
            std::memcpy(mt.buf.ptr(), tmp.data(), tmp.size() * sizeof(float));
        } else {
            mt.dtype = ti->dtype;
            if (!mt.buf.alloc(backend, static_cast<size_t>(ti->nbytes()))) return nullptr;
            std::memcpy(mt.buf.ptr(), ti->data_ptr, static_cast<size_t>(ti->nbytes()));
        }
        mt.buf.sync_to_device();
        auto res = mapped_tensors_.emplace(name, std::move(mt));
        return &res.first->second;
    }

    bool load_matrix_bundle_ex(HfHeteroBackend &backend, const std::string &stem,
                               uint32_t out_f, uint32_t in_f,
                               hf_policy_fmt_t default_pol,
                               HeteroMatrixBundle &dst,
                               std::string *err_out = nullptr,
                               bool allow_cr_host_cpu = true) {
        dst = HeteroMatrixBundle{};
        dst.out_features = out_f;
        dst.in_features  = in_f;
        dst.default_pol  = default_pol;

        if (allow_cr_host_cpu && cr_host_cpu_ && is_context_refiner_stem(stem)) {
            if (!load_matrix_host_fp16(stem, out_f, in_f, default_pol, dst.host_f16, err_out)) {
                return false;
            }
            dst.host_cpu_only = true;
            dst.default_pol   = dst.host_f16.source_pol;
            host_offload_saved_dma_bytes_ += dst.host_f16.orig_dma_bytes_saved;
            return true;
        }

        auto copy_into = [&](const std::string &tname, HfDmaBuffer &buf, bool required) -> bool {
            const StTensorInfo *ti = find_info(tname);
            if (!ti) {
                if (required && err_out) *err_out = "Missing tensor: " + tname;
                return !required;
            }
            if (!buf.alloc(backend, static_cast<size_t>(ti->nbytes()))) {
                if (err_out) *err_out = "DMA alloc failed for: " + tname;
                return false;
            }
            std::memcpy(buf.ptr(), ti->data_ptr, static_cast<size_t>(ti->nbytes()));
            buf.sync_to_device();
            return true;
        };

        auto copy_first_of = [&](const std::vector<std::string> &cands, HfDmaBuffer &buf,
                                 bool required, std::string *matched_out = nullptr) -> bool {
            for (const auto &c : cands) {
                if (has(c)) {
                    if (matched_out) *matched_out = c;
                    return copy_into(c, buf, true);
                }
            }
            if (required && err_out) *err_out = "Missing matrix payload for stem: " + stem;
            return !required;
        };

        const std::string wkey = stem + ".weight";
        std::string matched_w;
        const std::vector<std::string> primary_cands = {
            wkey + ".hf_nf4_2l",
            wkey + ".hf_free128_g32",
            wkey + ".hf_free128_g16",
            wkey + ".hf_free128_g8",
            wkey + ".hf_ms8_g32",
            wkey + ".hf_ms8_g16",
            wkey + ".hf_ms4_g8",
            wkey + ".hf_dualu8",
            wkey + ".hf_nf4",
            wkey + ".hf_vlut1",
            wkey + ".hf_vlut4",
            wkey + ".hf_vlut",
            wkey + ".hf_i8",
            wkey + ".hf_m8",
            wkey + ".hf_mulscale_m8",
            wkey + ".hf_vlut2",
            wkey + ".hf_q4_2x",
            wkey + ".hf_fp8",
            wkey + ".hf_f16",
            wkey,
        };
        if (!copy_first_of(primary_cands, dst.w, true, &matched_w)) return false;
        const StTensorInfo *ti_primary = find_info(matched_w);
        const size_t primary_nbytes = ti_primary ? static_cast<size_t>(ti_primary->nbytes()) : 0u;

        auto probe_optional_npb2_tail = [&](uint32_t fmt_id, size_t body_bytes,
                                            bool promote_to_protob) -> bool {
            if (!ti_primary || primary_nbytes < body_bytes + 4u) return true;
            uint32_t tail_magic = 0u;
            std::memcpy(&tail_magic, ti_primary->data_ptr + body_bytes, 4u);
            if (tail_magic != HF_NF4_PROTOB_MAGIC) return true;
            hf_nf4_2l_protob_tail_t tail{};
            if (!hf_ext_nf4_2l_read_protob_tail(ti_primary->data_ptr, fmt_id, out_f, in_f,
                                                static_cast<uint32_t>(primary_nbytes), &tail)) {
                if (err_out) *err_out = "Invalid/corrupt NPB2 Proto-B tail for: " + matched_w;
                return false;
            }
            dst.has_npb2_tail   = true;
            dst.npb2_khot       = tail.k_hot;
            dst.npb2_flags      = tail.flags;
            dst.npb2_body_bytes = tail.body_bytes;
            if (promote_to_protob) dst.ext_weight_fmt = HF_FMT_NF4_2L_PROTOB;
            return true;
        };

        if (matched_w == wkey + ".hf_nf4_2l") {
            if ((out_f % 32u) != 0u || (in_f % 128u) != 0u) {
                if (err_out) *err_out = "Invalid .hf_nf4_2l dims (require N%32==0, K%128==0): " + matched_w;
                return false;
            }
            const size_t body = hf_ext_nf4_2l_body_bytes(out_f, in_f);
            if (primary_nbytes < body) {
                if (err_out) *err_out = "Truncated .hf_nf4_2l Split-Plane (2176B/4kt) payload: " + matched_w;
                return false;
            }
            dst.default_pol    = HF_POLICY_VLUT4_2L_G16;
            dst.ext_weight_fmt = HF_FMT_NF4_2L_KH32;
            dst.ext_group_size = HF_NF4_2L_FINE_GROUP_K;
            if (!probe_optional_npb2_tail(HF_FMT_NF4_2L_KH32, body, true)) {
                return false;
            }
        } else if (matched_w == wkey + ".hf_free128_g32" ||
                   matched_w == wkey + ".hf_free128_g16" ||
                   matched_w == wkey + ".hf_free128_g8") {
            const uint32_t fmt_id = (matched_w == wkey + ".hf_free128_g32")
                                        ? HF_FMT_HWDEC_FREE128_G32
                                        : ((matched_w == wkey + ".hf_free128_g16")
                                               ? HF_FMT_HWDEC_FREE128_G16
                                               : HF_FMT_HWDEC_FREE128_G8);
            if ((out_f % 32u) != 0u || (in_f % 128u) != 0u) {
                if (err_out) *err_out = "Invalid .hf_free128 dims (require N%32==0, K%128==0): " + matched_w;
                return false;
            }
            const size_t body = hf_ext_hwdec_dualplane_body_bytes(fmt_id, out_f, in_f);
            if (primary_nbytes < body) {
                if (err_out) *err_out = "Truncated .hf_free128 payload: " + matched_w;
                return false;
            }
            dst.default_pol    = HF_POLICY_VLUT4_2L_G16;
            dst.ext_weight_fmt = fmt_id;
            dst.ext_group_size = hf_ext_hwdec_group_size(fmt_id);
            if (!probe_optional_npb2_tail(fmt_id, body, false)) {
                return false;
            }
        } else if (matched_w == wkey + ".hf_ms8_g32" ||
                   matched_w == wkey + ".hf_ms8_g16" ||
                   matched_w == wkey + ".hf_ms4_g8") {
            const uint32_t fmt_id = (matched_w == wkey + ".hf_ms8_g32")
                                        ? HF_FMT_HWDEC_MULSCALE8_G32
                                        : ((matched_w == wkey + ".hf_ms8_g16")
                                               ? HF_FMT_HWDEC_MULSCALE8_G16
                                               : HF_FMT_HWDEC_MULSCALE4_G8);
            if ((out_f % 32u) != 0u || (in_f % 128u) != 0u) {
                if (err_out) *err_out = "Invalid .hf_ms* dims (require N%32==0, K%128==0): " + matched_w;
                return false;
            }
            const size_t body = hf_ext_hwdec_dualplane_body_bytes(fmt_id, out_f, in_f);
            if (primary_nbytes < body) {
                if (err_out) *err_out = "Truncated .hf_ms* payload: " + matched_w;
                return false;
            }
            dst.default_pol    = HF_POLICY_MULSCALE_M8_G32;
            dst.ext_weight_fmt = fmt_id;
            dst.ext_group_size = hf_ext_hwdec_group_size(fmt_id);
            if (!probe_optional_npb2_tail(fmt_id, body, false)) {
                return false;
            }
        } else if (matched_w == wkey + ".hf_dualu8") {
            if ((out_f % 32u) != 0u || (in_f % 128u) != 0u) {
                if (err_out) *err_out = "Invalid .hf_dualu8 dims (require N%32==0, K%128==0): " + matched_w;
                return false;
            }
            const size_t min_1k = hf_ext_a3_dualu8_w_bytes(HF_A3_OP_3A2_ADAPT_2B, out_f, in_f);
            const size_t min_2k = hf_ext_a3_dualu8_w_bytes(HF_A3_OP_3A1_CVT_2X1, out_f, in_f);
            if (primary_nbytes < min_1k) {
                if (err_out) *err_out = "Truncated .hf_dualu8 weight payload: " + matched_w;
                return false;
            }
            dst.default_pol           = HF_POLICY_KH32_W8A8X2;
            dst.ext_weight_fmt        = HF_FMT_HWDEC_DUALU8_CVT2X1;
            dst.dualu8_bytes_per_tile = (primary_nbytes >= min_2k) ? 2048u : 1024u;
            std::string matched_dmeta;
            if (!copy_first_of({wkey + ".dualu8_meta", stem + ".hf_dualu8_meta",
                                wkey + ".vh", stem + ".hf_vh"},
                               dst.dualu8_meta, false, &matched_dmeta)) {
                return false;
            }
            if (!matched_dmeta.empty()) {
                const StTensorInfo *ti_dm = find_info(matched_dmeta);
                if (ti_dm && ti_dm->nbytes() >= 4u) {
                    uint32_t m32 = 0u;
                    std::memcpy(&m32, ti_dm->data_ptr, 4u);
                    if (m32 == HF_A3_ABI_MAGIC) {
                        if (ti_dm->nbytes() < sizeof(hf_a3_dualu8_meta_t)) {
                            if (err_out) *err_out = "Truncated A3U8 dualu8_meta header: " + matched_dmeta;
                            return false;
                        }
                        hf_a3_dualu8_meta_t hdr{};
                        std::memcpy(&hdr, ti_dm->data_ptr, sizeof(hdr));
                        if (hdr.version != HF_A3_ABI_VERSION || hdr.a3_op > HF_A3_OP_3B2_W16A16_4B) {
                            if (err_out) *err_out = "Invalid A3U8 dualu8_meta op/version: " + matched_dmeta;
                            return false;
                        }
                    }
                }
            }
        } else if (matched_w == wkey + ".hf_nf4" ||
                   matched_w == wkey + ".hf_vlut1" ||
                   matched_w == wkey + ".hf_vlut4" ||
                   matched_w == wkey + ".hf_vlut") {
            dst.default_pol = HF_POLICY_NF4_VLUT32;
        } else if (matched_w == wkey + ".hf_f16") {
            dst.default_pol = HF_POLICY_SAFE_FP16;
        } else if (matched_w == wkey + ".hf_fp8") {
            dst.default_pol = HF_POLICY_FFN_FP8_CASCADE;
        } else if (matched_w == wkey + ".hf_m8" ||
                   matched_w == wkey + ".hf_mulscale_m8") {
            dst.default_pol = HF_POLICY_MULSCALE_M8_G32;
        } else if (matched_w == wkey + ".hf_vlut2") {
            dst.default_pol = HF_POLICY_VLUT4_2L_G16;
        } else if (matched_w == wkey + ".hf_q4_2x") {
            if ((out_f % 64u) != 0u || (in_f % 32u) != 0u) {
                if (err_out) *err_out = "Invalid .hf_q4_2x dims (require N%64==0, K%32==0): " + matched_w;
                return false;
            }
            const size_t min_q4 = hf_ext_a1_weightn_2x_bytes(out_f, in_f);
            if (primary_nbytes < min_q4) {
                if (err_out) *err_out = "Truncated .hf_q4_2x payload: " + matched_w;
                return false;
            }
            dst.default_pol = HF_POLICY_HMX_INT4_2X;

            if (ti_primary && primary_nbytes >= 128u) {
                uint32_t m32 = 0u;
                std::memcpy(&m32, ti_primary->data_ptr, 4u);
                if (m32 == 0x4E345748u ) {
                    uint32_t seg_k = 0u, nseg = 0u;
                    std::memcpy(&seg_k, ti_primary->data_ptr + 20u, 4u);
                    std::memcpy(&nseg,  ti_primary->data_ptr + 24u, 4u);
                    if (seg_k > 0u && nseg > 0u && seg_k * nseg == in_f) {
                        dst.a1_seg_k       = seg_k;
                        dst.a1_nseg        = nseg;
                        dst.ext_group_size = seg_k;
                    }
                    dst.ext_weight_fmt = HF_FMT_HWDEC_WEIGHTN_2X_2L;
                }
            }

            std::string m_vh, m_sf16, m_weff;
            if (!copy_first_of({wkey + ".vh",       stem + ".hf_vh"},       dst.vh,       false, &m_vh))   return false;
            if (!copy_first_of({wkey + ".seg_sf16", stem + ".hf_seg_sf16"}, dst.seg_sf16, false, &m_sf16)) return false;
            if (!copy_first_of({wkey + ".weff_sum", stem + ".hf_weff_sum"}, dst.weff_sum, false, &m_weff)) return false;

            if (!m_vh.empty() || !m_sf16.empty() || !m_weff.empty()) {
                if ((in_f % 128u) != 0u) {
                    if (err_out) *err_out = "A1 two-level .hf_q4_2x requires K%128==0: " + matched_w;
                    return false;
                }
                const uint32_t npairs = out_f / 64u;
                uint32_t nseg_vh = 0u, nseg_sf = 0u;
                if (!m_vh.empty()) {
                    const StTensorInfo *ti_vh = find_info(m_vh);
                    const size_t unit_b = static_cast<size_t>(npairs) * 1024u;
                    if (!ti_vh || unit_b == 0u || ti_vh->nbytes() == 0u || (ti_vh->nbytes() % unit_b) != 0u) {
                        if (err_out) *err_out = "Invalid A1 .vh byte size for: " + m_vh;
                        return false;
                    }
                    nseg_vh = static_cast<uint32_t>(ti_vh->nbytes() / unit_b);
                }
                if (!m_sf16.empty()) {
                    const StTensorInfo *ti_sf = find_info(m_sf16);
                    const size_t unit_b = static_cast<size_t>(npairs) * 64u * sizeof(uint16_t);
                    if (!ti_sf || unit_b == 0u || ti_sf->nbytes() == 0u || (ti_sf->nbytes() % unit_b) != 0u) {
                        if (err_out) *err_out = "Invalid A1 .seg_sf16 byte size for: " + m_sf16;
                        return false;
                    }
                    nseg_sf = static_cast<uint32_t>(ti_sf->nbytes() / unit_b);
                }
                if (nseg_vh > 0u && nseg_sf > 0u && nseg_vh != nseg_sf) {
                    if (err_out) *err_out = "A1 .vh vs .seg_sf16 nseg mismatch for: " + matched_w;
                    return false;
                }
                const uint32_t nseg = (nseg_vh > 0u) ? nseg_vh : nseg_sf;
                if (nseg > 0u) {
                    if ((in_f % nseg) != 0u || ((in_f / nseg) % 32u) != 0u) {
                        if (err_out) *err_out = "A1 two-level seg_k = K/nseg must be multiple of 32: " + matched_w;
                        return false;
                    }
                    dst.a1_nseg        = nseg;
                    dst.a1_seg_k       = in_f / nseg;
                    dst.ext_group_size = dst.a1_seg_k;
                }
                if (!m_weff.empty()) {
                    const StTensorInfo *ti_we = find_info(m_weff);
                    if (!ti_we || ti_we->nbytes() < static_cast<size_t>(out_f) * sizeof(float)) {
                        if (err_out) *err_out = "Truncated A1 .weff_sum FP32[N] for: " + m_weff;
                        return false;
                    }
                }
                dst.ext_weight_fmt = HF_FMT_HWDEC_WEIGHTN_2X_2L;
            }
        } else if (matched_w == wkey + ".hf_i8" &&
                   dst.default_pol != HF_POLICY_KH32_W8A8X2) {
            dst.default_pol = HF_POLICY_KH32_I8PC_FOLD;
        }

        if (!copy_first_of({wkey + ".scale",    stem + ".hf_scale"},    dst.scale,    false)) return false;
        if (!copy_first_of({wkey + ".wsum",     stem + ".hf_wsum"},     dst.wsum,     false)) return false;
        std::string matched_lut;
        if (!copy_first_of({wkey + ".lut256",   wkey + ".lut128", wkey + ".lut16", wkey + ".scalelut16",
                            wkey + ".cb16",     wkey + ".nf4_cb16", stem + ".hf_lut"},
                           dst.lut, false, &matched_lut)) {
            return false;
        }
        if (!matched_lut.empty() &&
            (hf_ext_is_hwdec_free128_fmt(dst.ext_weight_fmt) ||
             dst.ext_weight_fmt == HF_FMT_NF4_2L_KH32 ||
             dst.ext_weight_fmt == HF_FMT_NF4_2L_PROTOB)) {
            const StTensorInfo *ti_lut = find_info(matched_lut);
            if (!ti_lut || ti_lut->nbytes() < 128u) {
                if (err_out) *err_out = "Truncated .lut128 codebook (need >= 128 B): " + matched_lut;
                return false;
            }
        }
        if (!copy_first_of({wkey + ".inv_fold", stem + ".hf_inv_fold"}, dst.inv_fold, false)) return false;

        {
            const std::vector<std::string> hot_cands = {
                stem + ".hot_fp16",
                wkey + ".hot_fp16",
                stem + ".hot_fp16.hf_f16",
                wkey + ".hf_hot_f16",
            };
            const StTensorInfo *ti_hot = nullptr;
            std::string hot_name;
            for (const auto &hc : hot_cands) {
                if (const StTensorInfo *cand = find_info(hc)) {
                    ti_hot = cand;
                    hot_name = hc;
                    break;
                }
            }
            if (ti_hot && ti_hot->nbytes() > 0u && out_f > 0u && (out_f % 32u) == 0u) {
                const size_t hbytes = static_cast<size_t>(ti_hot->nbytes());
                const size_t row_b  = static_cast<size_t>(out_f) * sizeof(uint16_t);
                uint32_t khot = (hbytes % row_b == 0u) ? static_cast<uint32_t>(hbytes / row_b) : 0u;
                const std::string meta_khot = meta_or("w2_sparse_norm_khot", meta_or("hf_w2_sparse_norm_khot", ""));
                if (khot == 0u && !meta_khot.empty()) {
                    khot = static_cast<uint32_t>(std::strtoul(meta_khot.c_str(), nullptr, 10));
                }
                if (khot >= 64u && (khot % 64u) == 0u && khot <= 256u && khot <= in_f &&
                    hbytes == static_cast<size_t>(out_f) * static_cast<size_t>(khot) * sizeof(uint16_t)) {
                    if (!dst.hot_fp16.alloc(backend, hbytes)) {
                        if (err_out) *err_out = "DMA alloc failed for hot_fp16: " + hot_name;
                        return false;
                    }
                    const std::string hlay = meta_or("w2_sparse_norm_hot_layout", meta_or("hf_w2_hot_layout", ""));
                    const bool explicit_hmx = (hlay == "hmx" || hlay == "hmx_f16" || hlay == "hmx_weight_hf" ||
                                               hlay == "weight_hf" || ti_hot->dtype == StDtype::U8 ||
                                               hot_name.find(".hf_") != std::string::npos);
                    const bool is_2d_f16 = (!explicit_hmx) && (ti_hot->dtype == StDtype::F16) && (ti_hot->shape.size() == 2u);
                    if (is_2d_f16 &&
                        static_cast<uint64_t>(ti_hot->shape[0]) == static_cast<uint64_t>(out_f) &&
                        static_cast<uint64_t>(ti_hot->shape[1]) == static_cast<uint64_t>(khot)) {
                        pack_hmx_fp16_raw_u16(reinterpret_cast<const uint16_t *>(ti_hot->data_ptr),
                                              out_f, khot, false,
                                              static_cast<uint16_t *>(dst.hot_fp16.ptr()));
                    } else if (is_2d_f16 &&
                               static_cast<uint64_t>(ti_hot->shape[0]) == static_cast<uint64_t>(khot) &&
                               static_cast<uint64_t>(ti_hot->shape[1]) == static_cast<uint64_t>(out_f)) {
                        pack_hmx_fp16_raw_u16(reinterpret_cast<const uint16_t *>(ti_hot->data_ptr),
                                              out_f, khot, true,
                                              static_cast<uint16_t *>(dst.hot_fp16.ptr()));
                    } else {
                        std::memcpy(dst.hot_fp16.ptr(), ti_hot->data_ptr, hbytes);
                    }
                    dst.hot_fp16.sync_to_device();
                    dst.sparse_norm_khot = khot;
                    dst.sparse_norm_mode = 2u;

                    const std::vector<std::string> hmeta_cands = {
                        stem + ".hot_meta",
                        wkey + ".hot_meta",
                        stem + ".hot_cols",
                        wkey + ".hot_cols",
                        stem + ".hot_idx",
                    };
                    const StTensorInfo *ti_hm = nullptr;
                    for (const auto &hmc : hmeta_cands) {
                        if (const StTensorInfo *cand = find_info(hmc)) {
                            ti_hm = cand;
                            break;
                        }
                    }
                    if (ti_hm && ti_hm->nbytes() > 0u) {
                        std::vector<uint16_t> hcols;
                        bool explicit_contig = false;
                        bool parsed_hm = false;
                        const size_t hm_bytes = static_cast<size_t>(ti_hm->nbytes());
                        if (hm_bytes >= 24u) {
                            uint32_t hdr[6] = {};
                            std::memcpy(hdr, ti_hm->data_ptr, 24u);
                            if (hdr[0] == 0x4D544F48u) {
                                const uint32_t hm_mode = hdr[2];
                                const uint32_t hm_khot = hdr[3];
                                if (hm_khot != khot) {
                                    if (err_out) *err_out = "hot_meta khot mismatch for: " + hot_name;
                                    return false;
                                }
                                parsed_hm = true;
                                if (hm_mode >= 2u) {
                                    explicit_contig = true;
                                } else if (hm_bytes >= 24u + static_cast<size_t>(khot) * sizeof(uint16_t)) {
                                    hcols.resize(khot);
                                    std::memcpy(hcols.data(), ti_hm->data_ptr + 24u,
                                                static_cast<size_t>(khot) * sizeof(uint16_t));
                                } else {
                                    if (err_out) *err_out = "Truncated hot_meta index payload for: " + hot_name;
                                    return false;
                                }
                            }
                        }
                        if (!parsed_hm) {
                            if ((ti_hm->dtype == StDtype::U16 || ti_hm->dtype == StDtype::I16) &&
                                hm_bytes >= static_cast<size_t>(khot) * sizeof(uint16_t)) {
                                hcols.resize(khot);
                                std::memcpy(hcols.data(), ti_hm->data_ptr,
                                            static_cast<size_t>(khot) * sizeof(uint16_t));
                                parsed_hm = true;
                            } else if ((ti_hm->dtype == StDtype::U32 || ti_hm->dtype == StDtype::I32) &&
                                       hm_bytes >= static_cast<size_t>(khot) * sizeof(uint32_t)) {
                                hcols.resize(khot);
                                const uint32_t *src32 = reinterpret_cast<const uint32_t *>(ti_hm->data_ptr);
                                for (uint32_t j = 0u; j < khot; ++j) {
                                    if (src32[j] >= in_f) {
                                        if (err_out) *err_out = "hot_meta index out of range for: " + hot_name;
                                        return false;
                                    }
                                    hcols[j] = static_cast<uint16_t>(src32[j]);
                                }
                                parsed_hm = true;
                            }
                        }
                        if (parsed_hm && !explicit_contig && hcols.size() == khot) {
                            bool is_contig_tail = true;
                            for (uint32_t j = 0u; j < khot; ++j) {
                                if (hcols[j] >= in_f) {
                                    if (err_out) *err_out = "hot_meta column index out of range for: " + hot_name;
                                    return false;
                                }
                                if (hcols[j] != static_cast<uint16_t>(in_f - khot + j)) {
                                    is_contig_tail = false;
                                }
                            }
                            if (is_contig_tail) {
                                dst.sparse_norm_mode = 2u;
                            } else {
                                if (!dst.hot_meta.alloc(backend, static_cast<size_t>(khot) * sizeof(uint16_t))) {
                                    if (err_out) *err_out = "DMA alloc failed for hot_meta: " + hot_name;
                                    return false;
                                }
                                std::memcpy(dst.hot_meta.ptr(), hcols.data(),
                                            static_cast<size_t>(khot) * sizeof(uint16_t));
                                dst.hot_meta.sync_to_device();
                                dst.sparse_norm_mode = 0u;
                            }
                        }
                    }
                } else {
                    if (err_out) *err_out = "Invalid hot_fp16 shape/khot for: " + hot_name;
                    return false;
                }
            }
        }

        const std::string s0_cand = has(stem + ".s0.weight") ? (stem + ".s0.weight")
                                  : ((matched_w != wkey + ".hf_f16" && has(wkey + ".hf_f16")) ? (wkey + ".hf_f16") : "");
        if (!s0_cand.empty()) {
            dst.has_step0_shadow = true;
            dst.step0_pol = parse_policy_name(meta_or("hf_step0_shadow_policy", "SAFE_FP16"));
            if (!copy_into(s0_cand, dst.s0_w, true) ||
                !copy_into(stem + ".s0.hf_scale", dst.s0_scale, false) ||
                !copy_into(stem + ".s0.hf_wsum", dst.s0_wsum, false) ||
                !copy_into(stem + ".s0.hf_lut", dst.s0_lut, false) ||
                !copy_into(stem + ".s0.hf_inv_fold", dst.s0_inv_fold, false)) {
                return false;
            }
        }
        return true;
    }

    bool load_matrix_bundle(HfHeteroBackend &backend, const std::string &stem,
                            uint32_t out_f, uint32_t in_f,
                            hf_policy_fmt_t default_pol,
                            HeteroMatrixBundle &dst,
                            std::string *err_out = nullptr) {
        return load_matrix_bundle_ex(backend, stem, out_f, in_f, default_pol, dst, err_out,
                                     false);
    }

    size_t total_mapped_dma_bytes() const {
        size_t s = 0u;
        for (const auto &kv : mapped_tensors_) s += kv.second.buf.size();
        return s;
    }

    size_t total_host_offload_saved_dma_bytes() const {
        return host_offload_saved_dma_bytes_;
    }

private:
    struct ShardRef {
        const SafetensorsFile *file = nullptr;
        const StTensorInfo    *info = nullptr;
    };

    bool                                          cr_host_cpu_ = default_cr_host_cpu();
    size_t                                        host_offload_saved_dma_bytes_ = 0u;
    std::vector<std::unique_ptr<SafetensorsFile>> shards_;
    std::unordered_map<std::string, ShardRef>     index_;
    std::unordered_map<std::string, std::string>  merged_meta_;
    std::unordered_map<std::string, MappedTensor> mapped_tensors_;
};

}

#endif
