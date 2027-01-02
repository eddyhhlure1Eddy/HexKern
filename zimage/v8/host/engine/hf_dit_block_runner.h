#ifndef HF_DIT_BLOCK_RUNNER_H
#define HF_DIT_BLOCK_RUNNER_H

#include "hf_engine_abi_ext.h"
#include "hf_hetero_dispatch.h"
#include "hf_model_loader.h"
#include "hf_reconcile.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace hf {

struct DitBlockRunStats {
    double   total_ms        = 0.0;
    double   qkv_ms          = 0.0;
    double   attn_ms         = 0.0;
    double   out_ms          = 0.0;
    double   ffn_ms          = 0.0;
    double   w1_ms           = 0.0;
    double   w3_ms           = 0.0;
    double   sw_ms           = 0.0;
    double   w2_ms           = 0.0;
    uint32_t route_qkv       = 0u;
    uint32_t route_attn      = 0u;
    uint32_t route_out       = 0u;
    uint32_t route_w1        = 0u;
    uint32_t route_w3        = 0u;
    uint32_t route_w2        = 0u;
    uint32_t attn_redo       = 0u;
    uint32_t dsp_mhz_x10     = 0u;
    uint32_t hmx_mhz_x10     = 0u;
    uint32_t two_lvl_64_mask = 0u;
    uint32_t shadow_switches = 0u;
    int      step_idx        = 0;
    std::string pol_qkv;
    std::string pol_out;
    std::string pol_w1;
    std::string pol_w3;
    std::string pol_w2;
};

struct HfDitWorkspace {
    HfDmaBuffer       d_act;
    HfDmaBuffer       d_out;
    HfDmaBuffer       d_big0;
    HfDmaBuffer       d_big1;
    uint32_t          cap_M     = 0u;
    HfFastRpcBackend *bound_bk  = nullptr;

    bool ensure(HfFastRpcBackend &bk, uint32_t M, uint32_t dim = 3840u, uint32_t ffn_h = 10240u) {
        if (bound_bk == &bk && cap_M >= M && d_act.valid() && d_out.valid() && d_big0.valid() && d_big1.valid()) {
            return true;
        }
        release();
        const size_t sz_md   = static_cast<size_t>(M) * dim * sizeof(float);
        const size_t sz_qkv  = static_cast<size_t>(M) * (3u * dim) * sizeof(float);
        const size_t sz_ffn  = static_cast<size_t>(M) * ffn_h * sizeof(float);
        const size_t sz_qkvo = 4u * ((static_cast<size_t>(M) * dim * 2u + 4095u) & ~static_cast<size_t>(4095u));
        const size_t sz_b0   = std::max(sz_qkv, sz_ffn);
        const size_t sz_b1   = std::max(sz_ffn, sz_qkvo);
        if (!d_act.alloc(bk, sz_md) || !d_out.alloc(bk, sz_md) ||
            !d_big0.alloc(bk, sz_b0) || !d_big1.alloc(bk, sz_b1)) {
            release();
            return false;
        }
        bound_bk = &bk;
        cap_M    = M;
        return true;
    }

    size_t total_bytes() const {
        return d_act.size() + d_out.size() + d_big0.size() + d_big1.size();
    }

    void release() {
        d_act.release();
        d_out.release();
        d_big0.release();
        d_big1.release();
        cap_M    = 0u;
        bound_bk = nullptr;
    }
};

struct ImgGenRope3D {
    std::vector<float> cs;

    void build(int h_lat = 128, int w_lat = 128, int patch_size = 2,
               int n_txt_eff = 32, int n_img_pad_extra = 0) {
        const int h_len = h_lat / patch_size;
        const int w_len = w_lat / patch_size;
        const int n_img = h_len * w_len;
        const int total = n_txt_eff + n_img + n_img_pad_extra;
        cs.resize(static_cast<size_t>(total) * 128u);

        const int axes_dim[3] = {32, 48, 48};
        const double theta = 256.0;
        std::vector<float> omega[3];
        for (int a = 0; a < 3; ++a) {
            const int half = axes_dim[a] / 2;
            omega[a].resize(static_cast<size_t>(half));
            for (int j = 0; j < half; ++j) {
                omega[a][static_cast<size_t>(j)] =
                    static_cast<float>(1.0 / std::pow(theta, (2.0 * static_cast<double>(j)) / static_cast<double>(axes_dim[a])));
            }
        }
        auto fill_tok = [&](int tok, float p0, float p1, float p2) {
            const float pos[3] = {p0, p1, p2};
            float *dst = cs.data() + static_cast<size_t>(tok) * 128u;
            int idx = 0;
            for (int a = 0; a < 3; ++a) {
                for (float om : omega[a]) {
                    const float ang = pos[a] * om;
                    dst[2 * idx + 0] = std::cos(ang);
                    dst[2 * idx + 1] = std::sin(ang);
                    ++idx;
                }
            }
        };
        for (int i = 0; i < n_txt_eff; ++i) fill_tok(i, static_cast<float>(i + 1), 0.0f, 0.0f);
        const float img_t = static_cast<float>(n_txt_eff + 1);
        for (int py = 0; py < h_len; ++py) {
            for (int px = 0; px < w_len; ++px) {
                fill_tok(n_txt_eff + py * w_len + px, img_t, static_cast<float>(py), static_cast<float>(px));
            }
        }
        for (int e = 0; e < n_img_pad_extra; ++e) {
            fill_tok(n_txt_eff + n_img + e, 0.0f, 0.0f, 0.0f);
        }
    }
};

namespace dit_math {

inline void rms_norm_mt(const float *x, const float *eff_w, float *out, uint32_t rows, uint32_t dim, float eps) {
    const uint32_t nth = std::min<uint32_t>(6u, std::max<uint32_t>(1u, rows / 16u));
    std::vector<std::thread> ts;
    ts.reserve(nth);
    for (uint32_t t = 0u; t < nth; ++t) {
        ts.emplace_back([&, t]() {
            const uint32_t r0 = (rows * t) / nth, r1 = (rows * (t + 1u)) / nth;
            for (uint32_t r = r0; r < r1; ++r) {
                const float *xr = x + static_cast<size_t>(r) * dim;
                float *dr = out + static_cast<size_t>(r) * dim;
                double s = 0.0;
                for (uint32_t c = 0u; c < dim; ++c) s += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
                const float inv = 1.0f / std::sqrt(static_cast<float>(s / static_cast<double>(dim)) + eps);
                for (uint32_t c = 0u; c < dim; ++c) dr[c] = (xr[c] * inv) * eff_w[c];
            }
        });
    }
    for (auto &th : ts) th.join();
}

inline void rms_norm_gate_add_mt(const float *y, const float *w, const float *gate, const float *res,
                                 float *out, uint32_t rows, uint32_t dim, float eps) {
    std::vector<float> eff(dim);
    if (gate) {
        for (uint32_t c = 0u; c < dim; ++c) eff[c] = w[c] * std::tanh(gate[c]);
    } else {
        std::memcpy(eff.data(), w, static_cast<size_t>(dim) * sizeof(float));
    }
    const uint32_t nth = std::min<uint32_t>(6u, std::max<uint32_t>(1u, rows / 16u));
    std::vector<std::thread> ts;
    ts.reserve(nth);
    for (uint32_t t = 0u; t < nth; ++t) {
        ts.emplace_back([&, t]() {
            const uint32_t r0 = (rows * t) / nth, r1 = (rows * (t + 1u)) / nth;
            for (uint32_t r = r0; r < r1; ++r) {
                const float *yr = y   + static_cast<size_t>(r) * dim;
                const float *rr = res + static_cast<size_t>(r) * dim;
                float       *dr = out + static_cast<size_t>(r) * dim;
                double s = 0.0;
                for (uint32_t c = 0u; c < dim; ++c) s += static_cast<double>(yr[c]) * static_cast<double>(yr[c]);
                const float inv = 1.0f / std::sqrt(static_cast<float>(s / static_cast<double>(dim)) + eps);
                for (uint32_t c = 0u; c < dim; ++c) dr[c] = rr[c] + (yr[c] * inv) * eff[c];
            }
        });
    }
    for (auto &th : ts) th.join();
}

inline void qkv_split_qknorm_rope_f16_mt(
    const float *qkv, const float *qn_w, const float *kn_w, const float *pe_cs,
    uint16_t *Q_f16, uint16_t *K_f16, uint16_t *V_f16,
    uint32_t M, uint32_t H, uint32_t D, float q_mul
) {
    const uint32_t nth = std::min<uint32_t>(6u, H);
    std::vector<std::thread> ts;
    ts.reserve(nth);
    for (uint32_t t = 0u; t < nth; ++t) {
        ts.emplace_back([&, t]() {
            const uint32_t h0 = (H * t) / nth, h1 = (H * (t + 1u)) / nth;
            for (uint32_t h = h0; h < h1; ++h) {
                uint16_t *qh = Q_f16 + static_cast<size_t>(h) * M * D;
                uint16_t *kh = K_f16 + static_cast<size_t>(h) * M * D;
                uint16_t *vh = V_f16 + static_cast<size_t>(h) * M * D;
                for (uint32_t m = 0u; m < M; ++m) {
                    const float *row = qkv + static_cast<size_t>(m) * (3u * H * D);
                    const float *rq  = row + static_cast<size_t>(h) * D;
                    const float *rk  = row + static_cast<size_t>(H + h) * D;
                    const float *rv  = row + static_cast<size_t>(2u * H + h) * D;
                    const float *pe  = pe_cs + static_cast<size_t>(m) * D;
                    uint16_t *dq = qh + static_cast<size_t>(m) * D;
                    uint16_t *dk = kh + static_cast<size_t>(m) * D;
                    uint16_t *dv = vh + static_cast<size_t>(m) * D;

                    for (uint32_t d = 0u; d < D; ++d) dv[d] = f32_to_f16(rv[d]);

                    double sq = 0.0, sk = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) {
                        sq += static_cast<double>(rq[d]) * rq[d];
                        sk += static_cast<double>(rk[d]) * rk[d];
                    }
                    const float inv_q = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + 1e-6f);
                    const float inv_k = 1.0f / std::sqrt(static_cast<float>(sk / static_cast<double>(D)) + 1e-6f);

                    for (uint32_t j = 0u; j < D / 2u; ++j) {
                        const uint32_t i0 = 2u * j;
                        const float c = pe[i0 + 0u], s = pe[i0 + 1u];
                        const float qa = (rq[i0] * inv_q) * qn_w[i0];
                        const float qb = (rq[i0 + 1u] * inv_q) * qn_w[i0 + 1u];
                        dq[i0]      = f32_to_f16((qa * c - qb * s) * q_mul);
                        dq[i0 + 1u] = f32_to_f16((qa * s + qb * c) * q_mul);

                        const float ka = (rk[i0] * inv_k) * kn_w[i0];
                        const float kb = (rk[i0 + 1u] * inv_k) * kn_w[i0 + 1u];
                        dk[i0]      = f32_to_f16(ka * c - kb * s);
                        dk[i0 + 1u] = f32_to_f16(ka * s + kb * c);
                    }
                }
            }
        });
    }
    for (auto &th : ts) th.join();
}

inline std::string extract_json_str_field(const std::string &js, const std::string &field_key) {
    const std::string needle = "\"" + field_key + "\"";
    size_t pos = js.find(needle);
    if (pos == std::string::npos) return "";
    pos = js.find(':', pos + needle.size());
    if (pos == std::string::npos) return "";
    pos = js.find('"', pos + 1u);
    if (pos == std::string::npos) return "";
    const size_t end = js.find('"', pos + 1u);
    if (end == std::string::npos) return "";
    return js.substr(pos + 1u, end - pos - 1u);
}

inline bool policies_share_i8_storage(hf_policy_fmt_t a, hf_policy_fmt_t b) {
    auto is_i8 = [](hf_policy_fmt_t p) {
        return p == HF_POLICY_KH32_I8PC_FOLD || p == HF_POLICY_KH32_W8A8X2;
    };
    return is_i8(a) && is_i8(b);
}

}

class HfDitBlockRunner {
public:
    static constexpr uint32_t kDim   = 3840u;
    static constexpr uint32_t kHeads = 30u;
    static constexpr uint32_t kHD    = 128u;
    static constexpr uint32_t kFfnH  = 10240u;

    enum MatSlot : size_t {
        MAT_QKV = 0u,
        MAT_OUT = 1u,
        MAT_W1  = 2u,
        MAT_W3  = 3u,
        MAT_W2  = 4u,
        MAT_COUNT = 5u,
    };

    bool load_block(HfFastRpcBackend &backend, const std::string &block_st_path,
                    const std::string &block_prefix, std::string *err_out = nullptr) {
        backend_ = &backend;
        prefix_  = block_prefix;
        if (!loader_.open_file(block_st_path, &backend.policy_table(), err_out)) return false;

        const std::string bid_s = loader_.meta_or("hf_block_id", "-1");
        block_id_ = std::atoi(bid_s.c_str());

        if (!loader_.read_f32(prefix_ + ".attention_norm1.weight", an1_) ||
            !loader_.read_f32(prefix_ + ".attention_norm2.weight", an2_) ||
            !loader_.read_f32(prefix_ + ".ffn_norm1.weight", fn1_) ||
            !loader_.read_f32(prefix_ + ".ffn_norm2.weight", fn2_) ||
            !loader_.read_f32(prefix_ + ".attention.q_norm.weight", qn_) ||
            !loader_.read_f32(prefix_ + ".attention.k_norm.weight", kn_)) {
            if (err_out) *err_out = "Missing norm weights in block safetensors for " + prefix_;
            return false;
        }
        has_adaln_ = loader_.has(prefix_ + ".adaLN_modulation.0.weight");
        if (has_adaln_) {
            if (!loader_.read_f32(prefix_ + ".adaLN_modulation.0.weight", adaln_w_) ||
                !loader_.read_f32(prefix_ + ".adaLN_modulation.0.bias", adaln_b_)) {
                if (err_out) *err_out = "Failed to load adaLN weights for " + prefix_;
                return false;
            }
        }

        static constexpr const char *kShorts[MAT_COUNT] = {
            "attention.qkv", "attention.out", "feed_forward.w1", "feed_forward.w3", "feed_forward.w2"
        };
        static constexpr uint32_t kOuts[MAT_COUNT] = { 3u * kDim, kDim, kFfnH, kFfnH, kDim };
        static constexpr uint32_t kIns[MAT_COUNT]  = { kDim, kDim, kDim, kDim, kFfnH };

        auto resolve_base_pol = [&](const std::string &mshort) -> hf_policy_fmt_t {
            const std::string mv = loader_.meta_or("hf_mat_policy_" + mshort, "");
            if (!mv.empty()) return parse_policy_name(mv);
            return backend.policy_table().lookup(block_id_, mshort, 0);
        };

        auto resolve_two_lvl_64 = [&](const std::string &mshort) -> bool {

            const std::string fs = loader_.meta_or("hf_mat_flags_" + mshort, "");
            if (!fs.empty()) {
                const unsigned long fl = std::strtoul(fs.c_str(), nullptr, 0);
                if ((fl & HF_FLAG_TWO_LVL_64) != 0ul) return true;
            }

            if (loader_.meta_or("hf_mat_policy_v2_" + mshort, "") == "VLUT4_2L_FREE4_2OP") return true;

            return loader_.meta_or("hf_mat_two_lvl_64_" + mshort, "0") == "1";
        };

        for (size_t i = 0u; i < MAT_COUNT; ++i) {
            const std::string ms(kShorts[i]);
            pol_base_[i] = resolve_base_pol(ms);
            two_lvl_64_[i] = resolve_two_lvl_64(ms);
            if (!loader_.load_matrix_bundle(backend, prefix_ + "." + ms, kOuts[i], kIns[i],
                                            pol_base_[i], bundles_[i], err_out)) {
                return false;
            }

            if (pol_base_[i] != HF_POLICY_KH32_W8A8X2) pol_base_[i] = bundles_[i].default_pol;
            pol_by_step_[i].fill(pol_base_[i]);
            has_shadow_[i] = false;

            const std::string sh_js = loader_.meta_or("hf_mat_step_shadow_" + ms, "");
            if (!sh_js.empty()) {
                const std::string p02_s = dit_math::extract_json_str_field(sh_js, "step_0_2");
                const std::string p34_s = dit_math::extract_json_str_field(sh_js, "step_3_4");
                if (!p02_s.empty()) {
                    const hf_policy_fmt_t p02 = parse_policy_name(p02_s);
                    if (p02 == pol_base_[i] || dit_math::policies_share_i8_storage(p02, pol_base_[i])) {
                        pol_by_step_[i][0] = p02;
                        pol_by_step_[i][1] = p02;
                        pol_by_step_[i][2] = p02;
                    }
                }
                if (!p34_s.empty()) {
                    const hf_policy_fmt_t p34 = parse_policy_name(p34_s);
                    if (p34 == pol_base_[i] || dit_math::policies_share_i8_storage(p34, pol_base_[i])) {
                        pol_by_step_[i][3] = p34;
                        pol_by_step_[i][4] = p34;
                    }
                }
                has_shadow_[i] = (pol_by_step_[i][0] != pol_by_step_[i][3]);
            } else if (block_id_ >= 0 &&
                       (pol_base_[i] == HF_POLICY_KH32_I8PC_FOLD || pol_base_[i] == HF_POLICY_KH32_W8A8X2)) {

                for (int s = 0; s < 5; ++s) {
                    const hf_policy_fmt_t ps = backend.policy_table().lookup(block_id_, ms, s);
                    if (dit_math::policies_share_i8_storage(ps, pol_base_[i])) {
                        pol_by_step_[i][static_cast<size_t>(s)] = ps;
                    }
                }
                has_shadow_[i] = (pol_by_step_[i][0] != pol_by_step_[i][3]);
            }
        }
        return true;
    }

    hf_policy_fmt_t policy_for_step(MatSlot slot, int step_idx) const {
        const size_t s = static_cast<size_t>(std::clamp(step_idx, 0, 4));
        return pol_by_step_[slot][s];
    }

    bool is_two_lvl_64(MatSlot slot) const { return two_lvl_64_[slot]; }
    bool has_step_shadow(MatSlot slot) const { return has_shadow_[slot]; }
    const std::string &prefix() const { return prefix_; }

    void unload() {
        owned_ws_.release();
        loader_.close();
        for (size_t i = 0u; i < MAT_COUNT; ++i) {
            bundles_[i] = HeteroMatrixBundle{};
        }
        backend_ = nullptr;
    }

    bool forward(const std::vector<float> &x_in, uint32_t M,
                 const float *pe_cs, const std::vector<float> *t_emb,
                 std::vector<float> &x_out, DitBlockRunStats *stats_out = nullptr,
                 int step_idx = 0, HfDitWorkspace *ext_ws = nullptr,
                 uint32_t trim_start = 0u, uint32_t trim_end = 0u) {
        if (!backend_ || x_in.size() != static_cast<size_t>(M) * kDim) return false;
        const auto t_all0 = std::chrono::steady_clock::now();

        const hf_policy_fmt_t pqkv = policy_for_step(MAT_QKV, step_idx);
        const hf_policy_fmt_t pout = policy_for_step(MAT_OUT, step_idx);
        const hf_policy_fmt_t pw1  = policy_for_step(MAT_W1,  step_idx);
        const hf_policy_fmt_t pw3  = policy_for_step(MAT_W3,  step_idx);
        const hf_policy_fmt_t pw2  = policy_for_step(MAT_W2,  step_idx);

        DitBlockRunStats st{};
        st.step_idx = step_idx;
        st.pol_qkv  = hf_policy_name(pqkv);
        st.pol_out  = hf_policy_name(pout);
        st.pol_w1   = hf_policy_name(pw1);
        st.pol_w3   = hf_policy_name(pw3);
        st.pol_w2   = hf_policy_name(pw2);
        for (size_t i = 0u; i < MAT_COUNT; ++i) {
            if (two_lvl_64_[i]) st.two_lvl_64_mask |= (1u << i);
            if (policy_for_step(static_cast<MatSlot>(i), step_idx) != pol_base_[i]) ++st.shadow_switches;
        }

        HfDitWorkspace *ws = ext_ws ? ext_ws : &owned_ws_;
        if (!ws->ensure(*backend_, M, kDim, kFfnH)) {
            std::fprintf(stderr, "[HF-DIT] DMA workspace ensure failed (M=%u)\n", M);
            return false;
        }
        HfDmaBuffer &d_act  = ws->d_act;
        HfDmaBuffer &d_out  = ws->d_out;
        HfDmaBuffer &d_big0 = ws->d_big0;
        HfDmaBuffer &d_big1 = ws->d_big1;

        const size_t sz_md  = static_cast<size_t>(M) * kDim * sizeof(float);
        const size_t sz_qkv = static_cast<size_t>(M) * (3u * kDim) * sizeof(float);

        std::vector<float> mod_vec;
        const float *scale_msa = nullptr, *gate_msa = nullptr, *scale_mlp = nullptr, *gate_mlp = nullptr;
        if (has_adaln_ && t_emb && t_emb->size() == 256u) {
            mod_vec.resize(4u * kDim);
            for (uint32_t o = 0u; o < 4u * kDim; ++o) {
                double acc = static_cast<double>(adaln_b_[o]);
                const float *wr = adaln_w_.data() + static_cast<size_t>(o) * 256u;
                for (uint32_t k = 0u; k < 256u; ++k) acc += static_cast<double>((*t_emb)[k]) * wr[k];
                mod_vec[o] = static_cast<float>(acc);
            }
            scale_msa = mod_vec.data() + 0u * kDim;
            gate_msa  = mod_vec.data() + 1u * kDim;
            scale_mlp = mod_vec.data() + 2u * kDim;
            gate_mlp  = mod_vec.data() + 3u * kDim;
        }

        auto exec_gemm = [&](const HeteroMatrixBundle &bun, hf_policy_fmt_t pol, bool two_lvl_64,
                             uint32_t m_rows,
                             const HfDmaBuffer &in_b, uint32_t in_bytes, bool cpu_wrote_in,
                             HfDmaBuffer &out_b, uint32_t out_bytes, bool cpu_will_read_out,
                             uint32_t &route_out, double &ms_out) -> bool {
            if (cpu_wrote_in) in_b.sync_to_device();
            hf_op_desc_t d{};
            d.m = m_rows;
            d.va_a = in_b.dsp_va();  d.size_a = in_bytes;
            d.va_c = out_b.dsp_va(); d.size_c = out_bytes;
            d.flags = HF_FLAG_USE_DMA_B | HF_FLAG_B_STATIC | HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32;
            bun.bind_to_desc(d, step_idx, *backend_, pol);
            if (two_lvl_64) d.flags |= HF_FLAG_TWO_LVL_64;
            hf_op_stats_t os{};
            const auto t0 = std::chrono::steady_clock::now();
            const int rc = backend_->exec(d, os);
            const auto t1 = std::chrono::steady_clock::now();
            if (rc != 0 || os.rc != 0) {
                std::fprintf(stderr, "[HF-DIT] GEMM failed blk=%s step=%d rc=%d st.rc=%d fmt=%u M=%u N=%u K=%u\n",
                             prefix_.c_str(), step_idx, rc, os.rc, d.weight_fmt, d.m, d.n, d.k);
                return false;
            }
            if (cpu_will_read_out) out_b.sync_from_device();
            route_out = os.route_taken;
            ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (os.dsp_mhz_x10 > 0u) st.dsp_mhz_x10 = os.dsp_mhz_x10;
            if (os.hmx_mhz_x10 > 0u) st.hmx_mhz_x10 = os.hmx_mhz_x10;
            return true;
        };

        {
            std::vector<float> eff(kDim);
            if (scale_msa) for (uint32_t c = 0u; c < kDim; ++c) eff[c] = an1_[c] * (1.0f + scale_msa[c]);
            else           std::memcpy(eff.data(), an1_.data(), kDim * sizeof(float));
            dit_math::rms_norm_mt(x_in.data(), eff.data(), static_cast<float *>(d_act.ptr()), M, kDim, 1e-5f);
        }

        if (!exec_gemm(bundles_[MAT_QKV], pqkv, two_lvl_64_[MAT_QKV], M,
                       d_act, static_cast<uint32_t>(sz_md), true,
                       d_big0, static_cast<uint32_t>(sz_qkv), true, st.route_qkv, st.qkv_ms)) {
            return false;
        }

        const size_t slice_f16 = (static_cast<size_t>(M) * kDim * 2u + 4095u) & ~static_cast<size_t>(4095u);
        uint8_t *b1_host = static_cast<uint8_t *>(d_big1.ptr());
        const uint64_t va_q = d_big1.dsp_va() + 0u * slice_f16;
        const uint64_t va_k = d_big1.dsp_va() + 1u * slice_f16;
        const uint64_t va_v = d_big1.dsp_va() + 2u * slice_f16;
        const uint64_t va_o = d_big1.dsp_va() + 3u * slice_f16;

        const bool use_v6_lossless = (M >= 64u && (M % 32u) == 0u);
        const float q_mul = use_v6_lossless
            ? (1.4426950408889634f / std::sqrt(static_cast<float>(kHD)))
            : 1.0f;

        dit_math::qkv_split_qknorm_rope_f16_mt(
            static_cast<const float *>(d_big0.ptr()), qn_.data(), kn_.data(), pe_cs,
            reinterpret_cast<uint16_t *>(b1_host + 0u * slice_f16),
            reinterpret_cast<uint16_t *>(b1_host + 1u * slice_f16),
            reinterpret_cast<uint16_t *>(b1_host + 2u * slice_f16),
            M, kHeads, kHD, q_mul);
        d_big1.sync_to_device();

        {
            hf_op_desc_t da{};
            da.magic       = HF_ABI_MAGIC;
            da.abi_version = HF_ABI_VERSION;
            da.op_id       = use_v6_lossless ? HF_OP_ATTN_V6_LOSSLESS : HF_OP_ATTN_FP16_EXACT;
            da.m           = M;
            da.n           = M;
            da.param[0]    = kHeads;
            da.param[1]    = kHD;
            da.param[2]    = kHeads;
            const float sc = 1.0f / std::sqrt(static_cast<float>(kHD));
            std::memcpy(&da.param[3], &sc, sizeof(sc));
            da.va_a  = va_q; da.size_a  = static_cast<uint32_t>(slice_f16);
            da.va_b  = va_k; da.size_b  = static_cast<uint32_t>(slice_f16);
            da.va_b2 = va_v; da.size_b2 = static_cast<uint32_t>(slice_f16);
            da.va_c  = va_o; da.size_c  = static_cast<uint32_t>(slice_f16);
            hf_op_stats_t os{};
            const auto t0 = std::chrono::steady_clock::now();
            const int rc = backend_->exec(da, os);
            const auto t1 = std::chrono::steady_clock::now();
            if (rc != 0 || os.rc != 0) {
                std::fprintf(stderr, "[HF-DIT] Attention op=%u failed rc=%d st.rc=%d\n", da.op_id, rc, os.rc);
                return false;
            }
            d_big1.sync_from_device();
            st.route_attn = os.route_taken;
            st.attn_redo  = os.extra[2];
            st.attn_ms    = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (os.dsp_mhz_x10 > 0u) st.dsp_mhz_x10 = os.dsp_mhz_x10;
            if (os.hmx_mhz_x10 > 0u) st.hmx_mhz_x10 = os.hmx_mhz_x10;
        }

        {
            const uint16_t *ao16 = reinterpret_cast<const uint16_t *>(b1_host + 3u * slice_f16);
            float *af32 = static_cast<float *>(d_act.ptr());
            const size_t n = static_cast<size_t>(M) * kDim;
            for (size_t i = 0; i < n; ++i) af32[i] = f16_to_f32(ao16[i]);
        }

        if (!exec_gemm(bundles_[MAT_OUT], pout, two_lvl_64_[MAT_OUT], M,
                       d_act, static_cast<uint32_t>(sz_md), true,
                       d_out, static_cast<uint32_t>(sz_md), true, st.route_out, st.out_ms)) {
            return false;
        }

        std::vector<float> x_mid(static_cast<size_t>(M) * kDim);
        dit_math::rms_norm_gate_add_mt(static_cast<const float *>(d_out.ptr()), an2_.data(),
                                       gate_msa, x_in.data(), x_mid.data(), M, kDim, 1e-5f);

        uint32_t M_ffn = M;
        const float *mid_ptr = x_mid.data();
        if (trim_end > trim_start && trim_end <= M && (trim_start > 0u || trim_end < M)) {
            M_ffn   = trim_end - trim_start;
            mid_ptr = x_mid.data() + static_cast<size_t>(trim_start) * kDim;
        }
        const size_t sz_md_ffn = static_cast<size_t>(M_ffn) * kDim * sizeof(float);
        const size_t sz_ffn    = static_cast<size_t>(M_ffn) * kFfnH * sizeof(float);

        {
            std::vector<float> eff(kDim);
            if (scale_mlp) for (uint32_t c = 0u; c < kDim; ++c) eff[c] = fn1_[c] * (1.0f + scale_mlp[c]);
            else           std::memcpy(eff.data(), fn1_.data(), kDim * sizeof(float));
            dit_math::rms_norm_mt(mid_ptr, eff.data(), static_cast<float *>(d_act.ptr()), M_ffn, kDim, 1e-5f);
        }

        double w1_ms = 0.0, w3_ms = 0.0, sw_ms = 0.0, w2_ms = 0.0;
        if (!exec_gemm(bundles_[MAT_W1], pw1, two_lvl_64_[MAT_W1], M_ffn,
                       d_act, static_cast<uint32_t>(sz_md_ffn), true,
                       d_big0, static_cast<uint32_t>(sz_ffn), false, st.route_w1, w1_ms)) return false;
        if (!exec_gemm(bundles_[MAT_W3], pw3, two_lvl_64_[MAT_W3], M_ffn,
                       d_act, static_cast<uint32_t>(sz_md_ffn), false,
                       d_big1, static_cast<uint32_t>(sz_ffn), false, st.route_w3, w3_ms)) return false;

        {
            hf_op_desc_t dsw{};
            dsw.magic = HF_ABI_MAGIC; dsw.abi_version = HF_ABI_VERSION;
            dsw.op_id = HF_OP_SWIGLU_F32;
            dsw.m = M_ffn; dsw.n = kFfnH; dsw.h_mid = kFfnH;
            dsw.va_a = d_big0.dsp_va(); dsw.size_a = static_cast<uint32_t>(sz_ffn);
            dsw.va_b = d_big1.dsp_va(); dsw.size_b = static_cast<uint32_t>(sz_ffn);
            dsw.va_c = d_big0.dsp_va(); dsw.size_c = static_cast<uint32_t>(sz_ffn);
            dsw.flags = HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32;
            hf_op_stats_t os{};
            const auto t0 = std::chrono::steady_clock::now();
            const int rc = backend_->exec(dsw, os);
            const auto t1 = std::chrono::steady_clock::now();
            if (rc != 0 || os.rc != 0) {
                std::fprintf(stderr, "[HF-DIT] SwiGLU failed rc=%d st.rc=%d\n", rc, os.rc);
                return false;
            }
            sw_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        if (!exec_gemm(bundles_[MAT_W2], pw2, two_lvl_64_[MAT_W2], M_ffn,
                       d_big0, static_cast<uint32_t>(sz_ffn), false,
                       d_out, static_cast<uint32_t>(sz_md_ffn), true, st.route_w2, w2_ms)) return false;
        st.w1_ms = w1_ms; st.w3_ms = w3_ms; st.sw_ms = sw_ms; st.w2_ms = w2_ms;
        st.ffn_ms = w1_ms + w3_ms + sw_ms + w2_ms;

        x_out.resize(static_cast<size_t>(M_ffn) * kDim);
        dit_math::rms_norm_gate_add_mt(static_cast<const float *>(d_out.ptr()), fn2_.data(),
                                       gate_mlp, mid_ptr, x_out.data(), M_ffn, kDim, 1e-5f);

        const auto t_all1 = std::chrono::steady_clock::now();
        st.total_ms = std::chrono::duration<double, std::milli>(t_all1 - t_all0).count();
        if (stats_out) *stats_out = st;
        return true;
    }

private:
    HfFastRpcBackend                               *backend_   = nullptr;
    HfModelLoader                                   loader_;
    HfDitWorkspace                                  owned_ws_;
    std::string                                     prefix_;
    int                                             block_id_  = -1;
    bool                                            has_adaln_ = false;
    std::vector<float>                              an1_, an2_, fn1_, fn2_, qn_, kn_, adaln_w_, adaln_b_;
    std::array<hf_policy_fmt_t, MAT_COUNT>          pol_base_{};
    std::array<std::array<hf_policy_fmt_t, 5>, MAT_COUNT> pol_by_step_{};
    std::array<bool, MAT_COUNT>                     two_lvl_64_{};
    std::array<bool, MAT_COUNT>                     has_shadow_{};
    std::array<HeteroMatrixBundle, MAT_COUNT>       bundles_{};
};

}

#endif
