#ifndef HF_HETERO_DISPATCH_H
#define HF_HETERO_DISPATCH_H

#include "hf_engine_abi_ext.h"
#include "hf_v6x_abi_ext.h"
#include "hf_ext_plugin_abi.h"
#include "hf_safetensors.h"

#ifndef HF_FEAT_V6X_MEGATILE
#define HF_FEAT_V6X_MEGATILE          (1u << 13)
#endif
#ifndef HF_FEAT_V6X_F32_RES
#define HF_FEAT_V6X_F32_RES           (1u << 14)
#endif
#ifndef HF_FEAT_V6X_HMX_HW_BIAS
#define HF_FEAT_V6X_HMX_HW_BIAS       (1u << 15)
#endif
#ifndef HF_FEAT_BATCH_128
#define HF_FEAT_BATCH_128             (1u << 16)
#endif
#ifndef HF_FEAT_BATCH_64_ONLY
#define HF_FEAT_BATCH_64_ONLY         (1u << 17)
#endif
#ifndef HF_FEAT_OP20_INLINE_SPNORM_HOT
#define HF_FEAT_OP20_INLINE_SPNORM_HOT (1u << 20)
#endif
#ifndef HF_FEAT_V6X_QKV_STRIP_OFFSET
#define HF_FEAT_V6X_QKV_STRIP_OFFSET   (1u << 21)
#endif
#ifndef HF_FEAT2_V6X_BF16_RES
#define HF_FEAT2_V6X_BF16_RES          (1u << 0)
#endif
#ifndef HF_FEAT2_V6X_PROTOB_HOT64
#define HF_FEAT2_V6X_PROTOB_HOT64      (1u << 1)
#endif
#ifndef HF_FLAG_OP20_INLINE_HOT_FP16
#define HF_FLAG_OP20_INLINE_HOT_FP16   (1u << 15)
#endif
#ifndef HF_OP_SPNORM_VLUT32
#define HF_OP_SPNORM_VLUT32           100u
#endif
#ifndef HF_OP_SPNORM_SPLIT_GATHER
#define HF_OP_SPNORM_SPLIT_GATHER     101u
#endif
#ifndef HF_OP_SPNORM_HOT_FP16_ACC
#define HF_OP_SPNORM_HOT_FP16_ACC     102u
#endif
#ifndef HF_OP_SPNORM_TILE32_EXP
#define HF_OP_SPNORM_TILE32_EXP       103u
#endif
#ifndef HF_OP_SPNORM_LINEAR_Q8
#define HF_OP_SPNORM_LINEAR_Q8        104u
#endif
#ifndef HF_ROUTE_SPNORM_SPLIT_STATIC
#define HF_ROUTE_SPNORM_SPLIT_STATIC  102u
#endif
#ifndef HF_ROUTE_SPNORM_SPLIT_DYN
#define HF_ROUTE_SPNORM_SPLIT_DYN     103u
#endif
#ifndef HF_ROUTE_SPNORM_HOT_FP16_ACC
#define HF_ROUTE_SPNORM_HOT_FP16_ACC  104u
#endif

#ifndef HF_FLAG_EXT_GN_STATS_ONLY
#define HF_FLAG_EXT_GN_STATS_ONLY (1u << 20)
#endif
#ifndef HF_FLAG_EXT_GN_USE_STATS
#define HF_FLAG_EXT_GN_USE_STATS  (1u << 21)
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#  include <dirent.h>
#  include <sys/mman.h>
#endif

#if defined(HF_ENABLE_FASTRPC) && defined(__ANDROID__)
#  include "hf_hetero_iface.h"
#  include <AEEStdErr.h>
#  include <remote.h>
#  include <rpcmem.h>
#  include <linux/dma-buf.h>
#  include <sys/ioctl.h>
#endif

namespace hf {

struct SysTherm {
    std::string cdsp_cdev = "n/a";
    std::string hmx_cdev  = "n/a";
    double      batt_c    = -1.0;
    double      aoss0_c   = -1.0;
    double      board_c   = -1.0;
    double      nsphmx_c  = -1.0;
};

inline std::string read_sysfs_trimmed(const std::string &path) {
    std::ifstream f(path);
    if (!f) return "";
    std::string s;
    std::getline(f, s);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

inline SysTherm read_sys_therm() {
    SysTherm t{};
#if defined(__linux__) || defined(__ANDROID__)
    DIR *d = ::opendir("/sys/class/thermal");
    if (!d) return t;
    struct dirent *e = nullptr;
    while ((e = ::readdir(d)) != nullptr) {
        const std::string nm(e->d_name);
        const std::string base = "/sys/class/thermal/" + nm;
        if (nm.rfind("cooling_device", 0) == 0) {
            const std::string tp = read_sysfs_trimmed(base + "/type");
            if (tp == "cdsp") {
                t.cdsp_cdev = read_sysfs_trimmed(base + "/cur_state") + "/" + read_sysfs_trimmed(base + "/max_state");
            } else if (tp == "cdsp_sw_hmx") {
                t.hmx_cdev = read_sysfs_trimmed(base + "/cur_state") + "/" + read_sysfs_trimmed(base + "/max_state");
            }
        } else if (nm.rfind("thermal_zone", 0) == 0) {
            const std::string tp = read_sysfs_trimmed(base + "/type");
            const std::string vs = read_sysfs_trimmed(base + "/temp");
            if (!vs.empty()) {
                const double mc = std::atof(vs.c_str()) / 1000.0;
                if (tp == "battery") t.batt_c = mc;
                else if (tp == "aoss-0") t.aoss0_c = mc;
                else if (tp.find("nsphmx-0") != std::string::npos) t.nsphmx_c = mc;
                else if (tp == "quiet-therm" || tp == "xo-therm" || tp == "board_sensor_temp") {
                    if (t.board_c < 0.0) t.board_c = mc;
                }
            }
        }
    }
    ::closedir(d);
    if (t.board_c < 0.0 && t.batt_c > 0.0) t.board_c = t.batt_c;
#endif
    return t;
}

class HfGpuOffloadBackend {
public:
    virtual ~HfGpuOffloadBackend() = default;
    virtual bool        is_available() const = 0;
    virtual const char *device_name() const = 0;
    virtual uint32_t    capability_flags() const = 0;
    virtual int         submit_async(hf_gpu_offload_req_t &req) = 0;
    virtual int         wait(uint64_t fence_id) = 0;
};

class NullAdrenoGpuBackend final : public HfGpuOffloadBackend {
public:
    bool        is_available() const override { return false; }
    const char *device_name() const override { return "AdrenoSlot(Unbound/Reserved)"; }
    uint32_t    capability_flags() const override { return 0u; }
    int         submit_async(hf_gpu_offload_req_t &req) override { req.fence_id = 0u; return -1; }
    int         wait(uint64_t) override { return 0; }
};

class HfHeteroBackend;

class HfDmaBuffer {
public:
    HfDmaBuffer() = default;
    ~HfDmaBuffer() { release(); }

    HfDmaBuffer(const HfDmaBuffer &) = delete;
    HfDmaBuffer &operator=(const HfDmaBuffer &) = delete;

    HfDmaBuffer(HfDmaBuffer &&o) noexcept { move_from(std::move(o)); }
    HfDmaBuffer &operator=(HfDmaBuffer &&o) noexcept {
        if (this != &o) { release(); move_from(std::move(o)); }
        return *this;
    }

    bool alloc(HfHeteroBackend &backend, size_t bytes, bool uncached = false);
    void release();
    bool sync_to_device() const;
    bool sync_from_device() const;

    void     *ptr() const         { return ptr_; }
    uint64_t  dsp_va() const      { return dsp_va_; }
    size_t    size() const        { return size_; }
    int32_t   dmabuf_fd() const   { return dmabuf_fd_; }
    bool      is_uncached() const { return is_uncached_; }
    bool      valid() const       { return ptr_ != nullptr && size_ > 0u; }

private:
    void move_from(HfDmaBuffer &&o) noexcept {
        backend_    = o.backend_;    o.backend_    = nullptr;
        ptr_        = o.ptr_;        o.ptr_        = nullptr;
        dsp_va_     = o.dsp_va_;     o.dsp_va_     = 0u;
        size_       = o.size_;       o.size_       = 0u;
        dmabuf_fd_  = o.dmabuf_fd_;  o.dmabuf_fd_  = -1;
        is_fastrpc_ = o.is_fastrpc_; o.is_fastrpc_ = false;
        is_uncached_= o.is_uncached_;o.is_uncached_= false;
    }

    HfHeteroBackend *backend_    = nullptr;
    void            *ptr_        = nullptr;
    uint64_t         dsp_va_     = 0u;
    size_t           size_       = 0u;
    int32_t          dmabuf_fd_  = -1;
    bool             is_fastrpc_ = false;
    bool             is_uncached_= false;
};

struct DispatchKey {
    int32_t     block_id;
    std::string matrix;
    int32_t     step_idx;

    bool operator==(const DispatchKey &o) const {
        return block_id == o.block_id && step_idx == o.step_idx && matrix == o.matrix;
    }
};

struct DispatchKeyHash {
    size_t operator()(const DispatchKey &k) const {
        size_t h = std::hash<int32_t>{}(k.block_id);
        h ^= std::hash<std::string>{}(k.matrix) + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int32_t>{}(k.step_idx) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

inline hf_policy_fmt_t parse_policy_name(const std::string &s) {
    if (s == "SAFE_FP16")       return HF_POLICY_SAFE_FP16;
    if (s == "KH32_I8PC_FOLD")  return HF_POLICY_KH32_I8PC_FOLD;
    if (s == "KH32_W8A8X2")     return HF_POLICY_KH32_W8A8X2;
    if (s == "VLUT4_2L_G16" || s == "VLUT4_2L" || s == "VLUT4_TWO_LEVEL" ||
        s == "NF4_2L_KH32" || s == "NF4_2L_PROTOB" ||
        s == "HWDEC_FREE128_G32" || s == "HWDEC_FREE128_G16" || s == "HWDEC_FREE128_G8") {
        return HF_POLICY_VLUT4_2L_G16;
    }
    if (s == "HMX_INT4_2X" || s == "HWDEC_WEIGHTN_2X_2L" || s == "WEIGHTN_2X_2L") {
        return HF_POLICY_HMX_INT4_2X;
    }
    if (s == "FFN_FP8_CASCADE") return HF_POLICY_FFN_FP8_CASCADE;
    if (s == "VLUT4_SINGLE" || s == "NF4_VLUT32" || s == "VLUT4_NF4" || s == "HF_POLICY_NF4_VLUT32") {
        return HF_POLICY_NF4_VLUT32;
    }
    if (s == "KH32_Q4X2_PC" || s == "HWDEC_WEIGHTN_1X_2L" || s == "WEIGHTN_1X_2L") {
        return HF_POLICY_KH32_Q4X2_PC;
    }
    if (s == "MULSCALE_M8_G32" || s == "MULSCALE_M8" || s == "VLUT4_MULSCALE_M8" ||
        s == "HWDEC_MULSCALE8_G32" || s == "HWDEC_MULSCALE8_G16" || s == "HWDEC_MULSCALE4_G8") {
        return HF_POLICY_MULSCALE_M8_G32;
    }
    if (s == "HWDEC_DUALU8" || s == "HWDEC_DUALU8_CVT2X1" || s == "DUALU8_CVT2X1") {
        return HF_POLICY_KH32_W8A8X2;
    }
    if (s == "FP32_EXACT" || s == "FP32") return HF_POLICY_FP32_EXACT;
    return HF_POLICY_KH32_I8PC_FOLD;
}

class HfDispatchTable {
public:
    void set_default(hf_policy_fmt_t pol) { default_policy_ = pol; }
    void set_rule(int32_t block_id, const std::string &matrix, int32_t step_idx, hf_policy_fmt_t pol) {
        rules_[DispatchKey{block_id, matrix, step_idx}] = pol;
    }

    bool lookup_explicit(int32_t block_id, const std::string &matrix, int32_t step_idx,
                         hf_policy_fmt_t &out) const {
        auto it = rules_.find(DispatchKey{block_id, matrix, step_idx});
        if (it != rules_.end()) { out = it->second; return true; }
        it = rules_.find(DispatchKey{block_id, matrix, -1});
        if (it != rules_.end()) { out = it->second; return true; }
        it = rules_.find(DispatchKey{-1, matrix, step_idx});
        if (it != rules_.end()) { out = it->second; return true; }
        it = rules_.find(DispatchKey{-1, matrix, -1});
        if (it != rules_.end()) { out = it->second; return true; }
        return false;
    }

    hf_policy_fmt_t lookup(int32_t block_id, const std::string &matrix, int32_t step_idx) const {
        auto it = rules_.find(DispatchKey{block_id, matrix, step_idx});
        if (it != rules_.end()) return it->second;
        it = rules_.find(DispatchKey{block_id, matrix, -1});
        if (it != rules_.end()) return it->second;
        it = rules_.find(DispatchKey{-1, matrix, step_idx});
        if (it != rules_.end()) return it->second;
        it = rules_.find(DispatchKey{-1, matrix, -1});
        if (it != rules_.end()) return it->second;
        return default_policy_;
    }

    size_t rule_count() const { return rules_.size(); }
    void clear() { rules_.clear(); }

    size_t parse_compact_rules(const std::string &spec) {
        size_t added = 0u;
        size_t pos = 0u;
        while (pos < spec.size()) {
            size_t end = spec.find(';', pos);
            if (end == std::string::npos) end = spec.size();
            std::string tok = spec.substr(pos, end - pos);
            pos = (end < spec.size()) ? (end + 1u) : spec.size();
            if (tok.empty()) continue;
            size_t eq = tok.find('=');
            if (eq == std::string::npos) continue;
            std::string lhs = tok.substr(0, eq);
            std::string rhs = tok.substr(eq + 1u);
            size_t c1 = lhs.find(':');
            size_t c2 = (c1 == std::string::npos) ? std::string::npos : lhs.find(':', c1 + 1u);
            if (c1 == std::string::npos || c2 == std::string::npos) continue;
            std::string s_blk  = lhs.substr(0, c1);
            std::string s_mat  = lhs.substr(c1 + 1u, c2 - c1 - 1u);
            std::string s_step = lhs.substr(c2 + 1u);
            int32_t blk  = (s_blk == "*")  ? -1 : std::atoi(s_blk.c_str());
            int32_t step = (s_step == "*") ? -1 : std::atoi(s_step.c_str());
            set_rule(blk, s_mat, step, parse_policy_name(rhs));
            ++added;
        }
        return added;
    }

private:
    hf_policy_fmt_t default_policy_ = HF_POLICY_KH32_I8PC_FOLD;
    std::unordered_map<DispatchKey, hf_policy_fmt_t, DispatchKeyHash> rules_;
};

namespace ref_math {

static constexpr int8_t kDefaultNf4Cb[16] = {
    -127, -88, -67, -50, -36, -23, -12, 0,
      10,  21,  31,  43,  56,  71,  92, 127
};
static constexpr float kDefaultTwoLvlFg[8] = {
    0.10f, 0.16f, 0.24f, 0.34f, 0.46f, 0.61f, 0.79f, 1.00f
};

inline void fwht32_inplace(float *x, size_t n_elems) {
    for (size_t base = 0; base + 32u <= n_elems; base += 32u) {
        float *v = x + base;
        for (size_t len = 1u; len < 32u; len <<= 1) {
            for (size_t i = 0; i < 32u; i += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    const float a = v[i + j], b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
    }
}

inline void unpack_hmx_i8(const uint8_t *src, uint32_t N, uint32_t K, std::vector<int8_t> &out) {
    out.resize(static_cast<size_t>(N) * K);
    const uint32_t nt = N / 32u, kt = K / 32u;
    for (uint32_t nb = 0; nb < nt; ++nb)
        for (uint32_t kb = 0; kb < kt; ++kb) {
            const uint8_t *tile = src + (static_cast<size_t>(nb) * kt + kb) * 1024u;
            for (uint32_t kg = 0; kg < 8u; ++kg) {
                const uint8_t *vec = tile + kg * 128u;
                for (uint32_t nr = 0; nr < 32u; ++nr)
                    for (uint32_t kc = 0; kc < 4u; ++kc)
                        out[(nb * 32u + nr) * K + kb * 32u + kg * 4u + kc] = static_cast<int8_t>(vec[nr * 4u + kc]);
            }
        }
}

inline void unpack_hmx_fp16(const uint8_t *src, uint32_t N, uint32_t K, std::vector<float> &out) {
    out.resize(static_cast<size_t>(N) * K);
    const uint32_t nt = N / 32u, kt = K / 32u;
    for (uint32_t nb = 0; nb < nt; ++nb)
        for (uint32_t kb = 0; kb < kt; ++kb) {
            const uint16_t *tile = reinterpret_cast<const uint16_t *>(src + (static_cast<size_t>(nb) * kt + kb) * 2048u);
            for (uint32_t kp = 0; kp < 16u; ++kp) {
                const uint16_t *vec = tile + kp * 64u;
                for (uint32_t nr = 0; nr < 32u; ++nr) {
                    out[(nb * 32u + nr) * K + kb * 32u + kp * 2u + 0u] = f16_to_f32(vec[nr * 2u + 0u]);
                    out[(nb * 32u + nr) * K + kb * 32u + kp * 2u + 1u] = f16_to_f32(vec[nr * 2u + 1u]);
                }
            }
        }
}

inline void unpack_hmx_fp8(const uint8_t *src, uint32_t N, uint32_t K, std::vector<float> &out) {
    static constexpr uint32_t kPerm[4] = { 0u, 2u, 1u, 3u };
    out.resize(static_cast<size_t>(N) * K);
    const uint32_t nt = N / 32u, kt = K / 32u;
    for (uint32_t nb = 0; nb < nt; ++nb)
        for (uint32_t kb = 0; kb < kt; ++kb) {
            const uint8_t *tile = src + (static_cast<size_t>(nb) * kt + kb) * 1024u;
            for (uint32_t kg = 0; kg < 8u; ++kg) {
                const uint8_t *vec = tile + kg * 128u;
                for (uint32_t nr = 0; nr < 32u; ++nr)
                    for (uint32_t p = 0; p < 4u; ++p)
                        out[(nb * 32u + nr) * K + kb * 32u + kg * 4u + kPerm[p]] = p3109_e4m3_to_f32(vec[nr * 4u + p]);
            }
        }
}

inline void unpack_vlut4_single(const uint8_t *src, const int8_t *cb16, uint32_t N, uint32_t K, std::vector<int8_t> &out) {
    const int8_t *cb = cb16 ? cb16 : kDefaultNf4Cb;
    const uint32_t nt = N / 32u, kt = K / 32u;
    std::vector<uint8_t> hmx_i8(static_cast<size_t>(nt) * kt * 1024u);
    const size_t total_pvecs = static_cast<size_t>(nt) * kt * 4u;
    for (size_t i = 0; i < total_pvecs; ++i) {
        const uint8_t *pv = src + i * 128u;
        uint8_t *w0 = hmx_i8.data() + (2u * i + 0u) * 128u;
        uint8_t *w1 = hmx_i8.data() + (2u * i + 1u) * 128u;
        for (size_t b = 0; b < 128u; ++b) {
            w0[b] = static_cast<uint8_t>(cb[pv[b] & 0x0Fu]);
            w1[b] = static_cast<uint8_t>(cb[(pv[b] >> 4) & 0x0Fu]);
        }
    }
    unpack_hmx_i8(hmx_i8.data(), N, K, out);
}

inline void unpack_vlut4_two_level(const uint8_t *src, const int8_t *cb128, uint32_t N, uint32_t K, bool two_segs_64, std::vector<int8_t> &out) {
    int8_t default_cb[128];
    const int8_t *cb = cb128;
    if (!cb) {
        for (uint32_t l = 0; l < 8u; ++l)
            for (uint32_t q = 0; q < 16u; ++q) {
                const float fv = kDefaultTwoLvlFg[l] * static_cast<float>(kDefaultNf4Cb[q]);
                const int v = static_cast<int>((fv >= 0.0f) ? (fv + 0.5f) : (fv - 0.5f));
                default_cb[(l << 4) | q] = static_cast<int8_t>(std::clamp(v, -127, 127));
            }
        cb = default_cb;
    }
    const uint32_t nt = N / 32u, kt = K / 32u, n_groups4 = (nt * kt) / 4u;
    const uint8_t sf_mask = two_segs_64 ? 0x30u : 0x70u;
    std::vector<uint8_t> hmx_i8(static_cast<size_t>(nt) * kt * 1024u);
    for (uint32_t g = 0; g < n_groups4; ++g) {
        const uint8_t *sg  = src + static_cast<size_t>(g) * 2176u;
        const uint8_t *sfv = sg + 16u * 128u;
        uint8_t *wg        = hmx_i8.data() + static_cast<size_t>(g) * 4096u;
        for (uint32_t t = 0; t < 4u; ++t) {
            const uint8_t *pt = sg + t * 512u;
            uint8_t       *wt = wg + t * 1024u;
            for (uint32_t p = 0; p < 4u; ++p) {
                const uint8_t *pv = pt + p * 128u;
                uint8_t *w0 = wt + (2u * p + 0u) * 128u;
                uint8_t *w1 = wt + (2u * p + 1u) * 128u;
                for (uint32_t nr = 0; nr < 32u; ++nr) {
                    const uint8_t sb = sfv[t * 32u + nr];
                    const uint8_t sf = (p < 2u) ? static_cast<uint8_t>((sb << 4) & sf_mask)
                                                : static_cast<uint8_t>(sb & sf_mask);
                    for (uint32_t kc = 0; kc < 4u; ++kc) {
                        const uint32_t idx_b = nr * 4u + kc;
                        w0[idx_b] = static_cast<uint8_t>(cb[(pv[idx_b] & 0x0Fu) | sf]);
                        w1[idx_b] = static_cast<uint8_t>(cb[((pv[idx_b] >> 4) & 0x0Fu) | sf]);
                    }
                }
            }
        }
    }
    unpack_hmx_i8(hmx_i8.data(), N, K, out);
}

inline int8_t mulscale_round_i8(uint8_t u_scale, int8_t w_base) {
    const int32_t prod = static_cast<int32_t>(u_scale) * static_cast<int32_t>(w_base);
    int32_t q = (prod + 128) >> 8;
    if (q < -128) q = -128;
    if (q > 127)  q = 127;
    return static_cast<int8_t>(q);
}

inline void unpack_mulscale_m8(const uint8_t *src, const int8_t *cb16, uint32_t N, uint32_t K, std::vector<int8_t> &out) {
    const int8_t *cb = cb16 ? cb16 : kDefaultNf4Cb;
    const uint32_t nt = N / 32u, kt = K / 32u, ng4 = kt / 4u;
    const size_t src_col_b = static_cast<size_t>(kt) * 544u;
    const size_t nib_col_b = static_cast<size_t>(kt) * 512u;
    const size_t dst_col_b = static_cast<size_t>(kt) * 1024u;
    std::vector<uint8_t> hmx_i8(static_cast<size_t>(nt) * dst_col_b);
    for (uint32_t j = 0u; j < nt; ++j) {
        const uint8_t *col_nib = src + static_cast<size_t>(j) * src_col_b;
        const uint8_t *col_sf  = col_nib + nib_col_b;
        uint8_t       *col_dst = hmx_i8.data() + static_cast<size_t>(j) * dst_col_b;
        for (uint32_t g = 0u; g < ng4; ++g) {
            const uint8_t *sfv = col_sf + static_cast<size_t>(g) * 128u;
            for (uint32_t t = 0u; t < 4u; ++t) {
                const uint8_t *pt = col_nib + (static_cast<size_t>(g) * 4u + t) * 512u;
                uint8_t       *wt = col_dst + (static_cast<size_t>(g) * 4u + t) * 1024u;
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint8_t *pv = pt + p * 128u;
                    uint8_t *w0 = wt + (2u * p + 0u) * 128u;
                    uint8_t *w1 = wt + (2u * p + 1u) * 128u;
                    for (uint32_t nr = 0u; nr < 32u; ++nr) {
                        const uint8_t us = sfv[t * 32u + nr];
                        for (uint32_t kc = 0u; kc < 4u; ++kc) {
                            const uint32_t idx_b = nr * 4u + kc;
                            w0[idx_b] = static_cast<uint8_t>(mulscale_round_i8(us, cb[pv[idx_b] & 0x0Fu]));
                            w1[idx_b] = static_cast<uint8_t>(mulscale_round_i8(us, cb[(pv[idx_b] >> 4) & 0x0Fu]));
                        }
                    }
                }
            }
        }
    }
    unpack_hmx_i8(hmx_i8.data(), N, K, out);
}

inline void unpack_hmx_i4_1x(const uint8_t *src, uint32_t N, uint32_t K, std::vector<int8_t> &out) {
    out.resize(static_cast<size_t>(N) * K);
    const uint32_t nt = N / 32u, kt = K / 32u;
    for (uint32_t nb = 0; nb < nt; ++nb)
        for (uint32_t kb = 0; kb < kt; ++kb) {
            const uint8_t *tile = src + (static_cast<size_t>(nb) * kt + kb) * 512u;
            for (uint32_t kg = 0; kg < 4u; ++kg) {
                const uint8_t *vec = tile + kg * 128u;
                for (uint32_t nr = 0; nr < 32u; ++nr)
                    for (uint32_t kc = 0; kc < 4u; ++kc) {
                        const uint8_t b = vec[nr * 4u + kc];
                        out[(nb * 32u + nr) * K + kb * 32u + kg * 8u + 0u + kc] = static_cast<int8_t>(static_cast<int8_t>(b << 4) >> 4);
                        out[(nb * 32u + nr) * K + kb * 32u + kg * 8u + 4u + kc] = static_cast<int8_t>(static_cast<int8_t>(b) >> 4);
                    }
            }
        }
}

inline void unpack_hmx_i4_2x(const uint8_t *src, uint32_t N, uint32_t K, std::vector<int8_t> &out) {
    out.resize(static_cast<size_t>(N) * K);
    const uint32_t nt64 = N / 64u, kt = K / 32u;
    for (uint32_t nb = 0; nb < nt64; ++nb)
        for (uint32_t kb = 0; kb < kt; ++kb) {
            const uint8_t *tile = src + (static_cast<size_t>(nb) * kt + kb) * 1024u;
            for (uint32_t kg = 0; kg < 8u; ++kg) {
                const uint8_t *vec = tile + kg * 128u;
                for (uint32_t nr = 0; nr < 32u; ++nr)
                    for (uint32_t kc = 0; kc < 4u; ++kc) {
                        const uint8_t b = vec[nr * 4u + kc];
                        const uint32_t col = kb * 32u + kg * 4u + kc;
                        out[(nb * 64u + 0u  + nr) * K + col] = static_cast<int8_t>(static_cast<int8_t>(b << 4) >> 4);
                        out[(nb * 64u + 32u + nr) * K + col] = static_cast<int8_t>(static_cast<int8_t>(b) >> 4);
                    }
            }
        }
}

inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

inline float clamp_f16_finite(float x) {
    if (x >  65504.0f) return  65504.0f;
    if (x < -65504.0f) return -65504.0f;
    return x;
}

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

}

inline bool parse_htr2_meta_from_elf_bytes(const uint8_t *elf_data, size_t elf_size,
                                           htr2_codegen_meta_t &out) {
    std::memset(&out, 0, sizeof(out));
    if (!elf_data || elf_size < 52u) return false;

    if (elf_data[0] != 0x7Fu || elf_data[1] != 'E' || elf_data[2] != 'L' || elf_data[3] != 'F') {
        return false;
    }
    if (elf_data[5] != 1u) return false;

    const uint8_t ei_class = elf_data[4];
    uint64_t shoff = 0u;
    uint16_t shentsize = 0u;
    uint16_t shnum = 0u;
    uint16_t shstrndx = 0u;

    if (ei_class == 1u) {

        uint32_t shoff32 = 0u;
        std::memcpy(&shoff32,   elf_data + 32u, 4u);
        std::memcpy(&shentsize, elf_data + 46u, 2u);
        std::memcpy(&shnum,     elf_data + 48u, 2u);
        std::memcpy(&shstrndx,  elf_data + 50u, 2u);
        shoff = static_cast<uint64_t>(shoff32);
        if (shentsize < 40u) return false;
    } else if (ei_class == 2u) {

        if (elf_size < 64u) return false;
        std::memcpy(&shoff,     elf_data + 40u, 8u);
        std::memcpy(&shentsize, elf_data + 58u, 2u);
        std::memcpy(&shnum,     elf_data + 60u, 2u);
        std::memcpy(&shstrndx,  elf_data + 62u, 2u);
        if (shentsize < 64u) return false;
    } else {
        return false;
    }

    if (shoff == 0u || shnum == 0u || shstrndx >= shnum) return false;
    const uint64_t sht_bytes = static_cast<uint64_t>(shnum) * static_cast<uint64_t>(shentsize);
    if (shoff > elf_size || sht_bytes > elf_size - shoff) return false;

    auto read_sh_entry = [&](uint16_t idx, uint32_t &sh_name, uint64_t &sh_off, uint64_t &sh_sz) {
        const uint8_t *ent = elf_data + shoff + static_cast<size_t>(idx) * static_cast<size_t>(shentsize);
        std::memcpy(&sh_name, ent + 0u, 4u);
        if (ei_class == 1u) {
            uint32_t off32 = 0u, sz32 = 0u;
            std::memcpy(&off32, ent + 16u, 4u);
            std::memcpy(&sz32,  ent + 20u, 4u);
            sh_off = static_cast<uint64_t>(off32);
            sh_sz  = static_cast<uint64_t>(sz32);
        } else {
            std::memcpy(&sh_off, ent + 24u, 8u);
            std::memcpy(&sh_sz,  ent + 32u, 8u);
        }
    };

    uint32_t str_name = 0u;
    uint64_t str_off = 0u, str_sz = 0u;
    read_sh_entry(shstrndx, str_name, str_off, str_sz);
    (void)str_name;
    if (str_off > elf_size || str_sz > elf_size - str_off || str_sz == 0u) return false;
    const char *shstr = reinterpret_cast<const char *>(elf_data + str_off);

    static constexpr const char *kTargetSec = HTR2_META_SECTION_NAME;
    const size_t kTargetLen = std::strlen(kTargetSec);

    for (uint16_t i = 0u; i < shnum; ++i) {
        uint32_t sname = 0u;
        uint64_t soff = 0u, ssz = 0u;
        read_sh_entry(i, sname, soff, ssz);
        if (static_cast<uint64_t>(sname) >= str_sz) continue;
        const size_t max_len = static_cast<size_t>(str_sz - static_cast<uint64_t>(sname));
        if (max_len <= kTargetLen) continue;
        if (std::memcmp(shstr + sname, kTargetSec, kTargetLen) == 0 && shstr[sname + kTargetLen] == '\0') {
            if (ssz < sizeof(htr2_codegen_meta_t)) return false;
            if (soff > elf_size || sizeof(htr2_codegen_meta_t) > elf_size - soff) return false;
            htr2_codegen_meta_t tmp{};
            std::memcpy(&tmp, elf_data + soff, sizeof(tmp));
            if (tmp.magic != HTR2_META_MAGIC) return false;
            out = tmp;
            return true;
        }
    }
    return false;
}

inline bool parse_htr2_meta_from_so_file(const std::string &so_path, htr2_codegen_meta_t &out) {
    std::memset(&out, 0, sizeof(out));
    std::ifstream f(so_path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff sz = f.tellg();
    if (sz < 52 || sz > (64LL * 1024LL * 1024LL)) return false;
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char *>(buf.data()), sz)) return false;
    return parse_htr2_meta_from_elf_bytes(buf.data(), buf.size(), out);
}

enum class BackendMode : uint8_t {
    HOST_REF           = 0,
    FASTRPC_CDSP       = 1,
    CHAIN_AUDIT_DRYRUN = 2,
};

struct ChainAuditCounters {
    uint64_t batches              = 0u;
    uint64_t ops                  = 0u;
    uint64_t fastrpc_chunks       = 0u;
    uint64_t fused_next_norms     = 0u;
    uint64_t op23_shared_acts     = 0u;
    uint64_t op23_bf16_rot        = 0u;
    uint64_t qkv_f16_ops          = 0u;
    uint64_t act_f16_ops          = 0u;
    uint64_t prepacked_v_ops      = 0u;
    uint64_t op23_scaled_fp16     = 0u;
    uint64_t v6x_qkv_ops          = 0u;
    uint64_t v6x_out_res_ops      = 0u;
    uint64_t v6x_ffn_swiglu_ops   = 0u;
    uint64_t v6x_w2_postnorm_ops  = 0u;
    uint64_t v6x_prefused_mod_ops = 0u;
    uint64_t v6x_fp16_res_ops     = 0u;
    uint64_t v6x_f32_res_ops      = 0u;
    uint64_t attn_v7_ops          = 0u;
    uint64_t op20_safe_fp16_ops   = 0u;
    uint64_t op20_w8a8x2_ops      = 0u;
    uint64_t op20_w8a8x2_bf16_bad = 0u;
    uint64_t op20_vlut4_ops       = 0u;
    uint64_t op20_mulscale_m8_ops = 0u;
    uint64_t op20_htr_hint_ops    = 0u;
    uint64_t sparse_norm_ops      = 0u;
    uint64_t spnorm_op101_ops     = 0u;
    uint64_t spnorm_op101_f16_ops = 0u;
    uint64_t spnorm_op102_ops     = 0u;
    uint64_t v6x_nf4_op92_ops     = 0u;
    uint64_t op23_nf4_ops         = 0u;
    uint64_t op23_i8_v79_ops      = 0u;
    uint64_t op20_w8a8x2_fast_ops = 0u;
    uint64_t op20_w8a8x2_dense_ops= 0u;
    uint64_t v6x_qkv_strip_ops    = 0u;
    uint64_t op20_inline_hot_ops  = 0u;
    uint64_t max_batch_ops_seen   = 0u;
};

struct BackendIoCounters {
    uint64_t fastrpc_submits         = 0u;
    uint64_t fastrpc_nop_submits     = 0u;
    uint64_t dma_sync_to_dev_calls   = 0u;
    uint64_t dma_sync_to_dev_bytes   = 0u;
    uint64_t dma_sync_from_dev_calls = 0u;
    uint64_t dma_sync_from_dev_bytes = 0u;
};

struct StaticPrewarmEntry {
    const HfDmaBuffer *buf              = nullptr;
    bool               needs_dsp_l2_inv = true;
};

inline size_t prewarm_touch_host_pages(const void *ptr, size_t nbytes, bool advise_willneed = true) {
    if (!ptr || nbytes == 0u) return 0u;
#if defined(__linux__) || defined(__ANDROID__)
    if (advise_willneed && nbytes >= 4096u) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        const uintptr_t page_base = addr & ~static_cast<uintptr_t>(4095u);
        const size_t span = (addr - page_base) + nbytes;
        (void)::madvise(reinterpret_cast<void *>(page_base), span, MADV_WILLNEED);
    }
#else
    (void)advise_willneed;
#endif
    const volatile uint8_t *p = static_cast<const volatile uint8_t *>(ptr);
    uint8_t sink = 0u;
    size_t pages = 0u;
    for (size_t off = 0u; off < nbytes; off += 4096u) {
        sink ^= p[off];
        ++pages;
    }
    sink ^= p[nbytes - 1u];
    std::atomic_signal_fence(std::memory_order_seq_cst);
    (void)sink;
    return pages;
}

class HfHeteroBackend {
public:
    HfHeteroBackend() : gpu_slot_(std::make_unique<NullAdrenoGpuBackend>()) {}
    ~HfHeteroBackend() { close(); }

    HfHeteroBackend(const HfHeteroBackend &) = delete;
    HfHeteroBackend &operator=(const HfHeteroBackend &) = delete;

    bool init_host_ref(uint32_t sim_arch = HF_TARGET_HEXAGON_V81) {
        close();
        mode_ = BackendMode::HOST_REF;
        std::memset(&prof_, 0, sizeof(prof_));
        prof_.magic        = HF_ABI_MAGIC;
        prof_.abi_version  = HF_ABI_VERSION;
        prof_.target_arch  = (sim_arch == HF_TARGET_HEXAGON_V79) ? HF_TARGET_HEXAGON_V79 : HF_TARGET_HEXAGON_V81;
        prof_.hvx_arch     = prof_.target_arch;
        prof_.hmx_arch     = prof_.target_arch;
        prof_.n_hvx_units  = (prof_.target_arch >= 81u) ? 8u : 6u;
        prof_.n_dma_workers= (prof_.target_arch >= 81u) ? 3u : 1u;
        prof_.n_hw_threads = (prof_.target_arch >= 81u) ? 12u : 8u;
        prof_.vtcm_total_kb= 8192u;
        prof_.vtcm_acq_kb  = 8192u;
        prof_.dsp_mhz_x10  = 21120u;
        prof_.hmx_mhz_x10  = (prof_.target_arch >= 81u) ? 17856u : 12096u;
        prof_.feat_mask    = HF_FEAT_HMX_FP16 | HF_FEAT_HMX_INT8 | HF_FEAT_HMX_INT4_1X |
                             HF_FEAT_HMX_INT4_2X | HF_FEAT_HMX_FP8_IN |
                             HF_FEAT_HVX_VLUT32_1LVL | HF_FEAT_HVX_VLUT32_2LVL |
                             HF_FEAT_HVX_FWHT32_0Q | HF_FEAT_HMX_SWAPACC | HF_FEAT_DMA_ASYNC_DB |
                             HF_FEAT_V6X_MEGATILE | HF_FEAT_V6X_F32_RES | HF_FEAT_BATCH_128 |
                             HF_FEAT_OP20_INLINE_SPNORM_HOT | HF_FEAT_V6X_QKV_STRIP_OFFSET;
        if (prof_.target_arch >= 81u) {
            prof_.feat_mask |= HF_FEAT_HMX_FP8_OUT_V81 | HF_FEAT_HVX_V81_F8_ENC | HF_FEAT_V6X_HMX_HW_BIAS;
        }
        prof_.reserved[0] |= HF_FEAT2_VAE_HTP_W8A8_U8;
        if (gpu_slot_ && gpu_slot_->is_available()) prof_.feat_mask |= HF_FEAT_ADRENO_GPU_SLOT;
        loaded_so_ = default_skel_so((prof_.target_arch >= HF_TARGET_HEXAGON_V81) ? 660 : 618);
        v6x_test_override_ = -1;
        v6x_f32_res_test_override_ = -1;
        ready_ = true;
        return true;
    }

    static std::string default_skel_so(int soc_id) {
        return (soc_id == 660) ? "libhf_prod_v81_skel.so" : "libhf_prod_v79_skel.so";
    }

    static bool is_v6_skel_name(const std::string &so) {
        return (so == "libhf_prod_v81_skel.so") ||
               (so == "libhf_prod_v79_skel.so") ||
               (so.find("libhf_prod_v6p1_") != std::string::npos) ||
               (so.find("libhf_prod_v6_") != std::string::npos) ||
               (so.find("libhf_prod_v6x_") != std::string::npos) ||
               (so.find("libhf_prod_v7_") != std::string::npos) ||
               (so.find("libhf_prod_v73_") != std::string::npos) ||
               (so.find("libhf_prod_v74_") != std::string::npos) ||
               (so.find("libhf_prod_htr_v7_") != std::string::npos);
    }

    static bool is_spnorm_skel_name(const std::string &so) {
        return (so == "libhf_prod_v81_skel.so") ||
               (so == "libhf_prod_v79_skel.so") ||
               (so.find("v7_surgical") != std::string::npos) ||
               (so.find("h503_spnorm") != std::string::npos) ||
               (so.find("v72_") != std::string::npos) ||
               (so.find("v73_") != std::string::npos) ||
               (so.find("v74_") != std::string::npos);
    }

    bool init_chain_audit(uint32_t sim_arch = HF_TARGET_HEXAGON_V81) {
        if (!init_host_ref(sim_arch)) return false;
        mode_ = BackendMode::CHAIN_AUDIT_DRYRUN;
        reset_chain_audit_counters();
        return true;
    }

    void set_loaded_so_for_audit(const std::string &so_name) {
        if (mode_ != BackendMode::FASTRPC_CDSP) {
            loaded_so_ = so_name;
            v6x_test_override_ = -1;
            v6x_f32_res_test_override_ = -1;
        }
    }

    void set_feat_mask_for_test(uint32_t mask) {
        if (mode_ != BackendMode::FASTRPC_CDSP) prof_.feat_mask = mask;
    }

    void set_v6x_feat_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        const uint32_t v6_bits = HF_FEAT_V6X_MEGATILE | HF_FEAT_V6X_F32_RES;
        if (enable) prof_.feat_mask |= v6_bits;
        else        prof_.feat_mask &= ~(v6_bits | HF_FEAT_V6X_HMX_HW_BIAS);
        v6x_test_override_ = enable ? 1 : 0;
        v6x_f32_res_test_override_ = enable ? 1 : 0;
    }

    void set_v6x_f32_res_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        if (enable) prof_.feat_mask |= HF_FEAT_V6X_F32_RES;
        else        prof_.feat_mask &= ~HF_FEAT_V6X_F32_RES;
        v6x_f32_res_test_override_ = enable ? 1 : 0;
    }

    void set_v6x_nf4_feat_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        if (enable) prof_.feat_mask |= HF_FEAT_V6X_NF4_VLUT32;
        else        prof_.feat_mask &= ~HF_FEAT_V6X_NF4_VLUT32;
    }

    void set_sparse_norm_feat_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        if (enable) prof_.feat_mask |= HF_FEAT_SPARSE_NORM_HVX;
        else        prof_.feat_mask &= ~HF_FEAT_SPARSE_NORM_HVX;
    }

    void set_op20_inline_spnorm_feat_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        if (enable) prof_.feat_mask |= HF_FEAT_OP20_INLINE_SPNORM_HOT;
        else        prof_.feat_mask &= ~HF_FEAT_OP20_INLINE_SPNORM_HOT;
    }

    void set_v6x_qkv_strip_feat_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        if (enable) prof_.feat_mask |= HF_FEAT_V6X_QKV_STRIP_OFFSET;
        else        prof_.feat_mask &= ~HF_FEAT_V6X_QKV_STRIP_OFFSET;
    }

    bool supports_op20_inline_spnorm_hot() const {
        return ready_ && ((prof_.feat_mask & HF_FEAT_OP20_INLINE_SPNORM_HOT) != 0u);
    }

    bool supports_v6x_qkv_strip_offset() const {
        return supports_v6x_megatile() && ((prof_.feat_mask & HF_FEAT_V6X_QKV_STRIP_OFFSET) != 0u);
    }

    bool supports_v6x_nf4_vlut32() const {
        if (!supports_v6x_megatile()) return false;

        return (prof_.feat_mask & HF_FEAT_V6X_NF4_VLUT32) != 0u;
    }

    bool supports_sparse_norm_hvx() const {
        if (!ready_) return false;
        if ((prof_.feat_mask & HF_FEAT_SPARSE_NORM_HVX) != 0u) return true;
        if (mode_ == BackendMode::FASTRPC_CDSP && is_spnorm_skel_name(loaded_so_)) return true;
        return false;
    }

    bool supports_v6x_megatile() const {
        if (!ready_) return false;
        if (mode_ != BackendMode::FASTRPC_CDSP && v6x_test_override_ >= 0) {
            return v6x_test_override_ != 0;
        }
        return ((prof_.feat_mask & HF_FEAT_V6X_MEGATILE) != 0u) || is_v6_skel_name(loaded_so_);
    }

    bool supports_v6x_fp16_residual() const {
        return supports_v6x_megatile();
    }

    bool supports_v6x_f32_residual() const {
        if (!supports_v6x_megatile()) return false;
        if (mode_ != BackendMode::FASTRPC_CDSP && v6x_f32_res_test_override_ >= 0) {
            return v6x_f32_res_test_override_ != 0;
        }
        return ((prof_.feat_mask & HF_FEAT_V6X_F32_RES) != 0u);
    }

    void set_v6x_bf16_res_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        if (enable) prof_.reserved[0] |= HF_FEAT2_V6X_BF16_RES;
        else        prof_.reserved[0] &= ~HF_FEAT2_V6X_BF16_RES;
    }

    void set_v6x_protob_hot64_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        if (enable) prof_.reserved[0] |= HF_FEAT2_V6X_PROTOB_HOT64;
        else        prof_.reserved[0] &= ~HF_FEAT2_V6X_PROTOB_HOT64;
    }

    bool supports_v6x_bf16_residual() const {
        return supports_v6x_megatile() && ((prof_.reserved[0] & HF_FEAT2_V6X_BF16_RES) != 0u);
    }

    bool supports_v6x_protob_hot64() const {
        return supports_v6x_megatile() && ((prof_.reserved[0] & HF_FEAT2_V6X_PROTOB_HOT64) != 0u);
    }

    void set_vae_htp_w8a8_u8_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        if (enable) prof_.reserved[0] |= HF_FEAT2_VAE_HTP_W8A8_U8;
        else        prof_.reserved[0] &= ~HF_FEAT2_VAE_HTP_W8A8_U8;
    }

    bool supports_vae_htp_w8a8_u8() const {
        return ready_ && ((prof_.reserved[0] & HF_FEAT2_VAE_HTP_W8A8_U8) != 0u);
    }

    bool supports_v6x_hmx_hw_bias() const {
        return ready_ && ((prof_.feat_mask & HF_FEAT_V6X_HMX_HW_BIAS) != 0u);
    }

    bool supports_htr2_dispatch() const {
        return ready_ && ((prof_.feat_mask & HF_FEAT_HTR2_DISPATCH) != 0u);
    }

    bool supports_htr2_proto_b_5op() const {
        return supports_htr2_dispatch() && ((prof_.feat_mask & HF_FEAT_HTR2_PROTO_B_5OP) != 0u);
    }

    bool supports_htr2_vlut4_2l_v6x() const {
        return supports_htr2_dispatch() && ((prof_.feat_mask & HF_FEAT_HTR2_VLUT4_2L_V6X) != 0u);
    }

    bool supports_htr2_int4_2x_v6x() const {
        return supports_htr2_dispatch() && ((prof_.feat_mask & HF_FEAT_HTR2_INT4_2X_V6X) != 0u);
    }

    bool supports_htr2_vtcm_ffn_casc() const {
        return supports_htr2_dispatch() && ((prof_.feat_mask & HF_FEAT_HTR2_VTCM_FFN_CASC) != 0u);
    }

    bool supports_hwdec_fp4() const {
        return ready_ && ((prof_.feat_mask & HF_FEAT_HWDEC_FP4_A1A2A3) != 0u);
    }

    bool supports_nf4_2l() const {
        return ready_ && ((prof_.feat_mask & HF_FEAT_NF4_2L_KH32) != 0u);
    }

    bool supports_nf4_2l_protob() const {
        return ready_ && ((prof_.feat_mask & HF_FEAT_NF4_2L_PROTOB) != 0u);
    }

    bool supports_nf4_2l_kv() const {
        return ready_ && ((prof_.feat_mask & HF_FEAT_NF4_2L_KV) != 0u);
    }

    bool supports_attn_v9_sparse() const {
        return ready_ && ((prof_.feat_mask & HF_FEAT_ATTN_V9_SPARSE) != 0u);
    }

    void set_htr2_feat_for_test(bool enable, uint32_t sub_mask = HF_FEAT_MASK_HTR2_ALL) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        const uint32_t bits = sub_mask & HF_FEAT_MASK_HTR2_ALL;
        if (enable) prof_.feat_mask |= (bits | HF_FEAT_HTR2_DISPATCH);
        else        prof_.feat_mask &= ~HF_FEAT_MASK_HTR2_ALL;
    }

    void set_hwdec_fp4_feat_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        if (enable) prof_.feat_mask |= HF_FEAT_HWDEC_FP4_A1A2A3;
        else        prof_.feat_mask &= ~HF_FEAT_HWDEC_FP4_A1A2A3;
    }

    void set_nf4_2l_feat_for_test(bool enable, bool protob = true, bool kv = true) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        const uint32_t bits = HF_FEAT_NF4_2L_KH32
                            | (protob ? HF_FEAT_NF4_2L_PROTOB : 0u)
                            | (kv ? HF_FEAT_NF4_2L_KV : 0u);
        if (enable) prof_.feat_mask |= bits;
        else        prof_.feat_mask &= ~(HF_FEAT_NF4_2L_KH32 | HF_FEAT_NF4_2L_PROTOB | HF_FEAT_NF4_2L_KV);
    }

    void set_attn_v9s_feat_for_test(bool enable) {
        if (mode_ == BackendMode::FASTRPC_CDSP) return;
        if (enable) prof_.feat_mask |= HF_FEAT_ATTN_V9_SPARSE;
        else        prof_.feat_mask &= ~HF_FEAT_ATTN_V9_SPARSE;
    }

    bool has_htr2_codegen_meta() const { return has_htr2_meta_; }
    const htr2_codegen_meta_t &htr2_codegen_meta() const { return htr2_meta_; }

    bool probe_htr2_meta_from_file(const std::string &so_path) {
        htr2_codegen_meta_t tmp{};
        has_htr2_meta_ = parse_htr2_meta_from_so_file(so_path, tmp);
        htr2_meta_ = has_htr2_meta_ ? tmp : htr2_codegen_meta_t{};
        return has_htr2_meta_;
    }

    bool probe_htr2_meta_from_bytes(const uint8_t *elf_data, size_t elf_size) {
        htr2_codegen_meta_t tmp{};
        has_htr2_meta_ = parse_htr2_meta_from_elf_bytes(elf_data, elf_size, tmp);
        htr2_meta_ = has_htr2_meta_ ? tmp : htr2_codegen_meta_t{};
        return has_htr2_meta_;
    }

    void reset_fastrpc_submit_count() const {
        fastrpc_submits_.store(0u, std::memory_order_relaxed);
        fastrpc_nop_submits_.store(0u, std::memory_order_relaxed);
    }

    static std::atomic<int> &op_breakdown_override_slot() {
        static std::atomic<int> ov{-1};
        return ov;
    }

    static void set_op_breakdown_override(int mode) {
        op_breakdown_override_slot().store(mode, std::memory_order_release);
    }

    static bool op_breakdown_enabled() {
        const int ov = op_breakdown_override_slot().load(std::memory_order_acquire);
        if (ov == 0) return false;
        if (ov == 1) return true;
        const char *e = std::getenv("HF_OP_BREAKDOWN");
        return (e && (e[0] == '1' || e[0] == 't' || e[0] == 'T'));
    }

    void reset_op_breakdown() const {
        const bool en = op_breakdown_enabled();
        op_bd_active_.store(en, std::memory_order_relaxed);
        if (!en) return;
        for (size_t i = 0u; i < kOpBreakdownMaxId; ++i) {
            op_bd_[i].calls.store(0u, std::memory_order_relaxed);
            op_bd_[i].us_sum.store(0u, std::memory_order_relaxed);
        }
    }

    bool op_breakdown_active() const noexcept {
        return op_bd_active_.load(std::memory_order_relaxed);
    }

    void record_op_breakdown(uint32_t op_id, uint64_t us_elapsed) const noexcept {
        const size_t slot = (op_id < kOpBreakdownMaxId) ? static_cast<size_t>(op_id) : (kOpBreakdownMaxId - 1u);
        op_bd_[slot].calls.fetch_add(1u, std::memory_order_relaxed);
        op_bd_[slot].us_sum.fetch_add(us_elapsed, std::memory_order_relaxed);
    }

    void dump_op_breakdown(uint16_t rank, uint32_t job_id) const {
        if (!op_bd_active_.load(std::memory_order_relaxed)) return;
        static constexpr uint32_t kKeyOps[] = {90u, 81u, 91u, 92u, 93u, 20u, 89u, 70u, 71u, 72u};
        bool printed[kOpBreakdownMaxId]{};
        uint64_t total_us = 0u;
        uint64_t total_calls = 0u;
        for (size_t i = 0u; i < kOpBreakdownMaxId; ++i) {
            total_calls += op_bd_[i].calls.load(std::memory_order_relaxed);
            total_us    += op_bd_[i].us_sum.load(std::memory_order_relaxed);
        }
        std::string line;
        char hdr[128];
        std::snprintf(hdr, sizeof(hdr),
                      "[K6-OP-BREAKDOWN] rank=%u job=%u total_dsp_ms=%.2f total_ops=%llu |",
                      static_cast<unsigned>(rank), static_cast<unsigned>(job_id),
                      static_cast<double>(total_us) * 1e-3,
                      static_cast<unsigned long long>(total_calls));
        line += hdr;
        auto append_op = [&](size_t id) {
            const uint64_t cnt = op_bd_[id].calls.load(std::memory_order_relaxed);
            if (cnt == 0u) return;
            const uint64_t us = op_bd_[id].us_sum.load(std::memory_order_relaxed);
            char buf[64];
            if (id + 1u == kOpBreakdownMaxId) {
                std::snprintf(buf, sizeof(buf), " op_other=%.2fms(%llu)",
                              static_cast<double>(us) * 1e-3, static_cast<unsigned long long>(cnt));
            } else {
                std::snprintf(buf, sizeof(buf), " op%zu=%.2fms(%llu)",
                              id, static_cast<double>(us) * 1e-3, static_cast<unsigned long long>(cnt));
            }
            line += buf;
        };
        for (uint32_t kid : kKeyOps) {
            if (kid < kOpBreakdownMaxId) {
                printed[kid] = true;
                append_op(kid);
            }
        }
        for (size_t i = 0u; i < kOpBreakdownMaxId; ++i) {
            if (!printed[i]) append_op(i);
        }
        std::fprintf(stderr, "%s\n", line.c_str());
        std::fflush(stderr);
    }

    uint64_t fastrpc_submit_count() const {
        return fastrpc_submits_.load(std::memory_order_relaxed);
    }

    void reset_io_counters() const {
        fastrpc_submits_.store(0u, std::memory_order_relaxed);
        fastrpc_nop_submits_.store(0u, std::memory_order_relaxed);
        dma_sync_to_dev_calls_.store(0u, std::memory_order_relaxed);
        dma_sync_to_dev_bytes_.store(0u, std::memory_order_relaxed);
        dma_sync_from_dev_calls_.store(0u, std::memory_order_relaxed);
        dma_sync_from_dev_bytes_.store(0u, std::memory_order_relaxed);
    }

    BackendIoCounters io_counters() const {
        BackendIoCounters c{};
        c.fastrpc_submits         = fastrpc_submits_.load(std::memory_order_relaxed);
        c.fastrpc_nop_submits     = fastrpc_nop_submits_.load(std::memory_order_relaxed);
        c.dma_sync_to_dev_calls   = dma_sync_to_dev_calls_.load(std::memory_order_relaxed);
        c.dma_sync_to_dev_bytes   = dma_sync_to_dev_bytes_.load(std::memory_order_relaxed);
        c.dma_sync_from_dev_calls = dma_sync_from_dev_calls_.load(std::memory_order_relaxed);
        c.dma_sync_from_dev_bytes = dma_sync_from_dev_bytes_.load(std::memory_order_relaxed);
        return c;
    }

    size_t effective_max_batch_ops() const {
        static const size_t env_cap = []() -> size_t {
            const char *e = std::getenv("HF_MAX_BATCH_OPS_OVERRIDE");
            if (!e || !e[0]) return 0u;
            const unsigned long v = std::strtoul(e, nullptr, 10);
            if (v == 0ul) return 0u;
            return std::min<size_t>(static_cast<size_t>(v), static_cast<size_t>(HF_MAX_BATCH_OPS));
        }();
        if (env_cap > 0u) return env_cap;
        if ((prof_.feat_mask & HF_FEAT_BATCH_64_ONLY) != 0u) return 64u;
        if ((prof_.feat_mask & HF_FEAT_BATCH_128) != 0u) return static_cast<size_t>(HF_MAX_BATCH_OPS);
        if (prof_.abi_version >= HF_ABI_VERSION) return static_cast<size_t>(HF_MAX_BATCH_OPS);
        return 64u;
    }

    void reset_chain_audit_counters() const {
        audit_batches_.store(0u, std::memory_order_relaxed);
        audit_ops_.store(0u, std::memory_order_relaxed);
        audit_fastrpc_chunks_.store(0u, std::memory_order_relaxed);
        audit_fused_next_norms_.store(0u, std::memory_order_relaxed);
        audit_op23_shared_acts_.store(0u, std::memory_order_relaxed);
        audit_op23_bf16_rot_.store(0u, std::memory_order_relaxed);
        audit_qkv_f16_ops_.store(0u, std::memory_order_relaxed);
        audit_act_f16_ops_.store(0u, std::memory_order_relaxed);
        audit_prepacked_v_ops_.store(0u, std::memory_order_relaxed);
        audit_op23_scaled_fp16_.store(0u, std::memory_order_relaxed);
        audit_v6x_qkv_ops_.store(0u, std::memory_order_relaxed);
        audit_v6x_out_res_ops_.store(0u, std::memory_order_relaxed);
        audit_v6x_ffn_swiglu_ops_.store(0u, std::memory_order_relaxed);
        audit_v6x_w2_postnorm_ops_.store(0u, std::memory_order_relaxed);
        audit_v6x_prefused_mod_ops_.store(0u, std::memory_order_relaxed);
        audit_v6x_fp16_res_ops_.store(0u, std::memory_order_relaxed);
        audit_v6x_f32_res_ops_.store(0u, std::memory_order_relaxed);
        audit_attn_v7_ops_.store(0u, std::memory_order_relaxed);
        audit_op20_safe_fp16_ops_.store(0u, std::memory_order_relaxed);
        audit_op20_w8a8x2_ops_.store(0u, std::memory_order_relaxed);
        audit_op20_w8a8x2_bf16_bad_.store(0u, std::memory_order_relaxed);
        audit_op20_vlut4_ops_.store(0u, std::memory_order_relaxed);
        audit_op20_mulscale_m8_ops_.store(0u, std::memory_order_relaxed);
        audit_op20_htr_hint_ops_.store(0u, std::memory_order_relaxed);
        audit_sparse_norm_ops_.store(0u, std::memory_order_relaxed);
        audit_spnorm_op101_ops_.store(0u, std::memory_order_relaxed);
        audit_spnorm_op101_f16_ops_.store(0u, std::memory_order_relaxed);
        audit_spnorm_op102_ops_.store(0u, std::memory_order_relaxed);
        audit_v6x_nf4_op92_ops_.store(0u, std::memory_order_relaxed);
        audit_op23_nf4_ops_.store(0u, std::memory_order_relaxed);
        audit_op23_i8_v79_ops_.store(0u, std::memory_order_relaxed);
        audit_op20_w8a8x2_fast_ops_.store(0u, std::memory_order_relaxed);
        audit_op20_w8a8x2_dense_ops_.store(0u, std::memory_order_relaxed);
        audit_v6x_qkv_strip_ops_.store(0u, std::memory_order_relaxed);
        audit_op20_inline_hot_ops_.store(0u, std::memory_order_relaxed);
        audit_max_batch_ops_seen_.store(0u, std::memory_order_relaxed);
    }

    ChainAuditCounters chain_audit_counters() const {
        ChainAuditCounters c{};
        c.batches              = audit_batches_.load(std::memory_order_relaxed);
        c.ops                  = audit_ops_.load(std::memory_order_relaxed);
        c.fastrpc_chunks       = audit_fastrpc_chunks_.load(std::memory_order_relaxed);
        c.fused_next_norms     = audit_fused_next_norms_.load(std::memory_order_relaxed);
        c.op23_shared_acts     = audit_op23_shared_acts_.load(std::memory_order_relaxed);
        c.op23_bf16_rot        = audit_op23_bf16_rot_.load(std::memory_order_relaxed);
        c.qkv_f16_ops          = audit_qkv_f16_ops_.load(std::memory_order_relaxed);
        c.act_f16_ops          = audit_act_f16_ops_.load(std::memory_order_relaxed);
        c.prepacked_v_ops      = audit_prepacked_v_ops_.load(std::memory_order_relaxed);
        c.op23_scaled_fp16     = audit_op23_scaled_fp16_.load(std::memory_order_relaxed);
        c.v6x_qkv_ops          = audit_v6x_qkv_ops_.load(std::memory_order_relaxed);
        c.v6x_out_res_ops      = audit_v6x_out_res_ops_.load(std::memory_order_relaxed);
        c.v6x_ffn_swiglu_ops   = audit_v6x_ffn_swiglu_ops_.load(std::memory_order_relaxed);
        c.v6x_w2_postnorm_ops  = audit_v6x_w2_postnorm_ops_.load(std::memory_order_relaxed);
        c.v6x_prefused_mod_ops = audit_v6x_prefused_mod_ops_.load(std::memory_order_relaxed);
        c.v6x_fp16_res_ops     = audit_v6x_fp16_res_ops_.load(std::memory_order_relaxed);
        c.v6x_f32_res_ops      = audit_v6x_f32_res_ops_.load(std::memory_order_relaxed);
        c.attn_v7_ops          = audit_attn_v7_ops_.load(std::memory_order_relaxed);
        c.op20_safe_fp16_ops   = audit_op20_safe_fp16_ops_.load(std::memory_order_relaxed);
        c.op20_w8a8x2_ops      = audit_op20_w8a8x2_ops_.load(std::memory_order_relaxed);
        c.op20_w8a8x2_bf16_bad = audit_op20_w8a8x2_bf16_bad_.load(std::memory_order_relaxed);
        c.op20_vlut4_ops       = audit_op20_vlut4_ops_.load(std::memory_order_relaxed);
        c.op20_mulscale_m8_ops = audit_op20_mulscale_m8_ops_.load(std::memory_order_relaxed);
        c.op20_htr_hint_ops    = audit_op20_htr_hint_ops_.load(std::memory_order_relaxed);
        c.sparse_norm_ops      = audit_sparse_norm_ops_.load(std::memory_order_relaxed);
        c.spnorm_op101_ops     = audit_spnorm_op101_ops_.load(std::memory_order_relaxed);
        c.spnorm_op101_f16_ops = audit_spnorm_op101_f16_ops_.load(std::memory_order_relaxed);
        c.spnorm_op102_ops     = audit_spnorm_op102_ops_.load(std::memory_order_relaxed);
        c.v6x_nf4_op92_ops     = audit_v6x_nf4_op92_ops_.load(std::memory_order_relaxed);
        c.op23_nf4_ops         = audit_op23_nf4_ops_.load(std::memory_order_relaxed);
        c.op23_i8_v79_ops      = audit_op23_i8_v79_ops_.load(std::memory_order_relaxed);
        c.op20_w8a8x2_fast_ops = audit_op20_w8a8x2_fast_ops_.load(std::memory_order_relaxed);
        c.op20_w8a8x2_dense_ops= audit_op20_w8a8x2_dense_ops_.load(std::memory_order_relaxed);
        c.v6x_qkv_strip_ops    = audit_v6x_qkv_strip_ops_.load(std::memory_order_relaxed);
        c.op20_inline_hot_ops  = audit_op20_inline_hot_ops_.load(std::memory_order_relaxed);
        c.max_batch_ops_seen   = audit_max_batch_ops_seen_.load(std::memory_order_relaxed);
        return c;
    }

    static int detect_soc_id() {
        std::ifstream f("/sys/devices/soc0/soc_id");
        int id = 0;
        if (f) f >> id;
        return id;
    }

    bool init_fastrpc(const std::string &dsp_dir, uint32_t n_hvx_req = 0u,
                      const std::string &so_override = "") {
        close();
#if defined(HF_ENABLE_FASTRPC) && defined(__ANDROID__)
        struct remote_rpc_control_unsigned_module u{};
        u.domain = CDSP_DOMAIN_ID;
        u.enable = 1;
        remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof(u));

        struct remote_rpc_control_latency lat{};
        lat.enable  = RPC_POLL_QOS;
        lat.latency = 0;
        remote_handle_control(DSPRPC_CONTROL_LATENCY, &lat, sizeof(lat));

        const int sid = detect_soc_id();
        std::vector<std::string> candidates;
        if (!so_override.empty()) {
            candidates.push_back(so_override);
        } else {
            candidates.push_back(default_skel_so(sid));
        }
        int rc = AEE_EFAILED;
        std::string prod_so = candidates.front();
        for (const auto &cand : candidates) {
            prod_so = cand;
            std::string uri = "file:///" + dsp_dir + "/" + prod_so +
                              "?hf_hetero_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp";
            rc = hf_hetero_iface_open(uri.c_str(), &cdsp_handle_);
            if (rc != AEE_SUCCESS || !cdsp_handle_) {
                uri = "file:///" + prod_so + "?hf_hetero_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp";
                rc = hf_hetero_iface_open(uri.c_str(), &cdsp_handle_);
            }
            if (rc == AEE_SUCCESS && cdsp_handle_) break;
        }
        loaded_so_ = prod_so;
        if (rc != AEE_SUCCESS || !cdsp_handle_) {
            std::fprintf(stderr, "[HF-PROD-DSP] hf_hetero_iface_open(%s) failed rc=%d (0x%x)\n",
                         prod_so.c_str(), rc, static_cast<unsigned>(rc));
            return false;
        }
        std::memset(&prof_, 0, sizeof(prof_));
        rc = hf_hetero_iface_init(cdsp_handle_, n_hvx_req,
                                  reinterpret_cast<uint8_t *>(&prof_),
                                  static_cast<int>(sizeof(prof_)));
        if (rc != AEE_SUCCESS || prof_.magic != HF_ABI_MAGIC) {
            std::fprintf(stderr, "[HF-PROD-DSP] hf_hetero_iface_init failed rc=%d magic=0x%08x\n",
                         rc, prof_.magic);
            close();
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(warm_mu_);
            warmed_vas_.clear();
        }
        has_htr2_meta_ = parse_htr2_meta_from_so_file(dsp_dir + "/" + prod_so, htr2_meta_);
        mode_  = BackendMode::FASTRPC_CDSP;
        ready_ = true;
        return true;
#else
        (void)dsp_dir; (void)n_hvx_req; (void)so_override;
        std::fprintf(stderr, "[HF-PROD-DSP] FastRPC not enabled in this build; use init_host_ref()\n");
        return false;
#endif
    }

    void close() {
#if defined(HF_ENABLE_FASTRPC) && defined(__ANDROID__)
        if (cdsp_handle_) {
            hf_hetero_iface_close_res(cdsp_handle_);
            hf_hetero_iface_close(cdsp_handle_);
            cdsp_handle_ = 0;
        }
#endif
        {
            std::lock_guard<std::mutex> lk(warm_mu_);
            warmed_vas_.clear();
        }
        has_htr2_meta_ = false;
        std::memset(&htr2_meta_, 0, sizeof(htr2_meta_));
        ready_ = false;
    }

    void attach_gpu_backend(std::unique_ptr<HfGpuOffloadBackend> gpu) {
        gpu_slot_ = gpu ? std::move(gpu) : std::make_unique<NullAdrenoGpuBackend>();
        if (gpu_slot_->is_available()) prof_.feat_mask |= HF_FEAT_ADRENO_GPU_SLOT;
        else                           prof_.feat_mask &= ~HF_FEAT_ADRENO_GPU_SLOT;
    }

    HfGpuOffloadBackend       &gpu_slot()       { return *gpu_slot_; }
    const HfGpuOffloadBackend &gpu_slot() const { return *gpu_slot_; }

    bool                     is_ready() const     { return ready_; }
    BackendMode              mode() const         { return mode_; }
    const hf_arch_profile_t &profile() const      { return prof_; }
    const std::string       &loaded_so() const    { return loaded_so_; }
    bool                     is_v81() const       { return prof_.target_arch >= HF_TARGET_HEXAGON_V81; }
    bool                     has_feat(uint32_t f) const { return (prof_.feat_mask & f) != 0u; }

    HfDispatchTable       &policy_table()       { return policy_; }
    const HfDispatchTable &policy_table() const { return policy_; }

    void stamp_desc(hf_op_desc_t &d, hf_policy_fmt_t pol) const {
        d.magic       = HF_ABI_MAGIC;
        d.abi_version = HF_ABI_VERSION;
        uint32_t op_id = 0u, wfmt = 0u, rot = 0u, act = 0u, flg = 0u, gsz = 0u;
        hf_policy_to_op_fields(pol, &op_id, &wfmt, &rot, &act, &flg, &gsz);
        if (d.op_id == 0u) d.op_id = op_id;
        d.weight_fmt = wfmt;
        d.rot_mode   = rot;
        d.act_mode   = act;
        d.flags     |= flg;
        if (gsz > 0u && d.group_size == 0u) d.group_size = gsz;
        if (has_feat(HF_FEAT_HMX_SWAPACC)) d.flags |= HF_FLAG_USE_SWAPACC;
        d.target_hint = HF_TARGET_AUTO;
    }

    void invalidate_warmed_va(uint64_t va) const {
        if (!va) return;
        std::lock_guard<std::mutex> lk(warm_mu_);
        warmed_vas_.erase(va);
    }

    size_t warmed_va_count() const {
        std::lock_guard<std::mutex> lk(warm_mu_);
        return warmed_vas_.size();
    }

    bool prewarm_static_entries_and_wake_hmx(const std::vector<StaticPrewarmEntry> &entries,
                                             uint32_t &warmed_vas_out,
                                             size_t &pages_touched_out,
                                             double &dsp_ms_out) {
        warmed_vas_out    = 0u;
        pages_touched_out = 0u;
        dsp_ms_out        = 0.0;
        if (!ready_) return false;
        const auto t0 = std::chrono::steady_clock::now();

        struct VaSz { uint64_t va; uint32_t sz; };
        std::vector<VaSz> to_inv;
        to_inv.reserve(entries.size());

        for (const auto &e : entries) {
            if (!e.buf || !e.buf->valid()) continue;
            pages_touched_out += prewarm_touch_host_pages(e.buf->ptr(), e.buf->size(), true);
        }

        {
            std::lock_guard<std::mutex> lk(warm_mu_);
            for (const auto &e : entries) {
                if (!e.buf || !e.buf->valid()) continue;
                const uint64_t va = e.buf->dsp_va();
                if (!va) continue;
                const bool inserted = warmed_vas_.insert(va).second;
                if (inserted && e.needs_dsp_l2_inv && e.buf->size() <= 0xFFFFFFFFULL) {
                    to_inv.push_back(VaSz{va, static_cast<uint32_t>(e.buf->size())});
                }
            }
            warmed_vas_out = static_cast<uint32_t>(warmed_vas_.size());
        }

        std::vector<hf_op_desc_t> batch;
        batch.reserve((to_inv.size() + 7u) / 8u + 1u);
        for (size_t idx = 0u; idx < to_inv.size(); idx += 8u) {
            hf_op_desc_t nop{};
            nop.magic       = HF_ABI_MAGIC;
            nop.abi_version = HF_ABI_VERSION;
            nop.op_id       = HF_OP_NOP;
            nop.flags       = HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
            const size_t rem = std::min<size_t>(8u, to_inv.size() - idx);
            if (rem > 0u) { nop.va_b      = to_inv[idx + 0u].va; nop.size_b      = to_inv[idx + 0u].sz; }
            if (rem > 1u) { nop.va_scale  = to_inv[idx + 1u].va; nop.size_scale  = to_inv[idx + 1u].sz; }
            if (rem > 2u) { nop.va_wsum   = to_inv[idx + 2u].va; nop.size_wsum   = to_inv[idx + 2u].sz; }
            if (rem > 3u) { nop.va_lut    = to_inv[idx + 3u].va; nop.size_lut    = to_inv[idx + 3u].sz; }
            if (rem > 4u) { nop.va_fold   = to_inv[idx + 4u].va; nop.size_fold   = to_inv[idx + 4u].sz; }
            if (rem > 5u) { nop.va_scale2 = to_inv[idx + 5u].va; nop.size_scale2 = to_inv[idx + 5u].sz; }
            if (rem > 6u) { nop.va_scale3 = to_inv[idx + 6u].va; nop.size_scale3 = to_inv[idx + 6u].sz; }
            if (rem > 7u) { nop.va_fold2  = to_inv[idx + 7u].va; nop.size_fold2  = to_inv[idx + 7u].sz; }
            batch.push_back(nop);
        }

        HfDmaBuffer dummy_a, dummy_b, dummy_c;
        const size_t sz_ac = 32u * 32u * sizeof(float);
        const size_t sz_w  = 2048u;
        if (!dummy_a.alloc(*this, sz_ac) || !dummy_b.alloc(*this, sz_w) || !dummy_c.alloc(*this, sz_ac)) {
            return false;
        }
        std::memset(dummy_a.ptr(), 0, sz_ac);
        std::memset(dummy_b.ptr(), 0, sz_w);
        std::memset(dummy_c.ptr(), 0, sz_ac);
        dummy_a.sync_to_device();
        dummy_b.sync_to_device();

        hf_op_desc_t wake{};
        stamp_desc(wake, HF_POLICY_SAFE_FP16);
        wake.m      = 32u;
        wake.n      = 32u;
        wake.k      = 32u;
        wake.va_a   = dummy_a.dsp_va(); wake.size_a = static_cast<uint32_t>(sz_ac);
        wake.va_b   = dummy_b.dsp_va(); wake.size_b = static_cast<uint32_t>(sz_w);
        wake.va_c   = dummy_c.dsp_va(); wake.size_c = static_cast<uint32_t>(sz_ac);
        wake.flags |= (HF_FLAG_A_IS_F32 | HF_FLAG_C_IS_F32);
        batch.push_back(wake);

        std::vector<hf_op_stats_t> per_op;
        hf_op_stats_t agg{};
        const int rc = exec_batch_detailed(batch, per_op, &agg);
        dsp_ms_out = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return (rc == 0 && agg.rc == 0);
    }

    static bool fmt_has_cpu_meta_in_b(uint32_t fmt) {
        return (fmt == 0x1Au) || (fmt >= 0x21u && fmt <= 0x28u);
    }

    static bool op_has_dsp_live_scale2(const hf_op_desc_t &d) {
        if ((d.flags & HF_FLAG_EXT_A_ON_DSP) == 0u || d.va_scale2 == 0u) return false;
        if (d.op_id == HF_OP_V6X_W2_POSTNORM_FUSED &&
            (d.flags & HF_FLAG_V6X_PROTOB_HOT64) != 0u) {
            return true;
        }
        if (d.op_id == HF_OP_GEMM_HETERO &&
            (d.flags & HF_FLAG_OP20_INLINE_HOT_FP16) != 0u) {
            return true;
        }
        return false;
    }

    static hf_op_desc_t make_static_prewarm_nop(const hf_op_desc_t &d) {
        hf_op_desc_t nop{};
        nop.magic       = HF_ABI_MAGIC;
        nop.abi_version = HF_ABI_VERSION;
        nop.op_id       = HF_OP_NOP;

        nop.flags       = HF_FLAG_EXT_A_ON_DSP | HF_FLAG_EXT_C_ON_DSP;
        const bool dma_b_stream = ((d.flags & HF_FLAG_USE_DMA_B) != 0u) && (d.weight_fmt != HF_FMT_FP32);
        if (!dma_b_stream || fmt_has_cpu_meta_in_b(d.weight_fmt)) {
            nop.va_b   = d.va_b;
            nop.size_b = d.size_b;
        }
        nop.va_scale  = d.va_scale;  nop.size_scale  = d.size_scale;
        nop.va_wsum   = d.va_wsum;   nop.size_wsum   = d.size_wsum;
        nop.va_lut    = d.va_lut;    nop.size_lut    = d.size_lut;
        nop.va_fold   = d.va_fold;   nop.size_fold   = d.size_fold;
        if (d.op_id == HF_OP_V6X_W2_POSTNORM_FUSED && (d.flags & HF_FLAG_V6X_PROTOB_HOT64) != 0u) {
            nop.va_scale3 = d.va_scale3; nop.size_scale3 = d.size_scale3;
        } else if (d.op_id == HF_OP_GEMM_HETERO && (d.flags & HF_FLAG_OP20_INLINE_HOT_FP16) != 0u) {
            nop.va_b3 = d.va_b3; nop.size_b3 = d.size_b3;
        }

        return nop;
    }

    void prepare_static_cache_guard_locked(hf_op_desc_t &d_local,
                                           std::vector<hf_op_desc_t> *prewarm_nops = nullptr) const {
        if ((d_local.flags & HF_FLAG_B_STATIC) == 0u) return;
        bool need_inv = false;
        auto chk_va = [&](uint64_t va) {
            if (va && warmed_vas_.find(va) == warmed_vas_.end()) {
                warmed_vas_.insert(va);
                need_inv = true;
            }
        };
        if (d_local.op_id == HF_OP_DIT_RMSNORM_MOD) {
            chk_va(d_local.va_b);
        } else if (d_local.op_id == HF_OP_DIT_QKV_NORM_ROPE_F16) {

            chk_va(d_local.va_b);
            chk_va(d_local.va_scale);
            chk_va(d_local.va_fold);
        } else if (d_local.op_id == HF_OP_DIT_POSTNORM_RES_ADD) {

            chk_va(d_local.va_scale);
            if (d_local.flags & HF_FLAG_EXT_FUSE_NEXT_NORM) chk_va(d_local.va_scale2);
        } else if (d_local.op_id == HF_OP_V6X_QKV_FUSED) {

            chk_va(d_local.va_b);
            chk_va(d_local.va_scale);
            chk_va(d_local.va_wsum);
            chk_va(d_local.va_lut);
            chk_va(d_local.va_fold);
            chk_va(d_local.va_scale2);
            chk_va(d_local.va_scale3);
            chk_va(d_local.va_fold2);
        } else if (d_local.op_id == HF_OP_V6X_OUT_RES_FUSED ||
                   d_local.op_id == HF_OP_V6X_W2_POSTNORM_FUSED) {

            chk_va(d_local.va_b);
            chk_va(d_local.va_scale);
            chk_va(d_local.va_wsum);
            chk_va(d_local.va_lut);
            chk_va(d_local.va_fold);
            if (d_local.op_id == HF_OP_V6X_W2_POSTNORM_FUSED &&
                (d_local.flags & HF_FLAG_V6X_PROTOB_HOT64) != 0u) {
                chk_va(d_local.va_scale3);
            }
        } else if (d_local.op_id == HF_OP_V6X_FFN_SWIGLU_FUSED) {

            chk_va(d_local.va_b);
            chk_va(d_local.va_scale);
            chk_va(d_local.va_wsum);
            chk_va(d_local.va_lut);
            chk_va(d_local.va_fold);
            chk_va(d_local.va_b3);
            chk_va(d_local.va_scale3);
            chk_va(d_local.va_b2);
            chk_va(d_local.va_fold2);
        } else if (d_local.op_id == HF_OP_SPNORM_SPLIT_GATHER) {

            if (d_local.param[0] < 2u) chk_va(d_local.va_lut);
        } else if (d_local.op_id == HF_OP_SPNORM_HOT_FP16_ACC) {

            chk_va(d_local.va_b);
        } else if (d_local.op_id == HF_OP_GEMM_HETERO &&
                   (d_local.flags & HF_FLAG_OP20_INLINE_HOT_FP16) != 0u) {

            chk_va(d_local.va_b);
            chk_va(d_local.va_scale);
            chk_va(d_local.va_wsum);
            chk_va(d_local.va_lut);
            chk_va(d_local.va_fold);
            chk_va(d_local.va_b3);
        } else if (d_local.op_id == HF_OP_VAE_CONV2D_W8A8) {

            chk_va(d_local.va_b);
            chk_va(d_local.va_scale);
            chk_va(d_local.va_wsum);
            chk_va(hf_desc_get_aux_va0(&d_local));
        } else if (d_local.op_id == HF_OP_VAE_CONV2D_FP16) {

            chk_va(d_local.va_b);
            chk_va(d_local.va_scale);
        } else if (d_local.op_id == HF_OP_ELEM_GROUPNORM_SILU) {

            if ((d_local.flags & HF_FLAG_EXT_GN_STATS_ONLY) == 0u) {
                chk_va(d_local.va_b);
                chk_va(d_local.va_scale);
                if ((d_local.flags & HF_FLAG_EXT_VAE_OUT_U8) != 0u) {
                    chk_va(hf_desc_get_aux_va0(&d_local));
                    chk_va(hf_desc_get_aux_va1(&d_local));
                }
            }
        } else if (d_local.op_id == HF_OP_ELEM_NCHW_TRANSPOSE) {
            return;
        } else {
            chk_va(d_local.va_b);
            chk_va(d_local.va_scale);
            chk_va(d_local.va_wsum);
            chk_va(d_local.va_lut);
            chk_va(d_local.va_fold);
            chk_va(d_local.va_b2);
            chk_va(d_local.va_scale2);
            chk_va(d_local.va_b3);
            chk_va(d_local.va_scale3);
            chk_va(d_local.va_fold2);
            if (d_local.op_id == HF_OP_FFN_GATE_UP_FUSED &&
                (d_local.flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) != 0u) {
                chk_va(hf_desc_get_aux_va0(&d_local));
            }
        }
        if (need_inv) {
            if (prewarm_nops && op_has_dsp_live_scale2(d_local)) {

                const hf_op_desc_t nop = make_static_prewarm_nop(d_local);
                if (nop.va_b || nop.va_b3 || nop.va_scale || nop.va_wsum ||
                    nop.va_lut || nop.va_fold || nop.va_scale3) {
                    prewarm_nops->push_back(nop);
                }
            } else {
                d_local.flags &= ~HF_FLAG_B_STATIC;
            }
        }
    }

    void prepare_static_cache_guard(hf_op_desc_t &d_local,
                                    std::vector<hf_op_desc_t> *prewarm_nops = nullptr) const {
        if ((d_local.flags & HF_FLAG_B_STATIC) == 0u) return;
        std::lock_guard<std::mutex> lk(warm_mu_);
        prepare_static_cache_guard_locked(d_local, prewarm_nops);
    }

    void prepare_static_cache_guard_batch(std::vector<hf_op_desc_t> &ops_local,
                                          std::vector<hf_op_desc_t> *prewarm_nops = nullptr) const {
        std::lock_guard<std::mutex> lk(warm_mu_);
        for (auto &d : ops_local) {
            if ((d.flags & HF_FLAG_B_STATIC) != 0u) {
                prepare_static_cache_guard_locked(d, prewarm_nops);
            }
        }
    }

    int exec(const hf_op_desc_t &desc, hf_op_stats_t &stats) const {
        std::memset(&stats, 0, sizeof(stats));
        if (!ready_) {
            stats.rc = -1;
            return -1;
        }
        if (mode_ == BackendMode::FASTRPC_CDSP) {
#if defined(HF_ENABLE_FASTRPC) && defined(__ANDROID__)
            hf_op_desc_t d_local = desc;
            std::vector<hf_op_desc_t> prewarm_nops;
            prepare_static_cache_guard(d_local, &prewarm_nops);
            if (!prewarm_nops.empty()) {
                hf_op_stats_t nop_st{};
                fastrpc_submits_.fetch_add(1u, std::memory_order_relaxed);
                fastrpc_nop_submits_.fetch_add(1u, std::memory_order_relaxed);
                const int pw_rc = hf_hetero_iface_exec(
                    cdsp_handle_,
                    reinterpret_cast<const uint8_t *>(prewarm_nops.data()),
                    static_cast<int>(prewarm_nops.size() * sizeof(hf_op_desc_t)),
                    reinterpret_cast<uint8_t *>(&nop_st),
                    static_cast<int>(sizeof(nop_st)));
                if (pw_rc != 0 || nop_st.rc != 0) {
                    stats.rc = (nop_st.rc != 0) ? nop_st.rc : pw_rc;
                    return (pw_rc != 0) ? pw_rc : nop_st.rc;
                }
            }
            fastrpc_submits_.fetch_add(1u, std::memory_order_relaxed);
            if (d_local.op_id == HF_OP_NOP) {
                fastrpc_nop_submits_.fetch_add(1u, std::memory_order_relaxed);
            }
            const int rc = hf_hetero_iface_exec(cdsp_handle_,
                                                reinterpret_cast<const uint8_t *>(&d_local),
                                                static_cast<int>(sizeof(d_local)),
                                                reinterpret_cast<uint8_t *>(&stats),
                                                static_cast<int>(sizeof(stats)));
            if (op_bd_active_.load(std::memory_order_relaxed)) {
                record_op_breakdown(d_local.op_id, stats.us_elapsed);
            }
            return rc;
#else
            stats.rc = -2;
            return -2;
#endif
        }
        if (mode_ == BackendMode::CHAIN_AUDIT_DRYRUN) {
            fastrpc_submits_.fetch_add(1u, std::memory_order_relaxed);
            if (desc.op_id == HF_OP_NOP) {
                fastrpc_nop_submits_.fetch_add(1u, std::memory_order_relaxed);
            }
            return exec_chain_audit_op(desc, stats);
        }
        return exec_host_ref(desc, stats);
    }

    int exec_batch_detailed(const std::vector<hf_op_desc_t> &ops,
                            std::vector<hf_op_stats_t> &per_op_stats,
                            hf_op_stats_t *agg_out = nullptr) const {
        per_op_stats.assign(ops.size(), hf_op_stats_t{});
        hf_op_stats_t agg{};
        agg.arch_used = prof_.target_arch;
        if (!ready_) {
            agg.rc = -1;
            if (agg_out) *agg_out = agg;
            return -1;
        }
        if (ops.empty()) {
            if (agg_out) *agg_out = agg;
            return 0;
        }
        if (mode_ == BackendMode::FASTRPC_CDSP) {
#if defined(HF_ENABLE_FASTRPC) && defined(__ANDROID__)

            thread_local std::vector<hf_op_desc_t> d_local;
            thread_local std::vector<hf_op_desc_t> prewarm_nops;
            thread_local std::vector<hf_op_stats_t> pw_stats;
            d_local.assign(ops.begin(), ops.end());
            prewarm_nops.clear();
            prepare_static_cache_guard_batch(d_local, &prewarm_nops);

            const size_t max_chunk = effective_max_batch_ops();
            if (!prewarm_nops.empty()) {
                pw_stats.assign(prewarm_nops.size(), hf_op_stats_t{});
                for (size_t off = 0u; off < prewarm_nops.size(); off += max_chunk) {
                    const size_t cur_n = std::min(max_chunk, prewarm_nops.size() - off);
                    fastrpc_submits_.fetch_add(1u, std::memory_order_relaxed);
                    fastrpc_nop_submits_.fetch_add(1u, std::memory_order_relaxed);
                    const int pw_rc = hf_hetero_iface_exec(
                        cdsp_handle_,
                        reinterpret_cast<const uint8_t *>(prewarm_nops.data() + off),
                        static_cast<int>(cur_n * sizeof(hf_op_desc_t)),
                        reinterpret_cast<uint8_t *>(pw_stats.data() + off),
                        static_cast<int>(cur_n * sizeof(hf_op_stats_t)));
                    if (pw_rc != 0) {
                        agg.rc = pw_rc;
                        if (agg_out) *agg_out = agg;
                        return pw_rc;
                    }
                    for (size_t j = 0u; j < cur_n; ++j) {
                        if (pw_stats[off + j].rc != 0) {
                            agg.rc = pw_stats[off + j].rc;
                            if (agg_out) *agg_out = agg;
                            return agg.rc;
                        }
                    }
                }
            }
            for (size_t off = 0u; off < d_local.size(); off += max_chunk) {
                const size_t cur_n = std::min(max_chunk, d_local.size() - off);
                fastrpc_submits_.fetch_add(1u, std::memory_order_relaxed);
                const int rpc_rc = hf_hetero_iface_exec(
                    cdsp_handle_,
                    reinterpret_cast<const uint8_t *>(d_local.data() + off),
                    static_cast<int>(cur_n * sizeof(hf_op_desc_t)),
                    reinterpret_cast<uint8_t *>(per_op_stats.data() + off),
                    static_cast<int>(cur_n * sizeof(hf_op_stats_t)));
                struct HeteroFmtCounters {
                    std::atomic<uint64_t> n_int8{0}, us_int8{0};
                    std::atomic<uint64_t> n_a1{0},   us_a1{0};
                    std::atomic<uint64_t> n_a2{0},   us_a2{0};
                    std::atomic<uint64_t> n_a3{0},   us_a3{0};
                    std::atomic<uint64_t> n_other{0}, n_replay{0}, n_err{0}, n_batches{0};
                    HeteroFmtCounters() {
                        inst_ptr() = this;
                        std::atexit([]() {
                            if (inst_ptr()) inst_ptr()->dump("exit");
                        });
                    }
                    static HeteroFmtCounters *&inst_ptr() {
                        static HeteroFmtCounters *p = nullptr;
                        return p;
                    }
                    void dump(const char *tag) const {
                        std::fprintf(stderr,
                            "[HETERO-STATS:%s] batches=%llu int8=%llu(%.1fms) a1_0x28=%llu(%.1fms) a2_0x26=%llu(%.1fms) a3_0x29=%llu(%.1fms) other=%llu op92_replay=%llu rc_err=%llu\n",
                            tag,
                            static_cast<unsigned long long>(n_batches.load(std::memory_order_relaxed)),
                            static_cast<unsigned long long>(n_int8.load(std::memory_order_relaxed)),
                            static_cast<double>(us_int8.load(std::memory_order_relaxed)) * 1e-3,
                            static_cast<unsigned long long>(n_a1.load(std::memory_order_relaxed)),
                            static_cast<double>(us_a1.load(std::memory_order_relaxed)) * 1e-3,
                            static_cast<unsigned long long>(n_a2.load(std::memory_order_relaxed)),
                            static_cast<double>(us_a2.load(std::memory_order_relaxed)) * 1e-3,
                            static_cast<unsigned long long>(n_a3.load(std::memory_order_relaxed)),
                            static_cast<double>(us_a3.load(std::memory_order_relaxed)) * 1e-3,
                            static_cast<unsigned long long>(n_other.load(std::memory_order_relaxed)),
                            static_cast<unsigned long long>(n_replay.load(std::memory_order_relaxed)),
                            static_cast<unsigned long long>(n_err.load(std::memory_order_relaxed)));
                    }
                };
                static HeteroFmtCounters s_hc;
                static const bool s_trace = (std::getenv("HF_HETERO_TRACE") && std::atoi(std::getenv("HF_HETERO_TRACE")) != 0);
                const bool bd_on = op_bd_active_.load(std::memory_order_relaxed);
                const uint64_t bno = s_hc.n_batches.fetch_add(1u, std::memory_order_relaxed) + 1u;
                bool batch_had_ext = false;
                for (size_t j = 0u; j < cur_n; ++j) {
                    const size_t i = off + j;
                    const auto &st = per_op_stats[i];
                    const auto &desc = d_local[i];
                    if (bd_on) record_op_breakdown(desc.op_id, st.us_elapsed);
                    const uint32_t wf = desc.weight_fmt;
                    if (desc.op_id == HF_OP_GEMM_HETERO || desc.op_id == HF_OP_V6X_QKV_FUSED ||
                        desc.op_id == HF_OP_V6X_OUT_RES_FUSED || desc.op_id == HF_OP_V6X_FFN_SWIGLU_FUSED ||
                        desc.op_id == HF_OP_V6X_W2_POSTNORM_FUSED) {
                        if (wf == HF_FMT_HWDEC_WEIGHTN_2X_2L || wf == HF_FMT_HWDEC_WEIGHTN_1X_2L) {
                            s_hc.n_a1.fetch_add(1u, std::memory_order_relaxed);
                            s_hc.us_a1.fetch_add(st.us_elapsed, std::memory_order_relaxed);
                            batch_had_ext = true;
                        } else if (wf == HF_FMT_HWDEC_MULSCALE4_G8) {
                            s_hc.n_a2.fetch_add(1u, std::memory_order_relaxed);
                            s_hc.us_a2.fetch_add(st.us_elapsed, std::memory_order_relaxed);
                            batch_had_ext = true;
                        } else if (wf == HF_FMT_HWDEC_DUALU8_CVT2X1) {
                            s_hc.n_a3.fetch_add(1u, std::memory_order_relaxed);
                            s_hc.us_a3.fetch_add(st.us_elapsed, std::memory_order_relaxed);
                            batch_had_ext = true;
                        } else if (wf == 0x03u || wf == 0x01u || wf == 0x02u || wf == 0x04u) {
                            s_hc.n_int8.fetch_add(1u, std::memory_order_relaxed);
                            s_hc.us_int8.fetch_add(st.us_elapsed, std::memory_order_relaxed);
                        } else {
                            s_hc.n_other.fetch_add(1u, std::memory_order_relaxed);
                        }
                    }
                    if ((st.extra[0] >> 16) == 0x7ffdu) {
                        s_hc.n_replay.fetch_add(1u, std::memory_order_relaxed);
                        std::fprintf(stderr, "[HETERO-REPLAY] i=%zu id=%u r=%u rows=%u cells=%u rc=%d\n",
                                     i, desc.op_id, st.extra[0] & 65535u, st.extra[1] >> 16, st.extra[1] & 65535u, st.rc);
                    }
                    if (s_trace && (wf == 0x26u || wf == 0x28u || wf == 0x29u)) {
                        std::fprintf(stderr, "[HETERO-OP] id=%u m=%u n=%u k=%u fmt=0x%02x flags=%08x us=%llu rc=%d route=%x feat=%x\n",
                                     desc.op_id, desc.m, desc.n, desc.k, wf, desc.flags,
                                     static_cast<unsigned long long>(st.us_elapsed), st.rc, st.route_taken, st.feat_used);
                    }
                    if (st.rc != 0) s_hc.n_err.fetch_add(1u, std::memory_order_relaxed);
                    agg.us_elapsed  += st.us_elapsed;
                    agg.pcycles     += st.pcycles;
                    agg.ops_done    += st.ops_done;
                    agg.bytes_moved += st.bytes_moved;
                    agg.route_taken  = st.route_taken;
                    agg.feat_used   |= st.feat_used;
                    if (st.dsp_mhz_x10 > 0u) agg.dsp_mhz_x10 = st.dsp_mhz_x10;
                    if (st.hmx_mhz_x10 > 0u) agg.hmx_mhz_x10 = st.hmx_mhz_x10;
                    if (st.rc != 0 && agg.rc == 0) {
                        agg.rc       = st.rc;
                        agg.extra[0] = static_cast<uint32_t>(i);
                        agg.extra[1] = ops[i].op_id;
                    }
                }
                if ((batch_had_ext && (bno % 5u == 0u)) || (bno % 50u == 0u)) {
                    s_hc.dump("live");
                }
                if (rpc_rc != 0 && agg.rc == 0) agg.rc = rpc_rc;
                if (agg.rc != 0) break;
            }
            if (agg_out) *agg_out = agg;
            return agg.rc;
#else
            agg.rc = -2;
            if (agg_out) *agg_out = agg;
            return -2;
#endif
        }
        if (mode_ == BackendMode::CHAIN_AUDIT_DRYRUN) {
            const size_t max_chunk = effective_max_batch_ops();
            const uint64_t n_chunks = static_cast<uint64_t>((ops.size() + max_chunk - 1u) / max_chunk);
            audit_batches_.fetch_add(1u, std::memory_order_relaxed);
            audit_ops_.fetch_add(static_cast<uint64_t>(ops.size()), std::memory_order_relaxed);
            audit_fastrpc_chunks_.fetch_add(n_chunks, std::memory_order_relaxed);
            fastrpc_submits_.fetch_add(n_chunks, std::memory_order_relaxed);
            uint64_t prev_max = audit_max_batch_ops_seen_.load(std::memory_order_relaxed);
            while (ops.size() > prev_max &&
                   !audit_max_batch_ops_seen_.compare_exchange_weak(prev_max, static_cast<uint64_t>(ops.size()),
                                                                    std::memory_order_relaxed)) {}
            for (size_t i = 0u; i < ops.size(); ++i) {
                const int rc = exec_chain_audit_op(ops[i], per_op_stats[i]);
                const auto &st = per_op_stats[i];
                agg.us_elapsed  += st.us_elapsed;
                agg.ops_done    += st.ops_done;
                agg.bytes_moved += st.bytes_moved;
                agg.route_taken  = st.route_taken;
                if (st.dsp_mhz_x10 > 0u) agg.dsp_mhz_x10 = st.dsp_mhz_x10;
                if (st.hmx_mhz_x10 > 0u) agg.hmx_mhz_x10 = st.hmx_mhz_x10;
                if (rc != 0 || st.rc != 0) {
                    agg.rc       = st.rc ? st.rc : rc;
                    agg.extra[0] = static_cast<uint32_t>(i);
                    agg.extra[1] = ops[i].op_id;
                    if (agg_out) *agg_out = agg;
                    return agg.rc;
                }
            }
            if (agg_out) *agg_out = agg;
            return 0;
        }
        for (size_t i = 0u; i < ops.size(); ++i) {
            int rc = exec_host_ref(ops[i], per_op_stats[i]);
            const auto &st = per_op_stats[i];
            agg.us_elapsed  += st.us_elapsed;
            agg.ops_done    += st.ops_done;
            agg.bytes_moved += st.bytes_moved;
            agg.route_taken  = st.route_taken;
            if (st.dsp_mhz_x10 > 0u) agg.dsp_mhz_x10 = st.dsp_mhz_x10;
            if (st.hmx_mhz_x10 > 0u) agg.hmx_mhz_x10 = st.hmx_mhz_x10;
            if (rc != 0 || st.rc != 0) {
                agg.rc       = st.rc ? st.rc : rc;
                agg.extra[0] = static_cast<uint32_t>(i);
                agg.extra[1] = ops[i].op_id;
                if (agg_out) *agg_out = agg;
                return agg.rc;
            }
        }
        if (agg_out) *agg_out = agg;
        return 0;
    }

    int exec_batch(const std::vector<hf_op_desc_t> &ops, hf_op_stats_t &agg_stats) const {
        std::vector<hf_op_stats_t> per_op;
        return exec_batch_detailed(ops, per_op, &agg_stats);
    }

private:
    friend class HfDmaBuffer;

    void notify_va_released(uint64_t va) {
        if (!va) return;
        std::lock_guard<std::mutex> lk(warm_mu_);
        warmed_vas_.erase(va);
    }

#if defined(HF_ENABLE_FASTRPC) && defined(__ANDROID__)
    remote_handle64 cdsp_handle_ = 0;
#endif

    int exec_chain_audit_op(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        st = hf_op_stats_t{};
        st.arch_used   = prof_.target_arch;
        st.dsp_mhz_x10 = prof_.dsp_mhz_x10;
        st.hmx_mhz_x10 = prof_.hmx_mhz_x10;
        st.us_elapsed  = 1u;
        if (d.magic != HF_ABI_MAGIC || d.abi_version != HF_ABI_VERSION) {
            st.rc = -100;
            return -100;
        }
        switch (d.op_id) {
            case HF_OP_NOP:
                st.route_taken = HF_ROUTE_HOST_REF_FP32;
                return 0;
            case HF_OP_DIT_RMSNORM_MOD:
                if (!d.m || !d.k || !d.va_a || !d.va_b || !d.va_c) { st.rc = -70; return -70; }
                if ((d.flags & HF_FLAG_EXT_C_IS_F16) != 0u) {
                    audit_act_f16_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                st.route_taken = HF_ROUTE_DIT_ELEM_HVX;
                return 0;
            case HF_OP_GEMM_HETERO: {
                if (!d.m || !d.n || !d.k || !d.va_a || !d.va_b || !d.va_c) { st.rc = -20; return -20; }
                if ((d.weight_fmt == HF_FMT_VLUT4_TWO_LEVEL || d.weight_fmt == HF_FMT_MULSCALE_M8) &&
                    ((d.k / 32u) % 4u != 0u)) {
                    st.rc = -13;
                    return -13;
                }
                if ((d.flags & HF_FLAG_EXT_SPARSE_NORM) != 0u) {
                    if (!supports_sparse_norm_hvx()) { st.rc = -208; return -208; }
                    if ((d.flags & HF_FLAG_EXT_OUTLIER_BYPASS) != 0u && hf_desc_get_aux_va0(&d) == 0u) {
                        st.rc = -209;
                        return -209;
                    }
                    audit_sparse_norm_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                if ((d.flags & HF_FLAG_OP20_INLINE_HOT_FP16) != 0u) {
                    if (!supports_op20_inline_spnorm_hot()) { st.rc = -210; return -210; }
                    if (!d.h_mid || (d.h_mid & 63u) != 0u || d.h_mid > 256u || !d.va_b2 || !d.va_b3) {
                        st.rc = -16;
                        return -16;
                    }
                    audit_op20_inline_hot_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                if (((d.reserved[6] >> 16) & 0xFFFFu) == 0x4854u) {
                    audit_op20_htr_hint_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                if ((d.flags & HF_FLAG_EXT_C_IS_F16) != 0u) {
                    audit_qkv_f16_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                if (d.weight_fmt == HF_FMT_SAFE_FP16) {
                    audit_op20_safe_fp16_ops_.fetch_add(1u, std::memory_order_relaxed);
                    st.route_taken = HF_ROUTE_SAFE_FP16;
                } else if (d.weight_fmt == HF_FMT_INT8_HMX && d.act_mode == HF_ACT_U8_DUAL_RES) {
                    audit_op20_w8a8x2_ops_.fetch_add(1u, std::memory_order_relaxed);
                    if (d.param[2] == 1u) {
                        audit_op20_w8a8x2_dense_ops_.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        audit_op20_w8a8x2_fast_ops_.fetch_add(1u, std::memory_order_relaxed);
                    }
                    if ((d.flags & HF_FLAG_A_IS_BF16_ROT) != 0u) {
                        audit_op20_w8a8x2_bf16_bad_.fetch_add(1u, std::memory_order_relaxed);
                    }
                    st.route_taken = HF_ROUTE_HMX_DUAL_ACT;
                } else if (d.weight_fmt == HF_FMT_INT8_HMX) {
                    st.route_taken = (d.flags & HF_FLAG_USE_SWAPACC) ? HF_ROUTE_HMX_INT8_SWAP : HF_ROUTE_HMX_INT8;
                } else if (d.weight_fmt == HF_FMT_VLUT4_SINGLE) {
                    audit_op20_vlut4_ops_.fetch_add(1u, std::memory_order_relaxed);
                    st.route_taken = HF_ROUTE_VLUT4_SINGLE;
                } else if (d.weight_fmt == HF_FMT_VLUT4_TWO_LEVEL) {
                    audit_op20_vlut4_ops_.fetch_add(1u, std::memory_order_relaxed);
                    st.route_taken = HF_ROUTE_VLUT4_TWO_LEVEL;
                } else if (d.weight_fmt == HF_FMT_MULSCALE_M8) {
                    audit_op20_mulscale_m8_ops_.fetch_add(1u, std::memory_order_relaxed);
                    st.route_taken = HF_ROUTE_MULSCALE_M8;
                } else {
                    st.route_taken = HF_ROUTE_HMX_INT4_1X;
                }
                return 0;
            }
            case HF_OP_DIT_QKV_NORM_ROPE_F16:
                if (!d.m || !d.va_a || !d.va_b || !d.va_scale || !d.va_fold ||
                    !d.va_c || !d.va_b2 || !d.va_b3) { st.rc = -71; return -71; }
                if ((d.flags & HF_FLAG_EXT_ATTN_PREPACKED_V) != 0u) {
                    if (d.param[1] != 128u || (d.m & 31u) != 0u) { st.rc = -711; return -711; }
                    audit_prepacked_v_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                st.route_taken = HF_ROUTE_DIT_ELEM_HVX;
                return 0;
            case HF_OP_ATTN_V6_LOSSLESS:
            case HF_OP_ATTN_V7_LOSSLESS:
            case HF_OP_ATTN_V9_SPARSE:
            case HF_OP_ATTN_FP16_EXACT:
                if (!d.m || !d.va_a || !d.va_b || !d.va_b2 || !d.va_c) { st.rc = -64; return -64; }
                if (d.op_id == HF_OP_ATTN_V7_LOSSLESS || d.op_id == HF_OP_ATTN_V9_SPARSE) {
                    audit_attn_v7_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                st.route_taken = (d.op_id == HF_OP_ATTN_FP16_EXACT) ? HF_ROUTE_ATTN_FP16_DSP
                               : ((d.op_id == HF_OP_ATTN_V9_SPARSE) ? HF_ROUTE_ATTN_V9_SPARSE : HF_ROUTE_ATTN_V7_DSP);
                return 0;
            case HF_OP_DIT_POSTNORM_RES_ADD:
                if (!d.m || !d.k || !d.va_a || !d.va_b || !d.va_scale || !d.va_c) { st.rc = -72; return -72; }
                if ((d.flags & HF_FLAG_EXT_FUSE_NEXT_NORM) != 0u) {
                    if (!d.va_scale2 || !d.va_b3) { st.rc = -721; return -721; }
                    audit_fused_next_norms_.fetch_add(1u, std::memory_order_relaxed);
                    if ((d.flags & HF_FLAG_EXT_C_IS_F16) != 0u) {
                        audit_act_f16_ops_.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
                st.route_taken = HF_ROUTE_DIT_ELEM_HVX;
                return 0;
            case HF_OP_FFN_GATE_UP_FUSED:
                if (!d.m || !d.k || !d.va_a || !d.va_b || !d.va_b3 || !d.va_c) { st.rc = -23; return -23; }
                if ((d.weight_fmt == HF_FMT_VLUT4_TWO_LEVEL || d.weight_fmt == HF_FMT_MULSCALE_M8) &&
                    ((d.k / 32u) % 4u != 0u)) {
                    st.rc = -233;
                    return -233;
                }
                if ((d.flags & HF_FLAG_EXT_F23_SHARED_ACT) != 0u) {
                    audit_op23_shared_acts_.fetch_add(1u, std::memory_order_relaxed);
                }
                if ((d.flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) != 0u) {
                    audit_op23_bf16_rot_.fetch_add(1u, std::memory_order_relaxed);
                }
                if ((d.flags & HF_FLAG_EXT_F23_OUT_SCALED_FP16) != 0u) {
                    audit_op23_scaled_fp16_.fetch_add(1u, std::memory_order_relaxed);
                }
                if (d.weight_fmt == HF_FMT_VLUT4_SINGLE) {
                    audit_op23_nf4_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                if (d.weight_fmt == HF_FMT_INT8_HMX && d.act_mode == HF_ACT_U8_SINGLE && !is_v81()) {
                    audit_op23_i8_v79_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                st.route_taken = HF_ROUTE_FFN_GATE_UP_FUSED;
                return 0;
            case HF_OP_SWIGLU_F32:
                if (!d.m || !d.va_a || !d.va_b || !d.va_c) { st.rc = -22; return -22; }
                st.route_taken = HF_ROUTE_HVX_SWIGLU_F32;
                return 0;
            case HF_OP_V6X_QKV_FUSED: {
                if (!supports_v6x_megatile()) { st.rc = -900; return -900; }
                const bool nf4_ok = (d.weight_fmt == HF_FMT_NF4_VLUT32) && supports_v6x_nf4_vlut32();
                if (d.weight_fmt != HF_FMT_INT8_HMX && d.weight_fmt != HF_FMT_INT4_1X_HMX && !nf4_ok) { st.rc = -901; return -901; }
                const uint32_t nh = d.param[0];
                const uint32_t hd = d.param[1];
                const uint32_t qkv_stride = (d.h_mid != 0u) ? d.h_mid : d.m;
                const uint32_t qkv_roff   = hf_desc_get_aux_sz1(&d);
                if (!d.m || !d.n || !d.k || (d.k % 128u) != 0u || (d.n % 32u) != 0u ||
                    !nh || hd != 128u || d.n != 3u * nh * hd ||
                    !d.va_a || !d.va_b || !d.va_scale || !d.va_c || !d.va_b2 || !d.va_b3 ||
                    !d.va_scale2 || !d.va_scale3 || !d.va_fold2 ||
                    qkv_roff > qkv_stride || (qkv_roff + d.m) > qkv_stride) {
                    st.rc = -90;
                    return -90;
                }
                audit_v6x_qkv_ops_.fetch_add(1u, std::memory_order_relaxed);
                if (d.h_mid != 0u && d.h_mid > d.m) {
                    audit_v6x_qkv_strip_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                if (hf_desc_get_aux_va0(&d) != 0u && d.va_fold == 0u && (d.flags & HF_FLAG_HAS_FOLD) == 0u) {
                    audit_v6x_prefused_mod_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                if ((d.flags & HF_FLAG_A_IS_F32) == 0u) {
                    audit_v6x_fp16_res_ops_.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    audit_v6x_f32_res_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                st.route_taken = HF_ROUTE_V6X_QKV_FUSED;
                return 0;
            }
            case HF_OP_V6X_OUT_RES_FUSED: {
                if (!supports_v6x_megatile()) { st.rc = -910; return -910; }
                const bool nf4_ok = (d.weight_fmt == HF_FMT_NF4_VLUT32) && supports_v6x_nf4_vlut32();
                if (d.weight_fmt != HF_FMT_INT8_HMX && d.weight_fmt != HF_FMT_INT4_1X_HMX && !nf4_ok) { st.rc = -911; return -911; }
                const bool x_is_f32  = ((d.flags & HF_FLAG_V6X_X_IS_F32) != 0u);
                const bool x_is_bf16 = (!x_is_f32) && ((d.flags & HF_FLAG_V6X_X_IS_BF16) != 0u);
                if (x_is_f32 && !supports_v6x_f32_residual()) { st.rc = -914; return -914; }
                if (x_is_bf16 && !supports_v6x_bf16_residual()) { st.rc = -915; return -915; }

                const uint64_t need_x = static_cast<uint64_t>(d.m) * d.n * (x_is_f32 ? 4ULL : 2ULL);
                if (!d.m || !d.n || !d.k || (d.k % 128u) != 0u || (d.n % 32u) != 0u ||
                    !d.va_a || !d.va_b || !d.va_scale || !d.va_b3 || !d.va_c || !hf_desc_get_aux_va0(&d) ||
                    static_cast<uint64_t>(d.size_b3) < need_x || static_cast<uint64_t>(d.size_c) < need_x) {
                    st.rc = -91;
                    return -91;
                }
                audit_v6x_out_res_ops_.fetch_add(1u, std::memory_order_relaxed);
                if (x_is_f32) audit_v6x_f32_res_ops_.fetch_add(1u, std::memory_order_relaxed);
                else          audit_v6x_fp16_res_ops_.fetch_add(1u, std::memory_order_relaxed);
                st.route_taken = HF_ROUTE_V6X_OUT_RES_FUSED;
                return 0;
            }
            case HF_OP_V6X_FFN_SWIGLU_FUSED: {
                if (!supports_v6x_megatile()) { st.rc = -920; return -920; }
                const bool nf4_ok = (d.weight_fmt == HF_FMT_NF4_VLUT32) && supports_v6x_nf4_vlut32();
                if (d.weight_fmt != HF_FMT_INT8_HMX && d.weight_fmt != HF_FMT_INT4_1X_HMX && !nf4_ok) { st.rc = -922; return -922; }
                if (!d.m || !d.n || !d.k || (d.k % 128u) != 0u || (d.n % 32u) != 0u ||
                    !d.va_a || !d.va_b || !d.va_scale || !d.va_b3 || !d.va_scale3 || !d.va_c) {
                    st.rc = -92;
                    return -92;
                }
                if (((d.flags & HF_FLAG_V6X_PROTOB_HOT64) != 0u) &&
                    (!supports_v6x_protob_hot64() || !d.va_scale2)) {
                    st.rc = -925;
                    return -925;
                }
                const bool plain_f16 = ((d.flags & HF_FLAG_EXT_C_IS_F16) != 0u) &&
                                       ((d.flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) == 0u);
                const bool do_bf16_rot = !plain_f16;
                audit_v6x_ffn_swiglu_ops_.fetch_add(1u, std::memory_order_relaxed);
                if (d.weight_fmt == HF_FMT_NF4_VLUT32) {
                    audit_v6x_nf4_op92_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                if (hf_desc_get_aux_va0(&d) != 0u && d.va_fold == 0u && (d.flags & HF_FLAG_HAS_FOLD) == 0u) {
                    audit_v6x_prefused_mod_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                if ((d.flags & HF_FLAG_A_IS_F32) == 0u) {
                    audit_v6x_fp16_res_ops_.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    audit_v6x_f32_res_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                if (do_bf16_rot) {
                    audit_op23_bf16_rot_.fetch_add(1u, std::memory_order_relaxed);
                }
                audit_op23_shared_acts_.fetch_add(1u, std::memory_order_relaxed);
                st.route_taken = HF_ROUTE_V6X_FFN_SWIGLU_FUSED;
                return 0;
            }
            case HF_OP_V6X_W2_POSTNORM_FUSED: {
                if (!supports_v6x_megatile()) { st.rc = -930; return -930; }

                const bool nf4_ok = (d.weight_fmt == HF_FMT_NF4_VLUT32) && supports_v6x_nf4_vlut32();
                if (d.weight_fmt != HF_FMT_INT8_HMX && d.weight_fmt != HF_FMT_INT4_1X_HMX && !nf4_ok) { st.rc = -932; return -932; }
                const bool x_is_f32  = ((d.flags & HF_FLAG_V6X_X_IS_F32) != 0u);
                const bool x_is_bf16 = (!x_is_f32) && ((d.flags & HF_FLAG_V6X_X_IS_BF16) != 0u);
                if (x_is_f32 && !supports_v6x_f32_residual()) { st.rc = -934; return -934; }
                if (x_is_bf16 && !supports_v6x_bf16_residual()) { st.rc = -935; return -935; }
                if (((d.flags & HF_FLAG_V6X_PROTOB_HOT64) != 0u) &&
                    (!supports_v6x_protob_hot64() || !d.va_scale2 || !d.va_scale3)) {
                    st.rc = -936;
                    return -936;
                }

                const uint64_t need_x = static_cast<uint64_t>(d.m) * d.n * (x_is_f32 ? 4ULL : 2ULL);
                if (!d.m || !d.n || !d.k || (d.k % 128u) != 0u || (d.n % 32u) != 0u ||
                    !d.va_a || !d.va_b || !d.va_scale || !d.va_b3 || !d.va_c || !hf_desc_get_aux_va0(&d) ||
                    static_cast<uint64_t>(d.size_b3) < need_x || static_cast<uint64_t>(d.size_c) < need_x) {
                    st.rc = -93;
                    return -93;
                }
                const bool a_bf16_rot = ((d.flags & HF_FLAG_A_IS_F32) == 0u) &&
                                        ((d.flags & HF_FLAG_A_IS_F16_EXPLICIT) == 0u);
                if (a_bf16_rot && d.rot_mode != HF_ROT_NONE) {
                    st.rc = -933;
                    return -933;
                }
                audit_v6x_w2_postnorm_ops_.fetch_add(1u, std::memory_order_relaxed);
                if (x_is_f32) audit_v6x_f32_res_ops_.fetch_add(1u, std::memory_order_relaxed);
                else          audit_v6x_fp16_res_ops_.fetch_add(1u, std::memory_order_relaxed);
                st.route_taken = HF_ROUTE_V6X_W2_POSTNORM_FUSED;
                return 0;
            }
            case HF_OP_SPNORM_SPLIT_GATHER: {
                if (!supports_sparse_norm_hvx()) { st.rc = -1010; return -1010; }
                if (!d.m || !d.k || (d.k & 127u) != 0u) { st.rc = -101; return -101; }
                const uint32_t khot = d.h_mid;
                if (khot == 0u || (khot & 63u) != 0u || khot > 256u || khot > d.k) { st.rc = -102; return -102; }
                if (!d.va_a || !d.va_c || !d.va_b2 || !d.va_b3) { st.rc = -103; return -103; }
                if (d.param[0] < 2u && !d.va_lut) { st.rc = -103; return -103; }
                const bool a_is_f16 = ((d.flags & HF_FLAG_A_IS_F32) == 0u);
                const uint64_t elem_b  = a_is_f16 ? 2ULL : 4ULL;
                const uint64_t need_a  = static_cast<uint64_t>(d.m) * d.k * elem_b;
                const uint64_t need_h  = static_cast<uint64_t>(d.m) * khot * 2ULL;
                const uint64_t need_rs = static_cast<uint64_t>(d.m) * 4ULL;
                if (static_cast<uint64_t>(d.size_a) < need_a ||
                    static_cast<uint64_t>(d.size_b2) < need_h ||
                    static_cast<uint64_t>(d.size_b3) < need_rs) {
                    st.rc = -1012;
                    return -1012;
                }
                audit_spnorm_op101_ops_.fetch_add(1u, std::memory_order_relaxed);
                if (a_is_f16) {
                    audit_spnorm_op101_f16_ops_.fetch_add(1u, std::memory_order_relaxed);
                }
                st.route_taken = (d.param[0] == 1u) ? HF_ROUTE_SPNORM_SPLIT_DYN : HF_ROUTE_SPNORM_SPLIT_STATIC;
                return 0;
            }
            case HF_OP_SPNORM_HOT_FP16_ACC: {
                if (!supports_sparse_norm_hvx()) { st.rc = -1020; return -1020; }
                if (!d.m || !d.n || !d.k || (d.n & 31u) != 0u) { st.rc = -104; return -104; }
                if ((d.k & 63u) != 0u || d.k > 256u) { st.rc = -105; return -105; }
                if (!d.va_a || !d.va_b || !d.va_c) { st.rc = -106; return -106; }
                const bool c_f16 = (d.flags & HF_FLAG_EXT_C_IS_F16) != 0u;
                const uint64_t need_a = static_cast<uint64_t>(d.m) * d.k * 2ULL;
                const uint64_t need_b = static_cast<uint64_t>(d.n) * d.k * 2ULL;
                const uint64_t need_c = static_cast<uint64_t>(d.m) * d.n * (c_f16 ? 2ULL : 4ULL);
                if (static_cast<uint64_t>(d.size_a) < need_a ||
                    static_cast<uint64_t>(d.size_b) < need_b ||
                    static_cast<uint64_t>(d.size_c) < need_c) {
                    st.rc = -1021;
                    return -1021;
                }
                audit_spnorm_op102_ops_.fetch_add(1u, std::memory_order_relaxed);
                st.route_taken = HF_ROUTE_SPNORM_HOT_FP16_ACC;
                return 0;
            }
            default:
                st.rc = -99;
                return -99;
        }
    }

    int exec_host_ref(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const auto t0 = std::chrono::steady_clock::now();
        st.arch_used   = prof_.target_arch;
        st.dsp_mhz_x10 = prof_.dsp_mhz_x10;
        st.hmx_mhz_x10 = prof_.hmx_mhz_x10;

        int rc = 0;
        switch (d.op_id) {
            case HF_OP_NOP:                   st.route_taken = HF_ROUTE_HOST_REF_FP32; rc = 0; break;
            case HF_OP_GEMM_HETERO:           rc = ref_exec_gemm(d, st); break;
            case HF_OP_FFN_FP8_CASCADE:       rc = ref_exec_ffn_fp8_cascade(d, st); break;
            case HF_OP_SWIGLU_F32:            rc = ref_exec_swiglu_f32(d, st); break;
            case HF_OP_FFN_GATE_UP_FUSED:     rc = ref_exec_ffn_gate_up_fused(d, st); break;
            case HF_OP_ATTN_V6_LOSSLESS:
            case HF_OP_ATTN_V7_LOSSLESS:
            case HF_OP_ATTN_V9_SPARSE:
            case HF_OP_ATTN_FP16_EXACT:       rc = ref_exec_attn(d, st); break;
            case HF_OP_ELEM_GROUPNORM_SILU:   rc = ref_exec_groupnorm(d, st); break;
            case HF_OP_ELEM_NCHW_TRANSPOSE:   rc = ref_exec_transpose(d, st); break;
            case HF_OP_VAE_CONV2D_W8A8:
            case HF_OP_VAE_CONV2D_FP16:       rc = ref_exec_conv2d(d, st); break;
            case HF_OP_DIT_RMSNORM_MOD:       rc = ref_exec_dit_rmsnorm_mod(d, st); break;
            case HF_OP_DIT_QKV_NORM_ROPE_F16: rc = ref_exec_dit_qkv_norm_rope_f16(d, st); break;
            case HF_OP_DIT_POSTNORM_RES_ADD:  rc = ref_exec_dit_postnorm_res_add(d, st); break;
            case HF_OP_V6X_QKV_FUSED:         rc = ref_exec_v6x_qkv_fused(d, st); break;
            case HF_OP_V6X_OUT_RES_FUSED:     rc = ref_exec_v6x_out_res_fused(d, st); break;
            case HF_OP_V6X_FFN_SWIGLU_FUSED:  rc = ref_exec_v6x_ffn_swiglu_fused(d, st); break;
            case HF_OP_V6X_W2_POSTNORM_FUSED: rc = ref_exec_v6x_w2_postnorm_fused(d, st); break;
            case HF_OP_SPNORM_SPLIT_GATHER:   rc = ref_exec_spnorm_split_gather(d, st); break;
            case HF_OP_SPNORM_HOT_FP16_ACC:   rc = ref_exec_spnorm_hot_fp16_acc(d, st); break;
            default:                          rc = -3; break;
        }
        const auto t1 = std::chrono::steady_clock::now();
        st.us_elapsed = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
        if (st.us_elapsed == 0u) st.us_elapsed = 1u;
        st.rc = rc;
        return rc;
    }

    int ref_exec_gemm(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t M = d.m, N = d.n, K = d.k;
        if (!M || !N || !K || !d.va_a || !d.va_b || !d.va_c) return -10;

        const bool a_is_bf16_rot   = (d.flags & (HF_FLAG_A_IS_BF16_ROT | HF_FLAG_EXT_F23_OUT_BF16_ROT)) != 0u;
        const bool a_is_scaled_f16 = (!a_is_bf16_rot) &&
                                     ((d.flags & (HF_FLAG_A_IS_SCALED_FP16 | HF_FLAG_EXT_F23_OUT_SCALED_FP16)) != 0u);
        const uint64_t aux1_va     = hf_desc_get_aux_va1(&d);
        const float *row_scale     = (a_is_scaled_f16 && aux1_va)
                                         ? reinterpret_cast<const float *>(static_cast<uintptr_t>(aux1_va))
                                         : nullptr;

        std::vector<float> A(static_cast<size_t>(M) * K);
        if (a_is_bf16_rot) {
            const uint16_t *ah = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a));
            for (size_t i = 0; i < A.size(); ++i) A[i] = ref_math::bf16_to_f32(ah[i]);
        } else if (d.flags & HF_FLAG_A_IS_F32) {
            std::memcpy(A.data(), reinterpret_cast<const void *>(static_cast<uintptr_t>(d.va_a)), A.size() * 4u);
        } else {
            const uint16_t *ah = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a));
            for (size_t i = 0; i < A.size(); ++i) A[i] = f16_to_f32(ah[i]);
        }
        if (!a_is_bf16_rot && (d.flags & HF_FLAG_HAS_FOLD) && d.va_fold) {
            const float *inv_f = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold));
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t c = 0; c < K; ++c) A[r * K + c] *= inv_f[c];
        }
        if (!a_is_bf16_rot && d.rot_mode == HF_ROT_FWHT32 && ((d.flags & HF_FLAG_A_PREROTATED) == 0u)) {
            ref_math::fwht32_inplace(A.data(), A.size());
        }

        const uint8_t *B_raw = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b));
        const float   *scale = d.va_scale ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale)) : nullptr;
        const int8_t  *lut   = d.va_lut   ? reinterpret_cast<const int8_t *>(static_cast<uintptr_t>(d.va_lut)) : nullptr;

        std::vector<float> C(static_cast<size_t>(M) * N, 0.0f);
        st.ops_done = 2ULL * M * N * K;
        st.bytes_moved = d.size_b;

        if (d.weight_fmt == HF_FMT_FP32) {
            st.route_taken = HF_ROUTE_HOST_REF_FP32;
            const float *W = reinterpret_cast<const float *>(B_raw);
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(A[r * K + k]) * W[n * K + k];
                    C[r * N + n] = static_cast<float>(acc);
                }
        } else if (d.weight_fmt == HF_FMT_SAFE_FP16) {
            st.route_taken = (d.flags & HF_FLAG_USE_SWAPACC) ? HF_ROUTE_SAFE_FP16_SWAP : HF_ROUTE_SAFE_FP16;
            std::vector<float> W;
            ref_math::unpack_hmx_fp16(B_raw, N, K, W);
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t k = 0; k < K; ++k)
                    A[r * K + k] = f16_to_f32(f32_to_f16(A[r * K + k] * (1.0f / 128.0f))) * 128.0f;
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(A[r * K + k]) * W[n * K + k];
                    C[r * N + n] = static_cast<float>(acc);
                }
        } else if (d.weight_fmt == HF_FMT_FP8_E4M3_HMX) {
            st.route_taken = HF_ROUTE_V81_FFN_FP8_DIRECT;
            std::vector<float> W;
            ref_math::unpack_hmx_fp8(B_raw, N, K, W);
            for (uint32_t r = 0; r < M; ++r)
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(A[r * K + k]) * W[n * K + k];
                    C[r * N + n] = static_cast<float>(acc) * (scale ? scale[n] : 1.0f);
                }
        } else {
            std::vector<int8_t> Wq;
            if (d.weight_fmt == HF_FMT_INT8_HMX) {
                st.route_taken = (d.act_mode == HF_ACT_U8_DUAL_RES)
                    ? HF_ROUTE_HMX_DUAL_ACT
                    : ((d.flags & HF_FLAG_USE_SWAPACC) ? HF_ROUTE_HMX_INT8_SWAP : HF_ROUTE_HMX_INT8);
                ref_math::unpack_hmx_i8(B_raw, N, K, Wq);
            } else if (d.weight_fmt == HF_FMT_VLUT4_SINGLE) {
                st.route_taken = HF_ROUTE_VLUT4_SINGLE;
                ref_math::unpack_vlut4_single(B_raw, lut, N, K, Wq);
            } else if (d.weight_fmt == HF_FMT_VLUT4_TWO_LEVEL) {
                st.route_taken = HF_ROUTE_VLUT4_TWO_LEVEL;
                ref_math::unpack_vlut4_two_level(B_raw, lut, N, K, (d.flags & HF_FLAG_TWO_LVL_64) != 0u, Wq);
            } else if (d.weight_fmt == HF_FMT_MULSCALE_M8) {
                if ((K / 32u) % 4u != 0u) return -13;
                st.route_taken = HF_ROUTE_MULSCALE_M8;
                ref_math::unpack_mulscale_m8(B_raw, lut, N, K, Wq);
            } else if (d.weight_fmt == HF_FMT_INT4_1X_HMX) {
                st.route_taken = HF_ROUTE_HMX_INT4_1X;
                ref_math::unpack_hmx_i4_1x(B_raw, N, K, Wq);
            } else if (d.weight_fmt == HF_FMT_INT4_2X_HMX) {
                st.route_taken = HF_ROUTE_HMX_INT4_2X;
                ref_math::unpack_hmx_i4_2x(B_raw, N, K, Wq);
            } else {
                return -11;
            }
            const bool dual = (d.act_mode == HF_ACT_U8_DUAL_RES);
            const uint32_t nth = std::min<uint32_t>(8u, std::max<uint32_t>(1u, M));
            std::vector<std::thread> ts;
            ts.reserve(nth);
            for (uint32_t t = 0u; t < nth; ++t) {
                ts.emplace_back([&, t]() {
                    const uint32_t r0 = (M * t) / nth, r1 = (M * (t + 1u)) / nth;
                    std::vector<float> a_q_rec(K);
                    std::vector<float> res(dual ? K : 0u);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const float *arow = A.data() + static_cast<size_t>(r) * K;
                        float amin = arow[0], amax = arow[0];
                        for (uint32_t k = 1; k < K; ++k) { amin = std::min(amin, arow[k]); amax = std::max(amax, arow[k]); }
                        const float span = std::max(amax - amin, 1e-8f);
                        const float sa1 = span / 255.0f, inv1 = 255.0f / span;
                        if (!dual) {
                            for (uint32_t k = 0; k < K; ++k) {
                                int q = std::clamp(static_cast<int>(std::floor((arow[k] - amin) * inv1 + 0.5f)), 0, 255);
                                a_q_rec[k] = amin + static_cast<float>(q) * sa1;
                            }
                        } else {
                            float rmin = 1e30f, rmax = -1e30f;
                            for (uint32_t k = 0; k < K; ++k) {
                                int q1 = std::clamp(static_cast<int>(std::floor((arow[k] - amin) * inv1 + 0.5f)), 0, 255);
                                float v1 = amin + static_cast<float>(q1) * sa1;
                                res[k] = arow[k] - v1; a_q_rec[k] = v1;
                                rmin = std::min(rmin, res[k]); rmax = std::max(rmax, res[k]);
                            }
                            const float rspan = std::max(rmax - rmin, 1e-10f);
                            const float sa2 = rspan / 255.0f, inv2 = 255.0f / rspan;
                            for (uint32_t k = 0; k < K; ++k) {
                                int q2 = std::clamp(static_cast<int>(std::floor((res[k] - rmin) * inv2 + 0.5f)), 0, 255);
                                a_q_rec[k] += rmin + static_cast<float>(q2) * sa2;
                            }
                        }
                        for (uint32_t n = 0; n < N; ++n) {
                            double acc = 0.0;
                            const int8_t *wrow = Wq.data() + static_cast<size_t>(n) * K;
                            for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(a_q_rec[k]) * wrow[k];
                            C[static_cast<size_t>(r) * N + n] = static_cast<float>(acc * static_cast<double>(scale ? scale[n] : 1.0f));
                        }
                    }
                });
            }
            for (auto &th : ts) th.join();
        }

        if (row_scale) {
            for (uint32_t r = 0u; r < M; ++r) {
                const float rs = row_scale[r];
                for (uint32_t n = 0u; n < N; ++n) C[static_cast<size_t>(r) * N + n] *= rs;
            }
        }
        if ((d.flags & HF_FLAG_OP20_INLINE_HOT_FP16) != 0u) {
            const uint32_t khot = d.h_mid;
            if (!khot || (khot & 63u) != 0u || khot > 256u || !d.va_b2 || !d.va_b3) return -16;
            const uint16_t *h_hot = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_b2));
            const uint8_t  *w_hot_raw = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b3));
            const float    *hot_rsc = d.va_scale2 ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale2)) : nullptr;
            std::vector<float> W_hot;
            ref_math::unpack_hmx_fp16(w_hot_raw, N, khot, W_hot);
            std::vector<float> H_f32(static_cast<size_t>(M) * khot);
            for (size_t i = 0u; i < H_f32.size(); ++i) H_f32[i] = f16_to_f32(h_hot[i]);
            for (uint32_t r = 0u; r < M; ++r) {
                const float rs = hot_rsc ? hot_rsc[r] : 1.0f;
                const float *hr = H_f32.data() + static_cast<size_t>(r) * khot;
                for (uint32_t n = 0u; n < N; ++n) {
                    const float *wr = W_hot.data() + static_cast<size_t>(n) * khot;
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < khot; ++k) acc += static_cast<double>(hr[k]) * static_cast<double>(wr[k]);
                    C[static_cast<size_t>(r) * N + n] += static_cast<float>(acc) * rs;
                }
            }
            st.feat_used |= HF_FEAT_HMX_FP16 | HF_FEAT_OP20_INLINE_SPNORM_HOT;
        }
        if (d.flags & HF_FLAG_C_IS_F32) {
            float *co = reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_c));
            if (d.flags & HF_FLAG_EXT_RESIDUAL_ADD) for (size_t i = 0; i < C.size(); ++i) co[i] += C[i];
            else std::memcpy(co, C.data(), C.size() * 4u);
        } else {
            uint16_t *co = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
            if (d.flags & HF_FLAG_EXT_RESIDUAL_ADD) for (size_t i = 0; i < C.size(); ++i) co[i] = f32_to_f16(f16_to_f32(co[i]) + C[i]);
            else for (size_t i = 0; i < C.size(); ++i) co[i] = f32_to_f16(C[i]);
        }
        return 0;
    }

    int ref_exec_ffn_fp8_cascade(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t M = d.m, N = d.n, K = d.k, H = d.h_mid;
        if (!M || !N || !K || !H || !d.va_a || !d.va_b || !d.va_b3 || !d.va_b2 || !d.va_c) return -12;
        if (has_feat(HF_FEAT_HMX_FP8_OUT_V81) && ((d.flags & HF_FLAG_FFN_FORCE_F16_MID) == 0u)) {
            st.route_taken = HF_ROUTE_V81_FFN_FP8_DIRECT;
            st.feat_used   = HF_FEAT_HMX_FP8_OUT_V81 | HF_FEAT_HMX_SWAPACC;
        } else if (has_feat(HF_FEAT_HMX_FP8_OUT_V81)) {
            st.route_taken = HF_ROUTE_V81_FFN_F16MID_AB;
            st.feat_used   = HF_FEAT_HVX_V81_F8_ENC;
        } else {
            st.route_taken = HF_ROUTE_V79_FFN_FP8_BRIDGE;
            st.feat_used   = HF_FEAT_HMX_FP8_IN;
        }
        std::vector<float> A(static_cast<size_t>(M) * K);
        if (d.flags & HF_FLAG_A_IS_F32) std::memcpy(A.data(), reinterpret_cast<const void *>(static_cast<uintptr_t>(d.va_a)), A.size() * 4u);
        else { const uint16_t *ah = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a)); for (size_t i = 0; i < A.size(); ++i) A[i] = f16_to_f32(ah[i]); }
        std::vector<float> W1, W3, W2;
        ref_math::unpack_hmx_fp8(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)),  H, K, W1);
        ref_math::unpack_hmx_fp8(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b3)), H, K, W3);
        ref_math::unpack_hmx_fp8(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b2)), N, H, W2);
        const float *s1 = d.va_scale  ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale))  : nullptr;
        const float *s3 = d.va_scale3 ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale3)) : nullptr;
        const float *s2 = d.va_scale2 ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale2)) : nullptr;
        const float *f2 = ((d.flags & HF_FLAG_FFN_HAS_FOLD2) && d.va_fold2) ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold2)) : nullptr;
        std::vector<float> mid(static_cast<size_t>(M) * H, 0.0f);
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t h = 0; h < H; ++h) {
                double a1 = 0.0, a3 = 0.0;
                for (uint32_t k = 0; k < K; ++k) { a1 += A[r*K+k] * W1[h*K+k]; a3 += A[r*K+k] * W3[h*K+k]; }
                float g = ref_math::silu_f32(static_cast<float>(a1) * (s1 ? s1[h] : 1.0f)) * (static_cast<float>(a3) * (s3 ? s3[h] : 1.0f));
                if (f2) g *= f2[h];
                mid[r * H + h] = g;
            }
        float *co_f32 = (d.flags & HF_FLAG_C_IS_F32) ? reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_c)) : nullptr;
        uint16_t *co_f16 = (d.flags & HF_FLAG_C_IS_F32) ? nullptr : reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        for (uint32_t r = 0; r < M; ++r)
            for (uint32_t n = 0; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t h = 0; h < H; ++h) acc += mid[r*H+h] * W2[n*H+h];
                float y = static_cast<float>(acc) * (s2 ? s2[n] : 1.0f);
                if (co_f32) co_f32[r*N+n] = y; else co_f16[r*N+n] = f32_to_f16(y);
            }
        st.ops_done = 2ULL * M * (2ULL * H * K + static_cast<uint64_t>(N) * H);
        st.bytes_moved = static_cast<uint64_t>(d.size_b) + d.size_b3 + d.size_b2;
        return 0;
    }

    int ref_exec_swiglu_f32(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t cols = d.n ? d.n : d.h_mid;
        const size_t total = static_cast<size_t>(d.m) * cols;
        if (!total || !d.va_a || !d.va_b || !d.va_c) return -13;
        const float *u1 = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a));
        const float *u3 = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_b));
        float       *co = reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_c));
        for (size_t i = 0; i < total; ++i) co[i] = ref_math::silu_f32(u1[i]) * u3[i];
        st.route_taken = HF_ROUTE_HVX_SWIGLU_F32;
        st.ops_done    = total * 4u;
        return 0;
    }

    int ref_exec_ffn_gate_up_fused(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t M = d.m, H = d.n ? d.n : d.h_mid, K = d.k;
        if (!M || !H || !K || !d.va_a || !d.va_b || !d.va_b3 || !d.va_c || !d.va_scale || !d.va_scale3) return -231;

        const bool expl_fold      = (d.param[1] & 2u) != 0u;
        const bool has_fold1_flag = (d.flags & HF_FLAG_HAS_FOLD) != 0u;
        const bool has_fold3_flag = expl_fold ? ((d.param[0] & HF_FLAG_HAS_FOLD) != 0u) : true;
        const float *fold1        = (has_fold1_flag && d.va_fold)  ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold))  : nullptr;
        const float *fold3        = (has_fold3_flag && d.va_fold2) ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold2)) : nullptr;
        const bool shared_act     = (!fold1 && !fold3) || (fold1 && fold3 && fold1 == fold3);

        const bool two_segs_64_w1 = (d.flags & HF_FLAG_TWO_LVL_64) != 0u;
        const bool two_segs_64_w3 = (d.param[1] & 1u) ? ((d.param[0] & HF_FLAG_TWO_LVL_64) != 0u) : two_segs_64_w1;
        const bool dual_act       = (d.act_mode == HF_ACT_U8_DUAL_RES) && (d.weight_fmt == HF_FMT_INT8_HMX);
        const bool use_h32        = (d.rot_mode == HF_ROT_FWHT32) && ((d.flags & HF_FLAG_A_PREROTATED) == 0u);

        const uint8_t *b1_raw = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b));
        const uint8_t *b3_raw = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b3));
        const float   *s1     = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale));
        const float   *s3     = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale3));
        const int8_t  *lut1   = d.va_lut    ? reinterpret_cast<const int8_t *>(static_cast<uintptr_t>(d.va_lut))    : nullptr;
        const int8_t  *lut3   = d.va_scale2 ? reinterpret_cast<const int8_t *>(static_cast<uintptr_t>(d.va_scale2)) : lut1;

        auto unpack_w = [&](const uint8_t *src, const int8_t *lut, bool two64, std::vector<int8_t> &Wq) -> bool {
            if (d.weight_fmt == HF_FMT_INT8_HMX)            ref_math::unpack_hmx_i8(src, H, K, Wq);
            else if (d.weight_fmt == HF_FMT_VLUT4_SINGLE)   ref_math::unpack_vlut4_single(src, lut, H, K, Wq);
            else if (d.weight_fmt == HF_FMT_VLUT4_TWO_LEVEL)ref_math::unpack_vlut4_two_level(src, lut, H, K, two64, Wq);
            else if (d.weight_fmt == HF_FMT_MULSCALE_M8)    ref_math::unpack_mulscale_m8(src, lut, H, K, Wq);
            else if (d.weight_fmt == HF_FMT_INT4_1X_HMX)    ref_math::unpack_hmx_i4_1x(src, H, K, Wq);
            else if (d.weight_fmt == HF_FMT_INT4_2X_HMX)    ref_math::unpack_hmx_i4_2x(src, H, K, Wq);
            else return false;
            return true;
        };
        std::vector<int8_t> W1, W3;
        if (!unpack_w(b1_raw, lut1, two_segs_64_w1, W1) || !unpack_w(b3_raw, lut3, two_segs_64_w3, W3)) return -232;

        std::vector<float> A_raw(static_cast<size_t>(M) * K);
        if (d.flags & HF_FLAG_A_IS_F32) {
            std::memcpy(A_raw.data(), reinterpret_cast<const void *>(static_cast<uintptr_t>(d.va_a)), A_raw.size() * 4u);
        } else {
            const uint16_t *ah = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a));
            for (size_t i = 0; i < A_raw.size(); ++i) A_raw[i] = f16_to_f32(ah[i]);
        }

        auto quant_row = [&](const float *src_row, const float *fold, std::vector<float> &rec, std::vector<float> &tmp) {
            for (uint32_t k = 0; k < K; ++k) tmp[k] = fold ? (src_row[k] * fold[k]) : src_row[k];
            if (use_h32) ref_math::fwht32_inplace(tmp.data(), K);
            float amin = tmp[0], amax = tmp[0];
            for (uint32_t k = 1; k < K; ++k) { amin = std::min(amin, tmp[k]); amax = std::max(amax, tmp[k]); }
            if (amin > 0.0f) amin = 0.0f;
            if (amax < 0.0f) amax = 0.0f;
            const float rng = std::max(amax - amin, 1e-8f);
            const float sa = rng / 255.0f, inv = 255.0f / rng;
            const int zp = std::clamp(static_cast<int>(std::floor(-amin * inv + 0.5f)), 0, 255);
            if (!dual_act) {
                for (uint32_t k = 0; k < K; ++k) {
                    const int q = std::clamp(static_cast<int>(std::floor(tmp[k] * inv + static_cast<float>(zp) + 0.5f)), 0, 255);
                    rec[k] = static_cast<float>(q - zp) * sa;
                }
            } else {
                float rmin = 1e30f, rmax = -1e30f;
                std::vector<float> res(K);
                for (uint32_t k = 0; k < K; ++k) {
                    const int q1 = std::clamp(static_cast<int>(std::floor(tmp[k] * inv + static_cast<float>(zp) + 0.5f)), 0, 255);
                    const float v1 = static_cast<float>(q1 - zp) * sa;
                    rec[k] = v1;
                    res[k] = tmp[k] - v1;
                    rmin = std::min(rmin, res[k]);
                    rmax = std::max(rmax, res[k]);
                }
                if (rmin > 0.0f) rmin = 0.0f;
                if (rmax < 0.0f) rmax = 0.0f;
                const float rrng = std::max(rmax - rmin, 1e-9f);
                const float sal = rrng / 255.0f, invl = 255.0f / rrng;
                const int zpl = std::clamp(static_cast<int>(std::floor(-rmin * invl + 0.5f)), 0, 255);
                for (uint32_t k = 0; k < K; ++k) {
                    const int q2 = std::clamp(static_cast<int>(std::floor(res[k] * invl + static_cast<float>(zpl) + 0.5f)), 0, 255);
                    rec[k] += static_cast<float>(q2 - zpl) * sal;
                }
            }
        };

        std::vector<float> C(static_cast<size_t>(M) * H, 0.0f);
        const uint32_t nth = std::min<uint32_t>(4u, std::max<uint32_t>(1u, M));
        std::vector<std::thread> ts;
        ts.reserve(nth);
        for (uint32_t t = 0u; t < nth; ++t) {
            ts.emplace_back([&, t]() {
                const uint32_t r0 = (M * t) / nth, r1 = (M * (t + 1u)) / nth;
                std::vector<float> a1_rec(K), a3_rec(shared_act ? 0u : K), tmp(K);
                for (uint32_t r = r0; r < r1; ++r) {
                    const float *src_r = A_raw.data() + static_cast<size_t>(r) * K;
                    quant_row(src_r, fold1, a1_rec, tmp);
                    if (!shared_act) quant_row(src_r, fold3, a3_rec, tmp);
                    const float *p1 = a1_rec.data();
                    const float *p3 = shared_act ? a1_rec.data() : a3_rec.data();
                    for (uint32_t h = 0u; h < H; ++h) {
                        const int8_t *w1r = W1.data() + static_cast<size_t>(h) * K;
                        const int8_t *w3r = W3.data() + static_cast<size_t>(h) * K;
                        double d1 = 0.0, d3 = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) {
                            d1 += static_cast<double>(p1[k]) * w1r[k];
                            d3 += static_cast<double>(p3[k]) * w3r[k];
                        }
                        const float u1 = static_cast<float>(d1 * static_cast<double>(s1[h]));
                        const float u3 = static_cast<float>(d3 * static_cast<double>(s3[h]));
                        C[static_cast<size_t>(r) * H + h] = ref_math::silu_f32(u1) * u3;
                    }
                }
            });
        }
        for (auto &th : ts) th.join();

        const bool out_bf16_rot   = (d.flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) != 0u;
        const bool out_scaled_f16 = (!out_bf16_rot) && ((d.flags & HF_FLAG_EXT_F23_OUT_SCALED_FP16) != 0u);
        const uint64_t aux0_va    = hf_desc_get_aux_va0(&d);
        const uint64_t aux1_va    = hf_desc_get_aux_va1(&d);
        if (out_bf16_rot) {
            const float *inv_fw2 = aux0_va ? reinterpret_cast<const float *>(static_cast<uintptr_t>(aux0_va)) : nullptr;
            float       *out_mm  = aux1_va ? reinterpret_cast<float *>(static_cast<uintptr_t>(aux1_va)) : nullptr;
            uint16_t    *co      = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
            std::vector<float> row(H);
            for (uint32_t r = 0u; r < M; ++r) {
                for (uint32_t h = 0u; h < H; ++h) {
                    float v = C[static_cast<size_t>(r) * H + h];
                    if (inv_fw2) v *= inv_fw2[h];
                    row[h] = v;
                }
                ref_math::fwht32_inplace(row.data(), H);
                float mn = row[0], mx = row[0];
                uint16_t *dr = co + static_cast<size_t>(r) * H;
                for (uint32_t h = 0u; h < H; ++h) {
                    mn = std::min(mn, row[h]);
                    mx = std::max(mx, row[h]);
                    dr[h] = ref_math::f32_to_bf16_rne(row[h]);
                }
                if (out_mm) { out_mm[2u * r + 0u] = mn; out_mm[2u * r + 1u] = mx; }
            }
        } else if (out_scaled_f16) {
            float    *out_rs = aux1_va ? reinterpret_cast<float *>(static_cast<uintptr_t>(aux1_va)) : nullptr;
            uint16_t *co     = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
            for (uint32_t r = 0u; r < M; ++r) {
                const float *sr = C.data() + static_cast<size_t>(r) * H;
                float amax = 0.0f;
                for (uint32_t h = 0u; h < H; ++h) amax = std::max(amax, std::fabs(sr[h]));
                float rsc = 1.0f;
                while (amax > rsc * 32768.0f && rsc < 1e20f) rsc *= 2.0f;
                const float inv_rsc = 1.0f / rsc;
                if (out_rs) out_rs[r] = rsc;
                uint16_t *dr = co + static_cast<size_t>(r) * H;
                for (uint32_t h = 0u; h < H; ++h) dr[h] = f32_to_f16(ref_math::clamp_f16_finite(sr[h] * inv_rsc));
            }
        } else if (d.flags & HF_FLAG_C_IS_F32) {
            std::memcpy(reinterpret_cast<void *>(static_cast<uintptr_t>(d.va_c)), C.data(), C.size() * 4u);
        } else {
            uint16_t *co = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
            for (size_t i = 0; i < C.size(); ++i) co[i] = f32_to_f16(ref_math::clamp_f16_finite(C[i]));
        }
        st.route_taken = HF_ROUTE_FFN_GATE_UP_FUSED;
        st.ops_done    = 4ULL * M * H * K + 8ULL * M * H;
        st.bytes_moved = static_cast<uint64_t>(d.size_b) + d.size_b3;
        st.extra[2]    = 1u | (shared_act ? 0x100u : 0u);
        return 0;
    }

    int ref_exec_dit_rmsnorm_mod(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t M = d.m, D = d.k;
        if (!M || !D || (D % 32u) != 0u || !d.va_a || !d.va_b || !d.va_c) return -70;
        float eps = 1e-5f;
        if (d.param[0]) std::memcpy(&eps, &d.param[0], 4u);
        const bool c_is_f16 = (d.flags & HF_FLAG_EXT_C_IS_F16) != 0u;
        const float *x = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a));
        const float *w = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_b));
        float       *o = reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_c));
        uint16_t    *o16 = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        for (uint32_t r = 0u; r < M; ++r) {
            const float *xr = x + static_cast<size_t>(r) * D;
            double s = 0.0;
            for (uint32_t c = 0u; c < D; ++c) s += static_cast<double>(xr[c]) * xr[c];
            const float inv = 1.0f / std::sqrt(static_cast<float>(s / static_cast<double>(D)) + eps);
            if (c_is_f16) {
                uint16_t *dr16 = o16 + static_cast<size_t>(r) * D;
                for (uint32_t c = 0u; c < D; ++c) dr16[c] = f32_to_f16((xr[c] * inv) * w[c]);
            } else {
                float *dr = o + static_cast<size_t>(r) * D;
                for (uint32_t c = 0u; c < D; ++c) dr[c] = (xr[c] * inv) * w[c];
            }
        }
        st.route_taken = HF_ROUTE_DIT_ELEM_HVX;
        st.ops_done    = static_cast<uint64_t>(M) * D * 4ULL;
        st.bytes_moved = static_cast<uint64_t>(M) * D * (c_is_f16 ? 6ULL : 8ULL);
        return 0;
    }

    int ref_exec_dit_qkv_norm_rope_f16(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t M = d.m, H = d.param[0], D = d.param[1];
        if (!M || !H || !D || (D % 64u) != 0u || !d.va_a || !d.va_b || !d.va_scale || !d.va_fold ||
            !d.va_c || !d.va_b2 || !d.va_b3) {
            return -71;
        }
        const bool prepacked_v = (d.flags & HF_FLAG_EXT_ATTN_PREPACKED_V) != 0u;
        const bool a_is_f16    = (d.flags & HF_FLAG_A_IS_F16_EXPLICIT) != 0u;
        if (prepacked_v && (D != 128u || (M & 31u) != 0u)) return -711;
        float q_mul = 1.0f, eps = 1e-6f;
        if (d.param[2]) std::memcpy(&q_mul, &d.param[2], 4u);
        if (d.param[3]) std::memcpy(&eps,   &d.param[3], 4u);
        const float    *qkv    = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a));
        const uint16_t *qkv16  = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a));
        const float    *qn_w   = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_b));
        const float    *kn_w   = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale));
        const float    *pe_cs  = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold));
        uint16_t       *Q_f16  = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        uint16_t       *K_f16  = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_b2));
        uint16_t       *V_f16  = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_b3));

        std::vector<float> rq_buf(D), rk_buf(D);
        for (uint32_t h = 0u; h < H; ++h) {
            uint16_t *qh = Q_f16 + static_cast<size_t>(h) * M * D;
            uint16_t *kh = K_f16 + static_cast<size_t>(h) * M * D;
            uint16_t *vh = V_f16 + static_cast<size_t>(h) * M * D;
            for (uint32_t m = 0u; m < M; ++m) {
                const size_t rbase = static_cast<size_t>(m) * (3u * H * D);
                const size_t q_off = rbase + static_cast<size_t>(h) * D;
                const size_t k_off = rbase + static_cast<size_t>(H + h) * D;
                const size_t v_off = rbase + static_cast<size_t>(2u * H + h) * D;
                const float *pe    = pe_cs + static_cast<size_t>(m) * D;
                uint16_t *dq = qh + static_cast<size_t>(m) * D;
                uint16_t *dk = kh + static_cast<size_t>(m) * D;
                uint16_t *dv = vh + static_cast<size_t>(m) * D;
                const float *rq = nullptr;
                const float *rk = nullptr;
                if (a_is_f16) {
                    for (uint32_t i = 0u; i < D; ++i) {
                        rq_buf[i] = f16_to_f32(qkv16[q_off + i]);
                        rk_buf[i] = f16_to_f32(qkv16[k_off + i]);
                        dv[i]     = qkv16[v_off + i];
                    }
                    rq = rq_buf.data();
                    rk = rk_buf.data();
                } else {
                    rq = qkv + q_off;
                    rk = qkv + k_off;
                    const float *rv = qkv + v_off;
                    for (uint32_t i = 0u; i < D; ++i) dv[i] = f32_to_f16(rv[i]);
                }
                double sq = 0.0, sk = 0.0;
                for (uint32_t i = 0u; i < D; ++i) {
                    sq += static_cast<double>(rq[i]) * rq[i];
                    sk += static_cast<double>(rk[i]) * rk[i];
                }
                const float inv_q = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + eps);
                const float inv_k = 1.0f / std::sqrt(static_cast<float>(sk / static_cast<double>(D)) + eps);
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
        st.route_taken = HF_ROUTE_DIT_ELEM_HVX;
        st.ops_done    = static_cast<uint64_t>(M) * H * D * 14ULL;
        st.bytes_moved = static_cast<uint64_t>(M) * H * D * (a_is_f16 ? 12ULL : 18ULL);
        return 0;
    }

    int ref_exec_dit_postnorm_res_add(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t M = d.m, D = d.k;
        if (!M || !D || (D % 32u) != 0u || !d.va_a || !d.va_b || !d.va_scale || !d.va_c) return -72;
        const bool fuse_next   = (d.flags & HF_FLAG_EXT_FUSE_NEXT_NORM) != 0u;
        const bool a_is_f16    = (d.flags & HF_FLAG_A_IS_F16_EXPLICIT) != 0u;
        const bool next_is_f16 = (d.flags & HF_FLAG_EXT_C_IS_F16) != 0u;
        const bool gate_only   = (d.flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u;
        const bool x_is_bf16   = (d.flags & HF_FLAG_V6X_X_IS_BF16) != 0u;
        if (fuse_next && (!d.va_scale2 || !d.va_b3)) return -721;
        float eps = 1e-5f;
        if (d.param[0]) std::memcpy(&eps, &d.param[0], 4u);
        uint32_t trim_start = fuse_next ? d.param[1] : 0u;
        uint32_t trim_end   = (fuse_next && d.param[2] > 0u) ? d.param[2] : M;
        if (trim_end > M) trim_end = M;
        if (trim_start > trim_end) return -722;
        float eps2 = eps;
        if (fuse_next && d.param[3]) std::memcpy(&eps2, &d.param[3], 4u);

        const float    *branch   = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a));
        const uint16_t *branch16 = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a));
        const float    *x_res    = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_b));
        const uint16_t *x_res_bf = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_b));
        const float    *eff_w    = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale));
        float          *x_out    = reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_c));
        uint16_t       *x_out_bf = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        const float    *eff_w2   = fuse_next ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale2)) : nullptr;
        float          *nxt      = fuse_next ? reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_b3)) : nullptr;
        uint16_t       *nxt16    = fuse_next ? reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_b3)) : nullptr;

        std::vector<float> y_tmp(a_is_f16 ? D : 0u);
        std::vector<float> x_tmp(x_is_bf16 ? D : 0u);
        for (uint32_t r = 0u; r < M; ++r) {
            const float *yr = nullptr;
            if (a_is_f16) {
                const uint16_t *yr16 = branch16 + static_cast<size_t>(r) * D;
                for (uint32_t c = 0u; c < D; ++c) y_tmp[c] = f16_to_f32(yr16[c]);
                yr = y_tmp.data();
            } else {
                yr = branch + static_cast<size_t>(r) * D;
            }
            float inv_y = 1.0f;
            if (!gate_only) {
                double sy = 0.0;
                for (uint32_t c = 0u; c < D; ++c) sy += static_cast<double>(yr[c]) * yr[c];
                inv_y = 1.0f / std::sqrt(static_cast<float>(sy / static_cast<double>(D)) + eps);
            }
            if (x_is_bf16) {
                const uint16_t *rr_bf = x_res_bf + static_cast<size_t>(r) * D;
                uint16_t       *dr_bf = x_out_bf + static_cast<size_t>(r) * D;
                double sx = 0.0;
                for (uint32_t c = 0u; c < D; ++c) {
                    const float rv = ref_math::bf16_to_f32(rr_bf[c]);
                    const float xv = rv + (yr[c] * inv_y) * eff_w[c];
                    const uint16_t bf = ref_math::f32_to_bf16_rne(xv);
                    dr_bf[c] = bf;
                    if (fuse_next && r >= trim_start && r < trim_end) {
                        const float xq = ref_math::bf16_to_f32(bf);
                        x_tmp[c] = xq;
                        sx += static_cast<double>(xq) * xq;
                    }
                }
                if (fuse_next && r >= trim_start && r < trim_end) {
                    const float inv_x = 1.0f / std::sqrt(static_cast<float>(sx / static_cast<double>(D)) + eps2);
                    if (next_is_f16) {
                        uint16_t *nr16 = nxt16 + static_cast<size_t>(r - trim_start) * D;
                        for (uint32_t c = 0u; c < D; ++c) nr16[c] = f32_to_f16((x_tmp[c] * inv_x) * eff_w2[c]);
                    } else {
                        float *nr = nxt + static_cast<size_t>(r - trim_start) * D;
                        for (uint32_t c = 0u; c < D; ++c) nr[c] = (x_tmp[c] * inv_x) * eff_w2[c];
                    }
                }
            } else {
                const float *rr = x_res + static_cast<size_t>(r) * D;
                float       *dr = x_out + static_cast<size_t>(r) * D;
                if (!fuse_next || r < trim_start || r >= trim_end) {
                    for (uint32_t c = 0u; c < D; ++c) dr[c] = rr[c] + (yr[c] * inv_y) * eff_w[c];
                } else {
                    double sx = 0.0;
                    for (uint32_t c = 0u; c < D; ++c) {
                        const float xv = rr[c] + (yr[c] * inv_y) * eff_w[c];
                        dr[c] = xv;
                        sx += static_cast<double>(xv) * xv;
                    }
                    const float inv_x = 1.0f / std::sqrt(static_cast<float>(sx / static_cast<double>(D)) + eps2);
                    if (next_is_f16) {
                        uint16_t *nr16 = nxt16 + static_cast<size_t>(r - trim_start) * D;
                        for (uint32_t c = 0u; c < D; ++c) nr16[c] = f32_to_f16((dr[c] * inv_x) * eff_w2[c]);
                    } else {
                        float *nr = nxt + static_cast<size_t>(r - trim_start) * D;
                        for (uint32_t c = 0u; c < D; ++c) nr[c] = (dr[c] * inv_x) * eff_w2[c];
                    }
                }
            }
        }
        st.route_taken = HF_ROUTE_DIT_ELEM_HVX;
        st.ops_done    = static_cast<uint64_t>(M) * D * (fuse_next ? 9ULL : 5ULL);
        st.bytes_moved = static_cast<uint64_t>(M) * D * (fuse_next ? 16ULL : (x_is_bf16 ? 8ULL : 12ULL));
        return 0;
    }

    int ref_exec_attn(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t L_q = d.m, L_k = d.n ? d.n : d.m, H = d.param[0], D = d.param[1] ? d.param[1] : 128u;
        const uint32_t o_row = d.param[2] & 0xFFFFu;
        uint32_t exact_txt = 0u;
        const bool is_v67 = (d.op_id == HF_OP_ATTN_V6_LOSSLESS ||
                             d.op_id == HF_OP_ATTN_V7_LOSSLESS ||
                             d.op_id == HF_OP_ATTN_V9_SPARSE);
        if (is_v67) {
            const uint32_t p2_txt   = (d.param[2] >> 16) & 0xFFFFu;
            const uint32_t req_txt  = p2_txt ? p2_txt : d.reserved[0];
            const bool     expl_txt = (d.flags & HF_FLAG_EXT_ATTN_EXACT_TXT) != 0u;
            if (req_txt == HF_ATTN_EXACT_TXT_NONE) exact_txt = 0u;
            else if (expl_txt)                     exact_txt = req_txt ? ((req_txt + 31u) & ~31u) : 0u;
            else if (req_txt != 0u)                exact_txt = (req_txt + 31u) & ~31u;
            else                                   exact_txt = (L_k >= 64u) ? 32u : 0u;
            if (exact_txt >= L_k || (exact_txt >> 5) > 16u) return -4;
        }
        float scale = 1.0f / std::sqrt(static_cast<float>(D));
        if (!is_v67 && d.param[3] != 0u) std::memcpy(&scale, &d.param[3], sizeof(scale));
        const bool is_f32 = (d.flags & HF_FLAG_A_IS_F32) != 0u;
        if (!L_q || !L_k || !H || !D || !d.va_a || !d.va_b || !d.va_b2 || !d.va_c) return -14;
        const uint8_t *qp = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_a));
        const uint8_t *kp = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b));
        const uint8_t *vp = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b2));
        uint8_t       *op = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d.va_c));
        auto rd = [is_f32](const uint8_t *base, size_t idx) -> float {
            return is_f32 ? reinterpret_cast<const float *>(base)[idx] : f16_to_f32(reinterpret_cast<const uint16_t *>(base)[idx]);
        };
        std::vector<float> scores(L_k), acc(D);
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t q = 0; q < L_q; ++q) {
                const size_t q_off = (static_cast<size_t>(h) * L_q + q) * D;
                float smax = -1e30f;
                for (uint32_t k = 0; k < L_k; ++k) {
                    const size_t k_off = (static_cast<size_t>(h) * L_k + k) * D;
                    double dot = 0.0;
                    for (uint32_t i = 0; i < D; ++i) dot += static_cast<double>(rd(qp, q_off + i)) * rd(kp, k_off + i);
                    float s = static_cast<float>(dot) * scale;
                    scores[k] = s; if (s > smax) smax = s;
                }
                double sum = 0.0;
                for (uint32_t k = 0; k < L_k; ++k) { float e = std::exp(scores[k] - smax); scores[k] = e; sum += e; }
                const float inv_s = 1.0f / static_cast<float>(std::max(sum, 1e-30));
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (uint32_t k = 0; k < L_k; ++k) {
                    const float p = scores[k] * inv_s;
                    const size_t v_off = (static_cast<size_t>(h) * L_k + k) * D;
                    for (uint32_t i = 0; i < D; ++i) acc[i] += p * rd(vp, v_off + i);
                }
                const size_t o_off = o_row ? (static_cast<size_t>(q) * o_row + h) * D : (static_cast<size_t>(h) * L_q + q) * D;
                if (d.flags & HF_FLAG_C_IS_F32) std::memcpy(reinterpret_cast<float *>(op) + o_off, acc.data(), D * 4u);
                else { uint16_t *dst = reinterpret_cast<uint16_t *>(op) + o_off; for (uint32_t i = 0; i < D; ++i) dst[i] = f32_to_f16(acc[i]); }
            }
        st.route_taken = (d.op_id == HF_OP_ATTN_V9_SPARSE) ? HF_ROUTE_ATTN_V9_SPARSE
                       : ((d.op_id == HF_OP_ATTN_V7_LOSSLESS) ? HF_ROUTE_ATTN_V7_DSP
                       : ((d.op_id == HF_OP_ATTN_V6_LOSSLESS) ? HF_ROUTE_ATTN_V6_DSP : HF_ROUTE_ATTN_FP16_DSP));
        st.ops_done    = 4ULL * H * L_q * L_k * D;
        if (is_v67) st.extra[3] = exact_txt;
        return 0;
    }

    static void ref_v6x_quant_row_u8(const float *src, uint32_t K, std::vector<float> &rec,
                                     const float *opt_minmax = nullptr) {
        float amin = src[0], amax = src[0];
        if (opt_minmax) {
            amin = opt_minmax[0];
            amax = opt_minmax[1];
        } else {
            for (uint32_t k = 1u; k < K; ++k) {
                amin = std::min(amin, src[k]);
                amax = std::max(amax, src[k]);
            }
        }
        if (amin > 0.0f) amin = 0.0f;
        if (amax < 0.0f) amax = 0.0f;
        const float rng = std::max(amax - amin, 1e-8f);
        const float sa  = rng / 255.0f;
        const float inv = 255.0f / rng;
        const int zp    = std::clamp(static_cast<int>(std::floor(-amin * inv + 0.5f)), 0, 255);
        for (uint32_t k = 0u; k < K; ++k) {
            const int q = std::clamp(static_cast<int>(std::floor(src[k] * inv + static_cast<float>(zp) + 0.5f)), 0, 255);
            rec[k] = static_cast<float>(q - zp) * sa;
        }
    }

    int ref_exec_v6x_qkv_fused(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        if (!supports_v6x_megatile()) return -900;
        const uint32_t M = d.m, N = d.n, K = d.k;
        const uint32_t qkv_stride = (d.h_mid != 0u) ? d.h_mid : M;
        const uint32_t qkv_roff   = hf_desc_get_aux_sz1(&d);
        const uint32_t H = d.param[0];
        const uint32_t D = d.param[1];
        const uint64_t mod_va = hf_desc_get_aux_va0(&d);
        if (!M || !N || !K || !H || D != 128u || N != 3u * H * D ||
            !d.va_a || !d.va_b || !d.va_scale || !d.va_c || !d.va_b2 || !d.va_b3 ||
            !d.va_scale2 || !d.va_scale3 || !d.va_fold2 ||
            qkv_roff > qkv_stride || (qkv_roff + M) > qkv_stride) {
            return -90;
        }
        const float op70_eps = d.reserved[6] ? hf_v6x_u32_to_f32(d.reserved[6]) : 1e-5f;
        const float q_mul    = d.param[2] ? hf_v6x_u32_to_f32(d.param[2]) : 1.0f;
        const float qk_eps   = d.param[3] ? hf_v6x_u32_to_f32(d.param[3]) : 1e-6f;
        const bool  a_is_f32 = (d.flags & HF_FLAG_A_IS_F32) != 0u;
        const bool  use_h32  = (d.rot_mode == HF_ROT_FWHT32) && ((d.flags & HF_FLAG_A_PREROTATED) == 0u);
        const bool  do_op70  = (mod_va != 0u);

        const float *op70_w = do_op70 ? reinterpret_cast<const float *>(static_cast<uintptr_t>(mod_va)) : nullptr;
        const float *inv_f  = ((d.flags & HF_FLAG_HAS_FOLD) && d.va_fold)
                                  ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold))
                                  : nullptr;
        const float *sc     = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale));
        const float *qn_w   = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale2));
        const float *kn_w   = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale3));
        const float *pe_cs  = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold2));
        uint16_t    *Q_f16  = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        uint16_t    *K_f16  = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_b2));
        uint16_t    *V_f16  = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_b3));

        std::vector<float> eff_wf(K, 1.0f);
        for (uint32_t k = 0u; k < K; ++k) {
            float w = do_op70 ? op70_w[k] : 1.0f;
            if (inv_f) w *= inv_f[k];
            eff_wf[k] = w;
        }

        std::vector<int8_t> Wq;
        if (d.weight_fmt == HF_FMT_INT8_HMX)         ref_math::unpack_hmx_i8(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)), N, K, Wq);
        else if (d.weight_fmt == HF_FMT_INT4_1X_HMX) ref_math::unpack_hmx_i4_1x(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)), N, K, Wq);
        else if (d.weight_fmt == HF_FMT_NF4_VLUT32)  ref_math::unpack_vlut4_single(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)), d.va_lut ? reinterpret_cast<const int8_t *>(static_cast<uintptr_t>(d.va_lut)) : nullptr, N, K, Wq);
        else return -901;

        std::vector<float> row_x(K), row_q(K), qkv_row(N);
        for (uint32_t r = 0u; r < M; ++r) {
            double sq = 0.0;
            if (a_is_f32) {
                const float *xr = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a)) + static_cast<size_t>(r) * K;
                for (uint32_t k = 0u; k < K; ++k) { row_x[k] = xr[k]; sq += static_cast<double>(xr[k]) * xr[k]; }
            } else {
                const uint16_t *xr = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a)) + static_cast<size_t>(r) * K;
                for (uint32_t k = 0u; k < K; ++k) { const float v = f16_to_f32(xr[k]); row_x[k] = v; sq += static_cast<double>(v) * v; }
            }
            const float inv_rms = do_op70 ? (1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(K)) + op70_eps)) : 1.0f;
            for (uint32_t k = 0u; k < K; ++k) row_x[k] = (row_x[k] * inv_rms) * eff_wf[k];
            if (use_h32) ref_math::fwht32_inplace(row_x.data(), K);
            ref_v6x_quant_row_u8(row_x.data(), K, row_q);

            for (uint32_t n = 0u; n < N; ++n) {
                double acc = 0.0;
                const int8_t *wr = Wq.data() + static_cast<size_t>(n) * K;
                for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(row_q[k]) * wr[k];
                qkv_row[n] = static_cast<float>(acc * static_cast<double>(sc[n]));
            }
            const float *pe = pe_cs + static_cast<size_t>(qkv_roff + r) * D;
            for (uint32_t h = 0u; h < H; ++h) {
                const float *rq = qkv_row.data() + static_cast<size_t>(h) * D;
                const float *rk = qkv_row.data() + static_cast<size_t>(H + h) * D;
                const float *rv = qkv_row.data() + static_cast<size_t>(2u * H + h) * D;
                uint16_t *dq = Q_f16 + (static_cast<size_t>(h) * qkv_stride + qkv_roff + r) * D;
                uint16_t *dk = K_f16 + (static_cast<size_t>(h) * qkv_stride + qkv_roff + r) * D;
                uint16_t *dv = V_f16 + (static_cast<size_t>(h) * qkv_stride + qkv_roff + r) * D;
                double sqh = 0.0, skh = 0.0;
                for (uint32_t i = 0u; i < D; ++i) {
                    sqh += static_cast<double>(rq[i]) * rq[i];
                    skh += static_cast<double>(rk[i]) * rk[i];
                    dv[i] = f32_to_f16(ref_math::clamp_f16_finite(rv[i]));
                }
                const float inv_q = 1.0f / std::sqrt(static_cast<float>(sqh / static_cast<double>(D)) + qk_eps);
                const float inv_k = 1.0f / std::sqrt(static_cast<float>(skh / static_cast<double>(D)) + qk_eps);
                for (uint32_t j = 0u; j < D / 2u; ++j) {
                    const uint32_t i0 = 2u * j;
                    const float c = pe[i0], s = pe[i0 + 1u];
                    const float qa = (rq[i0] * inv_q) * qn_w[i0];
                    const float qb = (rq[i0 + 1u] * inv_q) * qn_w[i0 + 1u];
                    dq[i0]      = f32_to_f16(ref_math::clamp_f16_finite((qa * c - qb * s) * q_mul));
                    dq[i0 + 1u] = f32_to_f16(ref_math::clamp_f16_finite((qa * s + qb * c) * q_mul));
                    const float ka = (rk[i0] * inv_k) * kn_w[i0];
                    const float kb = (rk[i0 + 1u] * inv_k) * kn_w[i0 + 1u];
                    dk[i0]      = f32_to_f16(ref_math::clamp_f16_finite(ka * c - kb * s));
                    dk[i0 + 1u] = f32_to_f16(ref_math::clamp_f16_finite(ka * s + kb * c));
                }
            }
        }
        st.route_taken = HF_ROUTE_V6X_QKV_FUSED;
        st.ops_done    = 2ULL * M * N * K;
        st.bytes_moved = d.size_b;
        return 0;
    }

    int ref_exec_v6x_out_res_fused(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        if (!supports_v6x_megatile()) return -910;
        const bool  x_is_f32   = (d.flags & HF_FLAG_V6X_X_IS_F32) != 0u;
        if (x_is_f32 && !supports_v6x_f32_residual()) return -914;
        const uint32_t M = d.m, N = d.n, K = d.k;
        const uint64_t mod_va = hf_desc_get_aux_va0(&d);
        if (!M || !N || !K || !d.va_a || !d.va_b || !d.va_scale || !d.va_b3 || !d.va_c || !mod_va) {
            return -91;
        }
        const float post_eps   = d.param[0] ? hf_v6x_u32_to_f32(d.param[0]) : 1e-5f;
        const bool  is_gate    = (d.flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u;
        const bool  a_is_f32   = (d.flags & HF_FLAG_A_IS_F32) != 0u;
        const bool  use_h32    = (d.rot_mode == HF_ROT_FWHT32) && ((d.flags & HF_FLAG_A_PREROTATED) == 0u);
        const float *inv_f     = ((d.flags & HF_FLAG_HAS_FOLD) && d.va_fold)
                                     ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold))
                                     : nullptr;
        const float *sc        = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale));
        const float *post_w    = reinterpret_cast<const float *>(static_cast<uintptr_t>(mod_va));
        const uint16_t *x_res16 = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_b3));
        uint16_t       *x_out16 = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        const float    *x_res32 = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_b3));
        float          *x_out32 = reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_c));

        std::vector<int8_t> Wq;
        if (d.weight_fmt == HF_FMT_INT8_HMX)         ref_math::unpack_hmx_i8(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)), N, K, Wq);
        else if (d.weight_fmt == HF_FMT_INT4_1X_HMX) ref_math::unpack_hmx_i4_1x(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)), N, K, Wq);
        else if (d.weight_fmt == HF_FMT_NF4_VLUT32)  ref_math::unpack_vlut4_single(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)), d.va_lut ? reinterpret_cast<const int8_t *>(static_cast<uintptr_t>(d.va_lut)) : nullptr, N, K, Wq);
        else return -911;

        std::vector<float> row_a(K), row_q(K), y_row(N);
        for (uint32_t r = 0u; r < M; ++r) {
            if (a_is_f32) {
                const float *ar = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a)) + static_cast<size_t>(r) * K;
                for (uint32_t k = 0u; k < K; ++k) row_a[k] = inv_f ? (ar[k] * inv_f[k]) : ar[k];
            } else {
                const uint16_t *ar = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a)) + static_cast<size_t>(r) * K;
                for (uint32_t k = 0u; k < K; ++k) {
                    const float v = f16_to_f32(ar[k]);
                    row_a[k] = inv_f ? (v * inv_f[k]) : v;
                }
            }
            if (use_h32) ref_math::fwht32_inplace(row_a.data(), K);
            ref_v6x_quant_row_u8(row_a.data(), K, row_q);

            double sy = 0.0;
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = 0.0;
                const int8_t *wr = Wq.data() + static_cast<size_t>(n) * K;
                for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(row_q[k]) * wr[k];
                const float y = static_cast<float>(acc * static_cast<double>(sc[n]));
                if (is_gate) {
                    y_row[n] = y;
                } else {
                    sy += static_cast<double>(y) * y;

                    y_row[n] = ref_math::bf16_to_f32(ref_math::f32_to_bf16_rne(y));
                }
            }
            const float inv_y = is_gate ? 1.0f : (1.0f / std::sqrt(static_cast<float>(sy / static_cast<double>(N)) + post_eps));
            if (x_is_f32) {
                const float *rr = x_res32 + static_cast<size_t>(r) * N;
                float       *dr = x_out32 + static_cast<size_t>(r) * N;
                for (uint32_t n = 0u; n < N; ++n) {
                    dr[n] = rr[n] + (y_row[n] * inv_y) * post_w[n];
                }
            } else {
                const uint16_t *rr = x_res16 + static_cast<size_t>(r) * N;
                uint16_t       *dr = x_out16 + static_cast<size_t>(r) * N;
                for (uint32_t n = 0u; n < N; ++n) {
                    const float v = f16_to_f32(rr[n]) + (y_row[n] * inv_y) * post_w[n];
                    dr[n] = f32_to_f16(ref_math::clamp_f16_finite(v));
                }
            }
        }
        st.route_taken = HF_ROUTE_V6X_OUT_RES_FUSED;
        st.ops_done    = 2ULL * M * N * K;
        st.bytes_moved = d.size_b;
        return 0;
    }

    int ref_exec_v6x_ffn_swiglu_fused(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        if (!supports_v6x_megatile()) return -920;
        const uint32_t M = d.m, H = d.n, K = d.k;
        const uint64_t mod_va = hf_desc_get_aux_va0(&d);
        const uint64_t mm_va  = hf_desc_get_aux_va1(&d);
        const bool plain_f16   = ((d.flags & HF_FLAG_EXT_C_IS_F16) != 0u) &&
                                 ((d.flags & HF_FLAG_EXT_F23_OUT_BF16_ROT) == 0u);
        const bool do_bf16_rot = !plain_f16;
        if (!M || !H || !K || !d.va_a || !d.va_b || !d.va_scale || !d.va_b3 || !d.va_scale3 || !d.va_c) {
            return -92;
        }
        const float op70_eps = d.param[0] ? hf_v6x_u32_to_f32(d.param[0]) : 1e-5f;
        const bool  a_is_f32 = (d.flags & HF_FLAG_A_IS_F32) != 0u;
        const bool  use_h32  = (d.rot_mode == HF_ROT_FWHT32) && ((d.flags & HF_FLAG_A_PREROTATED) == 0u);
        const bool  do_op70  = (mod_va != 0u);

        const float *op70_w  = do_op70 ? reinterpret_cast<const float *>(static_cast<uintptr_t>(mod_va)) : nullptr;
        const float *inv_f1  = ((d.flags & HF_FLAG_HAS_FOLD) && d.va_fold)
                                   ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold))
                                   : nullptr;
        const float *inv_fw2 = d.va_fold2 ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold2)) : nullptr;
        const float *s1      = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale));
        const float *s3      = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale3));
        uint16_t    *co      = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        float       *out_mm  = mm_va ? reinterpret_cast<float *>(static_cast<uintptr_t>(mm_va)) : nullptr;

        std::vector<float> eff_wf(K, 1.0f);
        for (uint32_t k = 0u; k < K; ++k) {
            float w = do_op70 ? op70_w[k] : 1.0f;
            if (inv_f1) w *= inv_f1[k];
            eff_wf[k] = w;
        }

        std::vector<int8_t> W1, W3;
        if (d.weight_fmt == HF_FMT_INT8_HMX) {
            ref_math::unpack_hmx_i8(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)),  H, K, W1);
            ref_math::unpack_hmx_i8(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b3)), H, K, W3);
        } else if (d.weight_fmt == HF_FMT_INT4_1X_HMX) {
            ref_math::unpack_hmx_i4_1x(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)),  H, K, W1);
            ref_math::unpack_hmx_i4_1x(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b3)), H, K, W3);
        } else if (d.weight_fmt == HF_FMT_NF4_VLUT32) {
            const int8_t *cb = d.va_lut ? reinterpret_cast<const int8_t *>(static_cast<uintptr_t>(d.va_lut)) : nullptr;
            ref_math::unpack_vlut4_single(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)),  cb, H, K, W1);
            ref_math::unpack_vlut4_single(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b3)), cb, H, K, W3);
        } else {
            return -922;
        }

        std::vector<float> row_x(K), row_q(K), mid_row(H);
        for (uint32_t r = 0u; r < M; ++r) {
            double sq = 0.0;
            if (a_is_f32) {
                const float *xr = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a)) + static_cast<size_t>(r) * K;
                for (uint32_t k = 0u; k < K; ++k) { row_x[k] = xr[k]; sq += static_cast<double>(xr[k]) * xr[k]; }
            } else {
                const uint16_t *xr = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a)) + static_cast<size_t>(r) * K;
                for (uint32_t k = 0u; k < K; ++k) { const float v = f16_to_f32(xr[k]); row_x[k] = v; sq += static_cast<double>(v) * v; }
            }
            const float inv_rms = do_op70 ? (1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(K)) + op70_eps)) : 1.0f;
            for (uint32_t k = 0u; k < K; ++k) row_x[k] = (row_x[k] * inv_rms) * eff_wf[k];
            if (use_h32) ref_math::fwht32_inplace(row_x.data(), K);
            ref_v6x_quant_row_u8(row_x.data(), K, row_q);

            for (uint32_t h = 0u; h < H; ++h) {
                double d1 = 0.0, d3 = 0.0;
                const int8_t *w1r = W1.data() + static_cast<size_t>(h) * K;
                const int8_t *w3r = W3.data() + static_cast<size_t>(h) * K;
                for (uint32_t k = 0u; k < K; ++k) {
                    d1 += static_cast<double>(row_q[k]) * w1r[k];
                    d3 += static_cast<double>(row_q[k]) * w3r[k];
                }
                const float u1 = static_cast<float>(d1 * static_cast<double>(s1[h]));
                const float u3 = static_cast<float>(d3 * static_cast<double>(s3[h]));
                float g = ref_math::silu_f32(u1) * u3;
                if (do_bf16_rot && inv_fw2) g *= inv_fw2[h];
                mid_row[h] = g;
            }
            uint16_t *dr = co + static_cast<size_t>(r) * H;
            if (do_bf16_rot) {
                ref_math::fwht32_inplace(mid_row.data(), H);
                float mn = mid_row[0], mx = mid_row[0];
                for (uint32_t h = 0u; h < H; ++h) {
                    mn = std::min(mn, mid_row[h]);
                    mx = std::max(mx, mid_row[h]);
                    dr[h] = ref_math::f32_to_bf16_rne(mid_row[h]);
                }
                if (out_mm) {
                    out_mm[2u * r + 0u] = mn;
                    out_mm[2u * r + 1u] = mx;
                }
            } else {
                for (uint32_t h = 0u; h < H; ++h) dr[h] = f32_to_f16(ref_math::clamp_f16_finite(mid_row[h]));
            }
        }
        st.route_taken = HF_ROUTE_V6X_FFN_SWIGLU_FUSED;
        st.ops_done    = 4ULL * M * H * K + 8ULL * M * H;
        st.bytes_moved = static_cast<uint64_t>(d.size_b) + d.size_b3;
        return 0;
    }

    int ref_exec_v6x_w2_postnorm_fused(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        if (!supports_v6x_megatile()) return -930;
        const bool  x_is_f32     = (d.flags & HF_FLAG_V6X_X_IS_F32) != 0u;
        if (x_is_f32 && !supports_v6x_f32_residual()) return -934;
        const uint32_t M = d.m, N = d.n, K = d.k;
        const uint64_t mod_va = hf_desc_get_aux_va0(&d);
        const uint64_t mm_va  = hf_desc_get_aux_va1(&d);
        if (!M || !N || !K || !d.va_a || !d.va_b || !d.va_scale || !d.va_b3 || !d.va_c || !mod_va) {
            return -93;
        }
        const float post_eps     = d.param[0] ? hf_v6x_u32_to_f32(d.param[0]) : 1e-5f;
        const bool  is_gate      = (d.flags & HF_FLAG_V6X_GATE_RES_ONLY) != 0u;
        const bool  a_is_f32     = (d.flags & HF_FLAG_A_IS_F32) != 0u;
        const bool  a_is_f16_raw = (d.flags & HF_FLAG_A_IS_F16_EXPLICIT) != 0u;
        const bool  a_bf16_rot   = (!a_is_f32) && (!a_is_f16_raw);
        const bool  use_h32      = (!a_bf16_rot) && (d.rot_mode == HF_ROT_FWHT32) && ((d.flags & HF_FLAG_A_PREROTATED) == 0u);
        const float *inv_f       = (!a_bf16_rot && (d.flags & HF_FLAG_HAS_FOLD) && d.va_fold)
                                       ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold))
                                       : nullptr;
        const float *sc          = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale));
        const float *post_w      = reinterpret_cast<const float *>(static_cast<uintptr_t>(mod_va));
        const float *in_mm       = mm_va ? reinterpret_cast<const float *>(static_cast<uintptr_t>(mm_va)) : nullptr;
        const uint16_t *x_res16  = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_b3));
        uint16_t       *x_out16  = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        const float    *x_res32  = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_b3));
        float          *x_out32  = reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_c));

        std::vector<int8_t> Wq;
        if (d.weight_fmt == HF_FMT_INT8_HMX)         ref_math::unpack_hmx_i8(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)), N, K, Wq);
        else if (d.weight_fmt == HF_FMT_INT4_1X_HMX) ref_math::unpack_hmx_i4_1x(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)), N, K, Wq);
        else if (d.weight_fmt == HF_FMT_NF4_VLUT32)  ref_math::unpack_vlut4_single(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)), d.va_lut ? reinterpret_cast<const int8_t *>(static_cast<uintptr_t>(d.va_lut)) : nullptr, N, K, Wq);
        else return -932;

        std::vector<float> row_a(K), row_q(K), y_row(N);
        for (uint32_t r = 0u; r < M; ++r) {
            if (a_bf16_rot) {
                const uint16_t *ar = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a)) + static_cast<size_t>(r) * K;
                for (uint32_t k = 0u; k < K; ++k) row_a[k] = ref_math::bf16_to_f32(ar[k]);
                ref_v6x_quant_row_u8(row_a.data(), K, row_q, in_mm ? (in_mm + 2u * r) : nullptr);
            } else {
                if (a_is_f32) {
                    const float *ar = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a)) + static_cast<size_t>(r) * K;
                    for (uint32_t k = 0u; k < K; ++k) row_a[k] = inv_f ? (ar[k] * inv_f[k]) : ar[k];
                } else {
                    const uint16_t *ar = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a)) + static_cast<size_t>(r) * K;
                    for (uint32_t k = 0u; k < K; ++k) {
                        const float v = f16_to_f32(ar[k]);
                        row_a[k] = inv_f ? (v * inv_f[k]) : v;
                    }
                }
                if (use_h32) ref_math::fwht32_inplace(row_a.data(), K);
                ref_v6x_quant_row_u8(row_a.data(), K, row_q);
            }

            double sy = 0.0;
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = 0.0;
                const int8_t *wr = Wq.data() + static_cast<size_t>(n) * K;
                for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(row_q[k]) * wr[k];
                const float y = static_cast<float>(acc * static_cast<double>(sc[n]));
                if (is_gate) {
                    y_row[n] = y;
                } else {
                    sy += static_cast<double>(y) * y;

                    y_row[n] = ref_math::bf16_to_f32(ref_math::f32_to_bf16_rne(y));
                }
            }
            const float inv_y = is_gate ? 1.0f : (1.0f / std::sqrt(static_cast<float>(sy / static_cast<double>(N)) + post_eps));
            if (x_is_f32) {
                const float *rr = x_res32 + static_cast<size_t>(r) * N;
                float       *dr = x_out32 + static_cast<size_t>(r) * N;
                for (uint32_t n = 0u; n < N; ++n) {
                    dr[n] = rr[n] + (y_row[n] * inv_y) * post_w[n];
                }
            } else {
                const uint16_t *rr = x_res16 + static_cast<size_t>(r) * N;
                uint16_t       *dr = x_out16 + static_cast<size_t>(r) * N;
                for (uint32_t n = 0u; n < N; ++n) {
                    const float v = f16_to_f32(rr[n]) + (y_row[n] * inv_y) * post_w[n];
                    dr[n] = f32_to_f16(ref_math::clamp_f16_finite(v));
                }
            }
        }
        st.route_taken = HF_ROUTE_V6X_W2_POSTNORM_FUSED;
        st.ops_done    = 2ULL * M * N * K;
        st.bytes_moved = d.size_b;
        return 0;
    }

    int ref_exec_groupnorm(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t H = d.m, C = d.k, W = d.param[0], G = d.param[1] ? d.param[1] : 32u;
        float eps = 1e-6f; if (d.param[2]) std::memcpy(&eps, &d.param[2], 4u);
        const bool silu       = (d.flags & HF_FLAG_EXT_ACT_SILU) != 0u;
        const bool stats_only = (d.flags & HF_FLAG_EXT_GN_STATS_ONLY) != 0u;
        const bool use_stats  = (d.flags & HF_FLAG_EXT_GN_USE_STATS)  != 0u;
        const bool out_rgb_u8 = (d.flags & HF_FLAG_EXT_VAE_OUT_U8)    != 0u;
        const bool u8_hwc     = (d.flags & HF_FLAG_EXT_VAE_U8_HWC)    != 0u;
        if (!H || !W || !C || !d.va_a) return -68;
        if (!stats_only && !d.va_c) return -68;

        uint32_t row0 = (d.param[3] >> 16) & 0xFFFFu, row1 = d.param[3] & 0xFFFFu;
        if (d.param[3] == 0u && d.h_mid != 0u) {
            row0 = (d.h_mid >> 16) & 0xFFFFu;
            row1 = d.h_mid & 0xFFFFu;
        }
        const bool use_row_win = stats_only || out_rgb_u8;
        if (!use_row_win || row1 == 0u || row1 > H || row0 >= row1) { row0 = 0u; row1 = H; }

        auto f32_to_u8_sat = [](float v) -> uint8_t {
            if (!std::isfinite(v)) return 0u;
            const float cl = std::clamp(v, -1.0f, 1.0f);
            const int q = static_cast<int>(cl * 127.5f + 127.5f + 0.5f);
            return static_cast<uint8_t>(std::clamp(q, 0, 255));
        };

        if (out_rgb_u8 && C == 3u) {
            const bool a_f32 = (d.flags & HF_FLAG_A_IS_F32) != 0u;
            const size_t plane_in  = static_cast<size_t>(H) * W;
            const uint32_t Hc      = row1 - row0;
            const size_t plane_out = static_cast<size_t>(Hc) * W;
            uint8_t *out_u8 = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d.va_c));
            for (uint32_t r = 0u; r < Hc; ++r) {
                const uint32_t y = row0 + r;
                for (uint32_t x = 0u; x < W; ++x) {
                    uint8_t rgb[3]{};
                    for (uint32_t c = 0u; c < 3u; ++c) {
                        const size_t idx = static_cast<size_t>(c) * plane_in + static_cast<size_t>(y) * W + x;
                        const float fv = a_f32
                            ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a))[idx]
                            : f16_to_f32(reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a))[idx]);
                        rgb[c] = f32_to_u8_sat(fv);
                    }
                    const size_t opx = static_cast<size_t>(r) * W + x;
                    if (!u8_hwc) {
                        out_u8[0u * plane_out + opx] = rgb[0];
                        out_u8[1u * plane_out + opx] = rgb[1];
                        out_u8[2u * plane_out + opx] = rgb[2];
                    } else {
                        out_u8[3u * opx + 0u] = rgb[0];
                        out_u8[3u * opx + 1u] = rgb[1];
                        out_u8[3u * opx + 2u] = rgb[2];
                    }
                }
            }
            st.route_taken = HF_ROUTE_VAE_DSP;
            return 0;
        }

        if (!G || G > 64u || (C % G) != 0u) return -68;
        if ((stats_only || use_stats) && !d.va_b2) return -68;
        const uint64_t aux0 = hf_desc_get_aux_va0(&d);
        const uint64_t aux1 = hf_desc_get_aux_va1(&d);
        if (out_rgb_u8 && aux0 == 0u) return -681;

        const size_t HW = static_cast<size_t>(H) * W;
        const uint32_t cpg = C / G;
        const size_t pix0 = static_cast<size_t>(row0) * W;
        const size_t core_hw = static_cast<size_t>(row1 - row0) * W;
        const uint16_t *in = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a));
        uint16_t *out = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        const float *gw = d.va_b ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_b)) : nullptr;
        const float *gb = d.va_scale ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale)) : nullptr;
        float *ext = d.va_b2 ? reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_b2)) : nullptr;

        std::vector<float> ew(C, 1.0f), eb(C, 0.0f);
        for (uint32_t g = 0u; g < G; ++g) {
            float mean_f = 0.0f, inv = 1.0f;
            if (use_stats) {
                mean_f = ext[g];
                inv    = ext[G + g];
            } else {
                double sum = 0.0, sq = 0.0;
                const size_t ng = static_cast<size_t>(cpg) * core_hw;
                for (uint32_t c = 0u; c < cpg; ++c) {
                    const uint16_t *ch_p = in + static_cast<size_t>(g * cpg + c) * HW + pix0;
                    for (size_t i = 0u; i < core_hw; ++i) sum += static_cast<double>(f16_to_f32(ch_p[i]));
                }
                const double mean = sum / static_cast<double>(ng);
                for (uint32_t c = 0u; c < cpg; ++c) {
                    const uint16_t *ch_p = in + static_cast<size_t>(g * cpg + c) * HW + pix0;
                    for (size_t i = 0u; i < core_hw; ++i) {
                        const double dv = static_cast<double>(f16_to_f32(ch_p[i])) - mean;
                        sq += dv * dv;
                    }
                }
                const float var = std::max(0.0f, static_cast<float>(sq / static_cast<double>(ng)));
                mean_f = static_cast<float>(mean);
                if (stats_only) {
                    ext[g]     = mean_f;
                    ext[G + g] = var;
                    continue;
                }
                inv = 1.0f / std::sqrt(var + eps);
            }
            for (uint32_t c = 0u; c < cpg; ++c) {
                const uint32_t ch = g * cpg + c;
                const float w = (gw ? gw[ch] : 1.0f) * inv;
                const float b = (gb ? gb[ch] : 0.0f) - mean_f * w;
                ew[ch] = w;
                eb[ch] = b;
            }
        }
        if (stats_only) {
            st.route_taken = HF_ROUTE_VAE_DSP;
            return 0;
        }

        if (out_rgb_u8) {
            const float *cw = reinterpret_cast<const float *>(static_cast<uintptr_t>(aux0));
            const float *cb = aux1 ? reinterpret_cast<const float *>(static_cast<uintptr_t>(aux1)) : nullptr;
            uint8_t *out_u8 = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d.va_c));
            float *out_f32_opt = (((d.flags & HF_FLAG_C_IS_F32) != 0u) && d.va_b3 != 0u)
                ? reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_b3))
                : nullptr;
            const uint32_t Hc      = row1 - row0;
            const size_t plane_out = static_cast<size_t>(Hc) * W;
            const uint32_t nth     = std::min<uint32_t>(8u, std::max<uint32_t>(1u, Hc));
            std::vector<std::thread> ts;
            ts.reserve(nth);
            for (uint32_t t = 0u; t < nth; ++t) {
                ts.emplace_back([&, t]() {
                    const uint32_t r0 = (Hc * t) / nth, r1 = (Hc * (t + 1u)) / nth;
                    std::vector<float> acc_r(W), acc_g(W), acc_b(W), norm_row(W);
                    for (uint32_t r = r0; r < r1; ++r) {
                        const int32_t y = static_cast<int32_t>(row0 + r);
                        std::fill(acc_r.begin(), acc_r.end(), cb ? cb[0] : 0.0f);
                        std::fill(acc_g.begin(), acc_g.end(), cb ? cb[1] : 0.0f);
                        std::fill(acc_b.begin(), acc_b.end(), cb ? cb[2] : 0.0f);
                        for (uint32_t ch = 0u; ch < C; ++ch) {
                            const float w = ew[ch], b = eb[ch];
                            const float *wr = cw + (static_cast<size_t>(0u) * C + ch) * 9u;
                            const float *wg = cw + (static_cast<size_t>(1u) * C + ch) * 9u;
                            const float *wb = cw + (static_cast<size_t>(2u) * C + ch) * 9u;
                            for (int32_t ky = 0; ky < 3; ++ky) {
                                const int32_t iy = y + ky - 1;
                                if (iy < 0 || iy >= static_cast<int32_t>(H)) continue;
                                const uint16_t *sr = in + (static_cast<size_t>(ch) * H + static_cast<uint32_t>(iy)) * W;
                                for (uint32_t x = 0u; x < W; ++x) {
                                    float v = f16_to_f32(sr[x]) * w + b;
                                    if (silu) v = ref_math::silu_f32(v);
                                    norm_row[x] = v;
                                }
                                const uint32_t tb = static_cast<uint32_t>(ky) * 3u;
                                for (int32_t kx = 0; kx < 3; ++kx) {
                                    const int32_t dx = kx - 1;
                                    const float fwr = wr[tb + static_cast<uint32_t>(kx)];
                                    const float fwg = wg[tb + static_cast<uint32_t>(kx)];
                                    const float fwb = wb[tb + static_cast<uint32_t>(kx)];
                                    const uint32_t x_lo = (dx < 0) ? static_cast<uint32_t>(-dx) : 0u;
                                    const uint32_t x_hi = (dx > 0 && static_cast<uint32_t>(dx) < W)
                                        ? (W - static_cast<uint32_t>(dx)) : (dx > 0 ? 0u : W);
                                    for (uint32_t x = x_lo; x < x_hi; ++x) {
                                        const float xv = norm_row[static_cast<size_t>(static_cast<int32_t>(x) + dx)];
                                        acc_r[x] += xv * fwr;
                                        acc_g[x] += xv * fwg;
                                        acc_b[x] += xv * fwb;
                                    }
                                }
                            }
                        }
                        const size_t roff = static_cast<size_t>(r) * W;
                        if (out_f32_opt) {
                            std::memcpy(out_f32_opt + 0u * plane_out + roff, acc_r.data(), W * sizeof(float));
                            std::memcpy(out_f32_opt + 1u * plane_out + roff, acc_g.data(), W * sizeof(float));
                            std::memcpy(out_f32_opt + 2u * plane_out + roff, acc_b.data(), W * sizeof(float));
                        }
                        for (uint32_t x = 0u; x < W; ++x) {
                            const uint8_t ur = f32_to_u8_sat(acc_r[x]);
                            const uint8_t ug = f32_to_u8_sat(acc_g[x]);
                            const uint8_t ub = f32_to_u8_sat(acc_b[x]);
                            if (!u8_hwc) {
                                out_u8[0u * plane_out + roff + x] = ur;
                                out_u8[1u * plane_out + roff + x] = ug;
                                out_u8[2u * plane_out + roff + x] = ub;
                            } else {
                                out_u8[3u * (roff + x) + 0u] = ur;
                                out_u8[3u * (roff + x) + 1u] = ug;
                                out_u8[3u * (roff + x) + 2u] = ub;
                            }
                        }
                    }
                });
            }
            for (auto &th : ts) th.join();
            st.route_taken = HF_ROUTE_VAE_DSP;
            return 0;
        }

        for (uint32_t ch = 0u; ch < C; ++ch) {
            const float w = ew[ch], b = eb[ch];
            const uint16_t *src = in  + static_cast<size_t>(ch) * HW;
            uint16_t       *dst = out + static_cast<size_t>(ch) * HW;
            for (size_t i = 0u; i < HW; ++i) {
                float y = f16_to_f32(src[i]) * w + b;
                if (silu) y = ref_math::silu_f32(y);
                dst[i] = f32_to_f16(y);
            }
        }
        st.route_taken = HF_ROUTE_VAE_DSP;
        return 0;
    }

    int ref_exec_transpose(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t HW = d.m, C = d.k, dir = d.param[0];
        if (!HW || !C || !d.va_a || !d.va_c) return -16;
        const uint16_t *src = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a));
        uint16_t *dst = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        if (dir == 0u) for (uint32_t c = 0; c < C; ++c) for (uint32_t i = 0; i < HW; ++i) dst[static_cast<size_t>(i)*C+c] = src[static_cast<size_t>(c)*HW+i];
        else           for (uint32_t i = 0; i < HW; ++i) for (uint32_t c = 0; c < C; ++c) dst[static_cast<size_t>(c)*HW+i] = src[static_cast<size_t>(i)*C+c];
        st.route_taken = HF_ROUTE_VAE_DSP;
        return 0;
    }

    int ref_exec_conv2d(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        const uint32_t H = d.m, Cout = d.n, Cin = d.k, W = d.param[0], KH = d.param[1], KW = d.param[2], pad = d.param[3], up2x = d.group_size;
        const bool is_w8a8    = (d.op_id == HF_OP_VAE_CONV2D_W8A8);
        const bool a_f32      = (d.flags & HF_FLAG_A_IS_F32) != 0u;
        const bool c_f32      = (d.flags & HF_FLAG_C_IS_F32) != 0u;
        const bool res_add    = (d.flags & HF_FLAG_EXT_RESIDUAL_ADD) != 0u;
        const bool out_rgb_u8 = (!is_w8a8) && ((d.flags & HF_FLAG_EXT_VAE_OUT_U8) != 0u);
        const bool u8_hwc     = (d.flags & HF_FLAG_EXT_VAE_U8_HWC) != 0u;
        if (!H || !W || !Cout || !Cin || !KH || !KW || !d.va_a || !d.va_b || !d.va_c) return is_w8a8 ? -66 : -67;
        if (up2x == 2u && ((H & 1u) != 0u || (W & 1u) != 0u)) return is_w8a8 ? -66 : -67;
        if (out_rgb_u8 && Cout != 3u) return -670;

        const bool in_place = (!out_rgb_u8) && (d.va_a == d.va_c);
        if (in_place && !d.va_b2) return is_w8a8 ? -662 : -671;

        const uint32_t Hin = (up2x == 2u) ? (H / 2u) : H;
        const uint32_t Win = (up2x == 2u) ? (W / 2u) : W;
        uint32_t Hin_full = Hin, keep_y0 = 0u;
        if (d.reserved[6] != 0u) {
            Hin_full = (d.reserved[6] >> 16) & 0xFFFFu;
            keep_y0  = d.reserved[6] & 0xFFFFu;
            if (keep_y0 + Hin > Hin_full) return is_w8a8 ? -663 : -675;
        }

        uint32_t core_y0 = 0u, core_y1 = H;
        if (!is_w8a8 && d.h_mid != 0u) {
            core_y0 = (d.h_mid >> 16) & 0xFFFFu;
            core_y1 = d.h_mid & 0xFFFFu;
            if (core_y1 == 0u || core_y1 > H || core_y0 >= core_y1) { core_y0 = 0u; core_y1 = H; }
        }
        const uint32_t out_y0 = (Cout == 3u && !is_w8a8) ? core_y0 : 0u;
        const uint32_t out_y1 = (Cout == 3u && !is_w8a8) ? core_y1 : H;
        const uint32_t Hc     = out_y1 - out_y0;

        std::vector<float> X(static_cast<size_t>(Cin) * H * W);
        for (uint32_t c = 0u; c < Cin; ++c) {
            for (uint32_t y = 0u; y < H; ++y) {
                const uint32_t sy = keep_y0 + ((up2x == 2u) ? (y >> 1) : y);
                for (uint32_t x = 0u; x < W; ++x) {
                    const uint32_t sx = (up2x == 2u) ? (x >> 1) : x;
                    const size_t sidx = (static_cast<size_t>(c) * Hin_full + sy) * Win + sx;
                    X[(static_cast<size_t>(c) * H + y) * W + x] = a_f32
                        ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a))[sidx]
                        : f16_to_f32(reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a))[sidx]);
                }
            }
        }

        const uint32_t K = Cin * KH * KW;
        const uint64_t res_va  = (res_add && d.va_b3 != 0u) ? d.va_b3 : d.va_c;
        const uint64_t out_va  = in_place ? d.va_b2 : d.va_c;
        const uint64_t aux0    = hf_desc_get_aux_va0(&d);
        const uint64_t aux1    = hf_desc_get_aux_va1(&d);

        std::vector<int8_t>  w_i8_unpacked;
        std::vector<float>   dyn_sc;
        std::vector<int32_t> dyn_ws;
        const float   *w_f32_ptr = nullptr;
        const float   *col_sc    = nullptr;
        const int32_t *col_ws    = nullptr;
        const float   *bs        = nullptr;

        if (is_w8a8) {
            const bool prequant_i8 = (d.weight_fmt == HF_FMT_INT8_HMX);
            if (!prequant_i8 && d.weight_fmt != HF_FMT_FP32) return -660;
            if (prequant_i8) {
                if (!d.va_scale || !d.va_wsum) return -661;
                ref_math::unpack_hmx_i8(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b)),
                                        Cout, K, w_i8_unpacked);
                col_sc = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale));
                col_ws = reinterpret_cast<const int32_t *>(static_cast<uintptr_t>(d.va_wsum));
                if (aux0 != 0u)           bs = reinterpret_cast<const float *>(static_cast<uintptr_t>(aux0));
                else if (d.va_fold != 0u) bs = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_fold));
            } else {
                const float *wf = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_b));
                w_i8_unpacked.assign(static_cast<size_t>(Cout) * K, 0);
                dyn_sc.assign(Cout, 1.0f / 127.0f);
                dyn_ws.assign(Cout, 0);
                for (uint32_t oc = 0u; oc < Cout; ++oc) {
                    const float *wr = wf + static_cast<size_t>(oc) * K;
                    float amax = 0.0f;
                    for (uint32_t k = 0u; k < K; ++k) amax = std::max(amax, std::fabs(wr[k]));
                    const float sw = (amax > 1e-12f) ? (amax / 127.0f) : (1.0f / 127.0f);
                    const float inv_sw = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                    dyn_sc[oc] = sw;
                    int32_t ws_acc = 0;
                    for (uint32_t k = 0u; k < K; ++k) {
                        const float fv = wr[k] * inv_sw;
                        int32_t qv = static_cast<int32_t>((fv >= 0.0f) ? (fv + 0.5f) : (fv - 0.5f));
                        qv = std::clamp<int32_t>(qv, -127, 127);
                        w_i8_unpacked[static_cast<size_t>(oc) * K + k] = static_cast<int8_t>(qv);
                        ws_acc += qv;
                    }
                    dyn_ws[oc] = ws_acc;
                }
                col_sc = dyn_sc.data();
                col_ws = dyn_ws.data();
                bs = d.va_scale ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale))
                                : (aux0 ? reinterpret_cast<const float *>(static_cast<uintptr_t>(aux0)) : nullptr);
            }
        } else {
            w_f32_ptr = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_b));
            bs        = d.va_scale ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale)) : nullptr;
        }

        if (is_w8a8) {

            const uint32_t nth = std::min<uint32_t>(8u, std::max<uint32_t>(1u, H));
            std::vector<std::thread> ts;
            ts.reserve(nth);
            for (uint32_t t = 0u; t < nth; ++t) {
                ts.emplace_back([&, t]() {
                    const uint32_t y0 = (H * t) / nth, y1 = (H * (t + 1u)) / nth;
                    std::vector<uint8_t> aq(K);
                    for (uint32_t y = y0; y < y1; ++y) {
                        for (uint32_t x = 0u; x < W; ++x) {
                            float vmin = 0.0f, vmax = 0.0f;
                            for (uint32_t ic = 0u; ic < Cin; ++ic) {
                                const float *x_ic = X.data() + static_cast<size_t>(ic) * H * W;
                                for (uint32_t ky = 0u; ky < KH; ++ky) {
                                    const int32_t iy = static_cast<int32_t>(y + ky) - static_cast<int32_t>(pad);
                                    if (iy < 0 || iy >= static_cast<int32_t>(H)) continue;
                                    const float *xr = x_ic + static_cast<size_t>(iy) * W;
                                    for (uint32_t kx = 0u; kx < KW; ++kx) {
                                        const int32_t ix = static_cast<int32_t>(x + kx) - static_cast<int32_t>(pad);
                                        if (ix < 0 || ix >= static_cast<int32_t>(W)) continue;
                                        const float v = xr[ix];
                                        if (v < vmin) vmin = v;
                                        if (v > vmax) vmax = v;
                                    }
                                }
                            }
                            const float rng = std::max(1e-8f, vmax - vmin);
                            const float sa  = rng / 255.0f;
                            const float inv_sa = 255.0f / rng;
                            const int32_t zp = std::clamp<int32_t>(
                                static_cast<int32_t>((-vmin) * inv_sa + 0.5f), 0, 255);
                            const float zpp = static_cast<float>(zp) + 0.5f;

                            uint32_t kk = 0u;
                            for (uint32_t ic = 0u; ic < Cin; ++ic) {
                                const float *x_ic = X.data() + static_cast<size_t>(ic) * H * W;
                                for (uint32_t ky = 0u; ky < KH; ++ky) {
                                    const int32_t iy = static_cast<int32_t>(y + ky) - static_cast<int32_t>(pad);
                                    for (uint32_t kx = 0u; kx < KW; ++kx) {
                                        const int32_t ix = static_cast<int32_t>(x + kx) - static_cast<int32_t>(pad);
                                        const float xv = (iy >= 0 && iy < static_cast<int32_t>(H) &&
                                                          ix >= 0 && ix < static_cast<int32_t>(W))
                                            ? x_ic[static_cast<size_t>(iy) * W + static_cast<uint32_t>(ix)]
                                            : 0.0f;
                                        const int32_t q = std::clamp<int32_t>(
                                            static_cast<int32_t>(xv * inv_sa + zpp), 0, 255);
                                        aq[kk++] = static_cast<uint8_t>(q);
                                    }
                                }
                            }

                            const size_t pix_off = static_cast<size_t>(y) * W + x;
                            const size_t HW_sz   = static_cast<size_t>(H) * W;
                            for (uint32_t oc = 0u; oc < Cout; ++oc) {
                                const int8_t *wq = w_i8_unpacked.data() + static_cast<size_t>(oc) * K;
                                int32_t acc_i32 = 0;
                                for (uint32_t k = 0u; k < K; ++k) {
                                    acc_i32 += static_cast<int32_t>(aq[k]) * static_cast<int32_t>(wq[k]);
                                }
                                const int32_t vc = acc_i32 - col_ws[oc] * zp;
                                float vo = static_cast<float>(vc) * (col_sc[oc] * sa) + (bs ? bs[oc] : 0.0f);
                                const size_t ch_off = static_cast<size_t>(oc) * HW_sz + pix_off;
                                if (c_f32) {
                                    if (res_add) vo += reinterpret_cast<const float *>(static_cast<uintptr_t>(res_va))[ch_off];
                                    reinterpret_cast<float *>(static_cast<uintptr_t>(out_va))[ch_off] = vo;
                                } else {
                                    if (res_add) vo += f16_to_f32(reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(res_va))[ch_off]);
                                    reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(out_va))[ch_off] = f32_to_f16(vo);
                                }
                            }
                        }
                    }
                });
            }
            for (auto &th : ts) th.join();
            if (in_place) {
                const size_t nb = static_cast<size_t>(Cout) * H * W * (c_f32 ? 4u : 2u);
                std::memcpy(reinterpret_cast<void *>(static_cast<uintptr_t>(d.va_c)),
                            reinterpret_cast<const void *>(static_cast<uintptr_t>(d.va_b2)), nb);
            }
            st.route_taken = HF_ROUTE_VAE_W8A8_HMX;
            st.ops_done    = 2ULL * Cout * Cin * KH * KW * H * W;
            return 0;
        }

        std::vector<float> out_c3_f32;
        if (out_rgb_u8) out_c3_f32.assign(static_cast<size_t>(3u) * Hc * W, 0.0f);

        const uint32_t nth = std::min<uint32_t>(8u, std::max<uint32_t>(1u, Cout));
        std::vector<std::thread> ts;
        ts.reserve(nth);
        for (uint32_t t = 0u; t < nth; ++t) {
            ts.emplace_back([&, t]() {
                const uint32_t oc0 = (Cout * t) / nth, oc1 = (Cout * (t + 1u)) / nth;
                std::vector<double> row_acc(W);
                for (uint32_t oc = oc0; oc < oc1; ++oc) {
                    const double bval = bs ? static_cast<double>(bs[oc]) : 0.0;
                    for (uint32_t r = 0u; r < Hc; ++r) {
                        const uint32_t y = out_y0 + r;
                        std::fill(row_acc.begin(), row_acc.end(), bval);
                        for (uint32_t ic = 0u; ic < Cin; ++ic) {
                            const float *x_ic = X.data() + static_cast<size_t>(ic) * H * W;
                            const float *w_oc_ic = w_f32_ptr + (static_cast<size_t>(oc) * Cin + ic) * KH * KW;
                            for (uint32_t ky = 0u; ky < KH; ++ky) {
                                const int32_t iy = static_cast<int32_t>(y + ky) - static_cast<int32_t>(pad);
                                if (iy < 0 || iy >= static_cast<int32_t>(H)) continue;
                                const float *x_row = x_ic + static_cast<size_t>(iy) * W;
                                for (uint32_t kx = 0u; kx < KW; ++kx) {
                                    const double wv = static_cast<double>(w_oc_ic[ky * KW + kx]);
                                    const int32_t shift = static_cast<int32_t>(kx) - static_cast<int32_t>(pad);
                                    const uint32_t x0 = (shift < 0) ? static_cast<uint32_t>(-shift) : 0u;
                                    const uint32_t x1 = (shift > 0 && static_cast<uint32_t>(shift) < W)
                                                            ? (W - static_cast<uint32_t>(shift))
                                                            : (shift > 0 ? 0u : W);
                                    for (uint32_t x = x0; x < x1; ++x) {
                                        row_acc[x] += static_cast<double>(x_row[static_cast<int32_t>(x) + shift]) * wv;
                                    }
                                }
                            }
                        }
                        const size_t obase = (static_cast<size_t>(oc) * Hc + r) * W;
                        if (out_rgb_u8) {
                            float *co = out_c3_f32.data() + obase;
                            for (uint32_t x = 0u; x < W; ++x) co[x] = static_cast<float>(row_acc[x]);
                        } else if (c_f32) {
                            float *co = reinterpret_cast<float *>(static_cast<uintptr_t>(out_va)) + obase;
                            const float *ro = reinterpret_cast<const float *>(static_cast<uintptr_t>(res_va)) + obase;
                            if (res_add) for (uint32_t x = 0u; x < W; ++x) co[x] = ro[x] + static_cast<float>(row_acc[x]);
                            else         for (uint32_t x = 0u; x < W; ++x) co[x] = static_cast<float>(row_acc[x]);
                        } else {
                            uint16_t *co = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(out_va)) + obase;
                            const uint16_t *ro = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(res_va)) + obase;
                            if (res_add) for (uint32_t x = 0u; x < W; ++x) co[x] = f32_to_f16(f16_to_f32(ro[x]) + static_cast<float>(row_acc[x]));
                            else         for (uint32_t x = 0u; x < W; ++x) co[x] = f32_to_f16(static_cast<float>(row_acc[x]));
                        }
                    }
                }
            });
        }
        for (auto &th : ts) th.join();

        if (out_rgb_u8) {
            uint8_t *out_u8 = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(d.va_c));
            const size_t plane = static_cast<size_t>(Hc) * W;
            uint32_t nans = 0u;
            for (size_t i = 0u; i < plane; ++i) {
                uint8_t rgb[3]{};
                for (size_t c = 0u; c < 3u; ++c) {
                    const float fv = out_c3_f32[c * plane + i];
                    if (!std::isfinite(fv)) { ++nans; rgb[c] = 0u; }
                    else {
                        const float cl = std::clamp(fv, -1.0f, 1.0f);
                        rgb[c] = static_cast<uint8_t>(std::clamp(static_cast<int>(cl * 127.5f + 127.5f + 0.5f), 0, 255));
                    }
                }
                if (!u8_hwc) {
                    out_u8[0u * plane + i] = rgb[0];
                    out_u8[1u * plane + i] = rgb[1];
                    out_u8[2u * plane + i] = rgb[2];
                } else {
                    out_u8[3u * i + 0u] = rgb[0];
                    out_u8[3u * i + 1u] = rgb[1];
                    out_u8[3u * i + 2u] = rgb[2];
                }
            }
            if (aux1 != 0u) *reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(aux1)) = nans;
        } else if (in_place) {
            const size_t nb = static_cast<size_t>(Cout) * Hc * W * (c_f32 ? 4u : 2u);
            std::memcpy(reinterpret_cast<void *>(static_cast<uintptr_t>(d.va_c)),
                        reinterpret_cast<const void *>(static_cast<uintptr_t>(d.va_b2)), nb);
        }
        st.route_taken = HF_ROUTE_VAE_DSP;
        st.ops_done    = 2ULL * Cout * Cin * KH * KW * Hc * W;
        return 0;
    }

    static float ref_spnorm_pow2_scale(uint32_t max_u) {
        const uint32_t exp8 = (max_u >> 23) & 0xFFu;
        if (exp8 < 141u) return 1.0f;
        uint32_t sh = exp8 - 140u;
        if (sh > 60u) sh = 60u;
        const uint32_t bits = (127u + sh) << 23;
        float f = 1.0f;
        std::memcpy(&f, &bits, 4u);
        return f;
    }

    int ref_exec_spnorm_split_gather(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        if (!d.m || !d.k || (d.k & 127u) != 0u) return -101;
        const uint32_t khot = d.h_mid;
        if (khot == 0u || (khot & 63u) != 0u || khot > 256u || khot > d.k) return -102;
        if (!d.va_a || !d.va_c || !d.va_b2 || !d.va_b3) return -103;
        const uint32_t mode = d.param[0];
        if (mode < 2u && !d.va_lut) return -103;
        const bool a_is_f16 = ((d.flags & HF_FLAG_A_IS_F32) == 0u);
        const uint64_t aux1 = hf_desc_get_aux_va1(&d);
        const float *in_rsc = (a_is_f16 &&
                               ((d.flags & (HF_FLAG_A_IS_SCALED_FP16 | HF_FLAG_EXT_F23_OUT_SCALED_FP16)) != 0u) &&
                               (aux1 != 0u))
                                  ? reinterpret_cast<const float *>(static_cast<uintptr_t>(aux1))
                                  : nullptr;
        const float    *x_in_f32   = reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_a));
        const uint16_t *x_in_f16   = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a));
        float          *x_body_f32 = reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_c));
        uint16_t       *x_body_f16 = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        uint16_t       *h_hot      = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_b2));
        float          *row_sc     = reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_b3));
        const uint16_t *hot_cols   = d.va_lut ? reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_lut)) : nullptr;
        const bool in_place = (d.va_c == d.va_a) && (a_is_f16 || (mode != 3u));
        const uint32_t M = d.m, K = d.k, K_body = K - khot;
        float thresh = 64.0f;
        if (d.param[1]) std::memcpy(&thresh, &d.param[1], 4u);

        std::vector<float> htmp(khot);
        for (uint32_t r = 0u; r < M; ++r) {
            const float in_s = in_rsc ? in_rsc[r] : 1.0f;
            uint32_t max_u = 0u;
            if (a_is_f16) {
                const uint16_t *xr16 = x_in_f16 + static_cast<size_t>(r) * K;
                uint16_t *br16 = x_body_f16 + static_cast<size_t>(r) * K;
                if (mode >= 2u) {
                    for (uint32_t j = 0u; j < khot; ++j) {
                        const float v = f16_to_f32(xr16[K_body + j]);
                        htmp[j] = v;
                        uint32_t u = 0u; std::memcpy(&u, &v, 4u);
                        u &= 0x7FFFFFFFu;
                        if (u > max_u) max_u = u;
                    }
                    if (!in_place) std::memcpy(br16, xr16, static_cast<size_t>(K_body) * sizeof(uint16_t));
                    for (uint32_t c = K_body; c < K; ++c) br16[c] = 0u;
                } else {
                    for (uint32_t j = 0u; j < khot; ++j) {
                        const float v = f16_to_f32(xr16[hot_cols[j]]);
                        htmp[j] = v;
                        uint32_t u = 0u; std::memcpy(&u, &v, 4u);
                        u &= 0x7FFFFFFFu;
                        if (u > max_u) max_u = u;
                    }
                    if (mode == 1u) {
                        for (uint32_t c = 0u; c < K; ++c) {
                            const float vf = f16_to_f32(xr16[c]);
                            br16[c] = (std::fabs(vf * in_s) > thresh) ? 0u : xr16[c];
                        }
                    } else if (!in_place) {
                        std::memcpy(br16, xr16, static_cast<size_t>(K) * sizeof(uint16_t));
                    }
                    for (uint32_t j = 0u; j < khot; ++j) br16[hot_cols[j]] = 0u;
                }
            } else {
                const float *xr = x_in_f32 + static_cast<size_t>(r) * K;
                if (mode >= 2u) {
                    for (uint32_t j = 0u; j < khot; ++j) {
                        const float v = xr[K_body + j];
                        htmp[j] = v;
                        uint32_t u = 0u; std::memcpy(&u, &v, 4u);
                        u &= 0x7FFFFFFFu;
                        if (u > max_u) max_u = u;
                    }
                    if (mode == 3u) {
                        uint16_t *bd = x_body_f16 + static_cast<size_t>(r) * K;
                        for (uint32_t c = 0u; c < K_body; ++c) bd[c] = f32_to_f16(xr[c]);
                        for (uint32_t c = K_body; c < K; ++c) bd[c] = 0u;
                    } else {
                        float *br = x_body_f32 + static_cast<size_t>(r) * K;
                        if (!in_place) std::memcpy(br, xr, static_cast<size_t>(K_body) * sizeof(float));
                        for (uint32_t c = K_body; c < K; ++c) br[c] = 0.0f;
                    }
                } else {
                    for (uint32_t j = 0u; j < khot; ++j) {
                        const float v = xr[hot_cols[j]];
                        htmp[j] = v;
                        uint32_t u = 0u; std::memcpy(&u, &v, 4u);
                        u &= 0x7FFFFFFFu;
                        if (u > max_u) max_u = u;
                    }
                    float *br = x_body_f32 + static_cast<size_t>(r) * K;
                    if (mode == 1u) {
                        for (uint32_t c = 0u; c < K; ++c) br[c] = (std::fabs(xr[c]) > thresh) ? 0.0f : xr[c];
                    } else if (!in_place) {
                        std::memcpy(br, xr, static_cast<size_t>(K) * sizeof(float));
                    }
                    for (uint32_t j = 0u; j < khot; ++j) br[hot_cols[j]] = 0.0f;
                }
            }
            const float rsc = ref_spnorm_pow2_scale(max_u);
            const float inv = 1.0f / rsc;
            row_sc[r] = rsc * in_s;
            uint16_t *hd = h_hot + static_cast<size_t>(r) * khot;
            for (uint32_t j = 0u; j < khot; ++j) hd[j] = f32_to_f16(htmp[j] * inv);
        }
        st.route_taken = (mode == 1u) ? HF_ROUTE_SPNORM_SPLIT_DYN : HF_ROUTE_SPNORM_SPLIT_STATIC;
        st.ops_done    = static_cast<uint64_t>(M) * khot;
        st.extra[2]    = (in_place ? 1u : 0u) | (a_is_f16 ? 0x10u : 0u) | (in_rsc ? 0x20u : 0u);
        st.extra[3]    = khot;
        return 0;
    }

    int ref_exec_spnorm_hot_fp16_acc(const hf_op_desc_t &d, hf_op_stats_t &st) const {
        if (!d.m || !d.n || !d.k || (d.n & 31u) != 0u) return -104;
        if ((d.k & 63u) != 0u || d.k > 256u) return -105;
        if (!d.va_a || !d.va_b || !d.va_c) return -106;
        const uint32_t M = d.m, N = d.n, K_hot = d.k;
        const uint16_t *h_hot = reinterpret_cast<const uint16_t *>(static_cast<uintptr_t>(d.va_a));
        const uint8_t  *w_raw = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(d.va_b));
        const float    *rsc   = d.va_scale ? reinterpret_cast<const float *>(static_cast<uintptr_t>(d.va_scale)) : nullptr;
        const bool c_is_f16   = (d.flags & HF_FLAG_EXT_C_IS_F16) != 0u;
        const bool res_add    = (d.flags & HF_FLAG_EXT_RESIDUAL_ADD) != 0u;

        std::vector<float> W_hot;
        ref_math::unpack_hmx_fp16(w_raw, N, K_hot, W_hot);
        std::vector<float> H_f32(static_cast<size_t>(M) * K_hot);
        for (size_t i = 0u; i < H_f32.size(); ++i) H_f32[i] = f16_to_f32(h_hot[i]);

        float *co_f32    = reinterpret_cast<float *>(static_cast<uintptr_t>(d.va_c));
        uint16_t *co_f16 = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(d.va_c));
        for (uint32_t r = 0u; r < M; ++r) {
            const float rs = rsc ? rsc[r] : 1.0f;
            const float *hr = H_f32.data() + static_cast<size_t>(r) * K_hot;
            for (uint32_t n = 0u; n < N; ++n) {
                const float *wr = W_hot.data() + static_cast<size_t>(n) * K_hot;
                double acc = 0.0;
                for (uint32_t k = 0u; k < K_hot; ++k) acc += static_cast<double>(hr[k]) * static_cast<double>(wr[k]);
                const float y = static_cast<float>(acc) * rs;
                const size_t idx = static_cast<size_t>(r) * N + n;
                if (!c_is_f16) {
                    co_f32[idx] = res_add ? (co_f32[idx] + y) : y;
                } else {
                    const float base_v = res_add ? f16_to_f32(co_f16[idx]) : 0.0f;
                    co_f16[idx] = f32_to_f16(base_v + y);
                }
            }
        }
        st.route_taken = HF_ROUTE_SPNORM_HOT_FP16_ACC;
        st.feat_used   = HF_FEAT_HMX_FP16;
        st.ops_done    = 2ULL * M * N * K_hot;
        st.bytes_moved = static_cast<uint64_t>(N) * K_hot * 2ULL;
        st.extra[3]    = res_add ? 1u : 0u;
        return 0;
    }

    void record_dma_sync_to_dev(size_t bytes) const {
        dma_sync_to_dev_calls_.fetch_add(1u, std::memory_order_relaxed);
        dma_sync_to_dev_bytes_.fetch_add(static_cast<uint64_t>(bytes), std::memory_order_relaxed);
    }

    void record_dma_sync_from_dev(size_t bytes) const {
        dma_sync_from_dev_calls_.fetch_add(1u, std::memory_order_relaxed);
        dma_sync_from_dev_bytes_.fetch_add(static_cast<uint64_t>(bytes), std::memory_order_relaxed);
    }

    BackendMode                         mode_  = BackendMode::HOST_REF;
    bool                                ready_ = false;
    int                                 v6x_test_override_ = -1;
    int                                 v6x_f32_res_test_override_ = -1;
    hf_arch_profile_t                   prof_{};
    bool                                has_htr2_meta_ = false;
    htr2_codegen_meta_t                 htr2_meta_{};
    std::string                         loaded_so_;
    HfDispatchTable                     policy_;
    std::unique_ptr<HfGpuOffloadBackend> gpu_slot_;
    mutable std::mutex                  warm_mu_;
    mutable std::unordered_set<uint64_t> warmed_vas_;
    mutable std::atomic<uint64_t>       audit_batches_{0u};
    mutable std::atomic<uint64_t>       audit_ops_{0u};
    mutable std::atomic<uint64_t>       audit_fastrpc_chunks_{0u};
    mutable std::atomic<uint64_t>       audit_fused_next_norms_{0u};
    mutable std::atomic<uint64_t>       audit_op23_shared_acts_{0u};
    mutable std::atomic<uint64_t>       audit_op23_bf16_rot_{0u};
    mutable std::atomic<uint64_t>       audit_qkv_f16_ops_{0u};
    mutable std::atomic<uint64_t>       audit_act_f16_ops_{0u};
    mutable std::atomic<uint64_t>       audit_prepacked_v_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op23_scaled_fp16_{0u};
    mutable std::atomic<uint64_t>       audit_v6x_qkv_ops_{0u};
    mutable std::atomic<uint64_t>       audit_v6x_out_res_ops_{0u};
    mutable std::atomic<uint64_t>       audit_v6x_ffn_swiglu_ops_{0u};
    mutable std::atomic<uint64_t>       audit_v6x_w2_postnorm_ops_{0u};
    mutable std::atomic<uint64_t>       audit_v6x_prefused_mod_ops_{0u};
    mutable std::atomic<uint64_t>       audit_v6x_fp16_res_ops_{0u};
    mutable std::atomic<uint64_t>       audit_v6x_f32_res_ops_{0u};
    mutable std::atomic<uint64_t>       audit_attn_v7_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op20_safe_fp16_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op20_w8a8x2_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op20_w8a8x2_bf16_bad_{0u};
    mutable std::atomic<uint64_t>       audit_op20_vlut4_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op20_mulscale_m8_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op20_htr_hint_ops_{0u};
    mutable std::atomic<uint64_t>       audit_sparse_norm_ops_{0u};
    mutable std::atomic<uint64_t>       audit_spnorm_op101_ops_{0u};
    mutable std::atomic<uint64_t>       audit_spnorm_op101_f16_ops_{0u};
    mutable std::atomic<uint64_t>       audit_spnorm_op102_ops_{0u};
    mutable std::atomic<uint64_t>       audit_v6x_nf4_op92_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op23_nf4_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op23_i8_v79_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op20_w8a8x2_fast_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op20_w8a8x2_dense_ops_{0u};
    mutable std::atomic<uint64_t>       audit_v6x_qkv_strip_ops_{0u};
    mutable std::atomic<uint64_t>       audit_op20_inline_hot_ops_{0u};
    mutable std::atomic<uint64_t>       audit_max_batch_ops_seen_{0u};
    mutable std::atomic<uint64_t>       fastrpc_submits_{0u};
    mutable std::atomic<uint64_t>       fastrpc_nop_submits_{0u};
    mutable std::atomic<uint64_t>       dma_sync_to_dev_calls_{0u};
    mutable std::atomic<uint64_t>       dma_sync_to_dev_bytes_{0u};
    mutable std::atomic<uint64_t>       dma_sync_from_dev_calls_{0u};
    mutable std::atomic<uint64_t>       dma_sync_from_dev_bytes_{0u};
    static constexpr size_t             kOpBreakdownMaxId = 128u;
    struct OpBreakdownSlot {
        std::atomic<uint64_t> calls{0u};
        std::atomic<uint64_t> us_sum{0u};
    };
    mutable std::array<OpBreakdownSlot, kOpBreakdownMaxId> op_bd_{};
    mutable std::atomic<bool>           op_bd_active_{false};
};

inline void set_op_breakdown_override(int mode) {
    HfHeteroBackend::set_op_breakdown_override(mode);
}

inline bool op_breakdown_enabled() {
    return HfHeteroBackend::op_breakdown_enabled();
}

using HfFastRpcBackend = HfHeteroBackend;

inline bool HfDmaBuffer::alloc(HfHeteroBackend &backend, size_t bytes, bool uncached) {
    release();
    if (!backend.is_ready() || bytes == 0u) return false;
    backend_ = &backend;

    size_ = (bytes + 256u + 4095u) & ~static_cast<size_t>(4095u);

#if defined(HF_ENABLE_FASTRPC) && defined(__ANDROID__)
    if (backend.mode() == BackendMode::FASTRPC_CDSP) {
        bool got_uncached = false;
        if (uncached) {
#ifdef RPCMEM_FLAG_UNCACHED
            ptr_ = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, static_cast<int>(size_));
#else
            ptr_ = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, static_cast<int>(size_));
#endif
            if (ptr_) got_uncached = true;
        }
        if (!ptr_) {
            ptr_ = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, static_cast<int>(size_));
        }
        if (!ptr_) { release(); return false; }

        is_fastrpc_  = true;
        is_uncached_ = got_uncached;
        dmabuf_fd_ = rpcmem_to_fd(ptr_);
        if (dmabuf_fd_ < 0) { release(); return false; }
        if (fastrpc_mmap(CDSP_DOMAIN_ID, dmabuf_fd_, ptr_, 0, size_, FASTRPC_MAP_FD_DELAYED) != 0) {
            dmabuf_fd_ = -1;
            release();
            return false;
        }
        uint64 tmp_va = 0;
        if (hf_hetero_iface_mmap_buf(backend.cdsp_handle_, dmabuf_fd_,
                                     static_cast<uint32_t>(size_), &tmp_va) != AEE_SUCCESS || !tmp_va) {
            release();
            return false;
        }
        dsp_va_      = static_cast<uint64_t>(tmp_va);
        return true;
    }
#else
    (void)uncached;
#endif
#if defined(_WIN32)
    ptr_ = _aligned_malloc(size_, 128u);
#else
    if (::posix_memalign(&ptr_, 128u, size_) != 0) ptr_ = nullptr;
#endif
    if (!ptr_) { release(); return false; }
    std::memset(ptr_, 0, size_);
    dsp_va_      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr_));
    dmabuf_fd_   = -1;
    is_fastrpc_  = false;
    is_uncached_ = false;
    return true;
}

inline void HfDmaBuffer::release() {
#if defined(HF_ENABLE_FASTRPC) && defined(__ANDROID__)
    if (is_fastrpc_) {
        if (dsp_va_ && backend_) backend_->notify_va_released(dsp_va_);
        if (dsp_va_ && backend_ && backend_->cdsp_handle_) {
            hf_hetero_iface_munmap_buf(backend_->cdsp_handle_, dsp_va_, static_cast<uint32_t>(size_));
        }
        if (dmabuf_fd_ >= 0 && ptr_) {
            fastrpc_munmap(CDSP_DOMAIN_ID, dmabuf_fd_, ptr_, size_);
        }
        if (ptr_) rpcmem_free(ptr_);
    } else
#endif
    if (ptr_) {
#if defined(_WIN32)
        _aligned_free(ptr_);
#else
        std::free(ptr_);
#endif
    }
    backend_     = nullptr;
    ptr_         = nullptr;
    dsp_va_      = 0u;
    size_        = 0u;
    dmabuf_fd_   = -1;
    is_fastrpc_  = false;
    is_uncached_ = false;
}

inline bool HfDmaBuffer::sync_to_device() const {
    if (is_uncached_) {

#if defined(__aarch64__)
        asm volatile("dsb sy" ::: "memory");
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
        return true;
    }
    if (backend_ && size_ > 0u) backend_->record_dma_sync_to_dev(size_);
#if defined(HF_ENABLE_FASTRPC) && defined(__ANDROID__) && defined(DMA_BUF_IOCTL_SYNC)
    if (dmabuf_fd_ >= 0) {
        struct dma_buf_sync s{};
        s.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
        return ::ioctl(dmabuf_fd_, DMA_BUF_IOCTL_SYNC, &s) == 0;
    }
#endif
    return true;
}

inline bool HfDmaBuffer::sync_from_device() const {
    if (is_uncached_) {
#if defined(__aarch64__)
        asm volatile("dsb sy" ::: "memory");
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
        return true;
    }
    if (backend_ && size_ > 0u) backend_->record_dma_sync_from_dev(size_);
#if defined(HF_ENABLE_FASTRPC) && defined(__ANDROID__) && defined(DMA_BUF_IOCTL_SYNC)
    if (dmabuf_fd_ >= 0) {
        struct dma_buf_sync s{};
        s.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ;
        return ::ioctl(dmabuf_fd_, DMA_BUF_IOCTL_SYNC, &s) == 0;
    }
#endif
    return true;
}

}

#endif
