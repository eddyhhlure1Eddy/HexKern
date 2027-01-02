#ifndef HF_VAE_OCL_H
#define HF_VAE_OCL_H

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace hf_vae_ocl {

using cl_int           = int32_t;
using cl_uint          = uint32_t;
using cl_ulong         = uint64_t;
using cl_bitfield      = uint64_t;
using cl_platform_id   = void*;
using cl_device_id     = void*;
using cl_context       = void*;
using cl_command_queue = void*;
using cl_mem           = void*;
using cl_program       = void*;
using cl_kernel        = void*;
using cl_event         = void*;

static constexpr cl_bitfield kCL_DEVICE_TYPE_GPU      = (1u << 2);
static constexpr cl_bitfield kCL_MEM_READ_WRITE       = (1u << 0);
static constexpr cl_bitfield kCL_MEM_WRITE_ONLY       = (1u << 1);
static constexpr cl_bitfield kCL_MEM_READ_ONLY        = (1u << 2);
static constexpr cl_bitfield kCL_MEM_USE_HOST_PTR     = (1u << 3);
static constexpr cl_bitfield kCL_MEM_COPY_HOST_PTR    = (1u << 5);
static constexpr cl_bitfield kCL_MEM_EXT_HOST_PTR_QCOM= (1u << 29);

static constexpr cl_uint kCL_DEVICE_MAX_MEM_ALLOC_SIZE   = 0x1010u;
static constexpr cl_uint kCL_DEVICE_IMAGE2D_MAX_WIDTH    = 0x1011u;
static constexpr cl_uint kCL_DEVICE_IMAGE2D_MAX_HEIGHT   = 0x1012u;
static constexpr cl_uint kCL_DEVICE_GLOBAL_MEM_SIZE      = 0x101Fu;
static constexpr cl_uint kCL_DEVICE_NAME                 = 0x102Bu;
static constexpr cl_uint kCL_DEVICE_IMAGE_PITCH_ALIGN    = 0x104Au;
static constexpr cl_uint kCL_PROGRAM_BUILD_LOG           = 0x1183u;
static constexpr cl_bitfield kCL_QUEUE_PROFILING_ENABLE  = (1u << 1);
static constexpr cl_uint kCL_PROFILING_COMMAND_START     = 0x1282u;
static constexpr cl_uint kCL_PROFILING_COMMAND_END       = 0x1283u;
static constexpr cl_uint kCL_RGBA                        = 0x10B5u;
static constexpr cl_uint kCL_HALF_FLOAT                  = 0x10DDu;
static constexpr cl_uint kCL_UNSIGNED_INT32              = 0x10DCu;
static constexpr cl_uint kCL_MEM_OBJECT_IMAGE2D          = 0x10F1u;
static constexpr intptr_t kCL_CONTEXT_PERF_HINT_QCOM     = 0x40C2;
static constexpr intptr_t kCL_PERF_HINT_HIGH_QCOM        = 0x40C3;
static constexpr cl_uint kCL_MEM_ION_HOST_PTR_QCOM       = 0x40A8u;
static constexpr cl_uint kCL_MEM_HOST_IOCOHERENT_QCOM    = 0x40A9u;

struct cl_image_format { cl_uint image_channel_order; cl_uint image_channel_data_type; };
struct cl_image_desc {
    cl_uint image_type;
    size_t  image_width;
    size_t  image_height;
    size_t  image_depth;
    size_t  image_array_size;
    size_t  image_row_pitch;
    size_t  image_slice_pitch;
    cl_uint num_mip_levels;
    cl_uint num_samples;
    cl_mem  buffer;
};
struct cl_mem_ext_host_ptr { cl_uint allocation_type; cl_uint host_cache_policy; };
struct cl_mem_ion_host_ptr { cl_mem_ext_host_ptr ext_host_ptr; int ion_filedesc; void* ion_hostptr; };

struct dma_heap_allocation_data {
    uint64_t len;
    uint32_t fd;
    uint32_t fd_flags;
    uint64_t heap_flags;
};
#ifndef HF_DMA_HEAP_IOCTL_ALLOC
#define HF_DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0x0, struct hf_vae_ocl::dma_heap_allocation_data)
#endif

inline uint16_t f32_to_f16(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, 4u);
    const uint32_t s = (x >> 16) & 0x8000u;
    const int e = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(s);
        const uint32_t m_sub = (m | 0x800000u) >> static_cast<uint32_t>(1 - e);
        return static_cast<uint16_t>(s | ((m_sub + 0x1000u) >> 13));
    }
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    const uint32_t rounded = (static_cast<uint32_t>(e) << 10) + ((m + 0x1000u) >> 13);
    if (rounded >= 0x7C00u) return static_cast<uint16_t>(s | 0x7BFFu);
    return static_cast<uint16_t>(s | rounded);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t out = 0u;
    if (e == 0u) {
        if (m == 0u) out = s;
        else {
            float v = static_cast<float>(m) * (1.0f / 16777216.0f);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4u);
    return f;
}

struct StTensorInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0u, off1 = 0u;
};

class MiniSafetensors {
public:
    ~MiniSafetensors() { close(); }

    bool open(const std::string& path, std::string* err = nullptr) {
        close();
        fp_ = std::fopen(path.c_str(), "rb");
        if (!fp_) { if (err) *err = "Cannot open safetensors: " + path; return false; }
        uint64_t hdr_len = 0u;
        if (std::fread(&hdr_len, 8u, 1u, fp_) != 1u || hdr_len == 0u || hdr_len > 64u * 1024u * 1024u) {
            if (err) *err = "Invalid safetensors header length";
            close();
            return false;
        }
        std::string js(static_cast<size_t>(hdr_len), '\0');
        if (std::fread(js.data(), 1u, static_cast<size_t>(hdr_len), fp_) != static_cast<size_t>(hdr_len)) {
            close(); return false;
        }
        data_base_ = 8u + hdr_len;
        if (!parse_header(js)) { close(); return false; }
        return true;
    }

    void close() {
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
        tensors_.clear();
        data_base_ = 0u;
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }

    bool read_f32(const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape_out = nullptr) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end() || !fp_) return false;
        const StTensorInfo& info = it->second;
        if (shape_out) *shape_out = info.shape;
        const uint64_t nbytes = info.off1 - info.off0;
        if (std::fseek(fp_, static_cast<long>(data_base_ + info.off0), SEEK_SET) != 0) return false;
        if (info.dtype == "F32") {
            out.resize(static_cast<size_t>(nbytes / 4u));
            return std::fread(out.data(), 1u, static_cast<size_t>(nbytes), fp_) == static_cast<size_t>(nbytes);
        } else if (info.dtype == "F16") {
            std::vector<uint16_t> tmp(static_cast<size_t>(nbytes / 2u));
            if (std::fread(tmp.data(), 1u, static_cast<size_t>(nbytes), fp_) != static_cast<size_t>(nbytes)) return false;
            out.resize(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) out[i] = f16_to_f32(tmp[i]);
            return true;
        } else if (info.dtype == "BF16") {
            std::vector<uint16_t> tmp(static_cast<size_t>(nbytes / 2u));
            if (std::fread(tmp.data(), 1u, static_cast<size_t>(nbytes), fp_) != static_cast<size_t>(nbytes)) return false;
            out.resize(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) {
                uint32_t u = static_cast<uint32_t>(tmp[i]) << 16;
                std::memcpy(&out[i], &u, 4u);
            }
            return true;
        }
        return false;
    }

private:
    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    static bool parse_str(const std::string& s, size_t& i, std::string& out) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i; out.clear();
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1u < s.size()) { ++i; out.push_back(s[i++]); }
            else out.push_back(s[i++]);
        }
        if (i >= s.size() || s[i] != '"') return false;
        ++i; return true;
    }
    static bool skip_value(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return false;
        if (s[i] == '"') { std::string tmp; return parse_str(s, i, tmp); }
        if (s[i] == '{' || s[i] == '[') {
            const char op = s[i], cl = (op == '{') ? '}' : ']';
            int depth = 1; ++i;
            while (i < s.size() && depth > 0) {
                if (s[i] == '"') { std::string tmp; if (!parse_str(s, i, tmp)) return false; }
                else { if (s[i] == op) ++depth; else if (s[i] == cl) --depth; ++i; }
            }
            return depth == 0;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
        return true;
    }
    static bool parse_u64(const std::string& s, size_t& i, uint64_t& val) {
        skip_ws(s, i);
        if (i >= s.size() || (s[i] < '0' || s[i] > '9')) return false;
        val = 0u;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') val = val * 10u + static_cast<uint64_t>(s[i++] - '0');
        return true;
    }
    bool parse_header(const std::string& js) {
        size_t i = 0u; skip_ws(js, i);
        if (i >= js.size() || js[i] != '{') return false;
        ++i;
        while (i < js.size()) {
            skip_ws(js, i);
            if (i < js.size() && js[i] == '}') return true;
            std::string key;
            if (!parse_str(js, i, key)) return false;
            skip_ws(js, i); if (i >= js.size() || js[i] != ':') return false; ++i;
            skip_ws(js, i);
            if (key == "__metadata__") {
                if (!skip_value(js, i)) return false;
            } else {
                if (i >= js.size() || js[i] != '{') return false;
                ++i;
                StTensorInfo info{};
                while (i < js.size()) {
                    skip_ws(js, i);
                    if (i < js.size() && js[i] == '}') { ++i; break; }
                    std::string fkey;
                    if (!parse_str(js, i, fkey)) return false;
                    skip_ws(js, i); if (i >= js.size() || js[i] != ':') return false; ++i;
                    if (fkey == "dtype") { if (!parse_str(js, i, info.dtype)) return false; }
                    else if (fkey == "shape") {
                        skip_ws(js, i); if (i >= js.size() || js[i] != '[') return false; ++i;
                        while (i < js.size()) {
                            skip_ws(js, i); if (js[i] == ']') { ++i; break; }
                            uint64_t dim = 0u; if (!parse_u64(js, i, dim)) return false;
                            info.shape.push_back(static_cast<int64_t>(dim));
                            skip_ws(js, i); if (i < js.size() && js[i] == ',') ++i;
                        }
                    } else if (fkey == "data_offsets") {
                        skip_ws(js, i); if (i >= js.size() || js[i] != '[') return false; ++i;
                        if (!parse_u64(js, i, info.off0)) return false;
                        skip_ws(js, i); if (i >= js.size() || js[i] != ',') return false; ++i;
                        if (!parse_u64(js, i, info.off1)) return false;
                        skip_ws(js, i); if (i >= js.size() || js[i] != ']') return false; ++i;
                    } else { if (!skip_value(js, i)) return false; }
                    skip_ws(js, i); if (i < js.size() && js[i] == ',') ++i;
                }
                tensors_[key] = std::move(info);
            }
            skip_ws(js, i); if (i < js.size() && js[i] == ',') ++i;
        }
        return false;
    }

    FILE* fp_ = nullptr;
    uint64_t data_base_ = 0u;
    std::map<std::string, StTensorInfo> tensors_;
};

enum class GemmPrecision : uint32_t {
    ALL_F32_ACC   = 0u,
    SMART_HYBRID  = 1u,
    FAST_H16_CORE = 2u,
};

enum class VaeMemMode : uint32_t {
    FULL_1K        = 0u,
    STRIP_WITH_MID = 1u,
    STRIP_ONLY     = 2u,
};

enum class VaeOutputLayout : uint32_t {
    F32_CHW_AND_U8_HWC = 0u,
    U8_CHW_ONLY        = 1u,
    F32_CHW_AND_U8_CHW = 2u,
};

struct VaeGpuTiming {
    double load_weights_ms = 0.0;
    double conv_in_ms      = 0.0;
    double mid_blk1_ms     = 0.0;
    double mid_attn_ms     = 0.0;
    double mid_blk2_ms     = 0.0;
    double mid_total_ms    = 0.0;
    double up3_ms          = 0.0;
    double up2_ms          = 0.0;
    double up1_ms          = 0.0;
    double up0_ms          = 0.0;
    double out_ms          = 0.0;
    double total_ms        = 0.0;
    double gn_sync_wait_ms = 0.0;
    double pure_gpu_ms     = 0.0;
    uint32_t nan_count     = 0u;
    uint32_t gn_sync_calls = 0u;
    bool used_dmabuf_io    = false;
    double op_gn_stats_ms  = 0.0;
    double op_gn_apply_ms  = 0.0;
    double op_wino_in_ms   = 0.0;
    double op_wino_gemm_ms = 0.0;
    double op_wino_k128_ms = 0.0;
    double op_wino_out_ms  = 0.0;
    double op_up_copy_ms   = 0.0;
    double op_up_gemm_ms   = 0.0;
    double op_up_gath_ms   = 0.0;
    double op_conv1x1_ms   = 0.0;
    double op_attn_tr_ms   = 0.0;
    double op_attn_qkt_ms  = 0.0;
    double op_attn_sm_ms   = 0.0;
    double op_attn_pv_ms   = 0.0;
    double op_conv_in_ms   = 0.0;
    double op_conv_out_ms  = 0.0;
};

using GlobalGnSyncFn = std::function<void(const float local_mean_var[64], float global_mean_rstd[64])>;

using StagePaceFn = std::function<void(int stage_id, bool is_heavy_stage)>;

inline void merge_gn32_strips_chan(const float* const* loc_mv_ptrs,
                                   const int* core_rows,
                                   int num_ranks,
                                   float global_mean_rstd[64])
{
    double n_tot = 0.0;
    for (int r = 0; r < num_ranks; ++r) n_tot += static_cast<double>(core_rows[r]);
    if (n_tot <= 0.0) {
        for (int g = 0; g < 32; ++g) { global_mean_rstd[g] = 0.0f; global_mean_rstd[32 + g] = 1.0f; }
        return;
    }
    for (int g = 0; g < 32; ++g) {
        double m_glob = 0.0;
        for (int r = 0; r < num_ranks; ++r) {
            m_glob += static_cast<double>(core_rows[r]) * static_cast<double>(loc_mv_ptrs[r][g]);
        }
        m_glob /= n_tot;
        double v_glob = 0.0;
        for (int r = 0; r < num_ranks; ++r) {
            const double dm = static_cast<double>(loc_mv_ptrs[r][g]) - m_glob;
            const double vr = std::max(0.0, static_cast<double>(loc_mv_ptrs[r][32 + g]));
            v_glob += static_cast<double>(core_rows[r]) * (vr + dm * dm);
        }
        v_glob = std::max(0.0, v_glob / n_tot);
        global_mean_rstd[g]      = static_cast<float>(m_glob);
        global_mean_rstd[32 + g] = static_cast<float>(1.0 / std::sqrt(v_glob + 1e-6));
    }
}

struct DmaBufOcl {
    int    heap_fd = -1;
    int    buf_fd  = -1;
    void*  host_ptr = nullptr;
    size_t bytes    = 0u;
    cl_mem mem      = nullptr;
    bool   is_dmabuf = false;
};

static constexpr const char* kVaeSafeSrc = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__kernel void lat_unscale_nchw_to_nhwc_f16(
    __global const float* __restrict__ lat_nchw,
    __global half* __restrict__ out_nhwc,
    const int H, const int W)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= W || y >= H) return;
    const int hw = H * W;
    const int p = y * W + x;
    __global half* dst = out_nhwc + p * 16;
    for (int c = 0; c < 16; ++c) {
        dst[c] = (half)(lat_nchw[c * hw + p] * (1.0f / 0.3611f) + 0.1159f);
    }
}

__kernel void conv3x3_in_16to512(
    __global const half4* __restrict__ X4,
    __global const half4* __restrict__ W4,
    __global const float* __restrict__ bias,
    __global half* __restrict__ Y,
    const int H, const int W)
{
    const int co = get_global_id(0);
    const int x0 = get_global_id(1) * 4;
    const int y  = get_global_id(2);
    if (co >= 512 || x0 >= W || y >= H) return;

    float a0 = bias[co], a1 = a0, a2 = a0, a3 = a0;
    __global const half4* wc = W4 + ((long)co * 36);
    for (int ky = -1; ky <= 1; ++ky) {
        int iy = y + ky;
        if (iy < 0 || iy >= H) continue;
        for (int kx = -1; kx <= 1; ++kx) {
            __global const half4* wp = wc + ((ky + 1) * 3 + (kx + 1)) * 4;
            {
                float4 w0 = convert_float4(wp[0]);
                float4 w1 = convert_float4(wp[1]);
                #define DO_PX_LO(DX, ACC) { \
                    int ix = x0 + (DX) + kx; \
                    if (ix >= 0 && ix < W) { \
                        __global const half4* xp = X4 + ((long)(iy * W + ix) * 4); \
                        ACC += dot(convert_float4(xp[0]), w0) + dot(convert_float4(xp[1]), w1); \
                    } \
                }
                DO_PX_LO(0, a0); DO_PX_LO(1, a1); DO_PX_LO(2, a2); DO_PX_LO(3, a3);
                #undef DO_PX_LO
            }
            {
                float4 w2 = convert_float4(wp[2]);
                float4 w3 = convert_float4(wp[3]);
                #define DO_PX_HI(DX, ACC) { \
                    int ix = x0 + (DX) + kx; \
                    if (ix >= 0 && ix < W) { \
                        __global const half4* xp = X4 + ((long)(iy * W + ix) * 4); \
                        ACC += dot(convert_float4(xp[2]), w2) + dot(convert_float4(xp[3]), w3); \
                    } \
                }
                DO_PX_HI(0, a0); DO_PX_HI(1, a1); DO_PX_HI(2, a2); DO_PX_HI(3, a3);
                #undef DO_PX_HI
            }
        }
    }
    if (x0+0 < W) Y[((long)(y * W + (x0+0)) * 512) + co] = (half)a0;
    if (x0+1 < W) Y[((long)(y * W + (x0+1)) * 512) + co] = (half)a1;
    if (x0+2 < W) Y[((long)(y * W + (x0+2)) * 512) + co] = (half)a2;
    if (x0+3 < W) Y[((long)(y * W + (x0+3)) * 512) + co] = (half)a3;
}

inline float4 load_px4_gn_silu_128(
    __global const half4* __restrict__ X4,
    const long x_off4, const long row_base, const int ix, const int W, const int c4,
    const float4 ew, const float4 eb)
{
    if (ix < 0 || ix >= W) return (float4)0.0f;
    float4 v = mad(convert_float4(X4[x_off4 + (row_base + ix) * 32 + c4]), ew, eb);
    return v * native_recip(1.0f + native_exp(clamp(-v, -40.0f, 40.0f)));
}

__kernel void fused_gn32_silu_conv3x3_out_128to3_coal_40gpr(
    __global const half4* __restrict__ X4,
    __global const float* __restrict__ gn_stats,
    __global const float4* __restrict__ gn_w4,
    __global const float4* __restrict__ gn_b4,
    __constant half4* __restrict__ W4,
    __constant float* __restrict__ bias,
    __global float* __restrict__ out_chw_f32,
    __global uchar* __restrict__ out_hwc_u8,
    const int H, const int W,
    const int y_core0, const int y_core1,
    const long x_off4)
{
    const int c4 = get_local_id(0);
    const int ly = get_local_id(1);
    const int x0 = (get_group_id(0) * 4 + ly) * 2;
    const int y  = y_core0 + get_group_id(1);
    if (y >= y_core1) return;

    const float4 ew = (float4)(gn_stats[32 + c4]) * gn_w4[c4];
    const float4 eb = mad((float4)(-gn_stats[c4]), ew, gn_b4[c4]);
    float3 a0 = (float3)0.0f, a1 = (float3)0.0f;
    const int valid0 = (x0 + 0 < W), valid1 = (x0 + 1 < W);

    for (int ky = -1; ky <= 1; ++ky) {
        int iy = y + ky;
        if (iy < 0 || iy >= H) continue;
        const long row_base = (long)iy * W;
        const int tap_base = (ky + 1) * 3;
        #define ACC_RGB_ONE(ACC, VEC, TAP) { \
            (ACC).s0 += dot((VEC), convert_float4(W4[(0 * 9 + (TAP)) * 32 + c4])); \
            (ACC).s1 += dot((VEC), convert_float4(W4[(1 * 9 + (TAP)) * 32 + c4])); \
            (ACC).s2 += dot((VEC), convert_float4(W4[(2 * 9 + (TAP)) * 32 + c4])); \
        }
        {
            float4 v = load_px4_gn_silu_128(X4, x_off4, row_base, x0 - 1, W, c4, ew, eb);
            ACC_RGB_ONE(a0, v, tap_base + 0);
        }
        {
            float4 v = load_px4_gn_silu_128(X4, x_off4, row_base, x0 + 0, W, c4, ew, eb);
            ACC_RGB_ONE(a0, v, tap_base + 1);
            ACC_RGB_ONE(a1, v, tap_base + 0);
        }
        {
            float4 v = load_px4_gn_silu_128(X4, x_off4, row_base, x0 + 1, W, c4, ew, eb);
            ACC_RGB_ONE(a0, v, tap_base + 2);
            ACC_RGB_ONE(a1, v, tap_base + 1);
        }
        {
            float4 v = load_px4_gn_silu_128(X4, x_off4, row_base, x0 + 2, W, c4, ew, eb);
            ACC_RGB_ONE(a1, v, tap_base + 2);
        }
        #undef ACC_RGB_ONE
    }

    __local float l0r[4][32], l0g[4][32], l0b[4][32];
    __local float l1r[4][32], l1g[4][32], l1b[4][32];
    l0r[ly][c4] = a0.s0; l0g[ly][c4] = a0.s1; l0b[ly][c4] = a0.s2;
    l1r[ly][c4] = a1.s0; l1g[ly][c4] = a1.s1; l1b[ly][c4] = a1.s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 16; s > 0; s >>= 1) {
        if (c4 < s) {
            l0r[ly][c4] += l0r[ly][c4 + s]; l0g[ly][c4] += l0g[ly][c4 + s]; l0b[ly][c4] += l0b[ly][c4 + s];
            l1r[ly][c4] += l1r[ly][c4 + s]; l1g[ly][c4] += l1g[ly][c4 + s]; l1b[ly][c4] += l1b[ly][c4 + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (c4 == 0) {
        const int Hc = y_core1 - y_core0;
        const long plane = (long)Hc * W;
        const long base = (long)(y - y_core0) * W + x0;
        if (valid0) {
            float r = l0r[ly][0] + bias[0], g = l0g[ly][0] + bias[1], b = l0b[ly][0] + bias[2];
            long p = base;
            out_chw_f32[0*plane+p] = r; out_chw_f32[1*plane+p] = g; out_chw_f32[2*plane+p] = b;
            out_hwc_u8[p*3+0] = (uchar)clamp((int)rint((clamp(r,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
            out_hwc_u8[p*3+1] = (uchar)clamp((int)rint((clamp(g,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
            out_hwc_u8[p*3+2] = (uchar)clamp((int)rint((clamp(b,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
        }
        if (valid1) {
            float r = l1r[ly][0] + bias[0], g = l1g[ly][0] + bias[1], b = l1b[ly][0] + bias[2];
            long p = base + 1;
            out_chw_f32[0*plane+p] = r; out_chw_f32[1*plane+p] = g; out_chw_f32[2*plane+p] = b;
            out_hwc_u8[p*3+0] = (uchar)clamp((int)rint((clamp(r,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
            out_hwc_u8[p*3+1] = (uchar)clamp((int)rint((clamp(g,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
            out_hwc_u8[p*3+2] = (uchar)clamp((int)rint((clamp(b,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
        }
    }
}

__kernel void fused_gn32_silu_conv3x3_out_128to3_u8_chw_40gpr(
    __global const half4* __restrict__ X4,
    __global const float* __restrict__ gn_stats,
    __global const float4* __restrict__ gn_w4,
    __global const float4* __restrict__ gn_b4,
    __constant half4* __restrict__ W4,
    __constant float* __restrict__ bias,
    __global float* __restrict__ out_chw_f32,
    __global uchar* __restrict__ out_chw_u8,
    __global volatile uint* nan_count,
    const int H, const int W,
    const int y_core0, const int y_core1,
    const long x_off4,
    const int write_f32)
{
    const int c4 = get_local_id(0);
    const int ly = get_local_id(1);
    const int x0 = (get_group_id(0) * 4 + ly) * 2;
    const int y  = y_core0 + get_group_id(1);
    if (y >= y_core1) return;

    const float4 ew = (float4)(gn_stats[32 + c4]) * gn_w4[c4];
    const float4 eb = mad((float4)(-gn_stats[c4]), ew, gn_b4[c4]);
    float3 a0 = (float3)0.0f, a1 = (float3)0.0f;
    const int valid0 = (x0 + 0 < W), valid1 = (x0 + 1 < W);

    for (int ky = -1; ky <= 1; ++ky) {
        int iy = y + ky;
        if (iy < 0 || iy >= H) continue;
        const long row_base = (long)iy * W;
        const int tap_base = (ky + 1) * 3;
        #define ACC_RGB_U8(ACC, VEC, TAP) { \
            (ACC).s0 += dot((VEC), convert_float4(W4[(0 * 9 + (TAP)) * 32 + c4])); \
            (ACC).s1 += dot((VEC), convert_float4(W4[(1 * 9 + (TAP)) * 32 + c4])); \
            (ACC).s2 += dot((VEC), convert_float4(W4[(2 * 9 + (TAP)) * 32 + c4])); \
        }
        {
            float4 v = load_px4_gn_silu_128(X4, x_off4, row_base, x0 - 1, W, c4, ew, eb);
            ACC_RGB_U8(a0, v, tap_base + 0);
        }
        {
            float4 v = load_px4_gn_silu_128(X4, x_off4, row_base, x0 + 0, W, c4, ew, eb);
            ACC_RGB_U8(a0, v, tap_base + 1);
            ACC_RGB_U8(a1, v, tap_base + 0);
        }
        {
            float4 v = load_px4_gn_silu_128(X4, x_off4, row_base, x0 + 1, W, c4, ew, eb);
            ACC_RGB_U8(a0, v, tap_base + 2);
            ACC_RGB_U8(a1, v, tap_base + 1);
        }
        {
            float4 v = load_px4_gn_silu_128(X4, x_off4, row_base, x0 + 2, W, c4, ew, eb);
            ACC_RGB_U8(a1, v, tap_base + 2);
        }
        #undef ACC_RGB_U8
    }

    __local float l0r[4][32], l0g[4][32], l0b[4][32];
    __local float l1r[4][32], l1g[4][32], l1b[4][32];
    l0r[ly][c4] = a0.s0; l0g[ly][c4] = a0.s1; l0b[ly][c4] = a0.s2;
    l1r[ly][c4] = a1.s0; l1g[ly][c4] = a1.s1; l1b[ly][c4] = a1.s2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 16; s > 0; s >>= 1) {
        if (c4 < s) {
            l0r[ly][c4] += l0r[ly][c4 + s]; l0g[ly][c4] += l0g[ly][c4 + s]; l0b[ly][c4] += l0b[ly][c4 + s];
            l1r[ly][c4] += l1r[ly][c4 + s]; l1g[ly][c4] += l1g[ly][c4 + s]; l1b[ly][c4] += l1b[ly][c4 + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (c4 == 0) {
        const int Hc = y_core1 - y_core0;
        const long plane = (long)Hc * W;
        const long base = (long)(y - y_core0) * W + x0;
        if (valid0) {
            float r = l0r[ly][0] + bias[0], g = l0g[ly][0] + bias[1], b = l0b[ly][0] + bias[2];
            long p = base;
            if (!isfinite(r) || !isfinite(g) || !isfinite(b)) atomic_inc(nan_count);
            out_chw_u8[0*plane+p] = (uchar)clamp((int)rint((clamp(r,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
            out_chw_u8[1*plane+p] = (uchar)clamp((int)rint((clamp(g,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
            out_chw_u8[2*plane+p] = (uchar)clamp((int)rint((clamp(b,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
            if (write_f32) {
                out_chw_f32[0*plane+p] = r; out_chw_f32[1*plane+p] = g; out_chw_f32[2*plane+p] = b;
            }
        }
        if (valid1) {
            float r = l1r[ly][0] + bias[0], g = l1g[ly][0] + bias[1], b = l1b[ly][0] + bias[2];
            long p = base + 1;
            if (!isfinite(r) || !isfinite(g) || !isfinite(b)) atomic_inc(nan_count);
            out_chw_u8[0*plane+p] = (uchar)clamp((int)rint((clamp(r,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
            out_chw_u8[1*plane+p] = (uchar)clamp((int)rint((clamp(g,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
            out_chw_u8[2*plane+p] = (uchar)clamp((int)rint((clamp(b,-1.0f,1.0f)+1.0f)*127.5f), 0, 255);
            if (write_f32) {
                out_chw_f32[0*plane+p] = r; out_chw_f32[1*plane+p] = g; out_chw_f32[2*plane+p] = b;
            }
        }
    }
}

__kernel void gn32_stats_part_coal(
    __global const half4* __restrict__ X4,
    __global float2* __restrict__ partials,
    const int W, const int C4, const int y0, const int y1, const int n_blk,
    const long x_off4)
{
    const int c4  = get_local_id(0);
    const int ly  = get_local_id(1);
    const int lsy = get_local_size(1);
    const int blk = get_group_id(1);
    const int tid = ly * C4 + c4;

    const int total_px = (y1 - y0) * W;
    const int px_per_blk = (total_px + n_blk - 1) / n_blk;
    const int p0 = blk * px_per_blk;
    const int p1 = min(total_px, p0 + px_per_blk);
    const long base_px = (long)y0 * W;

    float s1 = 0.0f, s2 = 0.0f;
    for (int p = p0 + ly; p < p1; p += lsy) {
        float4 v = convert_float4(X4[x_off4 + (base_px + p) * C4 + c4]);
        s1 += v.s0 + v.s1 + v.s2 + v.s3;
        s2 += dot(v, v);
    }

    __local float l1[256];
    __local float l2[256];
    l1[tid] = s1;
    l2[tid] = s2;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = lsy >> 1; s > 0; s >>= 1) {
        if (ly < s) {
            l1[tid] += l1[tid + s * C4];
            l2[tid] += l2[tid + s * C4];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (ly == 0 && c4 < 32) {
        const int c4_per_g = C4 >> 5;
        const int off = c4 * c4_per_g;
        float g1 = 0.0f, g2 = 0.0f;
        for (int k = 0; k < c4_per_g; ++k) {
            g1 += l1[off + k];
            g2 += l2[off + k];
        }
        partials[c4 * n_blk + blk] = (float2)(g1, g2);
    }
}

__kernel void gn32_stats_finalize(
    __global const float2* __restrict__ partials,
    __global float* __restrict__ stats_out,
    const int n_blk, const float inv_n, const int output_var)
{
    const int g = get_global_id(0);
    if (g >= 32) return;
    float s1 = 0.0f, s2 = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        float2 p = partials[g * n_blk + b];
        s1 += p.s0;
        s2 += p.s1;
    }
    float mean = s1 * inv_n;
    float var  = fmax(0.0f, s2 * inv_n - mean * mean);
    stats_out[g] = mean;
    stats_out[32 + g] = output_var ? var : rsqrt(var + 1e-6f);
}

__kernel void gn32_apply_nhwc_40gpr(
    __global const half4* X4,
    __global const float* __restrict__ stats,
    __global const float4* __restrict__ gw4,
    __global const float4* __restrict__ gb4,
    __global half4* Y4,
    const int total_px, const int C4, const int do_silu,
    const long x_off4, const long y_off4)
{
    const int c4 = get_global_id(0);
    const int p0 = get_global_id(1) * 2;
    if (c4 >= C4 || p0 >= total_px) return;

    const int g = (c4 * 32) / C4;
    const float4 eff_w = (float4)(stats[32 + g]) * gw4[c4];
    const float4 eff_b = mad((float4)(-stats[g]), eff_w, gb4[c4]);

    {
        const long idx = (long)p0 * C4 + c4;
        float4 v = mad(convert_float4(X4[x_off4 + idx]), eff_w, eff_b);
        if (do_silu) {
            float4 nv = clamp(-v, -40.0f, 40.0f);
            v = v * native_recip(1.0f + native_exp(nv));
        }
        Y4[y_off4 + idx] = convert_half4(v);
    }
    const int p1 = p0 + 1;
    if (p1 < total_px) {
        const long idx = (long)p1 * C4 + c4;
        float4 v = mad(convert_float4(X4[x_off4 + idx]), eff_w, eff_b);
        if (do_silu) {
            float4 nv = clamp(-v, -40.0f, 40.0f);
            v = v * native_recip(1.0f + native_exp(nv));
        }
        Y4[y_off4 + idx] = convert_half4(v);
    }
}

inline half2 load_px2_gn_f2(__global const half2* X2, int y, int x, int H, int W, int C2, int c2, long x_off2, float2 ew, float2 eb) {
    if (y < 0 || y >= H || x < 0 || x >= W) return (half2)0.0h;
    float2 v = mad(convert_float2(X2[x_off2 + ((long)y * W + x) * C2 + c2]), ew, eb);
    return convert_half2(v * native_recip(1.0f + native_exp(clamp(-v, -40.0f, 40.0f))));
}

__kernel void wino2x2_in_gn_silu_40gpr(
    __global const half2* X2,
    __global half2* V2,
    __global const float* __restrict__ stats,
    __global const float2* __restrict__ gw2,
    __global const float2* __restrict__ gb2,
    const int H, const int W, const int C2,
    const int ty_base, const int nt_h_chunk, const int nt_w, const int T_chunk,
    const long x_off2)
{
    const int c2 = get_global_id(0);
    const int t  = get_global_id(1);
    if (c2 >= C2 || t >= T_chunk) return;
    const int tx = t % nt_w;
    const int ty_loc = t / nt_w;
    if (ty_loc >= nt_h_chunk) return;
    const int y0 = (ty_base + ty_loc) * 2 - 1, x0 = tx * 2 - 1;

    const int g = (c2 * 32) / C2;
    const float2 ew = (float2)(stats[32 + g]) * gw2[c2];
    const float2 eb = mad((float2)(-stats[g]), ew, gb2[c2]);

    half2 d00 = load_px2_gn_f2(X2, y0+0, x0+0, H, W, C2, c2, x_off2, ew, eb);
    half2 d01 = load_px2_gn_f2(X2, y0+0, x0+1, H, W, C2, c2, x_off2, ew, eb);
    half2 d02 = load_px2_gn_f2(X2, y0+0, x0+2, H, W, C2, c2, x_off2, ew, eb);
    half2 d03 = load_px2_gn_f2(X2, y0+0, x0+3, H, W, C2, c2, x_off2, ew, eb);

    half2 d10 = load_px2_gn_f2(X2, y0+1, x0+0, H, W, C2, c2, x_off2, ew, eb);
    half2 d11 = load_px2_gn_f2(X2, y0+1, x0+1, H, W, C2, c2, x_off2, ew, eb);
    half2 d12 = load_px2_gn_f2(X2, y0+1, x0+2, H, W, C2, c2, x_off2, ew, eb);
    half2 d13 = load_px2_gn_f2(X2, y0+1, x0+3, H, W, C2, c2, x_off2, ew, eb);

    half2 d20 = load_px2_gn_f2(X2, y0+2, x0+0, H, W, C2, c2, x_off2, ew, eb);
    half2 d21 = load_px2_gn_f2(X2, y0+2, x0+1, H, W, C2, c2, x_off2, ew, eb);
    half2 d22 = load_px2_gn_f2(X2, y0+2, x0+2, H, W, C2, c2, x_off2, ew, eb);
    half2 d23 = load_px2_gn_f2(X2, y0+2, x0+3, H, W, C2, c2, x_off2, ew, eb);

    half2 d30 = load_px2_gn_f2(X2, y0+3, x0+0, H, W, C2, c2, x_off2, ew, eb);
    half2 d31 = load_px2_gn_f2(X2, y0+3, x0+1, H, W, C2, c2, x_off2, ew, eb);
    half2 d32 = load_px2_gn_f2(X2, y0+3, x0+2, H, W, C2, c2, x_off2, ew, eb);
    half2 d33 = load_px2_gn_f2(X2, y0+3, x0+3, H, W, C2, c2, x_off2, ew, eb);

    const long stride = (long)T_chunk * C2;
    const long off = (long)t * C2 + c2;

    half2 t0=d00-d20, t1=d01-d21, t2=d02-d22, t3=d03-d23;
    V2[ 0*stride+off] = t0 - t2; V2[ 1*stride+off] = t1 + t2;
    V2[ 2*stride+off] = t2 - t1; V2[ 3*stride+off] = t1 - t3;

    t0=d10+d20; t1=d11+d21; t2=d12+d22; t3=d13+d23;
    V2[ 4*stride+off] = t0 - t2; V2[ 5*stride+off] = t1 + t2;
    V2[ 6*stride+off] = t2 - t1; V2[ 7*stride+off] = t1 - t3;

    t0=d20-d10; t1=d21-d11; t2=d22-d12; t3=d23-d13;
    V2[ 8*stride+off] = t0 - t2; V2[ 9*stride+off] = t1 + t2;
    V2[10*stride+off] = t2 - t1; V2[11*stride+off] = t1 - t3;

    t0=d10-d30; t1=d11-d31; t2=d12-d32; t3=d13-d33;
    V2[12*stride+off] = t0 - t2; V2[13*stride+off] = t1 + t2;
    V2[14*stride+off] = t2 - t1; V2[15*stride+off] = t1 - t3;
}

__kernel void fused_wino2x2_out_bias_res_40gpr(
    __global const half2* __restrict__ M2,
    __global const float2* __restrict__ bias2,
    __global const half2* res2,
    __global half2* Y2,
    const int H, const int W, const int C2,
    const int ty_base, const int nt_h_chunk, const int nt_w, const int T_chunk,
    const int do_res,
    const int y_out_base, const long res_off2, const long y_off2)
{
    const int c2 = get_global_id(0);
    const int t  = get_global_id(1);
    if (c2 >= C2 || t >= T_chunk) return;
    const int tx = t % nt_w;
    const int ty_loc = t / nt_w;
    if (ty_loc >= nt_h_chunk) return;
    const int ty = ty_base + ty_loc;

    const long stride = (long)T_chunk * C2;
    const long off = (long)t * C2 + c2;

    float2 y00 = bias2[c2], y01 = y00, y10 = y00, y11 = y00;
    #define F2_ACC_ROW(RB, S0, S1) { \
        float2 m1 = convert_float2(M2[((RB)+1)*stride+off]); \
        float2 m2 = convert_float2(M2[((RB)+2)*stride+off]); \
        float2 h0 = convert_float2(M2[((RB)+0)*stride+off]) + m1 + m2; \
        float2 h1 = m1 - m2 - convert_float2(M2[((RB)+3)*stride+off]); \
        if (S0) { y00 += h0; y01 += h1; } \
        if ((S1) > 0) { y10 += h0; y11 += h1; } \
        if ((S1) < 0) { y10 -= h0; y11 -= h1; } \
    }
    F2_ACC_ROW(0,  1,  0);
    F2_ACC_ROW(4,  1,  1);
    F2_ACC_ROW(8,  1, -1);
    F2_ACC_ROW(12, 0, -1);
    #undef F2_ACC_ROW

    const int oy = ty * 2, ox = tx * 2;
    if (oy < H) {
        if (ox < W) {
            long p = ((long)(oy - y_out_base) * W + ox) * C2 + c2;
            if (do_res) y00 += convert_float2(res2[res_off2 + p]);
            Y2[y_off2 + p] = convert_half2(y00);
        }
        if (ox + 1 < W) {
            long p = ((long)(oy - y_out_base) * W + (ox + 1)) * C2 + c2;
            if (do_res) y01 += convert_float2(res2[res_off2 + p]);
            Y2[y_off2 + p] = convert_half2(y01);
        }
    }
    if (oy + 1 < H) {
        if (ox < W) {
            long p = ((long)(oy + 1 - y_out_base) * W + ox) * C2 + c2;
            if (do_res) y10 += convert_float2(res2[res_off2 + p]);
            Y2[y_off2 + p] = convert_half2(y10);
        }
        if (ox + 1 < W) {
            long p = ((long)(oy + 1 - y_out_base) * W + (ox + 1)) * C2 + c2;
            if (do_res) y11 += convert_float2(res2[res_off2 + p]);
            Y2[y_off2 + p] = convert_half2(y11);
        }
    }
}

inline float load_px1_gn(__global const half* X, int y, int x, int H, int W, int C, int c, long x_off1, float ew, float eb) {
    if (y < 0 || y >= H || x < 0 || x >= W) return 0.0f;
    float v = mad((float)X[x_off1 + ((long)y * W + x) * C + c], ew, eb);
    float nv = clamp(-v, -40.0f, 40.0f);
    return v * native_recip(1.0f + native_exp(nv));
}

__kernel void wino4x4_in_gn_silu_40gpr(
    __global const half* X,
    __global half* Va,
    __global half* __restrict__ Vb,
    __global const float* __restrict__ stats,
    __global const float* __restrict__ gw,
    __global const float* __restrict__ gb,
    const int H, const int W, const int C,
    const int ty_base, const int nt_h_chunk, const int nt_w, const int T_chunk,
    const long x_off1)
{
    const int c = get_global_id(0);
    const int t = get_global_id(1);
    if (c >= C || t >= T_chunk) return;
    const int tx = t % nt_w;
    const int ty_loc = t / nt_w;
    if (ty_loc >= nt_h_chunk) return;
    const int y0 = (ty_base + ty_loc) * 4 - 1;
    const int x0 = tx * 4 - 1;

    const int g = (c * 32) / C;
    const float ew = stats[32 + g] * gw[c];
    const float eb = mad(-stats[g], ew, gb[c]);

    half2 r0_01, r0_23, r0_45;
    half2 r1_01, r1_23, r1_45;
    half2 r2_01, r2_23, r2_45;
    half2 r3_01, r3_23, r3_45;
    half2 r4_01, r4_23, r4_45;
    half2 r5_01, r5_23, r5_45;

    #define WINO4_GN_ROW(IY, OUT01, OUT23, OUT45) { \
        const int _iy = (IY); \
        float _d2 = load_px1_gn(X, _iy, x0+2, H, W, C, c, x_off1, ew, eb); \
        float _d4 = load_px1_gn(X, _iy, x0+4, H, W, C, c, x_off1, ew, eb); \
        float _e1 = mad(-0.760337168f, _d2, 0.337927630f * _d4); \
        float _e2 = mad(-0.225285087f, _d2, 0.506891445f * _d4); \
        float _d0 = load_px1_gn(X, _iy, x0+0, H, W, C, c, x_off1, ew, eb); \
        half  _h0 = (half)mad(0.328619842f, _d0 + _d4, -0.885447908f * _d2); \
        float _d1 = load_px1_gn(X, _iy, x0+1, H, W, C, c, x_off1, ew, eb); \
        float _d3 = load_px1_gn(X, _iy, x0+3, H, W, C, c, x_off1, ew, eb); \
        float _o1 = mad(-0.506891445f, _d1, 0.225285087f * _d3); \
        OUT01 = (half2)(_h0, (half)(_e1 + _o1)); \
        half  _h2 = (half)(_e1 - _o1); \
        float _o2 = mad(-0.337927630f, _d1, 0.760337168f * _d3); \
        OUT23 = (half2)(_h2, (half)(_e2 + _o2)); \
        float _d5 = load_px1_gn(X, _iy, x0+5, H, W, C, c, x_off1, ew, eb); \
        OUT45 = (half2)((half)(_e2 - _o2), (half)mad(0.328619842f, _d1 + _d5, -0.885447908f * _d3)); \
    }
    WINO4_GN_ROW(y0 + 0, r0_01, r0_23, r0_45);
    WINO4_GN_ROW(y0 + 1, r1_01, r1_23, r1_45);
    WINO4_GN_ROW(y0 + 2, r2_01, r2_23, r2_45);
    WINO4_GN_ROW(y0 + 3, r3_01, r3_23, r3_45);
    WINO4_GN_ROW(y0 + 4, r4_01, r4_23, r4_45);
    WINO4_GN_ROW(y0 + 5, r5_01, r5_23, r5_45);
    #undef WINO4_GN_ROW

    const long stride = (long)T_chunk * C;
    const long off = (long)t * C + c;

    #define WINO4_COL_OUT(COL, A0, A1, A2, A3, A4, A5) { \
        float _d2 = (float)(A2); \
        float _d4 = (float)(A4); \
        float _e1 = mad(-0.760337168f, _d2, 0.337927630f * _d4); \
        float _e2 = mad(-0.225285087f, _d2, 0.506891445f * _d4); \
        Va[(0*6 + (COL)) * stride + off] = (half)mad(0.328619842f, (float)(A0) + _d4, -0.885447908f * _d2); \
        float _d1 = (float)(A1); \
        float _d3 = (float)(A3); \
        float _o1 = mad(-0.506891445f, _d1, 0.225285087f * _d3); \
        Va[(1*6 + (COL)) * stride + off] = (half)(_e1 + _o1); \
        Va[(2*6 + (COL)) * stride + off] = (half)(_e1 - _o1); \
        float _o2 = mad(-0.337927630f, _d1, 0.760337168f * _d3); \
        Vb[(0*6 + (COL)) * stride + off] = (half)(_e2 + _o2); \
        Vb[(1*6 + (COL)) * stride + off] = (half)(_e2 - _o2); \
        Vb[(2*6 + (COL)) * stride + off] = (half)mad(0.328619842f, _d1 + (float)(A5), -0.885447908f * _d3); \
    }
    WINO4_COL_OUT(0, r0_01.s0, r1_01.s0, r2_01.s0, r3_01.s0, r4_01.s0, r5_01.s0);
    WINO4_COL_OUT(1, r0_01.s1, r1_01.s1, r2_01.s1, r3_01.s1, r4_01.s1, r5_01.s1);
    WINO4_COL_OUT(2, r0_23.s0, r1_23.s0, r2_23.s0, r3_23.s0, r4_23.s0, r5_23.s0);
    WINO4_COL_OUT(3, r0_23.s1, r1_23.s1, r2_23.s1, r3_23.s1, r4_23.s1, r5_23.s1);
    WINO4_COL_OUT(4, r0_45.s0, r1_45.s0, r2_45.s0, r3_45.s0, r4_45.s0, r5_45.s0);
    WINO4_COL_OUT(5, r0_45.s1, r1_45.s1, r2_45.s1, r3_45.s1, r4_45.s1, r5_45.s1);
    #undef WINO4_COL_OUT
}

__kernel void fused_wino4x4_out_bias_res_40gpr(
    __global const half* __restrict__ Ma,
    __global const half* __restrict__ Mb,
    __global const float* __restrict__ bias,
    __global const half* res,
    __global half* Y,
    const int H, const int W, const int C,
    const int ty_base, const int nt_h_chunk, const int nt_w, const int T_chunk,
    const int do_res,
    const int y_out_base, const long res_off1, const long y_off1)
{
    const int c = get_global_id(0);
    const int t = get_global_id(1);
    if (c >= C || t >= T_chunk) return;
    const int tx = t % nt_w;
    const int ty_loc = t / nt_w;
    if (ty_loc >= nt_h_chunk) return;
    const int ty = ty_base + ty_loc;

    const long stride = (long)T_chunk * C;
    const long off = (long)t * C + c;

    const float b = bias[c];
    float y00 = b, y01 = b, y02 = b, y03 = b;
    float y10 = b, y11 = b, y12 = b, y13 = b;
    float y20 = b, y21 = b, y22 = b, y23 = b;
    float y30 = b, y31 = b, y32 = b, y33 = b;

    #define W4_ROW_HORIZ(SRC, RB, H0, H1, H2, H3) \
        float _m1 = (float)(SRC)[((RB)+1)*stride+off]; \
        float _m2 = (float)(SRC)[((RB)+2)*stride+off]; \
        float _s12 = _m1 + _m2, _d12 = _m1 - _m2; \
        float _m3 = (float)(SRC)[((RB)+3)*stride+off]; \
        float _m4 = (float)(SRC)[((RB)+4)*stride+off]; \
        float _s34 = _m3 + _m4, _d34 = _m3 - _m4; \
        float H0 = mad(3.043029882f, (float)(SRC)[((RB)+0)*stride+off], mad(2.362660251f, _s12, 0.700047482f * _s34)); \
        float H1 = mad(1.575106834f, _d12, 1.050071223f * _d34); \
        float H2 = mad(1.050071223f, _s12, 1.575106834f * _s34); \
        float H3 = mad(3.043029882f, (float)(SRC)[((RB)+5)*stride+off], mad(0.700047482f, _d12, 2.362660251f * _d34));

    {
        W4_ROW_HORIZ(Ma, 0, h0, h1, h2, h3);
        y00 = mad(3.043029882f, h0, y00); y01 = mad(3.043029882f, h1, y01);
        y02 = mad(3.043029882f, h2, y02); y03 = mad(3.043029882f, h3, y03);
    }

    {
        W4_ROW_HORIZ(Ma, 6, h0, h1, h2, h3);
        y00 = mad(2.362660251f, h0, y00); y01 = mad(2.362660251f, h1, y01);
        y02 = mad(2.362660251f, h2, y02); y03 = mad(2.362660251f, h3, y03);
        y10 = mad(1.575106834f, h0, y10); y11 = mad(1.575106834f, h1, y11);
        y12 = mad(1.575106834f, h2, y12); y13 = mad(1.575106834f, h3, y13);
        y20 = mad(1.050071223f, h0, y20); y21 = mad(1.050071223f, h1, y21);
        y22 = mad(1.050071223f, h2, y22); y23 = mad(1.050071223f, h3, y23);
        y30 = mad(0.700047482f, h0, y30); y31 = mad(0.700047482f, h1, y31);
        y32 = mad(0.700047482f, h2, y32); y33 = mad(0.700047482f, h3, y33);
    }

    {
        W4_ROW_HORIZ(Ma, 12, h0, h1, h2, h3);
        y00 = mad( 2.362660251f, h0, y00); y01 = mad( 2.362660251f, h1, y01);
        y02 = mad( 2.362660251f, h2, y02); y03 = mad( 2.362660251f, h3, y03);
        y10 = mad(-1.575106834f, h0, y10); y11 = mad(-1.575106834f, h1, y11);
        y12 = mad(-1.575106834f, h2, y12); y13 = mad(-1.575106834f, h3, y13);
        y20 = mad( 1.050071223f, h0, y20); y21 = mad( 1.050071223f, h1, y21);
        y22 = mad( 1.050071223f, h2, y22); y23 = mad( 1.050071223f, h3, y23);
        y30 = mad(-0.700047482f, h0, y30); y31 = mad(-0.700047482f, h1, y31);
        y32 = mad(-0.700047482f, h2, y32); y33 = mad(-0.700047482f, h3, y33);
    }

    {
        W4_ROW_HORIZ(Mb, 0, h0, h1, h2, h3);
        y00 = mad(0.700047482f, h0, y00); y01 = mad(0.700047482f, h1, y01);
        y02 = mad(0.700047482f, h2, y02); y03 = mad(0.700047482f, h3, y03);
        y10 = mad(1.050071223f, h0, y10); y11 = mad(1.050071223f, h1, y11);
        y12 = mad(1.050071223f, h2, y12); y13 = mad(1.050071223f, h3, y13);
        y20 = mad(1.575106834f, h0, y20); y21 = mad(1.575106834f, h1, y21);
        y22 = mad(1.575106834f, h2, y22); y23 = mad(1.575106834f, h3, y23);
        y30 = mad(2.362660251f, h0, y30); y31 = mad(2.362660251f, h1, y31);
        y32 = mad(2.362660251f, h2, y32); y33 = mad(2.362660251f, h3, y33);
    }

    {
        W4_ROW_HORIZ(Mb, 6, h0, h1, h2, h3);
        y00 = mad( 0.700047482f, h0, y00); y01 = mad( 0.700047482f, h1, y01);
        y02 = mad( 0.700047482f, h2, y02); y03 = mad( 0.700047482f, h3, y03);
        y10 = mad(-1.050071223f, h0, y10); y11 = mad(-1.050071223f, h1, y11);
        y12 = mad(-1.050071223f, h2, y12); y13 = mad(-1.050071223f, h3, y13);
        y20 = mad( 1.575106834f, h0, y20); y21 = mad( 1.575106834f, h1, y21);
        y22 = mad( 1.575106834f, h2, y22); y23 = mad( 1.575106834f, h3, y23);
        y30 = mad(-2.362660251f, h0, y30); y31 = mad(-2.362660251f, h1, y31);
        y32 = mad(-2.362660251f, h2, y32); y33 = mad(-2.362660251f, h3, y33);
    }

    {
        W4_ROW_HORIZ(Mb, 12, h0, h1, h2, h3);
        y30 = mad(3.043029882f, h0, y30); y31 = mad(3.043029882f, h1, y31);
        y32 = mad(3.043029882f, h2, y32); y33 = mad(3.043029882f, h3, y33);
    }
    #undef W4_ROW_HORIZ

    const int oy0 = ty * 4, ox0 = tx * 4;
    #define ST_W4(DY, DX, VAL) if ((oy0 + (DY)) < H && (ox0 + (DX)) < W) { \
        long p = ((long)(oy0 + (DY) - y_out_base) * W + (ox0 + (DX))) * C + c; \
        float ov = (VAL); \
        if (do_res) ov += (float)res[res_off1 + p]; \
        Y[y_off1 + p] = (half)ov; \
    }
    ST_W4(0, 0, y00); ST_W4(0, 1, y01); ST_W4(0, 2, y02); ST_W4(0, 3, y03);
    ST_W4(1, 0, y10); ST_W4(1, 1, y11); ST_W4(1, 2, y12); ST_W4(1, 3, y13);
    ST_W4(2, 0, y20); ST_W4(2, 1, y21); ST_W4(2, 2, y22); ST_W4(2, 3, y23);
    ST_W4(3, 0, y30); ST_W4(3, 1, y31); ST_W4(3, 2, y32); ST_W4(3, 3, y33);
    #undef ST_W4
}

inline float load_px1_up2x(__global const half* __restrict__ X,
                           int iy_2x, int ix_2x, int H2, int W2, int W, int C, int c, long x_off1)
{
    if (iy_2x < 0 || iy_2x >= H2 || ix_2x < 0 || ix_2x >= W2) return 0.0f;
    const int sy = iy_2x >> 1;
    const int sx = ix_2x >> 1;
    return (float)X[x_off1 + ((long)sy * W + sx) * C + c];
}

__kernel void wino4x4_in_upsample2x_40gpr(
    __global const half* __restrict__ X,
    __global half* __restrict__ Va,
    __global half* __restrict__ Vb,
    const int H_in, const int W_in, const int C,
    const int y_out_start,
    const int ty_base, const int nt_h_chunk, const int nt_w, const int T_chunk,
    const long x_off1)
{
    const int c = get_global_id(0);
    const int t = get_global_id(1);
    if (c >= C || t >= T_chunk) return;
    const int tx = t % nt_w;
    const int ty_loc = t / nt_w;
    if (ty_loc >= nt_h_chunk) return;

    const int H2 = H_in << 1;
    const int W2 = W_in << 1;

    const int iy_base = y_out_start + (ty_base + ty_loc) * 4 - 1;
    const int ix_base = tx * 4 - 1;

    half2 r0_01, r0_23, r0_45;
    half2 r1_01, r1_23, r1_45;
    half2 r3_01, r3_23, r3_45;
    half2 r5_01, r5_23, r5_45;

    #define WINO4_UP2X_ROW(IY2X, OUT01, OUT23, OUT45) { \
        const int _iy = (IY2X); \
        float _d0 = load_px1_up2x(X, _iy, ix_base + 0, H2, W2, W_in, C, c, x_off1); \
        float _d1 = load_px1_up2x(X, _iy, ix_base + 1, H2, W2, W_in, C, c, x_off1); \
        float _d3 = load_px1_up2x(X, _iy, ix_base + 3, H2, W2, W_in, C, c, x_off1); \
        float _d5 = load_px1_up2x(X, _iy, ix_base + 5, H2, W2, W_in, C, c, x_off1); \
        OUT01 = (half2)((half)mad( 0.328619842f, _d0 + _d3, -0.885447908f * _d1), \
                        (half)mad(-1.267228613f, _d1,        0.563212717f * _d3)); \
        OUT23 = (half2)((half)mad(-0.253445723f, _d1,        0.112642543f * _d3), \
                        (half)mad(-0.563212717f, _d1,        1.267228613f * _d3)); \
        OUT45 = (half2)((half)mad( 0.112642543f, _d1,       -0.253445723f * _d3), \
                        (half)mad( 0.328619842f, _d1 + _d5, -0.885447908f * _d3)); \
    }
    WINO4_UP2X_ROW(iy_base + 0, r0_01, r0_23, r0_45);
    WINO4_UP2X_ROW(iy_base + 1, r1_01, r1_23, r1_45);
    WINO4_UP2X_ROW(iy_base + 3, r3_01, r3_23, r3_45);
    WINO4_UP2X_ROW(iy_base + 5, r5_01, r5_23, r5_45);
    #undef WINO4_UP2X_ROW

    const long stride = (long)T_chunk * C;
    const long off = (long)t * C + c;

    #define WINO4_UP2X_COL(COL, A0, A1, A3, A5) { \
        float _d0 = (float)(A0), _d1 = (float)(A1), _d3 = (float)(A3), _d5 = (float)(A5); \
        Va[(0*6 + (COL)) * stride + off] = (half)mad( 0.328619842f, _d0 + _d3, -0.885447908f * _d1); \
        Va[(1*6 + (COL)) * stride + off] = (half)mad(-1.267228613f, _d1,        0.563212717f * _d3); \
        Va[(2*6 + (COL)) * stride + off] = (half)mad(-0.253445723f, _d1,        0.112642543f * _d3); \
        Vb[(0*6 + (COL)) * stride + off] = (half)mad(-0.563212717f, _d1,        1.267228613f * _d3); \
        Vb[(1*6 + (COL)) * stride + off] = (half)mad( 0.112642543f, _d1,       -0.253445723f * _d3); \
        Vb[(2*6 + (COL)) * stride + off] = (half)mad( 0.328619842f, _d1 + _d5, -0.885447908f * _d3); \
    }
    WINO4_UP2X_COL(0, r0_01.s0, r1_01.s0, r3_01.s0, r5_01.s0);
    WINO4_UP2X_COL(1, r0_01.s1, r1_01.s1, r3_01.s1, r5_01.s1);
    WINO4_UP2X_COL(2, r0_23.s0, r1_23.s0, r3_23.s0, r5_23.s0);
    WINO4_UP2X_COL(3, r0_23.s1, r1_23.s1, r3_23.s1, r5_23.s1);
    WINO4_UP2X_COL(4, r0_45.s0, r1_45.s0, r3_45.s0, r5_45.s0);
    WINO4_UP2X_COL(5, r0_45.s1, r1_45.s1, r3_45.s1, r5_45.s1);
    #undef WINO4_UP2X_COL
}

__kernel void transpose_f16_tile(
    __global const half* __restrict__ K_full,
    __global half* __restrict__ Kt_tile,
    const int k0, const int Bc, const int HW, const int D,
    const long k_off1)
{
    __local half tile[16][17];
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int d0 = get_group_id(0) * 16 + lx;
    const int b0 = get_group_id(1) * 16 + ly;
    tile[ly][lx] = (b0 < Bc && (k0 + b0) < HW && d0 < D) ? K_full[k_off1 + (long)(k0 + b0) * D + d0] : (half)0.0h;
    barrier(CLK_LOCAL_MEM_FENCE);
    const int dt = get_group_id(0) * 16 + ly;
    const int bt = get_group_id(1) * 16 + lx;
    if (dt < D && bt < Bc) Kt_tile[(long)dt * Bc + bt] = tile[lx][ly];
}

__kernel void attn_init_state(
    __global float* __restrict__ m_max,
    __global float* __restrict__ l_sum,
    __global float4* __restrict__ O_acc4,
    const int HW, const int D4, const long o_off4)
{
    const int i = get_global_id(0);
    if (i < HW) { m_max[i] = 0.0f; l_sum[i] = 0.0f; }
    const int total4 = HW * D4;
    for (int idx = i; idx < total4; idx += get_global_size(0)) O_acc4[o_off4 + idx] = (float4)0.0f;
}

__kernel void attn_online_softmax_f32_in(
    __global const float4* __restrict__ S4,
    __global half4* __restrict__ P4,
    __global float* __restrict__ m_max,
    __global float* __restrict__ l_sum,
    __global float* __restrict__ alpha_out,
    const int HW, const int Bc4, const int valid_bc, const int is_first, const float score_mul)
{
    const int q = get_group_id(0), lid = get_local_id(0);
    if (q >= HW) return;
    __global const float4* srow = S4 + (long)q * Bc4;
    __global half4* prow = P4 + (long)q * Bc4;
    __local float smem[64];

    float lmax = -1e30f;
    for (int j4 = lid; j4 < Bc4; j4 += 64) {
        int j = j4 << 2;
        if (j >= valid_bc) continue;
        float4 v = srow[j4] * score_mul;
        if (j+0 < valid_bc) lmax = fmax(lmax, v.s0);
        if (j+1 < valid_bc) lmax = fmax(lmax, v.s1);
        if (j+2 < valid_bc) lmax = fmax(lmax, v.s2);
        if (j+3 < valid_bc) lmax = fmax(lmax, v.s3);
    }
    smem[lid] = lmax; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) smem[lid] = fmax(smem[lid], smem[lid+s]); barrier(CLK_LOCAL_MEM_FENCE); }
    const float m_tile = smem[0];
    const float m_old  = is_first ? m_tile : m_max[q];
    const float m_new  = fmax(m_old, m_tile);
    const float alpha  = is_first ? 0.0f : exp(fmax(m_old - m_new, -80.0f));
    barrier(CLK_LOCAL_MEM_FENCE);

    float lsum = 0.0f;
    for (int j4 = lid; j4 < Bc4; j4 += 64) {
        int j = j4 << 2;
        if (j >= valid_bc) {
            prow[j4] = (half4)0.0h;
            continue;
        }
        float4 v = srow[j4] * score_mul;
        float4 e = (float4)0.0f;
        if (j+0 < valid_bc) { e.s0 = exp(fmax(v.s0 - m_new, -80.0f)); lsum += e.s0; }
        if (j+1 < valid_bc) { e.s1 = exp(fmax(v.s1 - m_new, -80.0f)); lsum += e.s1; }
        if (j+2 < valid_bc) { e.s2 = exp(fmax(v.s2 - m_new, -80.0f)); lsum += e.s2; }
        if (j+3 < valid_bc) { e.s3 = exp(fmax(v.s3 - m_new, -80.0f)); lsum += e.s3; }
        prow[j4] = convert_half4(e);
    }
    smem[lid] = lsum; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) smem[lid] += smem[lid+s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (lid == 0) {
        m_max[q] = m_new;
        l_sum[q] = (is_first ? 0.0f : l_sum[q] * alpha) + smem[0];
        alpha_out[q] = alpha;
    }
}

__kernel void attn_online_softmax_f16_inplace(
    __global half8* __restrict__ SP8,
    __global float* __restrict__ m_max,
    __global float* __restrict__ l_sum,
    __global float* __restrict__ alpha_out,
    __global uchar* __restrict__ active_out,
    const int HW, const int Bc8, const int valid_bc, const int is_first, const float score_mul)
{
    const int q = get_group_id(0), lid = get_local_id(0);
    if (q >= HW) return;
    __global half8* row = SP8 + (long)q * Bc8;
    __local float smem[64];

    float lmax = -1e30f;
    for (int j8 = lid; j8 < Bc8; j8 += 64) {
        const int j = j8 << 3;
        if (j >= valid_bc) continue;
        float8 v = convert_float8(row[j8]) * score_mul;
        if (j + 8 <= valid_bc) {
            float4 m4 = fmax(v.lo, v.hi);
            float2 m2 = fmax(m4.lo, m4.hi);
            lmax = fmax(lmax, fmax(m2.s0, m2.s1));
        } else {
            if (j + 0 < valid_bc) lmax = fmax(lmax, v.s0);
            if (j + 1 < valid_bc) lmax = fmax(lmax, v.s1);
            if (j + 2 < valid_bc) lmax = fmax(lmax, v.s2);
            if (j + 3 < valid_bc) lmax = fmax(lmax, v.s3);
            if (j + 4 < valid_bc) lmax = fmax(lmax, v.s4);
            if (j + 5 < valid_bc) lmax = fmax(lmax, v.s5);
            if (j + 6 < valid_bc) lmax = fmax(lmax, v.s6);
            if (j + 7 < valid_bc) lmax = fmax(lmax, v.s7);
        }
    }
    smem[lid] = lmax; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) smem[lid] = fmax(smem[lid], smem[lid+s]); barrier(CLK_LOCAL_MEM_FENCE); }
    const float m_tile = smem[0];
    const float m_old  = is_first ? m_tile : m_max[q];
    if (!is_first && m_tile < m_old - 18.0f) {
        if (lid == 0) {
            alpha_out[q]  = 1.0f;
            active_out[q] = (uchar)0;
        }
        return;
    }
    const float m_new  = fmax(m_old, m_tile);
    const float alpha  = is_first ? 0.0f : native_exp(fmax(m_old - m_new, -80.0f));
    barrier(CLK_LOCAL_MEM_FENCE);

    float lsum = 0.0f;
    for (int j8 = lid; j8 < Bc8; j8 += 64) {
        const int j = j8 << 3;
        if (j >= valid_bc) {
            row[j8] = (half8)0.0h;
            continue;
        }
        float8 v = convert_float8(row[j8]) * score_mul;
        v = native_exp(fmax(v - m_new, (float8)(-80.0f)));
        if (j + 8 > valid_bc) {
            if (j + 0 >= valid_bc) v.s0 = 0.0f;
            if (j + 1 >= valid_bc) v.s1 = 0.0f;
            if (j + 2 >= valid_bc) v.s2 = 0.0f;
            if (j + 3 >= valid_bc) v.s3 = 0.0f;
            if (j + 4 >= valid_bc) v.s4 = 0.0f;
            if (j + 5 >= valid_bc) v.s5 = 0.0f;
            if (j + 6 >= valid_bc) v.s6 = 0.0f;
            if (j + 7 >= valid_bc) v.s7 = 0.0f;
        }
        float4 s4 = v.lo + v.hi;
        lsum += (s4.s0 + s4.s1) + (s4.s2 + s4.s3);
        row[j8] = convert_half8(v);
    }
    smem[lid] = lsum; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) smem[lid] += smem[lid+s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (lid == 0) {
        m_max[q]      = m_new;
        l_sum[q]      = (is_first ? 0.0f : l_sum[q] * alpha) + smem[0];
        alpha_out[q]  = alpha;
        active_out[q] = (uchar)1;
    }
}

__kernel void attn_finalize_o(
    __global const float4* __restrict__ O_acc4,
    __global const float* __restrict__ l_sum,
    __global half4* __restrict__ O_out4,
    const int HW, const int D4, const long o_off4)
{
    const int d4 = get_global_id(0), q = get_global_id(1);
    if (d4 >= D4 || q >= HW) return;
    float inv_l = 1.0f / fmax(l_sum[q], 1e-30f);
    O_out4[(long)q * D4 + d4] = convert_half4(O_acc4[o_off4 + (long)q * D4 + d4] * inv_l);
}
)CLC";

static constexpr const char* kVaeFastGemmSrc = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__constant sampler_t SMP = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST;

__kernel void gemm_f32_plain_6x4(
    __read_only image2d_t A_h4,
    __read_only image2d_t B_h4,
    __global half4* __restrict__ C4,
    const int M, const int N4, const int K4, const long c_off4)
{
    const int n4 = get_global_id(0);
    const int m0 = get_global_id(1) * 6;
    const int pl = get_global_id(2);
    if (n4 >= N4 || m0 >= M) return;

    const int a_row = pl * M + m0;
    const int b_base = pl * (K4 << 2);
    float4 c0=0, c1=0, c2=0, c3=0, c4=0, c5=0;

    for (int k4 = 0; k4 < K4; ++k4) {
        const int kr = b_base + (k4 << 2);
        float4 b0 = read_imagef(B_h4, SMP, (int2)(n4, kr + 0));
        float4 b1 = read_imagef(B_h4, SMP, (int2)(n4, kr + 1));
        float4 b2 = read_imagef(B_h4, SMP, (int2)(n4, kr + 2));
        float4 b3 = read_imagef(B_h4, SMP, (int2)(n4, kr + 3));
        #define PF32(IDX, C) { \
            float4 a = read_imagef(A_h4, SMP, (int2)(k4, a_row + IDX)); \
            C = mad((float4)a.s0, b0, C); C = mad((float4)a.s1, b1, C); \
            C = mad((float4)a.s2, b2, C); C = mad((float4)a.s3, b3, C); \
        }
        PF32(0, c0); PF32(1, c1); PF32(2, c2);
        PF32(3, c3); PF32(4, c4); PF32(5, c5);
        #undef PF32
    }
    const long cp = c_off4 + (long)pl * M * N4;
    if (m0+0<M) C4[cp + (long)(m0+0)*N4 + n4] = convert_half4(c0);
    if (m0+1<M) C4[cp + (long)(m0+1)*N4 + n4] = convert_half4(c1);
    if (m0+2<M) C4[cp + (long)(m0+2)*N4 + n4] = convert_half4(c2);
    if (m0+3<M) C4[cp + (long)(m0+3)*N4 + n4] = convert_half4(c3);
    if (m0+4<M) C4[cp + (long)(m0+4)*N4 + n4] = convert_half4(c4);
    if (m0+5<M) C4[cp + (long)(m0+5)*N4 + n4] = convert_half4(c5);
}

__kernel void gemm_f32_out_f32_6x4(
    __read_only image2d_t A_h4,
    __read_only image2d_t B_h4,
    __global float4* __restrict__ C4,
    const int M, const int N4, const int K4)
{
    const int n4 = get_global_id(0);
    const int m0 = get_global_id(1) * 6;
    if (n4 >= N4 || m0 >= M) return;

    float4 c0=0, c1=0, c2=0, c3=0, c4=0, c5=0;
    for (int k4 = 0; k4 < K4; ++k4) {
        const int kr = k4 << 2;
        float4 b0 = read_imagef(B_h4, SMP, (int2)(n4, kr + 0));
        float4 b1 = read_imagef(B_h4, SMP, (int2)(n4, kr + 1));
        float4 b2 = read_imagef(B_h4, SMP, (int2)(n4, kr + 2));
        float4 b3 = read_imagef(B_h4, SMP, (int2)(n4, kr + 3));
        #define PF32O(IDX, C) { \
            float4 a = read_imagef(A_h4, SMP, (int2)(k4, m0 + IDX)); \
            C = mad((float4)a.s0, b0, C); C = mad((float4)a.s1, b1, C); \
            C = mad((float4)a.s2, b2, C); C = mad((float4)a.s3, b3, C); \
        }
        PF32O(0, c0); PF32O(1, c1); PF32O(2, c2);
        PF32O(3, c3); PF32O(4, c4); PF32O(5, c5);
        #undef PF32O
    }
    if (m0+0<M) C4[(long)(m0+0)*N4 + n4] = c0;
    if (m0+1<M) C4[(long)(m0+1)*N4 + n4] = c1;
    if (m0+2<M) C4[(long)(m0+2)*N4 + n4] = c2;
    if (m0+3<M) C4[(long)(m0+3)*N4 + n4] = c3;
    if (m0+4<M) C4[(long)(m0+4)*N4 + n4] = c4;
    if (m0+5<M) C4[(long)(m0+5)*N4 + n4] = c5;
}

__kernel void gemm_f32_k128_6x4(
    __read_only image2d_t A_h4,
    __read_only image2d_t B_h4,
    __global half4* __restrict__ C4,
    const int M, const int N4)
{
    const int n4 = get_global_id(0);
    const int m0 = get_global_id(1) * 6;
    const int pl = get_global_id(2);
    if (n4 >= N4 || m0 >= M) return;

    const int y0 = (pl * M + m0) >> 1;
    const int b_base = pl * 128;
    float4 c0=0, c1=0, c2=0, c3=0, c4=0, c5=0;

    for (int k4 = 0; k4 < 32; ++k4) {
        const int kr = b_base + (k4 << 2);
        float4 b0 = read_imagef(B_h4, SMP, (int2)(n4, kr + 0));
        float4 b1 = read_imagef(B_h4, SMP, (int2)(n4, kr + 1));
        float4 b2 = read_imagef(B_h4, SMP, (int2)(n4, kr + 2));
        float4 b3 = read_imagef(B_h4, SMP, (int2)(n4, kr + 3));
        #define PK32(OX, OY, C) { \
            float4 a = read_imagef(A_h4, SMP, (int2)(k4 + (OX), y0 + (OY))); \
            C = mad((float4)a.s0, b0, C); C = mad((float4)a.s1, b1, C); \
            C = mad((float4)a.s2, b2, C); C = mad((float4)a.s3, b3, C); \
        }
        PK32(0,0,c0); PK32(32,0,c1); PK32(0,1,c2); PK32(32,1,c3); PK32(0,2,c4); PK32(32,2,c5);
        #undef PK32
    }
    const long cp = (long)pl * M * N4;
    if (m0+0<M) C4[cp + (long)(m0+0)*N4 + n4] = convert_half4(c0);
    if (m0+1<M) C4[cp + (long)(m0+1)*N4 + n4] = convert_half4(c1);
    if (m0+2<M) C4[cp + (long)(m0+2)*N4 + n4] = convert_half4(c2);
    if (m0+3<M) C4[cp + (long)(m0+3)*N4 + n4] = convert_half4(c3);
    if (m0+4<M) C4[cp + (long)(m0+4)*N4 + n4] = convert_half4(c4);
    if (m0+5<M) C4[cp + (long)(m0+5)*N4 + n4] = convert_half4(c5);
}

__kernel void gemm_h16_plain_6x8(
    __read_only image2d_t A_h4,
    __read_only image2d_t B_u4,
    __global half8* __restrict__ C8,
    const int M, const int N8, const int K4, const long c_off8)
{
    const int n8 = get_global_id(0);
    const int m0 = get_global_id(1) * 6;
    const int pl = get_global_id(2);
    if (n8 >= N8 || m0 >= M) return;

    const int a_row = pl * M + m0;
    const int b_base = pl * (K4 << 2);
    half8 c0=0, c1=0, c2=0, c3=0, c4=0, c5=0;

    for (int k4 = 0; k4 < K4; ++k4) {
        half4 a0 = read_imageh(A_h4, SMP, (int2)(k4, a_row + 0));
        half4 a1 = read_imageh(A_h4, SMP, (int2)(k4, a_row + 1));
        half4 a2 = read_imageh(A_h4, SMP, (int2)(k4, a_row + 2));
        half4 a3 = read_imageh(A_h4, SMP, (int2)(k4, a_row + 3));
        half4 a4 = read_imageh(A_h4, SMP, (int2)(k4, a_row + 4));
        half4 a5 = read_imageh(A_h4, SMP, (int2)(k4, a_row + 5));
        const int kr = b_base + (k4 << 2);
        #define PH16(AK, KR) { \
            half8 b = as_half8(read_imageui(B_u4, SMP, (int2)(n8, KR))); \
            c0 = mad((half8)a0.AK, b, c0); c1 = mad((half8)a1.AK, b, c1); \
            c2 = mad((half8)a2.AK, b, c2); c3 = mad((half8)a3.AK, b, c3); \
            c4 = mad((half8)a4.AK, b, c4); c5 = mad((half8)a5.AK, b, c5); \
        }
        PH16(s0, kr+0); PH16(s1, kr+1); PH16(s2, kr+2); PH16(s3, kr+3);
        #undef PH16
    }
    const long cp = c_off8 + (long)pl * M * N8;
    if (m0+0<M) C8[cp + (long)(m0+0)*N8 + n8] = c0;
    if (m0+1<M) C8[cp + (long)(m0+1)*N8 + n8] = c1;
    if (m0+2<M) C8[cp + (long)(m0+2)*N8 + n8] = c2;
    if (m0+3<M) C8[cp + (long)(m0+3)*N8 + n8] = c3;
    if (m0+4<M) C8[cp + (long)(m0+4)*N8 + n8] = c4;
    if (m0+5<M) C8[cp + (long)(m0+5)*N8 + n8] = c5;
}

__kernel void conv1x1_bias_res_h16_buf(
    __global const half4* __restrict__ A4,
    __read_only image2d_t B_u4,
    __global const float8* __restrict__ bias8,
    __global const half8* res8,
    __global half8* C8,
    const int M, const int N8, const int K4, const int do_res,
    const long a_row_off, const long out_row_off)
{
    const int n8 = get_global_id(0);
    const int m0 = get_global_id(1) * 4;
    if (n8 >= N8 || m0 >= M) return;

    const long r0 = (a_row_off + m0) * K4;
    const int s1 = (m0 + 1 < M) ? K4 : 0;
    const int s2 = (m0 + 2 < M) ? (K4 * 2) : s1;
    const int s3 = (m0 + 3 < M) ? (K4 * 3) : s2;

    half8 c0=0, c1=0, c2=0, c3=0;
    for (int k4 = 0; k4 < K4; ++k4) {
        const long b_idx = r0 + k4;
        half4 a0 = A4[b_idx];
        half4 a1 = A4[b_idx + s1];
        half4 a2 = A4[b_idx + s2];
        half4 a3 = A4[b_idx + s3];
        const int kr = k4 << 2;
        #define C1B(AK, KR) { \
            half8 b = as_half8(read_imageui(B_u4, SMP, (int2)(n8, KR))); \
            c0 = mad((half8)a0.AK, b, c0); c1 = mad((half8)a1.AK, b, c1); \
            c2 = mad((half8)a2.AK, b, c2); c3 = mad((half8)a3.AK, b, c3); \
        }
        C1B(s0, kr+0); C1B(s1, kr+1); C1B(s2, kr+2); C1B(s3, kr+3);
        #undef C1B
    }
    float8 bv = bias8[n8];
    #define ST1B(IDX, C) if (m0 + IDX < M) { \
        long pos = (out_row_off + m0 + IDX) * N8 + n8; \
        float8 ov = convert_float8(C) + bv; \
        if (do_res) ov += convert_float8(res8[pos]); \
        C8[pos] = convert_half8(ov); \
    }
    ST1B(0, c0); ST1B(1, c1); ST1B(2, c2); ST1B(3, c3);
    #undef ST1B
}

__kernel void gemm_h16_k128_6x8(
    __read_only image2d_t A_h4,
    __read_only image2d_t B_u4,
    __global half8* __restrict__ C8,
    const int M, const int N8)
{
    const int n8 = get_global_id(0);
    const int m0 = get_global_id(1) * 6;
    const int pl = get_global_id(2);
    if (n8 >= N8 || m0 >= M) return;

    const int y0 = (pl * M + m0) >> 1;
    const int b_base = pl * 128;
    half8 c0=0, c1=0, c2=0, c3=0, c4=0, c5=0;

    for (int k4 = 0; k4 < 32; ++k4) {
        half4 a0 = read_imageh(A_h4, SMP, (int2)(k4,      y0 + 0));
        half4 a1 = read_imageh(A_h4, SMP, (int2)(k4 + 32, y0 + 0));
        half4 a2 = read_imageh(A_h4, SMP, (int2)(k4,      y0 + 1));
        half4 a3 = read_imageh(A_h4, SMP, (int2)(k4 + 32, y0 + 1));
        half4 a4 = read_imageh(A_h4, SMP, (int2)(k4,      y0 + 2));
        half4 a5 = read_imageh(A_h4, SMP, (int2)(k4 + 32, y0 + 2));
        const int kr = b_base + (k4 << 2);
        #define PK16(AK, KR) { \
            half8 b = as_half8(read_imageui(B_u4, SMP, (int2)(n8, KR))); \
            c0 = mad((half8)a0.AK, b, c0); c1 = mad((half8)a1.AK, b, c1); \
            c2 = mad((half8)a2.AK, b, c2); c3 = mad((half8)a3.AK, b, c3); \
            c4 = mad((half8)a4.AK, b, c4); c5 = mad((half8)a5.AK, b, c5); \
        }
        PK16(s0, kr+0); PK16(s1, kr+1); PK16(s2, kr+2); PK16(s3, kr+3);
        #undef PK16
    }
    const long cp = (long)pl * M * N8;
    if (m0+0<M) C8[cp + (long)(m0+0)*N8 + n8] = c0;
    if (m0+1<M) C8[cp + (long)(m0+1)*N8 + n8] = c1;
    if (m0+2<M) C8[cp + (long)(m0+2)*N8 + n8] = c2;
    if (m0+3<M) C8[cp + (long)(m0+3)*N8 + n8] = c3;
    if (m0+4<M) C8[cp + (long)(m0+4)*N8 + n8] = c4;
    if (m0+5<M) C8[cp + (long)(m0+5)*N8 + n8] = c5;
}

__kernel void conv1x1_bias_res_f32(
    __read_only image2d_t A_h4,
    __read_only image2d_t B_h4,
    __global const float4* __restrict__ bias4,
    __global const half4* res4,
    __global half4* C4,
    const int M, const int N4, const int K4, const int do_res, const long out_row_off)
{
    const int n4 = get_global_id(0);
    const int m0 = get_global_id(1) * 6;
    if (n4 >= N4 || m0 >= M) return;

    float4 c0 = bias4[n4];
    float4 c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0;
    for (int k4 = 0; k4 < K4; ++k4) {
        const int kr = k4 << 2;
        float4 b0 = read_imagef(B_h4, SMP, (int2)(n4, kr + 0));
        float4 b1 = read_imagef(B_h4, SMP, (int2)(n4, kr + 1));
        float4 b2 = read_imagef(B_h4, SMP, (int2)(n4, kr + 2));
        float4 b3 = read_imagef(B_h4, SMP, (int2)(n4, kr + 3));
        #define C1F(IDX, C) { \
            float4 a = read_imagef(A_h4, SMP, (int2)(k4, m0 + IDX)); \
            C = mad((float4)a.s0, b0, C); C = mad((float4)a.s1, b1, C); \
            C = mad((float4)a.s2, b2, C); C = mad((float4)a.s3, b3, C); \
        }
        C1F(0, c0); C1F(1, c1); C1F(2, c2);
        C1F(3, c3); C1F(4, c4); C1F(5, c5);
        #undef C1F
    }
    #define ST1F(IDX, C) if (m0 + IDX < M) { \
        long pos = (out_row_off + m0 + IDX) * N4 + n4; \
        float4 ov = C; \
        if (do_res) ov += convert_float4(res4[pos]); \
        C4[pos] = convert_half4(ov); \
    }
    ST1F(0, c0); ST1F(1, c1); ST1F(2, c2);
    ST1F(3, c3); ST1F(4, c4); ST1F(5, c5);
    #undef ST1F
}

__kernel void conv1x1_bias_res_h16(
    __read_only image2d_t A_h4,
    __read_only image2d_t B_u4,
    __global const float8* __restrict__ bias8,
    __global const half8* res8,
    __global half8* C8,
    const int M, const int N8, const int K4, const int do_res, const long out_row_off)
{
    const int n8 = get_global_id(0);
    const int m0 = get_global_id(1) * 6;
    if (n8 >= N8 || m0 >= M) return;

    half8 c0=0, c1=0, c2=0, c3=0, c4=0, c5=0;
    for (int k4 = 0; k4 < K4; ++k4) {
        half4 a0 = read_imageh(A_h4, SMP, (int2)(k4, m0 + 0));
        half4 a1 = read_imageh(A_h4, SMP, (int2)(k4, m0 + 1));
        half4 a2 = read_imageh(A_h4, SMP, (int2)(k4, m0 + 2));
        half4 a3 = read_imageh(A_h4, SMP, (int2)(k4, m0 + 3));
        half4 a4 = read_imageh(A_h4, SMP, (int2)(k4, m0 + 4));
        half4 a5 = read_imageh(A_h4, SMP, (int2)(k4, m0 + 5));
        const int kr = k4 << 2;
        #define C1H(AK, KR) { \
            half8 b = as_half8(read_imageui(B_u4, SMP, (int2)(n8, KR))); \
            c0 = mad((half8)a0.AK, b, c0); c1 = mad((half8)a1.AK, b, c1); \
            c2 = mad((half8)a2.AK, b, c2); c3 = mad((half8)a3.AK, b, c3); \
            c4 = mad((half8)a4.AK, b, c4); c5 = mad((half8)a5.AK, b, c5); \
        }
        C1H(s0, kr+0); C1H(s1, kr+1); C1H(s2, kr+2); C1H(s3, kr+3);
        #undef C1H
    }
    float8 bv = bias8[n8];
    #define ST1H(IDX, C) if (m0 + IDX < M) { \
        long pos = (out_row_off + m0 + IDX) * N8 + n8; \
        float8 ov = convert_float8(C) + bv; \
        if (do_res) ov += convert_float8(res8[pos]); \
        C8[pos] = convert_half8(ov); \
    }
    ST1H(0, c0); ST1H(1, c1); ST1H(2, c2);
    ST1H(3, c3); ST1H(4, c4); ST1H(5, c5);
    #undef ST1H
}

__kernel void attn_pv_accum_f32acc_6x4(
    __read_only image2d_t P_h4,
    __read_only image2d_t V_h4,
    __global const float* __restrict__ alpha_in,
    __global float4* __restrict__ O_acc4,
    const int Q_len, const int D4, const int valid_bc4, const int k0, const long o_off4, const int KV_len)
{
    const int d4 = get_global_id(0);
    const int q0 = get_global_id(1) * 6;
    if (d4 >= D4 || q0 >= Q_len) return;

    float4 c0=0, c1=0, c2=0, c3=0, c4=0, c5=0;
    for (int b4 = 0; b4 < valid_bc4; ++b4) {
        const int vr = k0 + (b4 << 2);
        float4 v0 = (vr + 0 < KV_len) ? read_imagef(V_h4, SMP, (int2)(d4, vr + 0)) : (float4)0.0f;
        float4 v1 = (vr + 1 < KV_len) ? read_imagef(V_h4, SMP, (int2)(d4, vr + 1)) : (float4)0.0f;
        float4 v2 = (vr + 2 < KV_len) ? read_imagef(V_h4, SMP, (int2)(d4, vr + 2)) : (float4)0.0f;
        float4 v3 = (vr + 3 < KV_len) ? read_imagef(V_h4, SMP, (int2)(d4, vr + 3)) : (float4)0.0f;
        #define PVF(IDX, C) { \
            float4 p = read_imagef(P_h4, SMP, (int2)(b4, q0 + IDX)); \
            C = mad((float4)p.s0, v0, C); C = mad((float4)p.s1, v1, C); \
            C = mad((float4)p.s2, v2, C); C = mad((float4)p.s3, v3, C); \
        }
        PVF(0, c0); PVF(1, c1); PVF(2, c2);
        PVF(3, c3); PVF(4, c4); PVF(5, c5);
        #undef PVF
    }
    #define UPD_F(IDX, C) if (q0 + IDX < Q_len) { \
        long pos = o_off4 + (long)(q0 + IDX) * D4 + d4; \
        float al = alpha_in[q0 + IDX]; \
        O_acc4[pos] = (al == 0.0f) ? C : mad(O_acc4[pos], al, C); \
    }
    UPD_F(0, c0); UPD_F(1, c1); UPD_F(2, c2);
    UPD_F(3, c3); UPD_F(4, c4); UPD_F(5, c5);
    #undef UPD_F
}

__kernel void attn_pv_accum_h16_k4_6x8(
    __read_only image2d_t P_u4,
    __read_only image2d_t V_u4,
    __global const float* __restrict__ alpha_in,
    __global const uchar* __restrict__ active_in,
    __global float8* __restrict__ O_acc8,
    const int Q_len, const int D8, const int valid_bc8, const int k0, const long o_off8, const int KV_len)
{
    const int d8 = get_global_id(0);
    const int q0 = get_global_id(1) * 4;
    if (d8 >= D8 || q0 >= Q_len) return;

    uchar a0 = active_in[q0 + 0];
    uchar a1 = (q0+1 < Q_len) ? active_in[q0 + 1] : (uchar)0;
    uchar a2 = (q0+2 < Q_len) ? active_in[q0 + 2] : (uchar)0;
    uchar a3 = (q0+3 < Q_len) ? active_in[q0 + 3] : (uchar)0;
    if ((a0 | a1 | a2 | a3) == (uchar)0) return;

    half8 c0=0, c1=0, c2=0, c3=0;
    for (int b8 = 0; b8 < valid_bc8; ++b8) {
        half8 p0 = as_half8(read_imageui(P_u4, SMP, (int2)(b8, q0 + 0)));
        half8 p1 = as_half8(read_imageui(P_u4, SMP, (int2)(b8, q0 + 1)));
        half8 p2 = as_half8(read_imageui(P_u4, SMP, (int2)(b8, q0 + 2)));
        half8 p3 = as_half8(read_imageui(P_u4, SMP, (int2)(b8, q0 + 3)));
        const int vr = k0 + (b8 << 3);
        #define PVHK8(AK, ROW) { \
            half8 v = ((ROW) < KV_len) ? as_half8(read_imageui(V_u4, SMP, (int2)(d8, ROW))) : (half8)0.0h; \
            c0 = mad((half8)p0.AK, v, c0); c1 = mad((half8)p1.AK, v, c1); \
            c2 = mad((half8)p2.AK, v, c2); c3 = mad((half8)p3.AK, v, c3); \
        }
        PVHK8(s0, vr+0); PVHK8(s1, vr+1); PVHK8(s2, vr+2); PVHK8(s3, vr+3);
        PVHK8(s4, vr+4); PVHK8(s5, vr+5); PVHK8(s6, vr+6); PVHK8(s7, vr+7);
        #undef PVHK8
    }
    #define UPD_H(IDX, ACT, C) if ((ACT) && (q0 + (IDX) < Q_len)) { \
        long pos = o_off8 + (long)(q0 + (IDX)) * D8 + d8; \
        float al = alpha_in[q0 + (IDX)]; \
        float8 cv = convert_float8(C); \
        O_acc8[pos] = (al == 0.0f) ? cv : mad(O_acc8[pos], al, cv); \
    }
    UPD_H(0, a0, c0); UPD_H(1, a1, c1); UPD_H(2, a2, c2); UPD_H(3, a3, c3);
    #undef UPD_H
}
)CLC";

class HfVaeOclEngine {
public:
    HfVaeOclEngine() = default;
    ~HfVaeOclEngine() { cleanup(); }

    HfVaeOclEngine(const HfVaeOclEngine&) = delete;
    HfVaeOclEngine& operator=(const HfVaeOclEngine&) = delete;

    bool init(const std::string& ae_safetensors_path,
              GemmPrecision prec = GemmPrecision::FAST_H16_CORE,
              std::string* err_out = nullptr,
              VaeMemMode mem_mode = VaeMemMode::FULL_1K,
              bool dual_prec_weights = false)
    {
        std::lock_guard<std::mutex> lk(mu_);
        cleanup_unlocked();
        prec_ = prec;
        mem_mode_ = mem_mode;
        dual_prec_weights_ = dual_prec_weights;
        last_cl_err_ = 0;
        const auto t0 = std::chrono::steady_clock::now();

        if (!load_opencl(err_out)) { cleanup_unlocked(); return false; }
        if (!build_kernels(err_out)) { cleanup_unlocked(); return false; }
        if (!load_weights_from_safetensors(ae_safetensors_path, err_out)) { cleanup_unlocked(); return false; }
        if (!alloc_persistent_workspace(err_out)) { cleanup_unlocked(); return false; }

        load_weights_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        initialized_ = true;
        return true;
    }

    bool set_precision(GemmPrecision prec) {
        std::lock_guard<std::mutex> lk(mu_);
        if (initialized_ && !dual_prec_weights_ && prec != prec_) {
            std::fprintf(stderr, "[HF-VAE-OCL] set_precision ignored: initialized with single-copy weights for prec=%u\n",
                         static_cast<unsigned>(prec_));
            return false;
        }
        prec_ = prec;
        return true;
    }
    void set_debug_stages(bool en) { std::lock_guard<std::mutex> lk(mu_); debug_stages_ = en; }
    void set_profile_ops(bool en)  { std::lock_guard<std::mutex> lk(mu_); profile_ops_ = en; }
    void set_stage_pace_callback(StagePaceFn fn) { std::lock_guard<std::mutex> lk(mu_); stage_pace_cb_ = std::move(fn); }
    int  gemm_h16_mode() const { return kGemmH16Mode; }
    GemmPrecision precision() const { return prec_; }
    VaeMemMode mem_mode() const { return mem_mode_; }
    double load_weights_ms() const { return load_weights_ms_; }
    size_t resident_weight_bytes() const { return weight_bytes_; }
    size_t resident_workspace_bytes() const { return workspace_bytes_; }
    size_t total_gpu_bytes() const { return weight_bytes_ + workspace_bytes_; }
    bool dmabuf_io_active() const { return dma_lat_.is_dmabuf && dma_rgb_f32_.is_dmabuf; }
    bool dmabuf_gn_active() const { return dma_gn_stats_.is_dmabuf; }
    int  max_strip_lat_px() const { return max_strip_lat_px_; }
    bool is_initialized() const { return initialized_; }
    const std::string& device_name() const { return dev_name_; }
    cl_ulong device_max_mem_alloc() const { return dev_max_alloc_; }

    bool decode_full_1k(const float* lat_nchw_f32,
                        int H_lat, int W_lat,
                        std::vector<float>& rgb_chw_f32,
                        std::vector<uint8_t>& rgb_hwc_u8,
                        VaeGpuTiming* timing = nullptr,
                        bool profile_stages = false)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!initialized_ || !lat_nchw_f32) return false;
        if (mem_mode_ != VaeMemMode::FULL_1K) {
            std::fprintf(stderr, "[HF-VAE-OCL] decode_full_1k requires VaeMemMode::FULL_1K\n");
            return false;
        }
        if (!validate_lat_dims(H_lat, W_lat, 16384, "decode_full_1k")) return false;

        const size_t lat_bytes = static_cast<size_t>(16) * static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat) * 4u;
        const size_t H_out = static_cast<size_t>(H_lat) * 8u;
        const size_t W_out = static_cast<size_t>(W_lat) * 8u;
        const size_t f32_bytes = 3u * H_out * W_out * 4u;
        const size_t u8_bytes  = 3u * H_out * W_out;
        if (lat_bytes > dma_lat_.bytes || f32_bytes > dma_rgb_f32_.bytes || u8_bytes > dma_rgb_u8_.bytes) {
            std::fprintf(stderr, "[HF-VAE-OCL] decode_full_1k buffer capacity exceeded (H_lat=%d W_lat=%d)\n", H_lat, W_lat);
            return false;
        }

        last_cl_err_ = 0;
        VaeGpuTiming tm{};
        tm.load_weights_ms = load_weights_ms_;
        tm.used_dmabuf_io  = dmabuf_io_active();
        cur_tm_ = profile_ops_ ? &tm : nullptr;

        const auto t_all0 = std::chrono::steady_clock::now();
        auto sync_stage = [&](double& field, std::chrono::steady_clock::time_point& ts) {
            if (profile_stages || debug_stages_) check_cl(pFinish_(active_q()), "clFinish(stage)");
            const auto now = std::chrono::steady_clock::now();
            field = std::chrono::duration<double, std::milli>(now - ts).count();
            ts = now;
        };

        cl_command_queue q_cur = active_q();
        if (dma_lat_.is_dmabuf) std::memcpy(dma_lat_.host_ptr, lat_nchw_f32, lat_bytes);
        else check_cl(pWriteBuf_(q_cur, dma_lat_.mem, 1u, 0u, lat_bytes, lat_nchw_f32, 0u, nullptr, nullptr), "write(lat)");

        auto ts = std::chrono::steady_clock::now();
        run_lat_unscale(dma_lat_.mem, buf_scr_, H_lat, W_lat);
        run_conv_in(buf_scr_, w_conv_in_, buf0_, H_lat, W_lat);
        sync_stage(tm.conv_in_ms, ts);

        const bool h16_mid_blk = (prec_ == GemmPrecision::FAST_H16_CORE);
        const size_t mid_sz = static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat) * 512u * 2u;
        run_resblock_pool(buf0_, 0u, buf0_, mid_sz, nullptr, 0u, buf0_, 0u,
                          mid_blk1_, H_lat, W_lat, 512, 512, 0, H_lat, nullptr, nullptr, h16_mid_blk);
        sync_stage(tm.mid_blk1_ms, ts);

        run_mid_attn(H_lat, W_lat);
        sync_stage(tm.mid_attn_ms, ts);

        run_resblock_pool(buf0_, 0u, buf0_, mid_sz, nullptr, 0u, buf0_, 0u,
                          mid_blk2_, H_lat, W_lat, 512, 512, 0, H_lat, nullptr, nullptr, h16_mid_blk);
        sync_stage(tm.mid_blk2_ms, ts);
        tm.mid_total_ms = tm.conv_in_ms + tm.mid_blk1_ms + tm.mid_attn_ms + tm.mid_blk2_ms;

        if (!run_up3_to_out_pipeline(H_lat, W_lat, 0, H_lat, nullptr, nullptr, profile_stages, tm)) {
            cur_tm_ = nullptr;
            return false;
        }

        check_cl(pFinish_(active_q()), "clFinish(full)");
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        rgb_chw_f32.resize(3u * H_out * W_out);
        rgb_hwc_u8.resize(u8_bytes);

        if (dma_rgb_f32_.is_dmabuf) std::memcpy(rgb_chw_f32.data(), dma_rgb_f32_.host_ptr, f32_bytes);
        else check_cl(pReadBuf_(active_q(), dma_rgb_f32_.mem, 1u, 0u, f32_bytes, rgb_chw_f32.data(), 0u, nullptr, nullptr), "read(rgb_f32)");
        if (dma_rgb_u8_.is_dmabuf) std::memcpy(rgb_hwc_u8.data(), dma_rgb_u8_.host_ptr, u8_bytes);
        else check_cl(pReadBuf_(active_q(), dma_rgb_u8_.mem, 1u, 0u, u8_bytes, rgb_hwc_u8.data(), 0u, nullptr, nullptr), "read(rgb_u8)");

        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        uint32_t nans = 0u;
        for (float v : rgb_chw_f32) if (!std::isfinite(v)) ++nans;
        tm.nan_count = nans;
        tm.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
        cur_tm_ = nullptr;
        if (timing) *timing = tm;
        return true;
    }

    bool decode_mid_only(const float* lat_nchw_f32,
                         int H_lat, int W_lat,
                         std::vector<uint16_t>& mid_nhwc_f16,
                         VaeGpuTiming* timing = nullptr,
                         bool profile_stages = false,
                         float* init_gn_out_64 = nullptr)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!initialized_ || !lat_nchw_f32 || !has_mid_weights_) return false;
        if (!validate_lat_dims(H_lat, W_lat, 16384, "decode_mid_only")) return false;

        const size_t lat_bytes = static_cast<size_t>(16) * static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat) * 4u;
        if (lat_bytes > dma_lat_.bytes) return false;

        last_cl_err_ = 0;
        VaeGpuTiming tm{};
        tm.load_weights_ms = load_weights_ms_;
        tm.used_dmabuf_io  = dmabuf_io_active();
        cur_tm_ = profile_ops_ ? &tm : nullptr;

        const auto t_all0 = std::chrono::steady_clock::now();
        auto sync_stage = [&](double& field, std::chrono::steady_clock::time_point& ts) {
            if (profile_stages || debug_stages_) check_cl(pFinish_(active_q()), "clFinish(mid_stage)");
            const auto now = std::chrono::steady_clock::now();
            field = std::chrono::duration<double, std::milli>(now - ts).count();
            ts = now;
        };

        cl_command_queue q_cur = active_q();
        if (dma_lat_.is_dmabuf) std::memcpy(dma_lat_.host_ptr, lat_nchw_f32, lat_bytes);
        else check_cl(pWriteBuf_(q_cur, dma_lat_.mem, 1u, 0u, lat_bytes, lat_nchw_f32, 0u, nullptr, nullptr), "write(lat_mid)");

        auto ts = std::chrono::steady_clock::now();
        run_lat_unscale(dma_lat_.mem, buf_scr_, H_lat, W_lat);
        run_conv_in(buf_scr_, w_conv_in_, buf0_, H_lat, W_lat);
        sync_stage(tm.conv_in_ms, ts);

        const bool h16_mid_blk = (prec_ == GemmPrecision::FAST_H16_CORE);
        const size_t mid_sz = static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat) * 512u * 2u;
        run_resblock_pool(buf0_, 0u, buf0_, mid_sz, nullptr, 0u, buf0_, 0u,
                          mid_blk1_, H_lat, W_lat, 512, 512, 0, H_lat, nullptr, nullptr, h16_mid_blk);
        sync_stage(tm.mid_blk1_ms, ts);

        run_mid_attn(H_lat, W_lat);
        sync_stage(tm.mid_attn_ms, ts);

        run_resblock_pool(buf0_, 0u, buf0_, mid_sz, nullptr, 0u, buf0_, 0u,
                          mid_blk2_, H_lat, W_lat, 512, 512, 0, H_lat, nullptr, nullptr, h16_mid_blk);

        if (init_gn_out_64 != nullptr) {

            run_gn32_stats(buf0_, H_lat, W_lat, 512, 0, H_lat, nullptr, 0u);
            check_cl(pReadBuf_(active_q(), buf_gn_stats_, 1u, 0u, 64u * sizeof(float), init_gn_out_64, 0u, nullptr, nullptr),
                     "read(init_gn_64)");
        } else if (profile_stages || debug_stages_) {
            check_cl(pFinish_(active_q()), "clFinish(mid)");
        }
        sync_stage(tm.mid_blk2_ms, ts);

        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        const size_t mid_elems = static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat) * 512u;
        mid_nhwc_f16.resize(mid_elems);
        check_cl(pReadBuf_(active_q(), buf0_, 1u, 0u, mid_elems * 2u, mid_nhwc_f16.data(), 0u, nullptr, nullptr), "read(mid)");

        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        tm.mid_total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
        tm.total_ms = tm.mid_total_ms;
        cur_tm_ = nullptr;
        if (timing) *timing = tm;
        return true;
    }

    bool decode_strip_up3_to_out(const uint16_t* mid_strip_nhwc_f16,
                                 int H_strip_lat, int W_lat,
                                 int core_y0_lat, int core_y1_lat,
                                 std::vector<float>& strip_rgb_chw_f32,
                                 std::vector<uint8_t>& strip_rgb_hwc_u8,
                                 VaeGpuTiming* timing = nullptr,
                                 const GlobalGnSyncFn& gn_sync_cb = nullptr,
                                 bool profile_stages = false,
                                 const float* init_gn_64 = nullptr)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!initialized_ || !mid_strip_nhwc_f16) return false;
        if (!validate_lat_dims(H_strip_lat, W_lat, max_strip_lat_px_, "decode_strip_up3_to_out")) return false;
        if (!validate_strip_capacity(H_strip_lat, W_lat, core_y0_lat, core_y1_lat, true, "decode_strip_up3_to_out")) {
            return false;
        }
        const size_t Hc = static_cast<size_t>(core_y1_lat - core_y0_lat) * 8u;
        const size_t W_out = static_cast<size_t>(W_lat) * 8u;
        const size_t f32_bytes = 3u * Hc * W_out * 4u;
        const size_t u8_bytes  = 3u * Hc * W_out;

        last_cl_err_ = 0;
        gn_sync_calls_cur_ = 0u;
        gn_sync_wait_ms_cur_ = 0.0;
        VaeGpuTiming tm{};
        tm.load_weights_ms = load_weights_ms_;
        tm.used_dmabuf_io  = dmabuf_io_active();
        cur_tm_ = profile_ops_ ? &tm : nullptr;

        const auto t_all0 = std::chrono::steady_clock::now();
        const size_t in_bytes = static_cast<size_t>(H_strip_lat) * static_cast<size_t>(W_lat) * 512u * 2u;
        check_cl(pWriteBuf_(active_q(), buf0_, 1u, 0u, in_bytes, mid_strip_nhwc_f16, 0u, nullptr, nullptr), "write(mid_strip)");
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        const GlobalGnSyncFn* cb_ptr = gn_sync_cb ? &gn_sync_cb : nullptr;
        if (!run_up3_to_out_pipeline(H_strip_lat, W_lat, core_y0_lat, core_y1_lat, cb_ptr, init_gn_64, profile_stages, tm)) {
            cur_tm_ = nullptr;
            return false;
        }

        check_cl(pFinish_(active_q()), "clFinish(strip)");
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        strip_rgb_chw_f32.resize(3u * Hc * W_out);
        strip_rgb_hwc_u8.resize(u8_bytes);
        if (dma_rgb_f32_.is_dmabuf) std::memcpy(strip_rgb_chw_f32.data(), dma_rgb_f32_.host_ptr, f32_bytes);
        else check_cl(pReadBuf_(active_q(), dma_rgb_f32_.mem, 1u, 0u, f32_bytes, strip_rgb_chw_f32.data(), 0u, nullptr, nullptr), "read(strip_f32)");
        if (dma_rgb_u8_.is_dmabuf) std::memcpy(strip_rgb_hwc_u8.data(), dma_rgb_u8_.host_ptr, u8_bytes);
        else check_cl(pReadBuf_(active_q(), dma_rgb_u8_.mem,  1u, 0u, u8_bytes,  strip_rgb_hwc_u8.data(),  0u, nullptr, nullptr), "read(strip_u8)");

        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        uint32_t nans = 0u;
        for (float v : strip_rgb_chw_f32) if (!std::isfinite(v)) ++nans;
        tm.nan_count = nans;
        tm.gn_sync_calls = gn_sync_calls_cur_;
        tm.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
        tm.gn_sync_wait_ms = gn_sync_wait_ms_cur_;
        tm.pure_gpu_ms = std::max(1.0, tm.total_ms - tm.gn_sync_wait_ms);
        cur_tm_ = nullptr;
        if (timing) *timing = tm;
        return true;
    }

    bool decode_lat_f16_strip_fused(const uint16_t* lat_nhwc_f16,
                                    int H_lat, int W_lat,
                                    int y0_lat, int y1_lat,
                                    int core_y0_lat, int core_y1_lat,
                                    std::vector<float>* strip_rgb_chw_f32_opt,
                                    std::vector<uint8_t>& strip_rgb_chw_u8,
                                    VaeGpuTiming* timing = nullptr,
                                    const GlobalGnSyncFn& gn_sync_cb = nullptr,
                                    bool profile_stages = false)
    {
        return decode_lat_strip_fused_impl(lat_nhwc_f16, true,
                                           H_lat, W_lat, y0_lat, y1_lat, core_y0_lat, core_y1_lat,
                                           strip_rgb_chw_f32_opt, strip_rgb_chw_u8,
                                           timing, gn_sync_cb, profile_stages);
    }

    bool decode_lat_f32_strip_fused(const float* lat_nchw_f32,
                                    int H_lat, int W_lat,
                                    int y0_lat, int y1_lat,
                                    int core_y0_lat, int core_y1_lat,
                                    std::vector<float>* strip_rgb_chw_f32_opt,
                                    std::vector<uint8_t>& strip_rgb_chw_u8,
                                    VaeGpuTiming* timing = nullptr,
                                    const GlobalGnSyncFn& gn_sync_cb = nullptr,
                                    bool profile_stages = false)
    {
        return decode_lat_strip_fused_impl(lat_nchw_f32, false,
                                           H_lat, W_lat, y0_lat, y1_lat, core_y0_lat, core_y1_lat,
                                           strip_rgb_chw_f32_opt, strip_rgb_chw_u8,
                                           timing, gn_sync_cb, profile_stages);
    }

    bool prewarm_lightweight() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!initialized_ || !q_ || !pFinish_) return false;
        auto touch_dma = [](const DmaBufOcl& d) {
            if (!d.is_dmabuf || !d.host_ptr || d.bytes == 0u) return;
            const volatile uint8_t* p = static_cast<const volatile uint8_t*>(d.host_ptr);
            uint8_t s = 0u;
            for (size_t off = 0u; off < d.bytes; off += 4096u) s ^= p[off];
            (void)s;
        };
        touch_dma(dma_lat_);
        touch_dma(dma_rgb_u8_);
        touch_dma(dma_rgb_f32_);
        touch_dma(dma_gn_stats_);
        touch_dma(dma_nan_);

        last_cl_err_ = 0;
        if (k_lat_unscale_ && dma_lat_.mem && buf_scr_) {
            if (dma_lat_.is_dmabuf && dma_lat_.host_ptr && dma_lat_.bytes >= 256u) {
                std::memset(dma_lat_.host_ptr, 0, 256u);
            }
            run_lat_unscale(dma_lat_.mem, buf_scr_, 2, 2);
        }
        check_cl(pFinish_(q_), "clFinish(prewarm_lightweight)");
        return last_cl_err_ == 0;
    }

    bool decode_lat_f16_tile_local(const uint16_t* tile_nhwc_f16,
                                   int H_tile, int W_lat,
                                   int cy0_lat, int cy1_lat,
                                   std::vector<float>* strip_rgb_chw_f32_opt,
                                   std::vector<uint8_t>& strip_rgb_chw_u8,
                                   VaeGpuTiming* timing = nullptr,
                                   const GlobalGnSyncFn& gn_sync_cb = nullptr,
                                   bool profile_stages = false)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!initialized_ || !tile_nhwc_f16 || !has_mid_weights_) return false;
        if (!validate_lat_dims(H_tile, W_lat, 16384, "decode_lat_f16_tile_local")) return false;
        if (cy0_lat < 0 || cy0_lat >= cy1_lat || cy1_lat > H_tile || (cy0_lat & 1) != 0 || (cy1_lat & 1) != 0) {
            return false;
        }
        const int ky0_up3 = std::max(0, cy0_lat - 8);
        const int ky1_up3 = std::min(H_tile, cy1_lat + 8);
        const int H_up3   = ky1_up3 - ky0_up3;
        const int cy0_up3 = cy0_lat - ky0_up3;
        const int cy1_up3 = cy1_lat - ky0_up3;
        const bool need_f32 = (strip_rgb_chw_f32_opt != nullptr);
        if (!validate_lat_dims(H_up3, W_lat, max_strip_lat_px_, "decode_lat_f16_tile_local(up3)")) return false;
        if (!validate_strip_capacity(H_up3, W_lat, cy0_up3, cy1_up3, need_f32, "decode_lat_f16_tile_local")) {
            return false;
        }

        const size_t tile_bytes = static_cast<size_t>(16) * static_cast<size_t>(H_tile) *
                                  static_cast<size_t>(W_lat) * sizeof(uint16_t);
        if (tile_bytes > dma_lat_.bytes) return false;

        if (img_view_cache_.size() > 192u) {
            if (q_ && pFinish_) pFinish_(q_);
            if (q_prof_ && pFinish_) pFinish_(q_prof_);
            for (auto& kv : img_view_cache_) {
                if (kv.second && pRelBuf_) pRelBuf_(kv.second);
            }
            img_view_cache_.clear();
        }

        last_cl_err_ = 0;
        gn_sync_calls_cur_ = 0u;
        gn_sync_wait_ms_cur_ = 0.0;
        VaeGpuTiming tm{};
        tm.load_weights_ms = load_weights_ms_;
        tm.used_dmabuf_io  = dmabuf_io_active();
        cur_tm_ = profile_ops_ ? &tm : nullptr;

        const auto t_all0 = std::chrono::steady_clock::now();
        auto sync_stage = [&](double& field, std::chrono::steady_clock::time_point& ts) {
            if (profile_stages || debug_stages_) check_cl(pFinish_(active_q()), "clFinish(tile_stage)");
            const auto now = std::chrono::steady_clock::now();
            field = std::chrono::duration<double, std::milli>(now - ts).count();
            ts = now;
        };

        cl_command_queue q_cur = active_q();
        if (dma_lat_.is_dmabuf) {
            std::memcpy(dma_lat_.host_ptr, tile_nhwc_f16, tile_bytes);
        } else {
            check_cl(pWriteBuf_(q_cur, dma_lat_.mem, 1u, 0u, tile_bytes, tile_nhwc_f16, 0u, nullptr, nullptr),
                     "write(lat_tile)");
        }
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        auto ts = std::chrono::steady_clock::now();
        run_conv_in(dma_lat_.mem, w_conv_in_, buf0_, H_tile, W_lat);
        if (pFlush_ && !profile_stages && !debug_stages_) pFlush_(q_cur);
        sync_stage(tm.conv_in_ms, ts);

        const bool h16_mid_blk = (prec_ == GemmPrecision::FAST_H16_CORE);
        const GlobalGnSyncFn* cb_ptr = gn_sync_cb ? &gn_sync_cb : nullptr;
        const size_t mid_sz = static_cast<size_t>(H_tile) * static_cast<size_t>(W_lat) * 512u * 2u;

        run_resblock_pool(buf0_, 0u, buf0_, mid_sz, nullptr, 0u, buf0_, 0u,
                          mid_blk1_, H_tile, W_lat, 512, 512, cy0_lat, cy1_lat, cb_ptr, nullptr, h16_mid_blk);
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }
        sync_stage(tm.mid_blk1_ms, ts);
        pace_stage(1, true);

        run_mid_attn_range(H_tile, W_lat, 0, H_tile, cy0_lat, cy1_lat, cb_ptr);
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }
        sync_stage(tm.mid_attn_ms, ts);
        pace_stage(2, true);

        const size_t mid_h_off = 16u * 1024u * 1024u;
        run_resblock_pool(buf0_, 0u, buf0_, mid_h_off, nullptr, 0u, buf1_, 0u,
                          mid_blk2_, H_tile, W_lat, 512, 512, cy0_lat, cy1_lat, cb_ptr, nullptr, h16_mid_blk);
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        const size_t trim_top_b = static_cast<size_t>(ky0_up3) * static_cast<size_t>(W_lat) * 512u * 2u;
        const size_t up3_b      = static_cast<size_t>(H_up3) * static_cast<size_t>(W_lat) * 512u * 2u;
        copy_b(buf1_, buf0_, trim_top_b, 0u, up3_b, nullptr);
        sync_stage(tm.mid_blk2_ms, ts);
        pace_stage(3, true);
        tm.mid_total_ms = tm.conv_in_ms + tm.mid_blk1_ms + tm.mid_attn_ms + tm.mid_blk2_ms;

        const VaeOutputLayout out_layout = need_f32 ? VaeOutputLayout::F32_CHW_AND_U8_CHW
                                                    : VaeOutputLayout::U8_CHW_ONLY;
        if (!run_up3_to_out_pipeline(H_up3, W_lat, cy0_up3, cy1_up3,
                                     cb_ptr, nullptr, profile_stages, tm, out_layout)) {
            cur_tm_ = nullptr;
            return false;
        }

        check_cl(pFinish_(active_q()), "clFinish(tile_local)");
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        uint32_t gpu_nans = 0u;
        if (dma_nan_.is_dmabuf) {
            std::memcpy(&gpu_nans, dma_nan_.host_ptr, sizeof(uint32_t));
        } else {
            check_cl(pReadBuf_(active_q(), dma_nan_.mem, 1u, 0u, sizeof(uint32_t), &gpu_nans, 0u, nullptr, nullptr),
                     "read(tile_nan_count)");
        }

        const size_t Hc        = static_cast<size_t>(cy1_up3 - cy0_up3) * 8u;
        const size_t W_out     = static_cast<size_t>(W_lat) * 8u;
        const size_t u8_bytes  = 3u * Hc * W_out;
        const size_t f32_bytes = 3u * Hc * W_out * 4u;

        strip_rgb_chw_u8.resize(u8_bytes);
        if (dma_rgb_u8_.is_dmabuf) {
            std::memcpy(strip_rgb_chw_u8.data(), dma_rgb_u8_.host_ptr, u8_bytes);
        } else {
            check_cl(pReadBuf_(active_q(), dma_rgb_u8_.mem, 1u, 0u, u8_bytes, strip_rgb_chw_u8.data(), 0u, nullptr, nullptr),
                     "read(tile_u8_chw)");
        }

        if (need_f32) {
            strip_rgb_chw_f32_opt->resize(3u * Hc * W_out);
            if (dma_rgb_f32_.is_dmabuf) {
                std::memcpy(strip_rgb_chw_f32_opt->data(), dma_rgb_f32_.host_ptr, f32_bytes);
            } else {
                check_cl(pReadBuf_(active_q(), dma_rgb_f32_.mem, 1u, 0u, f32_bytes, strip_rgb_chw_f32_opt->data(), 0u, nullptr, nullptr),
                         "read(tile_f32_chw)");
            }
        }
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        tm.nan_count       = gpu_nans;
        tm.gn_sync_calls   = gn_sync_calls_cur_;
        tm.total_ms        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
        tm.gn_sync_wait_ms = gn_sync_wait_ms_cur_;
        tm.pure_gpu_ms     = std::max(1.0, tm.total_ms - tm.gn_sync_wait_ms);
        cur_tm_ = nullptr;
        if (timing) *timing = tm;
        return true;
    }

    void cleanup() {
        std::lock_guard<std::mutex> lk(mu_);
        cleanup_unlocked();
    }

private:
    struct GnWeight         { cl_mem w = nullptr, b = nullptr; };
    struct WinoConvWeight   {
        bool use_f4 = false;
        cl_mem u_h4 = nullptr, u_u4 = nullptr;
        cl_mem u_h4_b = nullptr, u_u4_b = nullptr;
        cl_mem bias = nullptr;
    };
    struct Conv1x1Weight    { cl_mem w_h4 = nullptr, w_u4 = nullptr, bias = nullptr; };
    struct DirectConvWeight { cl_mem w = nullptr, bias = nullptr; };
    struct ResBlockWeight {
        GnWeight norm1, norm2;
        WinoConvWeight conv1, conv2;
        bool has_sc = false;
        Conv1x1Weight sc;
    };

    using fn_clGetPlatformIDs = cl_int(*)(cl_uint, cl_platform_id*, cl_uint*);
    using fn_clGetDeviceIDs   = cl_int(*)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id*, cl_uint*);
    using fn_clGetDeviceInfo  = cl_int(*)(cl_device_id, cl_uint, size_t, void*, size_t*);
    using fn_clCreateContext  = cl_context(*)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
    using fn_clReleaseContext = cl_int(*)(cl_context);
    using fn_clCreateCommandQueue  = cl_command_queue(*)(cl_context, cl_device_id, cl_bitfield, cl_int*);
    using fn_clReleaseCommandQueue = cl_int(*)(cl_command_queue);
    using fn_clCreateBuffer   = cl_mem(*)(cl_context, cl_bitfield, size_t, void*, cl_int*);
    using fn_clCreateImage    = cl_mem(*)(cl_context, cl_bitfield, const cl_image_format*, const cl_image_desc*, void*, cl_int*);
    using fn_clCreateProgramWithSource = cl_program(*)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
    using fn_clBuildProgram   = cl_int(*)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
    using fn_clReleaseProgram = cl_int(*)(cl_program);
    using fn_clGetProgramBuildInfo = cl_int(*)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
    using fn_clCreateKernel   = cl_kernel(*)(cl_program, const char*, cl_int*);
    using fn_clReleaseKernel  = cl_int(*)(cl_kernel);
    using fn_clSetKernelArg   = cl_int(*)(cl_kernel, cl_uint, size_t, const void*);
    using fn_clEnqueueNDRangeKernel = cl_int(*)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*);
    using fn_clEnqueueReadBuffer  = cl_int(*)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*);
    using fn_clEnqueueWriteBuffer = cl_int(*)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*);
    using fn_clEnqueueCopyBuffer  = cl_int(*)(cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event*, cl_event*);
    using fn_clFlush          = cl_int(*)(cl_command_queue);
    using fn_clFinish         = cl_int(*)(cl_command_queue);
    using fn_clReleaseMemObject = cl_int(*)(cl_mem);
    using fn_clGetEventProfilingInfo = cl_int(*)(cl_event, cl_uint, size_t, void*, size_t*);
    using fn_clReleaseEvent   = cl_int(*)(cl_event);
    using fn_clWaitForEvents  = cl_int(*)(cl_uint, const cl_event*);

    mutable std::mutex mu_;
    void* lib_ = nullptr;
    fn_clGetPlatformIDs pGetPlat_ = nullptr;
    fn_clGetDeviceIDs   pGetDev_  = nullptr;
    fn_clGetDeviceInfo  pGetDevInfo_ = nullptr;
    fn_clCreateContext  pCreateCtx_ = nullptr;
    fn_clReleaseContext pRelCtx_ = nullptr;
    fn_clCreateCommandQueue  pCreateQ_ = nullptr;
    fn_clReleaseCommandQueue pRelQ_ = nullptr;
    fn_clCreateBuffer   pCreateBuf_ = nullptr;
    fn_clCreateImage    pCreateImg_ = nullptr;
    fn_clCreateProgramWithSource pCreateProg_ = nullptr;
    fn_clBuildProgram   pBuildProg_ = nullptr;
    fn_clReleaseProgram pRelProg_ = nullptr;
    fn_clGetProgramBuildInfo pGetLog_ = nullptr;
    fn_clCreateKernel   pCreateK_ = nullptr;
    fn_clReleaseKernel  pRelK_ = nullptr;
    fn_clSetKernelArg   pSetArg_  = nullptr;
    fn_clEnqueueNDRangeKernel pEnqK_ = nullptr;
    fn_clEnqueueReadBuffer  pReadBuf_  = nullptr;
    fn_clEnqueueWriteBuffer pWriteBuf_ = nullptr;
    fn_clEnqueueCopyBuffer  pCopyBuf_  = nullptr;
    fn_clFlush          pFlush_   = nullptr;
    fn_clFinish         pFinish_  = nullptr;
    fn_clReleaseMemObject pRelBuf_ = nullptr;
    fn_clGetEventProfilingInfo pProfInfo_ = nullptr;
    fn_clReleaseEvent   pRelEv_   = nullptr;
    fn_clWaitForEvents  pWaitEv_  = nullptr;

    cl_device_id     dev_       = nullptr;
    cl_context       ctx_       = nullptr;
    cl_command_queue q_         = nullptr;
    cl_command_queue q_prof_    = nullptr;
    cl_program       prog_safe_ = nullptr;
    cl_program       prog_fast_ = nullptr;

    std::string dev_name_;
    cl_ulong dev_max_alloc_ = 0u;
    size_t   dev_img2d_max_h_ = 16384u;
    cl_uint  dev_pitch_align_ = 64u;

    cl_command_queue active_q() const { return (cur_tm_ && q_prof_) ? q_prof_ : q_; }

    cl_kernel k_lat_unscale_    = nullptr;
    cl_kernel k_conv_in_        = nullptr;
    cl_kernel k_conv_out_       = nullptr;
    cl_kernel k_conv_out_u8_chw_= nullptr;
    cl_kernel k_gn_part_        = nullptr;
    cl_kernel k_gn_fin_         = nullptr;
    cl_kernel k_gn_apply_       = nullptr;
    cl_kernel k_wino2_in_       = nullptr;
    cl_kernel k_wino2_out_      = nullptr;
    cl_kernel k_wino4_in_       = nullptr;
    cl_kernel k_wino4_in_up2x_  = nullptr;
    cl_kernel k_wino4_out_      = nullptr;
    cl_kernel k_tr_tile_        = nullptr;
    cl_kernel k_attn_init_      = nullptr;
    cl_kernel k_attn_sm_f32_    = nullptr;
    cl_kernel k_attn_sm_f16_    = nullptr;
    cl_kernel k_attn_fin_       = nullptr;

    cl_kernel k_gemm_f32_        = nullptr;
    cl_kernel k_gemm_f32_o32_    = nullptr;
    cl_kernel k_gemm_f32_k128_   = nullptr;
    cl_kernel k_gemm_h16_        = nullptr;
    cl_kernel k_gemm_h16_k128_   = nullptr;
    cl_kernel k_conv1x1_f32_     = nullptr;
    cl_kernel k_conv1x1_h16_     = nullptr;
    cl_kernel k_conv1x1_h16_buf_ = nullptr;
    cl_kernel k_attn_pv_f32_     = nullptr;
    cl_kernel k_attn_pv_h16k8_   = nullptr;

    std::vector<cl_mem> all_weight_mems_;
    DirectConvWeight w_conv_in_{}, w_conv_out_{};
    GnWeight         w_norm_out_{};
    ResBlockWeight   mid_blk1_{}, mid_blk2_{};
    GnWeight         mid_attn_norm_{};
    Conv1x1Weight    mid_attn_q_{}, mid_attn_k_{}, mid_attn_v_{}, mid_attn_proj_{};
    ResBlockWeight   up_blk_[4][3]{};
    WinoConvWeight   up_wino_conv_[4]{};

    cl_mem buf0_       = nullptr;
    cl_mem buf1_       = nullptr;
    cl_mem buf_scr_    = nullptr;
    cl_mem buf_scr_b_  = nullptr;
    cl_mem buf_scr2_   = nullptr;
    cl_mem buf_scr2_b_ = nullptr;
    cl_mem buf_gn_part_  = nullptr;
    cl_mem buf_gn_stats_ = nullptr;

    cl_mem buf_attn_m_      = nullptr;
    cl_mem buf_attn_l_      = nullptr;
    cl_mem buf_attn_alpha_  = nullptr;
    cl_mem buf_attn_active_ = nullptr;

    cl_mem img_attn_q_h4_  = nullptr;
    cl_mem img_attn_q_u4_  = nullptr;
    cl_mem img_attn_v_h4_  = nullptr;
    cl_mem img_attn_v_u4_  = nullptr;
    cl_mem img_attn_kt_h4_ = nullptr;
    cl_mem img_attn_kt_u4_ = nullptr;
    cl_mem img_attn_p_h4_  = nullptr;
    cl_mem img_attn_sp_u4_ = nullptr;

    struct ImgViewKey {
        cl_mem  buf;
        cl_uint dtype;
        size_t  w, h, pitch;
        bool operator==(const ImgViewKey& o) const {
            return buf == o.buf && dtype == o.dtype && w == o.w && h == o.h && pitch == o.pitch;
        }
    };
    std::vector<std::pair<ImgViewKey, cl_mem>> img_view_cache_;
    static constexpr int kGemmH16Mode = 0;
    int  gemm_h16_mode_ = kGemmH16Mode;
    int  gemm_lws_x_    = 16;
    StagePaceFn stage_pace_cb_;

    DmaBufOcl dma_lat_{}, dma_rgb_f32_{}, dma_rgb_u8_{}, dma_gn_stats_{}, dma_nan_{};

    float gn_loc_staging_[64]{};
    float gn_glob_staging_[64]{};
    const uint32_t zero_u32_staging_ = 0u;

    size_t buf0_bytes_ = 0u;
    size_t buf1_bytes_ = 0u;
    size_t buf_scr_bytes_ = 0u;
    int    max_strip_lat_px_ = 16384;
    bool   has_mid_weights_  = true;

    GemmPrecision prec_ = GemmPrecision::FAST_H16_CORE;
    VaeMemMode    mem_mode_ = VaeMemMode::FULL_1K;
    bool   dual_prec_weights_ = false;
    bool   debug_stages_ = false;
    bool   profile_ops_  = false;
    VaeGpuTiming* cur_tm_ = nullptr;
    bool   initialized_ = false;
    double load_weights_ms_ = 0.0;
    size_t weight_bytes_ = 0u;
    size_t workspace_bytes_ = 0u;
    cl_int last_cl_err_ = 0;
    uint32_t gn_sync_calls_cur_ = 0u;
    double   gn_sync_wait_ms_cur_ = 0.0;

    void check_cl(cl_int err, const char* what) {
        if (err != 0) {
            if (last_cl_err_ == 0) last_cl_err_ = err;
            std::fprintf(stderr, "[HF-VAE-OCL] OpenCL error %d in %s\n", err, what);
        }
    }

    void pace_stage(int stage_id, bool is_heavy_stage) {
        if (!stage_pace_cb_ || last_cl_err_ != 0) return;
        if (pFlush_) pFlush_(active_q());
        stage_pace_cb_(stage_id, is_heavy_stage);
    }

    static bool validate_lat_dims(int H_lat, int W_lat, int max_px, const char* fn) {
        if (H_lat <= 0 || W_lat <= 0) {
            std::fprintf(stderr, "[HF-VAE-OCL] %s: non-positive dims H=%d W=%d\n", fn, H_lat, W_lat);
            return false;
        }
        if ((H_lat & 1) != 0 || (W_lat & 1) != 0) {
            std::fprintf(stderr, "[HF-VAE-OCL] %s: odd latent dims not supported H=%d W=%d\n", fn, H_lat, W_lat);
            return false;
        }
        const int64_t px = static_cast<int64_t>(H_lat) * static_cast<int64_t>(W_lat);
        if (px > static_cast<int64_t>(max_px) || px > 16384) {
            std::fprintf(stderr, "[HF-VAE-OCL] %s: H_lat*W_lat=%lld exceeds limit %d\n",
                         fn, static_cast<long long>(px), std::min(max_px, 16384));
            return false;
        }
        return true;
    }

    bool validate_strip_capacity(int H_strip_lat, int W_lat, int cy0_lat, int cy1_lat,
                                 bool need_f32_out, const char* fn) const
    {
        if (cy0_lat < 0 || cy0_lat >= cy1_lat || cy1_lat > H_strip_lat) {
            std::fprintf(stderr, "[HF-VAE-OCL] %s: invalid strip core range [%d, %d) for H_strip_lat=%d\n",
                         fn, cy0_lat, cy1_lat, H_strip_lat);
            return false;
        }
        if ((cy0_lat & 1) != 0 || (cy1_lat & 1) != 0) {
            std::fprintf(stderr, "[HF-VAE-OCL] %s: odd core bounds [%d, %d) not supported\n",
                         fn, cy0_lat, cy1_lat);
            return false;
        }
        const int ky0_u3 = std::max(0, cy0_lat - 7);
        const int ky1_u3 = std::min(H_strip_lat, cy1_lat + 7);
        const int h_u2   = (ky1_u3 - ky0_u3) * 2;
        const int cy0_u2 = (cy0_lat - ky0_u3) * 2;
        const int cy1_u2 = (cy1_lat - ky0_u3) * 2;
        const int ky0_u2 = std::max(0, cy0_u2 - 6);
        const int ky1_u2 = std::min(h_u2, cy1_u2 + 6);
        const int h_u1   = (ky1_u2 - ky0_u2) * 2;
        const int cy0_u1 = (cy0_u2 - ky0_u2) * 2;
        const int cy1_u1 = (cy1_u2 - ky0_u2) * 2;
        const int ky0_u1 = std::max(0, cy0_u1 - 4);
        const int ky1_u1 = std::min(h_u1, cy1_u1 + 4);
        const int h_u0   = (ky1_u1 - ky0_u1) * 2;

        const size_t s3_bytes   = static_cast<size_t>(H_strip_lat) * static_cast<size_t>(W_lat) * 512u * 2u;
        const size_t s2_bytes   = static_cast<size_t>(h_u2) * static_cast<size_t>(W_lat * 2) * 512u * 2u;
        const size_t s1_out     = static_cast<size_t>(h_u1) * static_cast<size_t>(W_lat * 4) * 256u * 2u;
        const size_t q_u0       = static_cast<size_t>(h_u0 / 2) * static_cast<size_t>(W_lat * 8) * 128u * 2u;
        const size_t Hc         = static_cast<size_t>(cy1_lat - cy0_lat) * 8u;
        const size_t W_out      = static_cast<size_t>(W_lat) * 8u;
        const size_t u8_bytes   = 3u * Hc * W_out;
        const size_t f32_bytes  = 3u * Hc * W_out * 4u;

        if ((h_u0 & 7) != 0 ||
            2u * s3_bytes > buf0_bytes_ ||
            s2_bytes > buf1_bytes_ || s2_bytes > buf0_bytes_ ||
            s1_out > buf1_bytes_ || 4u * s1_out > buf0_bytes_ ||
            q_u0 > buf1_bytes_ || 4u * q_u0 > buf0_bytes_ ||
            u8_bytes > dma_rgb_u8_.bytes ||
            (need_f32_out && f32_bytes > dma_rgb_f32_.bytes)) {
            std::fprintf(stderr,
                         "[HF-VAE-OCL] %s: strip capacity exceeded (Hs=%d W=%d core=[%d,%d) s2=%zu s1=%zu q0=%zu)\n",
                         fn, H_strip_lat, W_lat, cy0_lat, cy1_lat, s2_bytes, s1_out, q_u0);
            return false;
        }
        return true;
    }

    bool decode_lat_strip_fused_impl(const void* lat_ptr,
                                     bool lat_is_nhwc_f16,
                                     int H_lat, int W_lat,
                                     int y0_lat, int y1_lat,
                                     int core_y0_lat, int core_y1_lat,
                                     std::vector<float>* strip_rgb_chw_f32_opt,
                                     std::vector<uint8_t>& strip_rgb_chw_u8,
                                     VaeGpuTiming* timing,
                                     const GlobalGnSyncFn& gn_sync_cb,
                                     bool profile_stages)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!initialized_ || !lat_ptr || !has_mid_weights_) return false;
        if (!validate_lat_dims(H_lat, W_lat, 16384, "decode_lat_strip_fused")) return false;
        if (y0_lat < 0 || y0_lat >= y1_lat || y1_lat > H_lat || (y0_lat & 1) != 0 || (y1_lat & 1) != 0) {
            std::fprintf(stderr, "[HF-VAE-OCL] decode_lat_strip_fused: invalid strip [%d,%d) in H_lat=%d\n",
                         y0_lat, y1_lat, H_lat);
            return false;
        }
        const int H_strip_lat = y1_lat - y0_lat;
        if (!validate_lat_dims(H_strip_lat, W_lat, max_strip_lat_px_, "decode_lat_strip_fused(strip)")) return false;
        const bool need_f32 = (strip_rgb_chw_f32_opt != nullptr);
        if (!validate_strip_capacity(H_strip_lat, W_lat, core_y0_lat, core_y1_lat, need_f32, "decode_lat_strip_fused")) {
            return false;
        }

        const size_t lat_elems = static_cast<size_t>(16) * static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat);
        const size_t lat_bytes = lat_elems * (lat_is_nhwc_f16 ? 2u : 4u);
        if (lat_bytes > dma_lat_.bytes) return false;

        if (img_view_cache_.size() > 192u) {
            if (q_ && pFinish_) pFinish_(q_);
            if (q_prof_ && pFinish_) pFinish_(q_prof_);
            for (auto& kv : img_view_cache_) {
                if (kv.second && pRelBuf_) pRelBuf_(kv.second);
            }
            img_view_cache_.clear();
        }

        last_cl_err_ = 0;
        gn_sync_calls_cur_ = 0u;
        gn_sync_wait_ms_cur_ = 0.0;
        VaeGpuTiming tm{};
        tm.load_weights_ms = load_weights_ms_;
        tm.used_dmabuf_io  = dmabuf_io_active();
        cur_tm_ = profile_ops_ ? &tm : nullptr;

        const auto t_all0 = std::chrono::steady_clock::now();
        auto sync_stage = [&](double& field, std::chrono::steady_clock::time_point& ts) {
            if (profile_stages || debug_stages_) check_cl(pFinish_(active_q()), "clFinish(fused_stage)");
            const auto now = std::chrono::steady_clock::now();
            field = std::chrono::duration<double, std::milli>(now - ts).count();
            ts = now;
        };

        cl_command_queue q_cur = active_q();
        if (dma_lat_.is_dmabuf) {
            std::memcpy(dma_lat_.host_ptr, lat_ptr, lat_bytes);
        } else {
            check_cl(pWriteBuf_(q_cur, dma_lat_.mem, 1u, 0u, lat_bytes, lat_ptr, 0u, nullptr, nullptr),
                     "write(lat_fused)");
        }
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        auto ts = std::chrono::steady_clock::now();
        if (lat_is_nhwc_f16) {
            run_conv_in(dma_lat_.mem, w_conv_in_, buf0_, H_lat, W_lat);
        } else {
            run_lat_unscale(dma_lat_.mem, buf_scr_, H_lat, W_lat);
            run_conv_in(buf_scr_, w_conv_in_, buf0_, H_lat, W_lat);
        }

        if (pFlush_ && !profile_stages && !debug_stages_) pFlush_(q_cur);
        sync_stage(tm.conv_in_ms, ts);

        const bool h16_mid_blk = (prec_ == GemmPrecision::FAST_H16_CORE);
        const size_t mid_sz = static_cast<size_t>(H_lat) * static_cast<size_t>(W_lat) * 512u * 2u;
        run_resblock_pool(buf0_, 0u, buf0_, mid_sz, nullptr, 0u, buf0_, 0u,
                          mid_blk1_, H_lat, W_lat, 512, 512, 0, H_lat, nullptr, nullptr, h16_mid_blk);
        sync_stage(tm.mid_blk1_ms, ts);
        pace_stage(1, true);

        const int mid_y0  = std::max(0, y0_lat - 2);
        const int mid_y1  = std::min(H_lat, y1_lat + 2);
        const int H_mid   = mid_y1 - mid_y0;
        const int g_cy0   = y0_lat + core_y0_lat;
        const int g_cy1   = y0_lat + core_y1_lat;
        const int mid_cy0 = g_cy0 - mid_y0;
        const int mid_cy1 = g_cy1 - mid_y0;

        run_mid_attn_range(H_lat, W_lat, mid_y0, mid_y1);
        sync_stage(tm.mid_attn_ms, ts);
        pace_stage(2, true);

        const GlobalGnSyncFn* cb_ptr = gn_sync_cb ? &gn_sync_cb : nullptr;
        const size_t mid_in_off = static_cast<size_t>(mid_y0) * static_cast<size_t>(W_lat) * 512u * 2u;
        const size_t mid_h_off  = 16u * 1024u * 1024u;
        run_resblock_pool(buf0_, mid_in_off, buf0_, mid_h_off, nullptr, 0u, buf1_, 0u,
                          mid_blk2_, H_mid, W_lat, 512, 512, mid_cy0, mid_cy1, cb_ptr, nullptr, h16_mid_blk);
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        const size_t trim_top_b = static_cast<size_t>(y0_lat - mid_y0) * static_cast<size_t>(W_lat) * 512u * 2u;
        const size_t strip_b    = static_cast<size_t>(H_strip_lat) * static_cast<size_t>(W_lat) * 512u * 2u;
        copy_b(buf1_, buf0_, trim_top_b, 0u, strip_b, nullptr);
        sync_stage(tm.mid_blk2_ms, ts);
        pace_stage(3, true);
        tm.mid_total_ms = tm.conv_in_ms + tm.mid_blk1_ms + tm.mid_attn_ms + tm.mid_blk2_ms;

        const VaeOutputLayout out_layout = need_f32 ? VaeOutputLayout::F32_CHW_AND_U8_CHW
                                                    : VaeOutputLayout::U8_CHW_ONLY;
        if (!run_up3_to_out_pipeline(H_strip_lat, W_lat, core_y0_lat, core_y1_lat,
                                     cb_ptr, nullptr, profile_stages, tm, out_layout)) {
            cur_tm_ = nullptr;
            return false;
        }

        check_cl(pFinish_(active_q()), "clFinish(fused_strip)");
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        uint32_t gpu_nans = 0u;
        if (dma_nan_.is_dmabuf) {
            std::memcpy(&gpu_nans, dma_nan_.host_ptr, sizeof(uint32_t));
        } else {
            check_cl(pReadBuf_(active_q(), dma_nan_.mem, 1u, 0u, sizeof(uint32_t), &gpu_nans, 0u, nullptr, nullptr),
                     "read(gpu_nan_count)");
        }

        const size_t Hc        = static_cast<size_t>(core_y1_lat - core_y0_lat) * 8u;
        const size_t W_out     = static_cast<size_t>(W_lat) * 8u;
        const size_t u8_bytes  = 3u * Hc * W_out;
        const size_t f32_bytes = 3u * Hc * W_out * 4u;

        strip_rgb_chw_u8.resize(u8_bytes);
        if (dma_rgb_u8_.is_dmabuf) {
            std::memcpy(strip_rgb_chw_u8.data(), dma_rgb_u8_.host_ptr, u8_bytes);
        } else {
            check_cl(pReadBuf_(active_q(), dma_rgb_u8_.mem, 1u, 0u, u8_bytes, strip_rgb_chw_u8.data(), 0u, nullptr, nullptr),
                     "read(strip_u8_chw)");
        }

        if (need_f32) {
            strip_rgb_chw_f32_opt->resize(3u * Hc * W_out);
            if (dma_rgb_f32_.is_dmabuf) {
                std::memcpy(strip_rgb_chw_f32_opt->data(), dma_rgb_f32_.host_ptr, f32_bytes);
            } else {
                check_cl(pReadBuf_(active_q(), dma_rgb_f32_.mem, 1u, 0u, f32_bytes, strip_rgb_chw_f32_opt->data(), 0u, nullptr, nullptr),
                         "read(strip_f32_chw)");
            }
        }
        if (last_cl_err_ != 0) { cur_tm_ = nullptr; return false; }

        tm.nan_count       = gpu_nans;
        tm.gn_sync_calls   = gn_sync_calls_cur_;
        tm.total_ms        = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all0).count();
        tm.gn_sync_wait_ms = gn_sync_wait_ms_cur_;
        tm.pure_gpu_ms     = std::max(1.0, tm.total_ms - tm.gn_sync_wait_ms);
        cur_tm_ = nullptr;
        if (timing) *timing = tm;
        return true;
    }

    void cleanup_unlocked() {
        auto rel_k = [&](cl_kernel& k) { if (k && pRelK_) { pRelK_(k); } k = nullptr; };
        auto rel_p = [&](cl_program& p) { if (p && pRelProg_) { pRelProg_(p); } p = nullptr; };
        auto rel_q = [&](cl_command_queue& cq) {
            if (cq) {
                if (pFinish_) pFinish_(cq);
                if (pRelQ_) pRelQ_(cq);
            }
            cq = nullptr;
        };
        auto rel_m = [&](cl_mem& m) { if (m && pRelBuf_) { pRelBuf_(m); } m = nullptr; };
        auto rel_dma = [&](DmaBufOcl& d) {
            if (d.mem && pRelBuf_) { pRelBuf_(d.mem); d.mem = nullptr; }
            if (d.host_ptr && d.host_ptr != MAP_FAILED) { munmap(d.host_ptr, d.bytes); d.host_ptr = nullptr; }
            if (d.buf_fd >= 0) { close(d.buf_fd); d.buf_fd = -1; }
            if (d.heap_fd >= 0) { close(d.heap_fd); d.heap_fd = -1; }
            d.bytes = 0u; d.is_dmabuf = false;
        };

        if (q_ && pFinish_) pFinish_(q_);
        if (q_prof_ && pFinish_) pFinish_(q_prof_);

        rel_k(k_lat_unscale_); rel_k(k_conv_in_); rel_k(k_conv_out_); rel_k(k_conv_out_u8_chw_);
        rel_k(k_gn_part_); rel_k(k_gn_fin_); rel_k(k_gn_apply_);
        rel_k(k_wino2_in_); rel_k(k_wino2_out_); rel_k(k_wino4_in_); rel_k(k_wino4_in_up2x_);
        rel_k(k_wino4_out_); rel_k(k_tr_tile_); rel_k(k_attn_init_);
        rel_k(k_attn_sm_f32_); rel_k(k_attn_sm_f16_); rel_k(k_attn_fin_);
        rel_k(k_gemm_f32_); rel_k(k_gemm_f32_o32_); rel_k(k_gemm_f32_k128_);
        rel_k(k_gemm_h16_); rel_k(k_gemm_h16_k128_);
        rel_k(k_conv1x1_f32_); rel_k(k_conv1x1_h16_); rel_k(k_conv1x1_h16_buf_);
        rel_k(k_attn_pv_f32_); rel_k(k_attn_pv_h16k8_);

        rel_p(prog_safe_);
        rel_p(prog_fast_);

        rel_q(q_prof_);
        rel_q(q_);

        for (auto& kv : img_view_cache_) { if (kv.second && pRelBuf_) pRelBuf_(kv.second); }
        img_view_cache_.clear();
        rel_m(img_attn_q_h4_); rel_m(img_attn_q_u4_); rel_m(img_attn_v_h4_); rel_m(img_attn_v_u4_);
        rel_m(img_attn_kt_h4_); rel_m(img_attn_kt_u4_); rel_m(img_attn_p_h4_); rel_m(img_attn_sp_u4_);

        for (cl_mem m : all_weight_mems_) { if (m && pRelBuf_) pRelBuf_(m); }
        all_weight_mems_.clear();
        w_conv_in_ = {}; w_conv_out_ = {}; w_norm_out_ = {};
        mid_blk1_ = {}; mid_blk2_ = {}; mid_attn_norm_ = {};
        mid_attn_q_ = {}; mid_attn_k_ = {}; mid_attn_v_ = {}; mid_attn_proj_ = {};
        for (int i = 0; i < 4; ++i) {
            up_wino_conv_[i] = {};
            for (int j = 0; j < 3; ++j) up_blk_[i][j] = {};
        }

        rel_m(buf0_); rel_m(buf1_);
        rel_m(buf_scr_); rel_m(buf_scr_b_); rel_m(buf_scr2_); rel_m(buf_scr2_b_);
        rel_m(buf_gn_part_);
        buf_gn_stats_ = nullptr;
        rel_m(buf_attn_m_); rel_m(buf_attn_l_); rel_m(buf_attn_alpha_); rel_m(buf_attn_active_);
        rel_dma(dma_lat_); rel_dma(dma_rgb_f32_); rel_dma(dma_rgb_u8_);
        rel_dma(dma_gn_stats_); rel_dma(dma_nan_);

        if (ctx_ && pRelCtx_) { pRelCtx_(ctx_); }
        ctx_ = nullptr;
        dev_ = nullptr;

        if (lib_) {
            dlclose(lib_);
            lib_ = nullptr;
        }
        pGetPlat_ = nullptr; pGetDev_ = nullptr; pGetDevInfo_ = nullptr;
        pCreateCtx_ = nullptr; pRelCtx_ = nullptr;
        pCreateQ_ = nullptr; pRelQ_ = nullptr;
        pCreateBuf_ = nullptr; pCreateImg_ = nullptr;
        pCreateProg_ = nullptr; pBuildProg_ = nullptr; pRelProg_ = nullptr; pGetLog_ = nullptr;
        pCreateK_ = nullptr; pRelK_ = nullptr;
        pSetArg_ = nullptr; pEnqK_ = nullptr;
        pReadBuf_ = nullptr; pWriteBuf_ = nullptr; pCopyBuf_ = nullptr;
        pFlush_ = nullptr; pFinish_ = nullptr; pRelBuf_ = nullptr;
        pProfInfo_ = nullptr; pRelEv_ = nullptr; pWaitEv_ = nullptr;

        buf0_bytes_ = 0u; buf1_bytes_ = 0u; buf_scr_bytes_ = 0u;
        weight_bytes_ = 0u; workspace_bytes_ = 0u;
        initialized_ = false;
        has_mid_weights_ = false;
        cur_tm_ = nullptr;
        last_cl_err_ = 0;
    }

    bool load_opencl(std::string* err_out) {
        lib_ = dlopen("/vendor/lib64/libOpenCL.so", RTLD_NOW);
        if (!lib_) lib_ = dlopen("/system/vendor/lib64/libOpenCL.so", RTLD_NOW);
        if (!lib_) { if (err_out) *err_out = std::string("dlopen libOpenCL.so failed: ") + (dlerror() ? dlerror() : "unknown"); return false; }

        pGetPlat_    = (fn_clGetPlatformIDs)dlsym(lib_, "clGetPlatformIDs");
        pGetDev_     = (fn_clGetDeviceIDs)dlsym(lib_, "clGetDeviceIDs");
        pGetDevInfo_ = (fn_clGetDeviceInfo)dlsym(lib_, "clGetDeviceInfo");
        pCreateCtx_  = (fn_clCreateContext)dlsym(lib_, "clCreateContext");
        pRelCtx_     = (fn_clReleaseContext)dlsym(lib_, "clReleaseContext");
        pCreateQ_    = (fn_clCreateCommandQueue)dlsym(lib_, "clCreateCommandQueue");
        pRelQ_       = (fn_clReleaseCommandQueue)dlsym(lib_, "clReleaseCommandQueue");
        pCreateBuf_  = (fn_clCreateBuffer)dlsym(lib_, "clCreateBuffer");
        pCreateImg_  = (fn_clCreateImage)dlsym(lib_, "clCreateImage");
        pCreateProg_ = (fn_clCreateProgramWithSource)dlsym(lib_, "clCreateProgramWithSource");
        pBuildProg_  = (fn_clBuildProgram)dlsym(lib_, "clBuildProgram");
        pRelProg_    = (fn_clReleaseProgram)dlsym(lib_, "clReleaseProgram");
        pGetLog_     = (fn_clGetProgramBuildInfo)dlsym(lib_, "clGetProgramBuildInfo");
        pCreateK_    = (fn_clCreateKernel)dlsym(lib_, "clCreateKernel");
        pRelK_       = (fn_clReleaseKernel)dlsym(lib_, "clReleaseKernel");
        pSetArg_     = (fn_clSetKernelArg)dlsym(lib_, "clSetKernelArg");
        pEnqK_       = (fn_clEnqueueNDRangeKernel)dlsym(lib_, "clEnqueueNDRangeKernel");
        pReadBuf_    = (fn_clEnqueueReadBuffer)dlsym(lib_, "clEnqueueReadBuffer");
        pWriteBuf_   = (fn_clEnqueueWriteBuffer)dlsym(lib_, "clEnqueueWriteBuffer");
        pCopyBuf_    = (fn_clEnqueueCopyBuffer)dlsym(lib_, "clEnqueueCopyBuffer");
        pFlush_      = (fn_clFlush)dlsym(lib_, "clFlush");
        pFinish_     = (fn_clFinish)dlsym(lib_, "clFinish");
        pRelBuf_     = (fn_clReleaseMemObject)dlsym(lib_, "clReleaseMemObject");
        pProfInfo_   = (fn_clGetEventProfilingInfo)dlsym(lib_, "clGetEventProfilingInfo");
        pRelEv_      = (fn_clReleaseEvent)dlsym(lib_, "clReleaseEvent");
        pWaitEv_     = (fn_clWaitForEvents)dlsym(lib_, "clWaitForEvents");

        if (!pGetPlat_ || !pGetDev_ || !pCreateCtx_ || !pCreateQ_ || !pCreateBuf_ || !pCreateImg_ ||
            !pCreateProg_ || !pBuildProg_ || !pCreateK_ || !pSetArg_ || !pEnqK_ ||
            !pReadBuf_ || !pWriteBuf_ || !pCopyBuf_ || !pFinish_ || !pRelBuf_) {
            if (err_out) *err_out = "Missing mandatory OpenCL symbols in libOpenCL.so";
            return false;
        }

        cl_platform_id plat = nullptr; cl_uint np = 0u;
        if (pGetPlat_(1u, &plat, &np) != 0 || np == 0u) return false;
        cl_uint nd = 0u;
        if (pGetDev_(plat, kCL_DEVICE_TYPE_GPU, 1u, &dev_, &nd) != 0 || nd == 0u) return false;

        if (pGetDevInfo_) {
            char name_buf[256] = {};
            if (pGetDevInfo_(dev_, kCL_DEVICE_NAME, sizeof(name_buf) - 1u, name_buf, nullptr) == 0) {
                dev_name_ = name_buf;
            }
            pGetDevInfo_(dev_, kCL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(dev_max_alloc_), &dev_max_alloc_, nullptr);
            pGetDevInfo_(dev_, kCL_DEVICE_IMAGE2D_MAX_HEIGHT, sizeof(dev_img2d_max_h_), &dev_img2d_max_h_, nullptr);
            pGetDevInfo_(dev_, kCL_DEVICE_IMAGE_PITCH_ALIGN,  sizeof(dev_pitch_align_), &dev_pitch_align_, nullptr);
        }

        cl_int err = 0;
        intptr_t props[] = { kCL_CONTEXT_PERF_HINT_QCOM, kCL_PERF_HINT_HIGH_QCOM, 0 };
        ctx_ = pCreateCtx_(props, 1u, &dev_, nullptr, nullptr, &err);
        if (!ctx_) ctx_ = pCreateCtx_(nullptr, 1u, &dev_, nullptr, nullptr, &err);
        if (!ctx_) return false;
        q_      = pCreateQ_(ctx_, dev_, 0u, &err);
        q_prof_ = pCreateQ_(ctx_, dev_, kCL_QUEUE_PROFILING_ENABLE, &err);
        return q_ != nullptr;
    }

    bool build_one_prog(const char* src, const char* opts, cl_program& out_p, std::string* err_out) {
        cl_int err = 0;
        const size_t len = std::strlen(src);
        out_p = pCreateProg_(ctx_, 1u, &src, &len, &err);
        if (!out_p || err != 0) return false;
        err = pBuildProg_(out_p, 1u, &dev_, opts, nullptr, nullptr);
        if (err != 0) {
            char log[16384] = {};
            if (pGetLog_) pGetLog_(out_p, dev_, kCL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
            if (err_out) *err_out = std::string("OpenCL build failed: ") + log;
            return false;
        }
        return true;
    }

    bool build_kernels(std::string* err_out) {
        if (!build_one_prog(kVaeSafeSrc, "-cl-std=CL3.0 -cl-mad-enable", prog_safe_, err_out)) return false;
        if (!build_one_prog(kVaeFastGemmSrc, "-cl-std=CL3.0 -cl-mad-enable -cl-fast-relaxed-math -cl-no-signed-zeros", prog_fast_, err_out)) return false;

        auto mk = [&](cl_program p, const char* name) -> cl_kernel {
            cl_int ke = 0;
            cl_kernel k = pCreateK_(p, name, &ke);
            if (!k || ke != 0) { if (err_out) *err_out = std::string("clCreateKernel failed: ") + name; }
            return k;
        };
        k_lat_unscale_    = mk(prog_safe_, "lat_unscale_nchw_to_nhwc_f16");
        k_conv_in_        = mk(prog_safe_, "conv3x3_in_16to512");
        k_conv_out_       = mk(prog_safe_, "fused_gn32_silu_conv3x3_out_128to3_coal_40gpr");
        k_conv_out_u8_chw_= mk(prog_safe_, "fused_gn32_silu_conv3x3_out_128to3_u8_chw_40gpr");
        k_gn_part_        = mk(prog_safe_, "gn32_stats_part_coal");
        k_gn_fin_         = mk(prog_safe_, "gn32_stats_finalize");
        k_gn_apply_       = mk(prog_safe_, "gn32_apply_nhwc_40gpr");
        k_wino2_in_       = mk(prog_safe_, "wino2x2_in_gn_silu_40gpr");
        k_wino2_out_      = mk(prog_safe_, "fused_wino2x2_out_bias_res_40gpr");
        k_wino4_in_       = mk(prog_safe_, "wino4x4_in_gn_silu_40gpr");
        k_wino4_in_up2x_  = mk(prog_safe_, "wino4x4_in_upsample2x_40gpr");
        k_wino4_out_      = mk(prog_safe_, "fused_wino4x4_out_bias_res_40gpr");
        k_tr_tile_        = mk(prog_safe_, "transpose_f16_tile");
        k_attn_init_      = mk(prog_safe_, "attn_init_state");
        k_attn_sm_f32_    = mk(prog_safe_, "attn_online_softmax_f32_in");
        k_attn_sm_f16_    = mk(prog_safe_, "attn_online_softmax_f16_inplace");
        k_attn_fin_       = mk(prog_safe_, "attn_finalize_o");

        k_gemm_f32_       = mk(prog_fast_, "gemm_f32_plain_6x4");
        k_gemm_f32_o32_   = mk(prog_fast_, "gemm_f32_out_f32_6x4");
        k_gemm_f32_k128_  = mk(prog_fast_, "gemm_f32_k128_6x4");
        k_gemm_h16_       = mk(prog_fast_, "gemm_h16_plain_6x8");
        k_gemm_h16_k128_  = mk(prog_fast_, "gemm_h16_k128_6x8");
        k_conv1x1_f32_    = mk(prog_fast_, "conv1x1_bias_res_f32");
        k_conv1x1_h16_    = mk(prog_fast_, "conv1x1_bias_res_h16");
        k_conv1x1_h16_buf_= mk(prog_fast_, "conv1x1_bias_res_h16_buf");
        k_attn_pv_f32_    = mk(prog_fast_, "attn_pv_accum_f32acc_6x4");
        k_attn_pv_h16k8_  = mk(prog_fast_, "attn_pv_accum_h16_k4_6x8");

        gemm_h16_mode_ = kGemmH16Mode;
        if (const char* el = std::getenv("HF_VAE_LWS_X")) gemm_lws_x_ = std::atoi(el);

        return k_lat_unscale_ && k_conv_in_ && k_conv_out_ && k_conv_out_u8_chw_ && k_gn_part_ && k_gn_fin_ &&
               k_gn_apply_ && k_wino2_in_ && k_wino2_out_ && k_wino4_in_ && k_wino4_in_up2x_ &&
               k_wino4_out_ && k_tr_tile_ && k_attn_init_ && k_attn_sm_f32_ && k_attn_sm_f16_ && k_attn_fin_ &&
               k_gemm_f32_ && k_gemm_f32_o32_ && k_gemm_f32_k128_ && k_gemm_h16_ && k_gemm_h16_k128_ &&
               k_conv1x1_f32_ && k_conv1x1_h16_ && k_conv1x1_h16_buf_ &&
               k_attn_pv_f32_ && k_attn_pv_h16k8_;
    }

    cl_mem make_ro_buf(const void* data, size_t bytes) {
        cl_int err = 0;
        cl_mem m = pCreateBuf_(ctx_, kCL_MEM_READ_ONLY | kCL_MEM_COPY_HOST_PTR, bytes, const_cast<void*>(data), &err);
        if (m && err == 0) { all_weight_mems_.push_back(m); weight_bytes_ += bytes; return m; }
        return nullptr;
    }

    cl_mem make_ro_img2d(cl_uint dtype, size_t width, size_t height, const void* data, size_t bytes) {
        cl_int err = 0;
        cl_image_format fmt{ kCL_RGBA, dtype };
        cl_image_desc desc{};
        desc.image_type = kCL_MEM_OBJECT_IMAGE2D; desc.image_width = width; desc.image_height = height;
        cl_mem m = pCreateImg_(ctx_, kCL_MEM_READ_ONLY | kCL_MEM_COPY_HOST_PTR, &fmt, &desc, const_cast<void*>(data), &err);
        if (m && err == 0) { all_weight_mems_.push_back(m); weight_bytes_ += bytes; return m; }
        return nullptr;
    }

    cl_mem make_img2d_view(cl_mem buf, cl_uint dtype, size_t width, size_t height, size_t row_pitch) {
        cl_int err = 0;
        cl_image_format fmt{ kCL_RGBA, dtype };
        cl_image_desc desc{};
        desc.image_type = kCL_MEM_OBJECT_IMAGE2D; desc.image_width = width;
        desc.image_height = height; desc.image_row_pitch = row_pitch; desc.buffer = buf;
        cl_mem m = pCreateImg_(ctx_, kCL_MEM_READ_ONLY, &fmt, &desc, nullptr, &err);
        if (!m || err != 0) {
            check_cl(err != 0 ? err : -1, "make_img2d_view");
            std::fprintf(stderr, "[HF-VAE-OCL] make_img2d_view failed w=%zu h=%zu pitch=%zu err=%d\n", width, height, row_pitch, err);
            return nullptr;
        }
        return m;
    }

    cl_mem get_cached_img2d_view(cl_mem buf, cl_uint dtype, size_t width, size_t height, size_t row_pitch) {
        const ImgViewKey key{buf, dtype, width, height, row_pitch};
        for (const auto& kv : img_view_cache_) {
            if (kv.first == key) return kv.second;
        }
        cl_mem m = make_img2d_view(buf, dtype, width, height, row_pitch);
        if (m) img_view_cache_.emplace_back(key, m);
        return m;
    }

    bool alloc_dmabuf_or_fallback(DmaBufOcl& d, size_t bytes) {
        d.bytes = (bytes + 4095u) & ~static_cast<size_t>(4095u);
        int hfd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
        if (hfd < 0) hfd = open("/dev/dma_heap/qcom,system", O_RDONLY | O_CLOEXEC);
        if (hfd >= 0) {
            dma_heap_allocation_data req{}; req.len = d.bytes; req.fd_flags = O_RDWR | O_CLOEXEC;
            if (ioctl(hfd, HF_DMA_HEAP_IOCTL_ALLOC, &req) == 0) {
                void* p = mmap(nullptr, d.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, static_cast<int>(req.fd), 0);
                if (p != MAP_FAILED) {
                    cl_mem_ion_host_ptr ion{};
                    ion.ext_host_ptr.allocation_type = kCL_MEM_ION_HOST_PTR_QCOM;
                    ion.ext_host_ptr.host_cache_policy = kCL_MEM_HOST_IOCOHERENT_QCOM;
                    ion.ion_filedesc = static_cast<int>(req.fd);
                    ion.ion_hostptr = p;
                    cl_int err = 0;
                    cl_mem m = pCreateBuf_(ctx_, kCL_MEM_READ_WRITE | kCL_MEM_USE_HOST_PTR | kCL_MEM_EXT_HOST_PTR_QCOM, d.bytes, &ion, &err);
                    if (m && err == 0) {
                        d.heap_fd = hfd; d.buf_fd = static_cast<int>(req.fd);
                        d.host_ptr = p; d.mem = m; d.is_dmabuf = true;
                        workspace_bytes_ += d.bytes;
                        return true;
                    }
                    munmap(p, d.bytes);
                }
                close(static_cast<int>(req.fd));
            }
            close(hfd);
        }
        cl_int err = 0;
        d.mem = pCreateBuf_(ctx_, kCL_MEM_READ_WRITE, d.bytes, nullptr, &err);
        d.is_dmabuf = false;
        if (d.mem && err == 0) { workspace_bytes_ += d.bytes; return true; }
        return false;
    }

    bool load_gn(const MiniSafetensors& st, const std::string& pfx, GnWeight& out) {
        std::vector<float> w, b;
        if (!st.read_f32(pfx + ".weight", w) || !st.read_f32(pfx + ".bias", b)) return false;
        out.w = make_ro_buf(w.data(), w.size() * 4u);
        out.b = make_ro_buf(b.data(), b.size() * 4u);
        return out.w && out.b;
    }

    bool load_wino_conv(const MiniSafetensors& st, const std::string& pfx, WinoConvWeight& out,
                        bool use_f4, bool need_h4, bool need_u4)
    {
        std::vector<float> w, b; std::vector<int64_t> sh;
        if (!st.read_f32(pfx + ".weight", w, &sh) || !st.read_f32(pfx + ".bias", b) || sh.size() != 4u) return false;
        const int Co = static_cast<int>(sh[0]), Ci = static_cast<int>(sh[1]);
        out.use_f4 = use_f4;
        if (!use_f4) {
            std::vector<uint16_t> U(static_cast<size_t>(16) * Ci * Co);
            for (int co = 0; co < Co; ++co) {
                for (int ci = 0; ci < Ci; ++ci) {
                    const float* g = w.data() + ((static_cast<size_t>(co) * Ci + ci) * 9u);
                    const float g00=g[0], g01=g[1], g02=g[2], g10=g[3], g11=g[4], g12=g[5], g20=g[6], g21=g[7], g22=g[8];
                    const float t00=g00, t01=g01, t02=g02;
                    const float t10=0.5f*(g00+g10+g20), t11=0.5f*(g01+g11+g21), t12=0.5f*(g02+g12+g22);
                    const float t20=0.5f*(g00-g10+g20), t21=0.5f*(g01-g11+g21), t22=0.5f*(g02-g12+g22);
                    const float t30=g20, t31=g21, t32=g22;
                    const float u[16] = {
                        t00, 0.5f*(t00+t01+t02), 0.5f*(t00-t01+t02), t02,
                        t10, 0.5f*(t10+t11+t12), 0.5f*(t10-t11+t12), t12,
                        t20, 0.5f*(t20+t21+t22), 0.5f*(t20-t21+t22), t22,
                        t30, 0.5f*(t30+t31+t32), 0.5f*(t30-t31+t32), t32,
                    };
                    for (int p = 0; p < 16; ++p) U[(static_cast<size_t>(p) * Ci + ci) * Co + co] = f32_to_f16(u[p]);
                }
            }
            const size_t nb = U.size() * 2u;
            if (need_h4) out.u_h4 = make_ro_img2d(kCL_HALF_FLOAT,     static_cast<size_t>(Co/4), static_cast<size_t>(16*Ci), U.data(), nb);
            if (need_u4) out.u_u4 = make_ro_img2d(kCL_UNSIGNED_INT32, static_cast<size_t>(Co/8), static_cast<size_t>(16*Ci), U.data(), nb);
            out.bias = make_ro_buf(b.data(), b.size() * 4u);
            return (!need_h4 || out.u_h4) && (!need_u4 || out.u_u4) && out.bias;
        }
        static constexpr float kG4[6][3] = {
            { 1.000000000f,  0.000000000f,  0.000000000f},
            {-0.780398973f, -0.520265982f, -0.346843988f},
            {-0.780398973f,  0.520265982f, -0.346843988f},
            { 0.346843988f,  0.520265982f,  0.780398973f},
            { 0.346843988f, -0.520265982f,  0.780398973f},
            { 0.000000000f,  0.000000000f,  1.000000000f},
        };
        std::vector<uint16_t> Ua(static_cast<size_t>(18) * Ci * Co);
        std::vector<uint16_t> Ub(static_cast<size_t>(18) * Ci * Co);
        for (int co = 0; co < Co; ++co) {
            for (int ci = 0; ci < Ci; ++ci) {
                const float* g = w.data() + ((static_cast<size_t>(co) * Ci + ci) * 9u);
                float t[6][3];
                for (int r = 0; r < 6; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        t[r][c] = kG4[r][0]*g[0*3+c] + kG4[r][1]*g[1*3+c] + kG4[r][2]*g[2*3+c];
                    }
                }
                for (int r = 0; r < 6; ++r) {
                    for (int c = 0; c < 6; ++c) {
                        const float val = t[r][0]*kG4[c][0] + t[r][1]*kG4[c][1] + t[r][2]*kG4[c][2];
                        if (r < 3) Ua[(static_cast<size_t>(r*6 + c) * Ci + ci) * Co + co] = f32_to_f16(val);
                        else       Ub[(static_cast<size_t>((r-3)*6 + c) * Ci + ci) * Co + co] = f32_to_f16(val);
                    }
                }
            }
        }
        const size_t nb = Ua.size() * 2u;
        if (need_h4) {
            out.u_h4   = make_ro_img2d(kCL_HALF_FLOAT, static_cast<size_t>(Co/4), static_cast<size_t>(18*Ci), Ua.data(), nb);
            out.u_h4_b = make_ro_img2d(kCL_HALF_FLOAT, static_cast<size_t>(Co/4), static_cast<size_t>(18*Ci), Ub.data(), nb);
        }
        if (need_u4) {
            out.u_u4   = make_ro_img2d(kCL_UNSIGNED_INT32, static_cast<size_t>(Co/8), static_cast<size_t>(18*Ci), Ua.data(), nb);
            out.u_u4_b = make_ro_img2d(kCL_UNSIGNED_INT32, static_cast<size_t>(Co/8), static_cast<size_t>(18*Ci), Ub.data(), nb);
        }
        out.bias = make_ro_buf(b.data(), b.size() * 4u);
        return (!need_h4 || (out.u_h4 && out.u_h4_b)) && (!need_u4 || (out.u_u4 && out.u_u4_b)) && out.bias;
    }

    bool load_conv1x1(const MiniSafetensors& st, const std::string& pfx, Conv1x1Weight& out,
                      bool need_h4, bool need_u4, float pre_scale = 1.0f)
    {
        std::vector<float> w, b; std::vector<int64_t> sh;
        if (!st.read_f32(pfx + ".weight", w, &sh) || !st.read_f32(pfx + ".bias", b) || sh.size() < 2u) return false;
        const int Co = static_cast<int>(sh[0]), Ci = static_cast<int>(sh[1]);
        std::vector<uint16_t> wt(static_cast<size_t>(Ci) * Co);
        for (int co = 0; co < Co; ++co) {
            b[static_cast<size_t>(co)] *= pre_scale;
            for (int ci = 0; ci < Ci; ++ci) wt[static_cast<size_t>(ci) * Co + co] = f32_to_f16(w[static_cast<size_t>(co) * Ci + ci] * pre_scale);
        }
        const size_t nb = wt.size() * 2u;
        if (need_h4) out.w_h4 = make_ro_img2d(kCL_HALF_FLOAT,     static_cast<size_t>(Co/4), static_cast<size_t>(Ci), wt.data(), nb);
        if (need_u4) out.w_u4 = make_ro_img2d(kCL_UNSIGNED_INT32, static_cast<size_t>(Co/8), static_cast<size_t>(Ci), wt.data(), nb);
        out.bias = make_ro_buf(b.data(), b.size() * 4u);
        return (!need_h4 || out.w_h4) && (!need_u4 || out.w_u4) && out.bias;
    }

    bool load_direct_conv(const MiniSafetensors& st, const std::string& pfx, DirectConvWeight& out) {
        std::vector<float> w, b; std::vector<int64_t> sh;
        if (!st.read_f32(pfx + ".weight", w, &sh) || !st.read_f32(pfx + ".bias", b) || sh.size() != 4u) return false;
        const int Co = static_cast<int>(sh[0]), Ci = static_cast<int>(sh[1]);
        std::vector<uint16_t> wp(static_cast<size_t>(Co) * 9u * Ci);
        for (int co = 0; co < Co; ++co)
            for (int tap = 0; tap < 9; ++tap)
                for (int ci = 0; ci < Ci; ++ci)
                    wp[(static_cast<size_t>(co) * 9u + tap) * Ci + ci] = f32_to_f16(w[(static_cast<size_t>(co) * Ci + ci) * 9u + tap]);
        out.w    = make_ro_buf(wp.data(), wp.size() * 2u);
        out.bias = make_ro_buf(b.data(), b.size() * 4u);
        return out.w && out.bias;
    }

    bool load_resblock(const MiniSafetensors& st, const std::string& pfx, ResBlockWeight& out,
                       bool use_f4, bool need_h4, bool need_u4)
    {
        if (!load_gn(st, pfx + ".norm1", out.norm1)) return false;
        if (!load_wino_conv(st, pfx + ".conv1", out.conv1, use_f4, need_h4, need_u4)) return false;
        if (!load_gn(st, pfx + ".norm2", out.norm2)) return false;
        if (!load_wino_conv(st, pfx + ".conv2", out.conv2, use_f4, need_h4, need_u4)) return false;
        out.has_sc = st.has(pfx + ".nin_shortcut.weight");
        if (out.has_sc && !load_conv1x1(st, pfx + ".nin_shortcut", out.sc, need_h4, need_u4)) return false;
        return true;
    }

    bool load_weights_from_safetensors(const std::string& path, std::string* err_out) {
        MiniSafetensors st;
        if (!st.open(path, err_out)) return false;

        has_mid_weights_ = (mem_mode_ != VaeMemMode::STRIP_ONLY);
        const bool mid_h16 = (prec_ == GemmPrecision::FAST_H16_CORE);
        const bool mid_need_h4 = dual_prec_weights_ || !mid_h16;
        const bool mid_need_u4 = dual_prec_weights_ ||  mid_h16;

        if (has_mid_weights_) {
            if (!load_direct_conv(st, "decoder.conv_in", w_conv_in_) ||
                !load_resblock(st, "decoder.mid.block_1", mid_blk1_, true, mid_need_h4, mid_need_u4) ||
                !load_gn(st, "decoder.mid.attn_1.norm", mid_attn_norm_) ||
                !load_conv1x1(st, "decoder.mid.attn_1.q", mid_attn_q_, mid_need_h4, mid_need_u4, (1.0f / std::sqrt(512.0f)) * (1.0f / 64.0f)) ||
                !load_conv1x1(st, "decoder.mid.attn_1.k", mid_attn_k_, mid_need_h4, mid_need_u4, 1.0f / 64.0f) ||
                !load_conv1x1(st, "decoder.mid.attn_1.v", mid_attn_v_, mid_need_h4, mid_need_u4) ||
                !load_conv1x1(st, "decoder.mid.attn_1.proj_out", mid_attn_proj_, mid_need_h4, mid_need_u4) ||
                !load_resblock(st, "decoder.mid.block_2", mid_blk2_, true, mid_need_h4, mid_need_u4)) {
                if (err_out) *err_out = "Failed loading mid decoder weights";
                return false;
            }
        }
        if (!load_gn(st, "decoder.norm_out", w_norm_out_) ||
            !load_direct_conv(st, "decoder.conv_out", w_conv_out_)) {
            if (err_out) *err_out = "Failed loading norm_out / conv_out weights";
            return false;
        }
        for (int i = 3; i >= 0; --i) {
            const bool use_f4 = true;
            const bool stage_h16 = (prec_ == GemmPrecision::FAST_H16_CORE) ||
                                   (prec_ == GemmPrecision::SMART_HYBRID && i <= 1);
            const bool s_need_h4 = dual_prec_weights_ || !stage_h16;
            const bool s_need_u4 = dual_prec_weights_ ||  stage_h16;
            for (int j = 0; j < 3; ++j) {
                const std::string pfx = "decoder.up." + std::to_string(i) + ".block." + std::to_string(j);
                if (!load_resblock(st, pfx, up_blk_[i][j], use_f4, s_need_h4, s_need_u4)) return false;
            }
            if (i != 0) {

                const std::string upfx = "decoder.up." + std::to_string(i) + ".upsample.conv";
                if (!load_wino_conv(st, upfx, up_wino_conv_[i], true, s_need_h4, s_need_u4)) return false;
            }
        }
        return true;
    }

    bool alloc_persistent_workspace(std::string* err_out) {
        auto mk_rw = [&](size_t bytes) -> cl_mem {
            cl_int err = 0;
            cl_mem m = pCreateBuf_(ctx_, kCL_MEM_READ_WRITE, bytes, nullptr, &err);
            if (!m || err != 0) {
                if (err_out) *err_out = "Failed allocating GPU buffer (" + std::to_string(bytes) + " B, err=" + std::to_string(err) + ")";
                return nullptr;
            }
            workspace_bytes_ += bytes;
            return m;
        };

        const bool is_full = (mem_mode_ == VaeMemMode::FULL_1K);

        max_strip_lat_px_ = is_full ? 16384 : (58 * 128);

        buf0_bytes_    = is_full ? (512u * 1024u * 1024u) : (192u * 1024u * 1024u);
        buf1_bytes_    = is_full ? (128u * 1024u * 1024u) : ( 48u * 1024u * 1024u);
        buf_scr_bytes_ = 32u * 1024u * 1024u;

        buf0_       = mk_rw(buf0_bytes_);
        buf1_       = mk_rw(buf1_bytes_);
        buf_scr_    = mk_rw(buf_scr_bytes_);
        buf_scr_b_  = mk_rw(16u * 1024u * 1024u);
        buf_scr2_   = mk_rw(16u * 1024u * 1024u);
        buf_scr2_b_ = mk_rw(16u * 1024u * 1024u);
        buf_gn_part_  = mk_rw(32u * 64u * sizeof(float) * 2u);

        if (!alloc_dmabuf_or_fallback(dma_gn_stats_, 4096u) ||
            !alloc_dmabuf_or_fallback(dma_nan_,      4096u)) {
            if (err_out) *err_out = "Failed allocating GN/NaN IO-coherent DMA-BUF";
            return false;
        }
        buf_gn_stats_ = dma_gn_stats_.mem;

        if (!buf0_ || !buf1_ || !buf_scr_ || !buf_scr_b_ || !buf_scr2_ || !buf_scr2_b_ ||
            !buf_gn_part_ || !buf_gn_stats_) return false;

        if (has_mid_weights_) {
            buf_attn_m_      = mk_rw(16384u * 4u);
            buf_attn_l_      = mk_rw(16384u * 4u);
            buf_attn_alpha_  = mk_rw(16384u * 4u);
            buf_attn_active_ = mk_rw(16384u);
            if (!buf_attn_m_ || !buf_attn_l_ || !buf_attn_alpha_ || !buf_attn_active_) return false;
        }

        const size_t dma_lat_sz  = has_mid_weights_ ? (16u * 128u * 128u * 4u) : 4096u;
        const size_t max_out_px  = is_full ? (1024u * 1024u) : (384u * 1024u);
        if (!alloc_dmabuf_or_fallback(dma_lat_,     dma_lat_sz) ||
            !alloc_dmabuf_or_fallback(dma_rgb_f32_, 3u * max_out_px * 4u) ||
            !alloc_dmabuf_or_fallback(dma_rgb_u8_,  3u * max_out_px)) {
            if (err_out) *err_out = "Failed allocating DMA-BUF / I/O buffers";
            return false;
        }

        if (has_mid_weights_) {

            img_attn_q_h4_  = make_img2d_view(buf1_,       kCL_HALF_FLOAT,     128u, 16384u,  512u * 2u);
            img_attn_q_u4_  = make_img2d_view(buf1_,       kCL_UNSIGNED_INT32,  64u, 16384u,  512u * 2u);
            img_attn_v_h4_  = make_img2d_view(buf_scr_b_,  kCL_HALF_FLOAT,     128u, 16384u,  512u * 2u);
            img_attn_v_u4_  = make_img2d_view(buf_scr_b_,  kCL_UNSIGNED_INT32,  64u, 16384u,  512u * 2u);
            img_attn_kt_h4_ = make_img2d_view(buf_scr2_,   kCL_HALF_FLOAT,     128u,   512u,  512u * 2u);
            img_attn_kt_u4_ = make_img2d_view(buf_scr2_,   kCL_UNSIGNED_INT32, 128u,   512u, 1024u * 2u);
            img_attn_p_h4_  = make_img2d_view(buf_scr2_b_, kCL_HALF_FLOAT,     128u, 16384u,  512u * 2u);
            img_attn_sp_u4_ = make_img2d_view(buf_scr_,    kCL_UNSIGNED_INT32, 128u, 16384u, 1024u * 2u);
            if (!img_attn_q_h4_ || !img_attn_q_u4_ || !img_attn_v_h4_ || !img_attn_v_u4_ ||
                !img_attn_kt_h4_ || !img_attn_kt_u4_ || !img_attn_p_h4_ || !img_attn_sp_u4_) {
                if (err_out) *err_out = "Failed creating attention image2d views";
                return false;
            }
        }
        return true;
    }

    static size_t round_up(size_t x, size_t a) { return ((x + a - 1u) / a) * a; }

    void enq_k(cl_kernel k, cl_uint dim, const size_t* gws, const size_t* lws, double* bucket) {
        if (last_cl_err_ != 0) return;
        cl_command_queue cq = active_q();
        if (cur_tm_ && bucket && pProfInfo_ && pWaitEv_ && pRelEv_) {
            cl_event ev = nullptr;
            check_cl(pEnqK_(cq, k, dim, nullptr, gws, lws, 0u, nullptr, &ev), "clEnqueueNDRangeKernel(prof)");
            if (ev) {
                pWaitEv_(1u, &ev);
                cl_ulong t0 = 0u, t1 = 0u;
                pProfInfo_(ev, kCL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
                pProfInfo_(ev, kCL_PROFILING_COMMAND_END,   sizeof(t1), &t1, nullptr);
                *bucket += static_cast<double>(t1 - t0) * 1e-6;
                pRelEv_(ev);
            }
        } else {
            check_cl(pEnqK_(cq, k, dim, nullptr, gws, lws, 0u, nullptr, nullptr), "clEnqueueNDRangeKernel");
        }
    }

    void copy_b(cl_mem src, cl_mem dst, size_t so, size_t doff, size_t sz, double* bucket) {
        if (last_cl_err_ != 0 || sz == 0u) return;
        cl_command_queue cq = active_q();
        if (cur_tm_ && bucket && pProfInfo_ && pWaitEv_ && pRelEv_) {
            cl_event ev = nullptr;
            check_cl(pCopyBuf_(cq, src, dst, so, doff, sz, 0u, nullptr, &ev), "clEnqueueCopyBuffer(prof)");
            if (ev) {
                pWaitEv_(1u, &ev);
                cl_ulong t0 = 0u, t1 = 0u;
                pProfInfo_(ev, kCL_PROFILING_COMMAND_START, sizeof(t0), &t0, nullptr);
                pProfInfo_(ev, kCL_PROFILING_COMMAND_END,   sizeof(t1), &t1, nullptr);
                *bucket += static_cast<double>(t1 - t0) * 1e-6;
                pRelEv_(ev);
            }
        } else {
            check_cl(pCopyBuf_(cq, src, dst, so, doff, sz, 0u, nullptr, nullptr), "clEnqueueCopyBuffer");
        }
    }

    void run_lat_unscale(cl_mem lat_buf, cl_mem out_nhwc, int H, int W) {
        pSetArg_(k_lat_unscale_, 0u, sizeof(cl_mem), &lat_buf);
        pSetArg_(k_lat_unscale_, 1u, sizeof(cl_mem), &out_nhwc);
        pSetArg_(k_lat_unscale_, 2u, sizeof(int), &H);
        pSetArg_(k_lat_unscale_, 3u, sizeof(int), &W);
        size_t lws[2] = {16u, 16u};
        size_t gws[2] = {round_up(static_cast<size_t>(W), 16u), round_up(static_cast<size_t>(H), 16u)};
        enq_k(k_lat_unscale_, 2u, gws, lws, cur_tm_ ? &cur_tm_->op_conv_in_ms : nullptr);
    }

    void run_conv_in(cl_mem x_buf, const DirectConvWeight& wt, cl_mem y_buf, int H, int W) {
        pSetArg_(k_conv_in_, 0u, sizeof(cl_mem), &x_buf);
        pSetArg_(k_conv_in_, 1u, sizeof(cl_mem), &wt.w);
        pSetArg_(k_conv_in_, 2u, sizeof(cl_mem), &wt.bias);
        pSetArg_(k_conv_in_, 3u, sizeof(cl_mem), &y_buf);
        pSetArg_(k_conv_in_, 4u, sizeof(int), &H);
        pSetArg_(k_conv_in_, 5u, sizeof(int), &W);
        size_t lws[3] = {32u, 4u, 1u};
        size_t gws[3] = {512u, round_up(static_cast<size_t>((W + 3) / 4), 4u), static_cast<size_t>(H)};
        enq_k(k_conv_in_, 3u, gws, lws, cur_tm_ ? &cur_tm_->op_conv_in_ms : nullptr);
    }

    void run_gn32_stats(cl_mem x_buf, int H, int W, int C, int cy0, int cy1,
                        const GlobalGnSyncFn* sync_cb, size_t x_byte_off = 0u,
                        const float* precomputed_gn_64 = nullptr)
    {
        (void)H;
        if (last_cl_err_ != 0) return;

        if (precomputed_gn_64 != nullptr) {
            std::memcpy(gn_glob_staging_, precomputed_gn_64, sizeof(gn_glob_staging_));

            check_cl(pWriteBuf_(active_q(), buf_gn_stats_, 0u, 0u, sizeof(gn_glob_staging_),
                                gn_glob_staging_, 0u, nullptr, nullptr),
                     "write(precomputed_gn_64)");
            return;
        }

        const int C4 = C / 4;
        const int Hc = cy1 - cy0;
        const int total_px = Hc * W;
        const int n_blk = std::min(64, std::max(1, (total_px + 4095) / 4096));
        const size_t lsy = 256u / static_cast<size_t>(C4);
        const int64_t x_off4 = static_cast<int64_t>(x_byte_off / 8u);

        pSetArg_(k_gn_part_, 0u, sizeof(cl_mem), &x_buf);
        pSetArg_(k_gn_part_, 1u, sizeof(cl_mem), &buf_gn_part_);
        pSetArg_(k_gn_part_, 2u, sizeof(int), &W);
        pSetArg_(k_gn_part_, 3u, sizeof(int), &C4);
        pSetArg_(k_gn_part_, 4u, sizeof(int), &cy0);
        pSetArg_(k_gn_part_, 5u, sizeof(int), &cy1);
        pSetArg_(k_gn_part_, 6u, sizeof(int), &n_blk);
        pSetArg_(k_gn_part_, 7u, sizeof(int64_t), &x_off4);
        size_t lws1[2] = {static_cast<size_t>(C4), lsy};
        size_t gws1[2] = {static_cast<size_t>(C4), static_cast<size_t>(n_blk) * lsy};
        enq_k(k_gn_part_, 2u, gws1, lws1, cur_tm_ ? &cur_tm_->op_gn_stats_ms : nullptr);

        const float inv_n = 1.0f / (static_cast<float>(total_px) * static_cast<float>(C / 32));
        const int out_var = (sync_cb && *sync_cb) ? 1 : 0;
        pSetArg_(k_gn_fin_, 0u, sizeof(cl_mem), &buf_gn_part_);
        pSetArg_(k_gn_fin_, 1u, sizeof(cl_mem), &buf_gn_stats_);
        pSetArg_(k_gn_fin_, 2u, sizeof(int), &n_blk);
        pSetArg_(k_gn_fin_, 3u, sizeof(float), &inv_n);
        pSetArg_(k_gn_fin_, 4u, sizeof(int), &out_var);
        size_t lws2 = 32u, gws2 = 32u;
        enq_k(k_gn_fin_, 1u, &gws2, &lws2, cur_tm_ ? &cur_tm_->op_gn_stats_ms : nullptr);

        if (out_var) {
            cl_command_queue cq = active_q();
            if (dma_gn_stats_.is_dmabuf) {

                check_cl(pFinish_(cq), "finish(gn_loc_dmabuf)");
                if (last_cl_err_ != 0) return;
                std::memcpy(gn_loc_staging_, dma_gn_stats_.host_ptr, sizeof(gn_loc_staging_));
            } else {
                check_cl(pReadBuf_(cq, buf_gn_stats_, 1u, 0u, sizeof(gn_loc_staging_),
                                   gn_loc_staging_, 0u, nullptr, nullptr),
                         "read(gn_loc)");
                if (last_cl_err_ != 0) return;
            }

            for (int g = 0; g < 32; ++g) {
                if (!std::isfinite(gn_loc_staging_[g])) gn_loc_staging_[g] = 0.0f;
                if (!std::isfinite(gn_loc_staging_[32 + g]) || gn_loc_staging_[32 + g] < 0.0f) {
                    gn_loc_staging_[32 + g] = 0.0f;
                }
            }

            ++gn_sync_calls_cur_;
            const auto t_gn0 = std::chrono::steady_clock::now();
            (*sync_cb)(gn_loc_staging_, gn_glob_staging_);
            gn_sync_wait_ms_cur_ += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_gn0).count();

            if (gn_glob_staging_[32] < 0.0f || !std::isfinite(gn_glob_staging_[32])) {
                std::fprintf(stderr, "[HF-VAE-OCL] gn_sync_cb signaled abort/invalid rstd at round %u\n", gn_sync_calls_cur_);
                last_cl_err_ = -999;
                return;
            }
            for (int g = 0; g < 32; ++g) {
                if (!std::isfinite(gn_glob_staging_[g])) gn_glob_staging_[g] = 0.0f;
                if (!std::isfinite(gn_glob_staging_[32 + g]) || gn_glob_staging_[32 + g] <= 0.0f) {
                    gn_glob_staging_[32 + g] = 1.0f;
                }
            }
            if (dma_gn_stats_.is_dmabuf) {

                std::memcpy(dma_gn_stats_.host_ptr, gn_glob_staging_, sizeof(gn_glob_staging_));
            } else {

                check_cl(pWriteBuf_(cq, buf_gn_stats_, 0u, 0u, sizeof(gn_glob_staging_),
                                    gn_glob_staging_, 0u, nullptr, nullptr),
                         "write(gn_glob_async)");
            }
        }
    }

    void run_gn32_apply(cl_mem x_buf, const GnWeight& gn, cl_mem y_buf,
                        int total_px, int C, bool silu,
                        size_t x_byte_off = 0u, size_t y_byte_off = 0u)
    {
        if (last_cl_err_ != 0 || total_px <= 0) return;
        const int C4 = C / 4;
        const int do_silu = silu ? 1 : 0;
        const int64_t x_off4 = static_cast<int64_t>(x_byte_off / 8u);
        const int64_t y_off4 = static_cast<int64_t>(y_byte_off / 8u);
        pSetArg_(k_gn_apply_, 0u, sizeof(cl_mem), &x_buf);
        pSetArg_(k_gn_apply_, 1u, sizeof(cl_mem), &buf_gn_stats_);
        pSetArg_(k_gn_apply_, 2u, sizeof(cl_mem), &gn.w);
        pSetArg_(k_gn_apply_, 3u, sizeof(cl_mem), &gn.b);
        pSetArg_(k_gn_apply_, 4u, sizeof(cl_mem), &y_buf);
        pSetArg_(k_gn_apply_, 5u, sizeof(int), &total_px);
        pSetArg_(k_gn_apply_, 6u, sizeof(int), &C4);
        pSetArg_(k_gn_apply_, 7u, sizeof(int), &do_silu);
        pSetArg_(k_gn_apply_, 8u, sizeof(int64_t), &x_off4);
        pSetArg_(k_gn_apply_, 9u, sizeof(int64_t), &y_off4);
        size_t lx = std::min<size_t>(32u, static_cast<size_t>(C4));
        size_t ly = 128u / lx;
        size_t lws[2] = {lx, ly};
        size_t gws[2] = {round_up(static_cast<size_t>(C4), lx),
                         round_up(static_cast<size_t>((total_px + 1) / 2), ly)};
        enq_k(k_gn_apply_, 2u, gws, lws, cur_tm_ ? &cur_tm_->op_gn_apply_ms : nullptr);
    }

    void run_gemm_3d(cl_mem A_h4, cl_mem A_u4, cl_mem B_h4, cl_mem B_u4, cl_mem C_buf,
                     int M, int N, int K, int planes, bool k128, bool use_h16,
                     int64_t c_off_elems = 0, double* prof_bucket = nullptr)
    {
        (void)A_u4;
        if (last_cl_err_ != 0) return;
        if (use_h16 && (N % 8) == 0) {
            const int N8 = N / 8;
            size_t lx = (gemm_lws_x_ > 0)
                            ? std::min<size_t>(static_cast<size_t>(gemm_lws_x_), static_cast<size_t>(N8))
                            : ((N8 >= 64) ? 64u : std::min<size_t>(32u, static_cast<size_t>(N8)));
            if (lx == 0u) lx = 1u;
            size_t ly = std::max<size_t>(1u, 128u / lx);
            size_t lws[3] = {lx, ly, 1u};
            size_t gws[3] = {round_up(static_cast<size_t>(N8), lx),
                             round_up(static_cast<size_t>((M + 5) / 6), ly),
                             static_cast<size_t>(planes)};
            if (k128) {
                pSetArg_(k_gemm_h16_k128_, 0u, sizeof(cl_mem), &A_h4);
                pSetArg_(k_gemm_h16_k128_, 1u, sizeof(cl_mem), &B_u4);
                pSetArg_(k_gemm_h16_k128_, 2u, sizeof(cl_mem), &C_buf);
                pSetArg_(k_gemm_h16_k128_, 3u, sizeof(int), &M);
                pSetArg_(k_gemm_h16_k128_, 4u, sizeof(int), &N8);
                enq_k(k_gemm_h16_k128_, 3u, gws, lws, prof_bucket);
            } else {
                const int K4 = K / 4;
                const int64_t c_off8 = c_off_elems / 8;
                pSetArg_(k_gemm_h16_, 0u, sizeof(cl_mem), &A_h4);
                pSetArg_(k_gemm_h16_, 1u, sizeof(cl_mem), &B_u4);
                pSetArg_(k_gemm_h16_, 2u, sizeof(cl_mem), &C_buf);
                pSetArg_(k_gemm_h16_, 3u, sizeof(int), &M);
                pSetArg_(k_gemm_h16_, 4u, sizeof(int), &N8);
                pSetArg_(k_gemm_h16_, 5u, sizeof(int), &K4);
                pSetArg_(k_gemm_h16_, 6u, sizeof(int64_t), &c_off8);
                enq_k(k_gemm_h16_, 3u, gws, lws, prof_bucket);
            }
        } else {
            const int N4 = N / 4;
            size_t lx = std::min<size_t>(32u, static_cast<size_t>(N4));
            size_t ly = 128u / lx;
            size_t lws[3] = {lx, ly, 1u};
            size_t gws[3] = {round_up(static_cast<size_t>(N4), lx),
                             round_up(static_cast<size_t>((M + 5) / 6), ly),
                             static_cast<size_t>(planes)};
            if (k128) {
                pSetArg_(k_gemm_f32_k128_, 0u, sizeof(cl_mem), &A_h4);
                pSetArg_(k_gemm_f32_k128_, 1u, sizeof(cl_mem), &B_h4);
                pSetArg_(k_gemm_f32_k128_, 2u, sizeof(cl_mem), &C_buf);
                pSetArg_(k_gemm_f32_k128_, 3u, sizeof(int), &M);
                pSetArg_(k_gemm_f32_k128_, 4u, sizeof(int), &N4);
                enq_k(k_gemm_f32_k128_, 3u, gws, lws, prof_bucket);
            } else {
                const int K4 = K / 4;
                const int64_t c_off4 = c_off_elems / 4;
                pSetArg_(k_gemm_f32_, 0u, sizeof(cl_mem), &A_h4);
                pSetArg_(k_gemm_f32_, 1u, sizeof(cl_mem), &B_h4);
                pSetArg_(k_gemm_f32_, 2u, sizeof(cl_mem), &C_buf);
                pSetArg_(k_gemm_f32_, 3u, sizeof(int), &M);
                pSetArg_(k_gemm_f32_, 4u, sizeof(int), &N4);
                pSetArg_(k_gemm_f32_, 5u, sizeof(int), &K4);
                pSetArg_(k_gemm_f32_, 6u, sizeof(int64_t), &c_off4);
                enq_k(k_gemm_f32_, 3u, gws, lws, prof_bucket);
            }
        }
    }

    void run_gn_wino_conv_pool(cl_mem x_buf, size_t x_byte_off,
                               const GnWeight& gn, const WinoConvWeight& cv,
                               cl_mem res_buf, size_t res_byte_off,
                               cl_mem y_buf,   size_t y_byte_off,
                               int H, int W, int Cin, int Cout,
                               int cy0, int cy1, const GlobalGnSyncFn* sync_cb,
                               const float* precomputed_gn_64,
                               bool do_res, bool use_h16,
                               bool compute_gn_stats = true,
                               int ty_begin = 0, int ty_end = -1, int y_out_base = 0)
    {
        if (last_cl_err_ != 0) return;
        if (compute_gn_stats) {
            run_gn32_stats(x_buf, H, W, Cin, cy0, cy1, sync_cb, x_byte_off, precomputed_gn_64);
            if (last_cl_err_ != 0) return;
        }

        if (cv.use_f4) {
            const int nt_h = (H + 3) / 4, nt_w = (W + 3) / 4;
            const int tb = std::max(0, ty_begin);
            const int te = (ty_end < 0) ? nt_h : std::min(nt_h, ty_end);
            if (tb >= te) return;

            const bool k128 = (Cin == 128) && ((nt_w & 1) == 0);
            const int max_t_img = k128 ? 1820 : 910;

            const int max_c = std::max(Cin, Cout);
            const int max_t_mem = static_cast<int>((16u * 1024u * 1024u) / (18u * static_cast<size_t>(max_c) * 2u));
            const int max_t = std::min(max_t_img, max_t_mem);
            const int max_ty = std::max(1, max_t / nt_w);
            const int T_cap = max_ty * nt_w;

            const size_t img_w = k128 ? 64u : static_cast<size_t>(Cin / 4);
            const size_t img_h = k128 ? static_cast<size_t>((18 * T_cap) / 2) : static_cast<size_t>(18 * T_cap);
            cl_mem va_img = get_cached_img2d_view(buf_scr_,   kCL_HALF_FLOAT, img_w, img_h, img_w * 8u);
            cl_mem vb_img = get_cached_img2d_view(buf_scr_b_, kCL_HALF_FLOAT, img_w, img_h, img_w * 8u);
            if (!va_img || !vb_img) return;

            const int64_t x_off1   = static_cast<int64_t>(x_byte_off / 2u);
            const int64_t res_off1 = static_cast<int64_t>(res_byte_off / 2u);
            const int64_t y_off1   = static_cast<int64_t>(y_byte_off / 2u);

            for (int ty0 = tb; ty0 < te; ty0 += max_ty) {
                const int nt_h_c = std::min(max_ty, te - ty0);
                const int T_c = nt_h_c * nt_w;

                pSetArg_(k_wino4_in_, 0u, sizeof(cl_mem), &x_buf);
                pSetArg_(k_wino4_in_, 1u, sizeof(cl_mem), &buf_scr_);
                pSetArg_(k_wino4_in_, 2u, sizeof(cl_mem), &buf_scr_b_);
                pSetArg_(k_wino4_in_, 3u, sizeof(cl_mem), &buf_gn_stats_);
                pSetArg_(k_wino4_in_, 4u, sizeof(cl_mem), &gn.w);
                pSetArg_(k_wino4_in_, 5u, sizeof(cl_mem), &gn.b);
                pSetArg_(k_wino4_in_, 6u, sizeof(int), &H);
                pSetArg_(k_wino4_in_, 7u, sizeof(int), &W);
                pSetArg_(k_wino4_in_, 8u, sizeof(int), &Cin);
                pSetArg_(k_wino4_in_, 9u, sizeof(int), &ty0);
                pSetArg_(k_wino4_in_, 10u, sizeof(int), &nt_h_c);
                pSetArg_(k_wino4_in_, 11u, sizeof(int), &nt_w);
                pSetArg_(k_wino4_in_, 12u, sizeof(int), &T_c);
                pSetArg_(k_wino4_in_, 13u, sizeof(int64_t), &x_off1);
                size_t lws_in[2] = {64u, 2u};
                size_t gws_in[2] = {round_up(static_cast<size_t>(Cin), 64u), round_up(static_cast<size_t>(T_c), 2u)};
                enq_k(k_wino4_in_, 2u, gws_in, lws_in, cur_tm_ ? &cur_tm_->op_wino_in_ms : nullptr);

                double* gb = cur_tm_ ? (k128 ? &cur_tm_->op_wino_k128_ms : &cur_tm_->op_wino_gemm_ms) : nullptr;
                run_gemm_3d(va_img, nullptr, cv.u_h4,   cv.u_u4,   buf_scr2_,   T_c, Cout, Cin, 18, k128, use_h16, 0, gb);
                run_gemm_3d(vb_img, nullptr, cv.u_h4_b, cv.u_u4_b, buf_scr2_b_, T_c, Cout, Cin, 18, k128, use_h16, 0, gb);

                cl_mem safe_res = res_buf ? res_buf : buf0_;
                const int dr = do_res ? 1 : 0;
                pSetArg_(k_wino4_out_, 0u, sizeof(cl_mem), &buf_scr2_);
                pSetArg_(k_wino4_out_, 1u, sizeof(cl_mem), &buf_scr2_b_);
                pSetArg_(k_wino4_out_, 2u, sizeof(cl_mem), &cv.bias);
                pSetArg_(k_wino4_out_, 3u, sizeof(cl_mem), &safe_res);
                pSetArg_(k_wino4_out_, 4u, sizeof(cl_mem), &y_buf);
                pSetArg_(k_wino4_out_, 5u, sizeof(int), &H);
                pSetArg_(k_wino4_out_, 6u, sizeof(int), &W);
                pSetArg_(k_wino4_out_, 7u, sizeof(int), &Cout);
                pSetArg_(k_wino4_out_, 8u, sizeof(int), &ty0);
                pSetArg_(k_wino4_out_, 9u, sizeof(int), &nt_h_c);
                pSetArg_(k_wino4_out_, 10u, sizeof(int), &nt_w);
                pSetArg_(k_wino4_out_, 11u, sizeof(int), &T_c);
                pSetArg_(k_wino4_out_, 12u, sizeof(int), &dr);
                pSetArg_(k_wino4_out_, 13u, sizeof(int), &y_out_base);
                pSetArg_(k_wino4_out_, 14u, sizeof(int64_t), &res_off1);
                pSetArg_(k_wino4_out_, 15u, sizeof(int64_t), &y_off1);
                size_t lws_out[2] = {64u, 2u};
                size_t gws_out[2] = {round_up(static_cast<size_t>(Cout), 64u), round_up(static_cast<size_t>(T_c), 2u)};
                enq_k(k_wino4_out_, 2u, gws_out, lws_out, cur_tm_ ? &cur_tm_->op_wino_out_ms : nullptr);
            }
            return;
        }

        const int nt_h = (H + 1) / 2, nt_w = (W + 1) / 2;
        const int tb = std::max(0, ty_begin);
        const int te = (ty_end < 0) ? nt_h : std::min(nt_h, ty_end);
        if (tb >= te) return;

        const int Cin2 = Cin / 2, Cout2 = Cout / 2, Cin4 = Cin / 4;
        const bool k128 = (Cin == 128) && ((nt_w & 1) == 0);
        const int max_t_img = k128 ? 2048 : 1024;
        const int max_c = std::max(Cin, Cout);
        const int max_t_mem = static_cast<int>((16u * 1024u * 1024u) / (16u * static_cast<size_t>(max_c) * 2u));
        const int max_t = std::min(max_t_img, max_t_mem);
        const int max_ty = std::max(1, max_t / nt_w);
        const int T_cap = max_ty * nt_w;

        const size_t img_w = k128 ? 64u : static_cast<size_t>(Cin4);
        const size_t img_h = k128 ? static_cast<size_t>((16 * T_cap) / 2) : static_cast<size_t>(16 * T_cap);
        cl_mem v_img_a = get_cached_img2d_view(buf_scr_, kCL_HALF_FLOAT, img_w, img_h, img_w * 8u);
        if (!v_img_a) return;

        const int64_t x_off2   = static_cast<int64_t>(x_byte_off / 4u);
        const int64_t res_off2 = static_cast<int64_t>(res_byte_off / 4u);
        const int64_t y_off2   = static_cast<int64_t>(y_byte_off / 4u);

        for (int ty0 = tb; ty0 < te; ty0 += max_ty) {
            const int nt_h_c = std::min(max_ty, te - ty0);
            const int T_c = nt_h_c * nt_w;

            pSetArg_(k_wino2_in_, 0u, sizeof(cl_mem), &x_buf);
            pSetArg_(k_wino2_in_, 1u, sizeof(cl_mem), &buf_scr_);
            pSetArg_(k_wino2_in_, 2u, sizeof(cl_mem), &buf_gn_stats_);
            pSetArg_(k_wino2_in_, 3u, sizeof(cl_mem), &gn.w);
            pSetArg_(k_wino2_in_, 4u, sizeof(cl_mem), &gn.b);
            pSetArg_(k_wino2_in_, 5u, sizeof(int), &H);
            pSetArg_(k_wino2_in_, 6u, sizeof(int), &W);
            pSetArg_(k_wino2_in_, 7u, sizeof(int), &Cin2);
            pSetArg_(k_wino2_in_, 8u, sizeof(int), &ty0);
            pSetArg_(k_wino2_in_, 9u, sizeof(int), &nt_h_c);
            pSetArg_(k_wino2_in_, 10u, sizeof(int), &nt_w);
            pSetArg_(k_wino2_in_, 11u, sizeof(int), &T_c);
            pSetArg_(k_wino2_in_, 12u, sizeof(int64_t), &x_off2);
            size_t lxi = std::min<size_t>(64u, static_cast<size_t>(Cin2));
            size_t lyi = 128u / lxi;
            size_t lws_in[2] = {lxi, lyi};
            size_t gws_in[2] = {round_up(static_cast<size_t>(Cin2), lxi),
                                round_up(static_cast<size_t>(T_c), lyi)};
            enq_k(k_wino2_in_, 2u, gws_in, lws_in, cur_tm_ ? &cur_tm_->op_wino_in_ms : nullptr);

            double* gb = cur_tm_ ? (k128 ? &cur_tm_->op_wino_k128_ms : &cur_tm_->op_wino_gemm_ms) : nullptr;
            run_gemm_3d(v_img_a, nullptr, cv.u_h4, cv.u_u4, buf_scr2_,
                        T_c, Cout, Cin, 16, k128, use_h16, 0, gb);

            cl_mem safe_res = res_buf ? res_buf : buf0_;
            const int dr = do_res ? 1 : 0;
            pSetArg_(k_wino2_out_, 0u, sizeof(cl_mem), &buf_scr2_);
            pSetArg_(k_wino2_out_, 1u, sizeof(cl_mem), &cv.bias);
            pSetArg_(k_wino2_out_, 2u, sizeof(cl_mem), &safe_res);
            pSetArg_(k_wino2_out_, 3u, sizeof(cl_mem), &y_buf);
            pSetArg_(k_wino2_out_, 4u, sizeof(int), &H);
            pSetArg_(k_wino2_out_, 5u, sizeof(int), &W);
            pSetArg_(k_wino2_out_, 6u, sizeof(int), &Cout2);
            pSetArg_(k_wino2_out_, 7u, sizeof(int), &ty0);
            pSetArg_(k_wino2_out_, 8u, sizeof(int), &nt_h_c);
            pSetArg_(k_wino2_out_, 9u, sizeof(int), &nt_w);
            pSetArg_(k_wino2_out_, 10u, sizeof(int), &T_c);
            pSetArg_(k_wino2_out_, 11u, sizeof(int), &dr);
            pSetArg_(k_wino2_out_, 12u, sizeof(int), &y_out_base);
            pSetArg_(k_wino2_out_, 13u, sizeof(int64_t), &res_off2);
            pSetArg_(k_wino2_out_, 14u, sizeof(int64_t), &y_off2);
            size_t lxo = std::min<size_t>(64u, static_cast<size_t>(Cout2));
            size_t lyo = 128u / lxo;
            size_t lws_out[2] = {lxo, lyo};
            size_t gws_out[2] = {round_up(static_cast<size_t>(Cout2), lxo),
                                 round_up(static_cast<size_t>(T_c), lyo)};
            enq_k(k_wino2_out_, 2u, gws_out, lws_out, cur_tm_ ? &cur_tm_->op_wino_out_ms : nullptr);
        }
    }

    void run_conv1x1(cl_mem x_buf, const Conv1x1Weight& cv, cl_mem res_buf, cl_mem y_buf,
                     int H, int W, int Cin, int Cout, bool do_res, bool use_h16,
                     size_t x_byte_off = 0u, size_t y_byte_off = 0u,
                     int px_start = 0, int px_count = -1)
    {
        if (last_cl_err_ != 0) return;
        const int total_px = (px_count >= 0) ? px_count : (H * W);
        const int Cin4 = Cin / 4, Cout4 = Cout / 4, Cout8 = Cout / 8;
        const int chunk_px = 16384;
        const int64_t y_row_base = static_cast<int64_t>(y_byte_off / (static_cast<size_t>(Cout) * 2u));
        cl_mem safe_res = res_buf ? res_buf : buf0_;

        const size_t x_start = x_byte_off + static_cast<size_t>(px_start) * static_cast<size_t>(Cin) * 2u;
        const size_t x_end   = x_start + static_cast<size_t>(total_px) * static_cast<size_t>(Cin) * 2u;
        const size_t y_start = y_byte_off;
        const size_t y_end   = y_start + static_cast<size_t>(total_px) * static_cast<size_t>(Cout) * 2u;
        const bool ranges_disjoint = (x_buf != y_buf) || (x_end <= y_start) || (y_end <= x_start);
        if (use_h16 && ranges_disjoint && ((Cout % 8) == 0) && ((Cin % 4) == 0) &&
            (x_start % (static_cast<size_t>(Cin) * 2u)) == 0u) {
            const int dr = do_res ? 1 : 0;
            const int64_t a_row_off = static_cast<int64_t>(x_start / (static_cast<size_t>(Cin) * 2u));
            pSetArg_(k_conv1x1_h16_buf_, 0u, sizeof(cl_mem), &x_buf);
            pSetArg_(k_conv1x1_h16_buf_, 1u, sizeof(cl_mem), &cv.w_u4);
            pSetArg_(k_conv1x1_h16_buf_, 2u, sizeof(cl_mem), &cv.bias);
            pSetArg_(k_conv1x1_h16_buf_, 3u, sizeof(cl_mem), &safe_res);
            pSetArg_(k_conv1x1_h16_buf_, 4u, sizeof(cl_mem), &y_buf);
            pSetArg_(k_conv1x1_h16_buf_, 5u, sizeof(int), &total_px);
            pSetArg_(k_conv1x1_h16_buf_, 6u, sizeof(int), &Cout8);
            pSetArg_(k_conv1x1_h16_buf_, 7u, sizeof(int), &Cin4);
            pSetArg_(k_conv1x1_h16_buf_, 8u, sizeof(int), &dr);
            pSetArg_(k_conv1x1_h16_buf_, 9u, sizeof(int64_t), &a_row_off);
            pSetArg_(k_conv1x1_h16_buf_, 10u, sizeof(int64_t), &y_row_base);
            size_t lx = std::min<size_t>(32u, static_cast<size_t>(Cout8));
            size_t ly = 128u / lx;
            size_t lws[2] = {lx, ly};
            size_t gws[2] = {round_up(static_cast<size_t>(Cout8), lx), round_up(static_cast<size_t>((total_px + 3) / 4), ly)};
            enq_k(k_conv1x1_h16_buf_, 2u, gws, lws, cur_tm_ ? &cur_tm_->op_conv1x1_ms : nullptr);
            return;
        }

        for (int p0 = 0; p0 < total_px; p0 += chunk_px) {
            const int mp = std::min(chunk_px, total_px - p0);
            cl_mem a_buf = x_buf;
            const bool need_stage = (total_px > chunk_px) || (x_byte_off != 0u) || (px_start != 0) || (x_buf == y_buf);
            if (need_stage) {

                cl_mem stage_buf = (x_buf == buf_scr_) ? buf_scr2_ : buf_scr_;
                const size_t x_off = x_byte_off + static_cast<size_t>(px_start + p0) * static_cast<size_t>(Cin) * 2u;
                copy_b(x_buf, stage_buf, x_off, 0u, static_cast<size_t>(mp) * static_cast<size_t>(Cin) * 2u,
                       cur_tm_ ? &cur_tm_->op_conv1x1_ms : nullptr);
                a_buf = stage_buf;
            }
            cl_mem a_img = get_cached_img2d_view(a_buf, kCL_HALF_FLOAT, static_cast<size_t>(Cin4),
                                                 static_cast<size_t>(mp), static_cast<size_t>(Cin) * 2u);
            if (!a_img) return;
            const int dr = do_res ? 1 : 0;
            const int64_t out_row_off = y_row_base + static_cast<int64_t>(p0);
            if (use_h16 && (Cout % 8) == 0) {
                pSetArg_(k_conv1x1_h16_, 0u, sizeof(cl_mem), &a_img);
                pSetArg_(k_conv1x1_h16_, 1u, sizeof(cl_mem), &cv.w_u4);
                pSetArg_(k_conv1x1_h16_, 2u, sizeof(cl_mem), &cv.bias);
                pSetArg_(k_conv1x1_h16_, 3u, sizeof(cl_mem), &safe_res);
                pSetArg_(k_conv1x1_h16_, 4u, sizeof(cl_mem), &y_buf);
                pSetArg_(k_conv1x1_h16_, 5u, sizeof(int), &mp);
                pSetArg_(k_conv1x1_h16_, 6u, sizeof(int), &Cout8);
                pSetArg_(k_conv1x1_h16_, 7u, sizeof(int), &Cin4);
                pSetArg_(k_conv1x1_h16_, 8u, sizeof(int), &dr);
                pSetArg_(k_conv1x1_h16_, 9u, sizeof(int64_t), &out_row_off);
                size_t lx = std::min<size_t>(32u, static_cast<size_t>(Cout8));
                size_t ly = 128u / lx;
                size_t lws[2] = {lx, ly};
                size_t gws[2] = {round_up(static_cast<size_t>(Cout8), lx), round_up(static_cast<size_t>((mp + 5) / 6), ly)};
                enq_k(k_conv1x1_h16_, 2u, gws, lws, cur_tm_ ? &cur_tm_->op_conv1x1_ms : nullptr);
            } else {
                pSetArg_(k_conv1x1_f32_, 0u, sizeof(cl_mem), &a_img);
                pSetArg_(k_conv1x1_f32_, 1u, sizeof(cl_mem), &cv.w_h4);
                pSetArg_(k_conv1x1_f32_, 2u, sizeof(cl_mem), &cv.bias);
                pSetArg_(k_conv1x1_f32_, 3u, sizeof(cl_mem), &safe_res);
                pSetArg_(k_conv1x1_f32_, 4u, sizeof(cl_mem), &y_buf);
                pSetArg_(k_conv1x1_f32_, 5u, sizeof(int), &mp);
                pSetArg_(k_conv1x1_f32_, 6u, sizeof(int), &Cout4);
                pSetArg_(k_conv1x1_f32_, 7u, sizeof(int), &Cin4);
                pSetArg_(k_conv1x1_f32_, 8u, sizeof(int), &dr);
                pSetArg_(k_conv1x1_f32_, 9u, sizeof(int64_t), &out_row_off);
                size_t lx = std::min<size_t>(32u, static_cast<size_t>(Cout4));
                size_t ly = 128u / lx;
                size_t lws[2] = {lx, ly};
                size_t gws[2] = {round_up(static_cast<size_t>(Cout4), lx), round_up(static_cast<size_t>((mp + 5) / 6), ly)};
                enq_k(k_conv1x1_f32_, 2u, gws, lws, cur_tm_ ? &cur_tm_->op_conv1x1_ms : nullptr);
            }
        }
    }

    void run_resblock_pool(cl_mem x_buf, size_t x_off,
                           cl_mem h_buf, size_t h_off,
                           cl_mem sc_buf, size_t sc_off,
                           cl_mem out_buf, size_t out_off,
                           const ResBlockWeight& blk, int H, int W, int Cin, int Cout,
                           int cy0, int cy1, const GlobalGnSyncFn* sync_cb,
                           const float* norm1_init_gn_64, bool use_h16)
    {
        if (last_cl_err_ != 0) return;
        if (blk.has_sc) {
            run_conv1x1(x_buf, blk.sc, nullptr, sc_buf, H, W, Cin, Cout, false, use_h16, x_off, sc_off);
        }
        run_gn_wino_conv_pool(x_buf, x_off, blk.norm1, blk.conv1, nullptr, 0u, h_buf, h_off,
                              H, W, Cin, Cout, cy0, cy1, sync_cb, norm1_init_gn_64, false, use_h16);
        cl_mem res_src = blk.has_sc ? sc_buf : x_buf;
        const size_t res_off = blk.has_sc ? sc_off : x_off;
        run_gn_wino_conv_pool(h_buf, h_off, blk.norm2, blk.conv2, res_src, res_off, out_buf, out_off,
                              H, W, Cout, Cout, cy0, cy1, sync_cb, nullptr, true, use_h16);
    }

    void run_up0_block0_slim(const ResBlockWeight& blk, int H, int W,
                             int cy0, int cy1, const GlobalGnSyncFn* sync_cb, bool use_h16,
                             bool x_in_q1 = false)
    {
        if (last_cl_err_ != 0) return;
        const int half_H = H / 2;
        const int half_px = half_H * W;
        const int nt_h = (H + 3) / 4;
        const int nt_h_half = nt_h / 2;
        const size_t Q = static_cast<size_t>(half_px) * 128u * 2u;

        if (x_in_q1 && (5u * Q <= buf0_bytes_)) {

            run_gn32_stats(buf0_, H, W, 256, cy0, cy1, sync_cb, Q, nullptr);
            if (last_cl_err_ != 0) return;

            run_conv1x1(buf0_, blk.sc, nullptr, buf0_, H, W, 256, 128, false, use_h16,
                        Q, 0u, 0, half_px);

            run_gn_wino_conv_pool(buf0_, Q, blk.norm1, blk.conv1, nullptr, 0u, buf1_, 0u,
                                  H, W, 256, 128, cy0, cy1, nullptr, nullptr, false, use_h16,
                                  false, 0, nt_h_half, 0);

            run_conv1x1(buf0_, blk.sc, nullptr, buf0_, H, W, 256, 128, false, use_h16,
                        Q, Q, half_px, half_px);

            run_gn_wino_conv_pool(buf0_, Q, blk.norm1, blk.conv1, nullptr, 0u, buf0_, 3u * Q,
                                  H, W, 256, 128, cy0, cy1, nullptr, nullptr, false, use_h16,
                                  false, nt_h_half, nt_h, half_H);

            copy_b(buf1_, buf0_, 0u, 2u * Q, Q, nullptr);

            run_gn_wino_conv_pool(buf0_, 2u * Q, blk.norm2, blk.conv2, buf0_, 0u, buf0_, 0u,
                                  H, W, 128, 128, cy0, cy1, sync_cb, nullptr, true, use_h16,
                                  true, 0, -1, 0);
            return;
        }

        run_gn32_stats(buf0_, H, W, 256, cy0, cy1, sync_cb, 0u, nullptr);
        if (last_cl_err_ != 0) return;

        run_gn_wino_conv_pool(buf0_, 0u, blk.norm1, blk.conv1, nullptr, 0u, buf1_, 0u,
                              H, W, 256, 128, cy0, cy1, nullptr, nullptr, false, use_h16,
                              false, 0, nt_h_half, 0);
        run_conv1x1(buf0_, blk.sc, nullptr, buf0_, H, W, 256, 128, false, use_h16,
                    0u, 0u, 0, half_px);
        run_gn_wino_conv_pool(buf0_, 0u, blk.norm1, blk.conv1, nullptr, 0u, buf0_, Q,
                              H, W, 256, 128, cy0, cy1, nullptr, nullptr, false, use_h16,
                              false, nt_h_half, nt_h, half_H);
        run_conv1x1(buf0_, blk.sc, nullptr, buf0_, H, W, 256, 128, false, use_h16,
                    0u, 2u * Q, half_px, half_px);
        copy_b(buf0_, buf0_, Q,      3u * Q, Q, nullptr);
        copy_b(buf0_, buf0_, 2u * Q, Q,      Q, nullptr);
        copy_b(buf1_, buf0_, 0u,     2u * Q, Q, nullptr);
        run_gn_wino_conv_pool(buf0_, 2u * Q, blk.norm2, blk.conv2, buf0_, 0u, buf0_, 0u,
                              H, W, 128, 128, cy0, cy1, sync_cb, nullptr, true, use_h16,
                              true, 0, -1, 0);
    }

    void run_wino4x4_upsample2x_pool(cl_mem x_in, size_t x_byte_off,
                                     cl_mem y_out, size_t y_byte_off,
                                     const WinoConvWeight& cv,
                                     int H_in, int W_in, int C, bool use_h16,
                                     int keep_y0 = 0, int keep_y1 = -1)
    {
        if (last_cl_err_ != 0) return;
        const int ky0 = std::max(0, keep_y0);
        const int ky1 = (keep_y1 < 0) ? H_in : std::min(H_in, keep_y1);
        if (ky0 >= ky1) return;

        const int H_out = (ky1 - ky0) * 2;
        const int W_out = W_in * 2;
        const int y_out_start = ky0 * 2;
        const int nt_h = (H_out + 3) / 4;
        const int nt_w = (W_out + 3) / 4;

        const int max_t_img = 910;
        const int max_t_mem = static_cast<int>((16u * 1024u * 1024u) / (18u * static_cast<size_t>(C) * 2u));
        const int max_t     = std::min(max_t_img, max_t_mem);
        const int max_ty    = std::max(1, max_t / nt_w);
        const int T_cap     = max_ty * nt_w;

        const size_t img_w = static_cast<size_t>(C / 4);
        const size_t img_h = static_cast<size_t>(18 * T_cap);
        cl_mem va_img = get_cached_img2d_view(buf_scr_,   kCL_HALF_FLOAT, img_w, img_h, img_w * 8u);
        cl_mem vb_img = get_cached_img2d_view(buf_scr_b_, kCL_HALF_FLOAT, img_w, img_h, img_w * 8u);
        if (!va_img || !vb_img) return;

        const int64_t x_off1 = static_cast<int64_t>(x_byte_off / 2u);
        const int64_t y_off1 = static_cast<int64_t>(y_byte_off / 2u);
        const int64_t z_off1 = 0;
        const int dr = 0;
        const int y_out_base = 0;

        for (int ty0 = 0; ty0 < nt_h; ty0 += max_ty) {
            const int nt_h_c = std::min(max_ty, nt_h - ty0);
            const int T_c = nt_h_c * nt_w;

            pSetArg_(k_wino4_in_up2x_, 0u, sizeof(cl_mem), &x_in);
            pSetArg_(k_wino4_in_up2x_, 1u, sizeof(cl_mem), &buf_scr_);
            pSetArg_(k_wino4_in_up2x_, 2u, sizeof(cl_mem), &buf_scr_b_);
            pSetArg_(k_wino4_in_up2x_, 3u, sizeof(int), &H_in);
            pSetArg_(k_wino4_in_up2x_, 4u, sizeof(int), &W_in);
            pSetArg_(k_wino4_in_up2x_, 5u, sizeof(int), &C);
            pSetArg_(k_wino4_in_up2x_, 6u, sizeof(int), &y_out_start);
            pSetArg_(k_wino4_in_up2x_, 7u, sizeof(int), &ty0);
            pSetArg_(k_wino4_in_up2x_, 8u, sizeof(int), &nt_h_c);
            pSetArg_(k_wino4_in_up2x_, 9u, sizeof(int), &nt_w);
            pSetArg_(k_wino4_in_up2x_, 10u, sizeof(int), &T_c);
            pSetArg_(k_wino4_in_up2x_, 11u, sizeof(int64_t), &x_off1);
            size_t lws_in[2] = {64u, 2u};
            size_t gws_in[2] = {round_up(static_cast<size_t>(C), 64u), round_up(static_cast<size_t>(T_c), 2u)};
            enq_k(k_wino4_in_up2x_, 2u, gws_in, lws_in, cur_tm_ ? &cur_tm_->op_wino_in_ms : nullptr);

            double* gb = cur_tm_ ? &cur_tm_->op_up_gemm_ms : nullptr;
            run_gemm_3d(va_img, nullptr, cv.u_h4,   cv.u_u4,   buf_scr2_,   T_c, C, C, 18, false, use_h16, 0, gb);
            run_gemm_3d(vb_img, nullptr, cv.u_h4_b, cv.u_u4_b, buf_scr2_b_, T_c, C, C, 18, false, use_h16, 0, gb);

            pSetArg_(k_wino4_out_, 0u, sizeof(cl_mem), &buf_scr2_);
            pSetArg_(k_wino4_out_, 1u, sizeof(cl_mem), &buf_scr2_b_);
            pSetArg_(k_wino4_out_, 2u, sizeof(cl_mem), &cv.bias);
            pSetArg_(k_wino4_out_, 3u, sizeof(cl_mem), &buf0_);
            pSetArg_(k_wino4_out_, 4u, sizeof(cl_mem), &y_out);
            pSetArg_(k_wino4_out_, 5u, sizeof(int), &H_out);
            pSetArg_(k_wino4_out_, 6u, sizeof(int), &W_out);
            pSetArg_(k_wino4_out_, 7u, sizeof(int), &C);
            pSetArg_(k_wino4_out_, 8u, sizeof(int), &ty0);
            pSetArg_(k_wino4_out_, 9u, sizeof(int), &nt_h_c);
            pSetArg_(k_wino4_out_, 10u, sizeof(int), &nt_w);
            pSetArg_(k_wino4_out_, 11u, sizeof(int), &T_c);
            pSetArg_(k_wino4_out_, 12u, sizeof(int), &dr);
            pSetArg_(k_wino4_out_, 13u, sizeof(int), &y_out_base);
            pSetArg_(k_wino4_out_, 14u, sizeof(int64_t), &z_off1);
            pSetArg_(k_wino4_out_, 15u, sizeof(int64_t), &y_off1);
            size_t lws_out[2] = {64u, 2u};
            size_t gws_out[2] = {round_up(static_cast<size_t>(C), 64u), round_up(static_cast<size_t>(T_c), 2u)};
            enq_k(k_wino4_out_, 2u, gws_out, lws_out, cur_tm_ ? &cur_tm_->op_up_gath_ms : nullptr);
        }
    }

    bool run_up3_to_out_pipeline(int H_lat, int W_lat, int cy0_lat, int cy1_lat,
                                 const GlobalGnSyncFn* sync_cb, const float* init_gn_64,
                                 bool profile_stages, VaeGpuTiming& tm,
                                 VaeOutputLayout out_layout = VaeOutputLayout::F32_CHW_AND_U8_HWC)
    {
        auto ts = std::chrono::steady_clock::now();
        auto sync_stage = [&](double& field) {
            if (profile_stages || debug_stages_) check_cl(pFinish_(active_q()), "clFinish(up_stage)");
            const auto now = std::chrono::steady_clock::now();
            field = std::chrono::duration<double, std::milli>(now - ts).count();
            ts = now;
        };

        const bool h16_u3 = (prec_ == GemmPrecision::FAST_H16_CORE);
        const bool h16_u2 = (prec_ == GemmPrecision::FAST_H16_CORE);
        const bool h16_u1 = (prec_ == GemmPrecision::FAST_H16_CORE) || (prec_ == GemmPrecision::SMART_HYBRID);
        const bool h16_u0 = h16_u1;

        int cur_H = H_lat, cur_W = W_lat, cy0 = cy0_lat, cy1 = cy1_lat;

        {
            const size_t s3 = static_cast<size_t>(cur_H) * static_cast<size_t>(cur_W) * 512u * 2u;
            for (int j = 0; j < 3; ++j) {
                const float* pre_gn = (j == 0) ? init_gn_64 : nullptr;
                run_resblock_pool(buf0_, 0u, buf0_, s3, nullptr, 0u, buf0_, 0u,
                                  up_blk_[3][j], cur_H, cur_W, 512, 512, cy0, cy1, sync_cb, pre_gn, h16_u3);
                if (last_cl_err_ != 0) return false;
            }
            const int ky0_u3  = std::max(0, cy0 - 7);
            const int ky1_u3  = std::min(cur_H, cy1 + 7);
            const int kept_u3 = ky1_u3 - ky0_u3;
            run_wino4x4_upsample2x_pool(buf0_, 0u, buf1_, 0u, up_wino_conv_[3],
                                        cur_H, cur_W, 512, h16_u3, ky0_u3, ky1_u3);
            if (last_cl_err_ != 0) return false;
            cur_H = kept_u3 * 2;
            cur_W *= 2;
            cy0 = (cy0 - ky0_u3) * 2;
            cy1 = (cy1 - ky0_u3) * 2;
            sync_stage(tm.up3_ms);
            pace_stage(4, true);
        }

        {
            for (int j = 0; j < 3; ++j) {
                run_resblock_pool(buf1_, 0u, buf0_, 0u, nullptr, 0u, buf1_, 0u,
                                  up_blk_[2][j], cur_H, cur_W, 512, 512, cy0, cy1, sync_cb, nullptr, h16_u2);
                if (last_cl_err_ != 0) return false;
            }
            const int ky0_u2 = std::max(0, cy0 - 6);
            const int ky1_u2 = std::min(cur_H, cy1 + 6);
            const int kept_u2 = ky1_u2 - ky0_u2;
            run_wino4x4_upsample2x_pool(buf1_, 0u, buf0_, 0u, up_wino_conv_[2],
                                        cur_H, cur_W, 512, h16_u2, ky0_u2, ky1_u2);
            if (last_cl_err_ != 0) return false;
            cur_H = kept_u2 * 2;
            cur_W *= 2;
            cy0 = (cy0 - ky0_u2) * 2;
            cy1 = (cy1 - ky0_u2) * 2;
            sync_stage(tm.up2_ms);
            pace_stage(5, true);
        }

        bool up0_x_in_q1 = false;
        {
            const size_t s1_out = static_cast<size_t>(cur_H) * static_cast<size_t>(cur_W) * 256u * 2u;
            const size_t s1_in  = 2u * s1_out;
            run_resblock_pool(buf0_, 0u, buf0_, 3u * s1_out, buf0_, s1_in, buf0_, 0u,
                              up_blk_[1][0], cur_H, cur_W, 512, 256, cy0, cy1, sync_cb, nullptr, h16_u1);
            if (last_cl_err_ != 0) return false;
            run_resblock_pool(buf0_, 0u, buf0_, s1_out, nullptr, 0u, buf0_, 0u,
                              up_blk_[1][1], cur_H, cur_W, 256, 256, cy0, cy1, sync_cb, nullptr, h16_u1);
            if (last_cl_err_ != 0) return false;
            run_resblock_pool(buf0_, 0u, buf0_, s1_out, nullptr, 0u, buf1_, 0u,
                              up_blk_[1][2], cur_H, cur_W, 256, 256, cy0, cy1, sync_cb, nullptr, h16_u1);
            if (last_cl_err_ != 0) return false;

            const int ky0_u1 = std::max(0, cy0 - 4);
            const int ky1_u1 = std::min(cur_H, cy1 + 4);
            const int kept_u1 = ky1_u1 - ky0_u1;
            const size_t q_u0 = static_cast<size_t>(kept_u1) * static_cast<size_t>(cur_W * 2) * 128u * 2u;
            up0_x_in_q1 = (5u * q_u0 <= buf0_bytes_);
            const size_t up1_y_off = up0_x_in_q1 ? q_u0 : 0u;
            run_wino4x4_upsample2x_pool(buf1_, 0u, buf0_, up1_y_off, up_wino_conv_[1],
                                        cur_H, cur_W, 256, h16_u1, ky0_u1, ky1_u1);
            if (last_cl_err_ != 0) return false;
            cur_H = kept_u1 * 2;
            cur_W *= 2;
            cy0 = (cy0 - ky0_u1) * 2;
            cy1 = (cy1 - ky0_u1) * 2;
            sync_stage(tm.up1_ms);
            pace_stage(6, true);
        }

        {
            run_up0_block0_slim(up_blk_[0][0], cur_H, cur_W, cy0, cy1, sync_cb, h16_u0, up0_x_in_q1);
            if (last_cl_err_ != 0) return false;

            const size_t s0 = static_cast<size_t>(cur_H) * static_cast<size_t>(cur_W) * 128u * 2u;
            for (int j = 1; j < 3; ++j) {
                run_resblock_pool(buf0_, 0u, buf0_, s0, nullptr, 0u, buf0_, 0u,
                                  up_blk_[0][j], cur_H, cur_W, 128, 128, cy0, cy1, sync_cb, nullptr, h16_u0);
                if (last_cl_err_ != 0) return false;
            }
            sync_stage(tm.up0_ms);
            pace_stage(7, true);

            run_norm_and_conv_out(buf0_, 0u, buf0_, s0, cur_H, cur_W, cy0, cy1, sync_cb, out_layout);
            if (last_cl_err_ != 0) return false;
            sync_stage(tm.out_ms);
        }
        return last_cl_err_ == 0;
    }

    void run_mid_attn(int H, int W) {
        run_mid_attn_range(H, W, 0, H);
    }

    void run_mid_attn_range(int H, int W, int q_y0, int q_y1,
                            int gn_cy0 = -1, int gn_cy1 = -1,
                            const GlobalGnSyncFn* gn_sync_cb = nullptr) {
        if (last_cl_err_ != 0) return;
        const int HW         = H * W;
        const int H_q        = q_y1 - q_y0;
        const int Q_px       = H_q * W;
        const int q_px_start = q_y0 * W;
        if (Q_px <= 0 || q_y0 < 0 || q_y1 > H) return;

        const int D  = 512, D4 = D / 4, D8 = D / 8;
        const bool use_h16_attn = (prec_ != GemmPrecision::ALL_F32_ACC);
        const bool use_h16_proj = (prec_ == GemmPrecision::FAST_H16_CORE);
        const float kScoreMul = 4096.0f;

        const size_t k_off_bytes = 16u * 1024u * 1024u;
        const size_t o_off_bytes = 32u * 1024u * 1024u;
        const int64_t k_off1 = static_cast<int64_t>(k_off_bytes / 2u);
        const int64_t o_off4 = static_cast<int64_t>(o_off_bytes / 16u);
        const int64_t o_off8 = static_cast<int64_t>(o_off_bytes / 32u);

        const int eff_cy0 = (gn_cy0 >= 0 && gn_cy1 > gn_cy0 && gn_cy1 <= H) ? gn_cy0 : 0;
        const int eff_cy1 = (gn_cy0 >= 0 && gn_cy1 > gn_cy0 && gn_cy1 <= H) ? gn_cy1 : H;
        run_gn32_stats(buf0_, H, W, D, eff_cy0, eff_cy1, gn_sync_cb, 0u);
        if (last_cl_err_ != 0) return;
        run_gn32_apply(buf0_, mid_attn_norm_, buf_scr_, HW, D, false, 0u, 0u);

        run_conv1x1(buf_scr_, mid_attn_k_, nullptr, buf0_,      H, W, D, D, false, use_h16_proj, 0u, k_off_bytes);
        run_conv1x1(buf_scr_, mid_attn_v_, nullptr, buf_scr_b_, H, W, D, D, false, use_h16_proj, 0u, 0u);
        run_conv1x1(buf_scr_, mid_attn_q_, nullptr, buf1_,      H, W, D, D, false, use_h16_proj, 0u, 0u, q_px_start, Q_px);

        pSetArg_(k_attn_init_, 0u, sizeof(cl_mem), &buf_attn_m_);
        pSetArg_(k_attn_init_, 1u, sizeof(cl_mem), &buf_attn_l_);
        pSetArg_(k_attn_init_, 2u, sizeof(cl_mem), &buf0_);
        pSetArg_(k_attn_init_, 3u, sizeof(int), &Q_px);
        pSetArg_(k_attn_init_, 4u, sizeof(int), &D4);
        pSetArg_(k_attn_init_, 5u, sizeof(int64_t), &o_off4);
        size_t lws_i = 256u, gws_i = round_up(static_cast<size_t>(Q_px), 256u);
        enq_k(k_attn_init_, 1u, &gws_i, &lws_i, cur_tm_ ? &cur_tm_->op_attn_tr_ms : nullptr);

        if (use_h16_attn) {
            static constexpr int kTileOrder16[16] = {8, 0, 4, 12, 2, 6, 10, 14, 1, 3, 5, 7, 9, 11, 13, 15};
            const int Bc = 1024, Bc8 = Bc / 8;
            const int n_tiles = (HW + Bc - 1) / Bc;

            int order[16];
            if (n_tiles == 16) {
                for (int i = 0; i < 16; ++i) order[i] = kTileOrder16[i];
            } else {
                int idx = 0;
                const int mid = n_tiles / 2;
                order[idx++] = mid;
                for (int d = 1; idx < n_tiles; ++d) {
                    if (mid - d >= 0)      order[idx++] = mid - d;
                    if (mid + d < n_tiles) order[idx++] = mid + d;
                }
            }

            for (int ti = 0; ti < n_tiles; ++ti) {
                const int tile_id = order[ti];
                const int k0 = tile_id * Bc;
                const int valid_bc = std::min(Bc, HW - k0);
                const int valid_bc8 = (valid_bc + 7) / 8;
                const int is_first = (ti == 0) ? 1 : 0;

                pSetArg_(k_tr_tile_, 0u, sizeof(cl_mem), &buf0_);
                pSetArg_(k_tr_tile_, 1u, sizeof(cl_mem), &buf_scr2_);
                pSetArg_(k_tr_tile_, 2u, sizeof(int), &k0);
                pSetArg_(k_tr_tile_, 3u, sizeof(int), &Bc);
                pSetArg_(k_tr_tile_, 4u, sizeof(int), &HW);
                pSetArg_(k_tr_tile_, 5u, sizeof(int), &D);
                pSetArg_(k_tr_tile_, 6u, sizeof(int64_t), &k_off1);
                size_t lws_t[2] = {16u, 16u}, gws_t[2] = {static_cast<size_t>(D), static_cast<size_t>(Bc)};
                enq_k(k_tr_tile_, 2u, gws_t, lws_t, cur_tm_ ? &cur_tm_->op_attn_tr_ms : nullptr);

                run_gemm_3d(img_attn_q_h4_, img_attn_q_u4_, img_attn_kt_h4_, img_attn_kt_u4_, buf_scr_,
                            Q_px, Bc, D, 1, false, true, 0, cur_tm_ ? &cur_tm_->op_attn_qkt_ms : nullptr);

                pSetArg_(k_attn_sm_f16_, 0u, sizeof(cl_mem), &buf_scr_);
                pSetArg_(k_attn_sm_f16_, 1u, sizeof(cl_mem), &buf_attn_m_);
                pSetArg_(k_attn_sm_f16_, 2u, sizeof(cl_mem), &buf_attn_l_);
                pSetArg_(k_attn_sm_f16_, 3u, sizeof(cl_mem), &buf_attn_alpha_);
                pSetArg_(k_attn_sm_f16_, 4u, sizeof(cl_mem), &buf_attn_active_);
                pSetArg_(k_attn_sm_f16_, 5u, sizeof(int), &Q_px);
                pSetArg_(k_attn_sm_f16_, 6u, sizeof(int), &Bc8);
                pSetArg_(k_attn_sm_f16_, 7u, sizeof(int), &valid_bc);
                pSetArg_(k_attn_sm_f16_, 8u, sizeof(int), &is_first);
                pSetArg_(k_attn_sm_f16_, 9u, sizeof(float), &kScoreMul);
                size_t lws_s = 64u, gws_s = static_cast<size_t>(Q_px) * 64u;
                enq_k(k_attn_sm_f16_, 1u, &gws_s, &lws_s, cur_tm_ ? &cur_tm_->op_attn_sm_ms : nullptr);

                pSetArg_(k_attn_pv_h16k8_, 0u, sizeof(cl_mem), &img_attn_sp_u4_);
                pSetArg_(k_attn_pv_h16k8_, 1u, sizeof(cl_mem), &img_attn_v_u4_);
                pSetArg_(k_attn_pv_h16k8_, 2u, sizeof(cl_mem), &buf_attn_alpha_);
                pSetArg_(k_attn_pv_h16k8_, 3u, sizeof(cl_mem), &buf_attn_active_);
                pSetArg_(k_attn_pv_h16k8_, 4u, sizeof(cl_mem), &buf0_);
                pSetArg_(k_attn_pv_h16k8_, 5u, sizeof(int), &Q_px);
                pSetArg_(k_attn_pv_h16k8_, 6u, sizeof(int), &D8);
                pSetArg_(k_attn_pv_h16k8_, 7u, sizeof(int), &valid_bc8);
                pSetArg_(k_attn_pv_h16k8_, 8u, sizeof(int), &k0);
                pSetArg_(k_attn_pv_h16k8_, 9u, sizeof(int64_t), &o_off8);
                pSetArg_(k_attn_pv_h16k8_, 10u, sizeof(int), &HW);
                size_t lws_p[2] = {64u, 2u};
                size_t gws_p[2] = {round_up(static_cast<size_t>(D8), 64u),
                                   round_up(static_cast<size_t>((Q_px + 3) / 4), 2u)};
                enq_k(k_attn_pv_h16k8_, 2u, gws_p, lws_p, cur_tm_ ? &cur_tm_->op_attn_pv_ms : nullptr);
            }
        } else {
            const int Bc = 512, Bc4 = Bc / 4;
            for (int k0 = 0; k0 < HW; k0 += Bc) {
                const int valid_bc = std::min(Bc, HW - k0);
                const int valid_bc4 = (valid_bc + 3) / 4;
                const int is_first = (k0 == 0) ? 1 : 0;

                pSetArg_(k_tr_tile_, 0u, sizeof(cl_mem), &buf0_);
                pSetArg_(k_tr_tile_, 1u, sizeof(cl_mem), &buf_scr2_);
                pSetArg_(k_tr_tile_, 2u, sizeof(int), &k0);
                pSetArg_(k_tr_tile_, 3u, sizeof(int), &Bc);
                pSetArg_(k_tr_tile_, 4u, sizeof(int), &HW);
                pSetArg_(k_tr_tile_, 5u, sizeof(int), &D);
                pSetArg_(k_tr_tile_, 6u, sizeof(int64_t), &k_off1);
                size_t lws_t[2] = {16u, 16u}, gws_t[2] = {static_cast<size_t>(D), static_cast<size_t>(Bc)};
                enq_k(k_tr_tile_, 2u, gws_t, lws_t, cur_tm_ ? &cur_tm_->op_attn_tr_ms : nullptr);

                {
                    const int N4 = Bc / 4, K4 = D / 4;
                    pSetArg_(k_gemm_f32_o32_, 0u, sizeof(cl_mem), &img_attn_q_h4_);
                    pSetArg_(k_gemm_f32_o32_, 1u, sizeof(cl_mem), &img_attn_kt_h4_);
                    pSetArg_(k_gemm_f32_o32_, 2u, sizeof(cl_mem), &buf_scr_);
                    pSetArg_(k_gemm_f32_o32_, 3u, sizeof(int), &Q_px);
                    pSetArg_(k_gemm_f32_o32_, 4u, sizeof(int), &N4);
                    pSetArg_(k_gemm_f32_o32_, 5u, sizeof(int), &K4);
                    size_t lws_q[2] = {32u, 4u};
                    size_t gws_q[2] = {round_up(static_cast<size_t>(N4), 32u),
                                       round_up(static_cast<size_t>((Q_px + 5) / 6), 4u)};
                    enq_k(k_gemm_f32_o32_, 2u, gws_q, lws_q, cur_tm_ ? &cur_tm_->op_attn_qkt_ms : nullptr);
                }

                pSetArg_(k_attn_sm_f32_, 0u, sizeof(cl_mem), &buf_scr_);
                pSetArg_(k_attn_sm_f32_, 1u, sizeof(cl_mem), &buf_scr2_b_);
                pSetArg_(k_attn_sm_f32_, 2u, sizeof(cl_mem), &buf_attn_m_);
                pSetArg_(k_attn_sm_f32_, 3u, sizeof(cl_mem), &buf_attn_l_);
                pSetArg_(k_attn_sm_f32_, 4u, sizeof(cl_mem), &buf_attn_alpha_);
                pSetArg_(k_attn_sm_f32_, 5u, sizeof(int), &Q_px);
                pSetArg_(k_attn_sm_f32_, 6u, sizeof(int), &Bc4);
                pSetArg_(k_attn_sm_f32_, 7u, sizeof(int), &valid_bc);
                pSetArg_(k_attn_sm_f32_, 8u, sizeof(int), &is_first);
                pSetArg_(k_attn_sm_f32_, 9u, sizeof(float), &kScoreMul);
                size_t lws_s = 64u, gws_s = static_cast<size_t>(Q_px) * 64u;
                enq_k(k_attn_sm_f32_, 1u, &gws_s, &lws_s, cur_tm_ ? &cur_tm_->op_attn_sm_ms : nullptr);

                pSetArg_(k_attn_pv_f32_, 0u, sizeof(cl_mem), &img_attn_p_h4_);
                pSetArg_(k_attn_pv_f32_, 1u, sizeof(cl_mem), &img_attn_v_h4_);
                pSetArg_(k_attn_pv_f32_, 2u, sizeof(cl_mem), &buf_attn_alpha_);
                pSetArg_(k_attn_pv_f32_, 3u, sizeof(cl_mem), &buf0_);
                pSetArg_(k_attn_pv_f32_, 4u, sizeof(int), &Q_px);
                pSetArg_(k_attn_pv_f32_, 5u, sizeof(int), &D4);
                pSetArg_(k_attn_pv_f32_, 6u, sizeof(int), &valid_bc4);
                pSetArg_(k_attn_pv_f32_, 7u, sizeof(int), &k0);
                pSetArg_(k_attn_pv_f32_, 8u, sizeof(int64_t), &o_off4);
                pSetArg_(k_attn_pv_f32_, 9u, sizeof(int), &HW);
                size_t lws_p[2] = {32u, 4u};
                size_t gws_p[2] = {round_up(static_cast<size_t>(D4), 32u),
                                   round_up(static_cast<size_t>((Q_px + 5) / 6), 4u)};
                enq_k(k_attn_pv_f32_, 2u, gws_p, lws_p, cur_tm_ ? &cur_tm_->op_attn_pv_ms : nullptr);
            }
        }

        pSetArg_(k_attn_fin_, 0u, sizeof(cl_mem), &buf0_);
        pSetArg_(k_attn_fin_, 1u, sizeof(cl_mem), &buf_attn_l_);
        pSetArg_(k_attn_fin_, 2u, sizeof(cl_mem), &buf_scr_);
        pSetArg_(k_attn_fin_, 3u, sizeof(int), &Q_px);
        pSetArg_(k_attn_fin_, 4u, sizeof(int), &D4);
        pSetArg_(k_attn_fin_, 5u, sizeof(int64_t), &o_off4);
        size_t lws_f[2] = {32u, 4u}, gws_f[2] = {static_cast<size_t>(D4), round_up(static_cast<size_t>(Q_px), 4u)};
        enq_k(k_attn_fin_, 2u, gws_f, lws_f, cur_tm_ ? &cur_tm_->op_attn_tr_ms : nullptr);

        const size_t y_byte_off = static_cast<size_t>(q_px_start) * static_cast<size_t>(D) * 2u;
        run_conv1x1(buf_scr_, mid_attn_proj_, buf0_, buf0_, H_q, W, D, D, true, use_h16_proj, 0u, y_byte_off, 0, Q_px);
    }

    void run_norm_and_conv_out(cl_mem x_buf, size_t x_off, cl_mem h_buf, size_t h_off,
                               int H, int W, int cy0, int cy1, const GlobalGnSyncFn* sync_cb,
                               VaeOutputLayout out_layout = VaeOutputLayout::F32_CHW_AND_U8_HWC)
    {

        (void)h_buf;
        (void)h_off;
        if (last_cl_err_ != 0) return;
        run_gn32_stats(x_buf, H, W, 128, cy0, cy1, sync_cb, x_off);
        if (last_cl_err_ != 0) return;

        const int64_t x_off4 = static_cast<int64_t>(x_off / 8u);
        size_t lws[2] = {32u, 4u};
        size_t gws[2] = {static_cast<size_t>((W + 7) / 8) * 32u, static_cast<size_t>(cy1 - cy0) * 4u};

        if (out_layout != VaeOutputLayout::F32_CHW_AND_U8_HWC) {
            if (dma_nan_.is_dmabuf && dma_nan_.host_ptr != nullptr) {

                const uint32_t zero_val = 0u;
                std::memcpy(dma_nan_.host_ptr, &zero_val, sizeof(uint32_t));
            } else {

                check_cl(pWriteBuf_(active_q(), dma_nan_.mem, 0u, 0u, sizeof(uint32_t),
                                    &zero_u32_staging_, 0u, nullptr, nullptr),
                         "write(zero_nan_count)");
            }
            const int write_f32 = (out_layout == VaeOutputLayout::F32_CHW_AND_U8_CHW) ? 1 : 0;
            pSetArg_(k_conv_out_u8_chw_, 0u, sizeof(cl_mem), &x_buf);
            pSetArg_(k_conv_out_u8_chw_, 1u, sizeof(cl_mem), &buf_gn_stats_);
            pSetArg_(k_conv_out_u8_chw_, 2u, sizeof(cl_mem), &w_norm_out_.w);
            pSetArg_(k_conv_out_u8_chw_, 3u, sizeof(cl_mem), &w_norm_out_.b);
            pSetArg_(k_conv_out_u8_chw_, 4u, sizeof(cl_mem), &w_conv_out_.w);
            pSetArg_(k_conv_out_u8_chw_, 5u, sizeof(cl_mem), &w_conv_out_.bias);
            pSetArg_(k_conv_out_u8_chw_, 6u, sizeof(cl_mem), &dma_rgb_f32_.mem);
            pSetArg_(k_conv_out_u8_chw_, 7u, sizeof(cl_mem), &dma_rgb_u8_.mem);
            pSetArg_(k_conv_out_u8_chw_, 8u, sizeof(cl_mem), &dma_nan_.mem);
            pSetArg_(k_conv_out_u8_chw_, 9u, sizeof(int), &H);
            pSetArg_(k_conv_out_u8_chw_, 10u, sizeof(int), &W);
            pSetArg_(k_conv_out_u8_chw_, 11u, sizeof(int), &cy0);
            pSetArg_(k_conv_out_u8_chw_, 12u, sizeof(int), &cy1);
            pSetArg_(k_conv_out_u8_chw_, 13u, sizeof(int64_t), &x_off4);
            pSetArg_(k_conv_out_u8_chw_, 14u, sizeof(int), &write_f32);
            enq_k(k_conv_out_u8_chw_, 2u, gws, lws, cur_tm_ ? &cur_tm_->op_conv_out_ms : nullptr);
            return;
        }

        pSetArg_(k_conv_out_, 0u, sizeof(cl_mem), &x_buf);
        pSetArg_(k_conv_out_, 1u, sizeof(cl_mem), &buf_gn_stats_);
        pSetArg_(k_conv_out_, 2u, sizeof(cl_mem), &w_norm_out_.w);
        pSetArg_(k_conv_out_, 3u, sizeof(cl_mem), &w_norm_out_.b);
        pSetArg_(k_conv_out_, 4u, sizeof(cl_mem), &w_conv_out_.w);
        pSetArg_(k_conv_out_, 5u, sizeof(cl_mem), &w_conv_out_.bias);
        pSetArg_(k_conv_out_, 6u, sizeof(cl_mem), &dma_rgb_f32_.mem);
        pSetArg_(k_conv_out_, 7u, sizeof(cl_mem), &dma_rgb_u8_.mem);
        pSetArg_(k_conv_out_, 8u, sizeof(int), &H);
        pSetArg_(k_conv_out_, 9u, sizeof(int), &W);
        pSetArg_(k_conv_out_, 10u, sizeof(int), &cy0);
        pSetArg_(k_conv_out_, 11u, sizeof(int), &cy1);
        pSetArg_(k_conv_out_, 12u, sizeof(int64_t), &x_off4);
        enq_k(k_conv_out_, 2u, gws, lws, cur_tm_ ? &cur_tm_->op_conv_out_ms : nullptr);
    }
};

}

#endif
