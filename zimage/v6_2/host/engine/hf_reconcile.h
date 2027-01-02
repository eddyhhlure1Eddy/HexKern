#ifndef HF_RECONCILE_H
#define HF_RECONCILE_H

#include "hf_safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace hf {

struct ReconcileMetrics {
    double   snr_db       = 0.0;
    double   worst_row_db = 0.0;
    double   cosine       = 0.0;
    double   mae          = 0.0;
    double   max_abs_err  = 0.0;
    double   rms_ref      = 0.0;
    double   rms_act      = 0.0;
    uint32_t nan_count    = 0u;
    uint32_t inf_count    = 0u;
    uint32_t crc32c       = 0u;
    uint64_t fnv1a        = 0u;
    size_t   numel        = 0u;

    bool pass(double min_cos, double min_snr_db = 0.0) const {
        return nan_count == 0u && inf_count == 0u && cosine >= min_cos && snr_db >= min_snr_db;
    }
};

inline ReconcileMetrics compare_f32_arrays(const float *actual, const float *ref,
                                           size_t rows, size_t cols) {
    ReconcileMetrics m{};
    const size_t n = rows * cols;
    m.numel = n;
    if (!actual || !ref || n == 0u) return m;

    m.crc32c = crc32c_sw(actual, n * sizeof(float));
    m.fnv1a  = fnv1a_64(actual, n * sizeof(float));

    double sum_rp = 0.0;
    double sum_ep = 0.0;
    double sum_ap = 0.0;
    double dot    = 0.0;
    double sum_ae = 0.0;
    double max_ae = 0.0;
    double wrow   = 1e9;

    for (size_t r = 0; r < rows; ++r) {
        double r_rp = 0.0;
        double r_ep = 0.0;
        for (size_t c = 0; c < cols; ++c) {
            const float a = actual[r * cols + c];
            const float b = ref[r * cols + c];
            if (std::isnan(a)) { ++m.nan_count; continue; }
            if (std::isinf(a)) { ++m.inf_count; continue; }
            const double da = static_cast<double>(a);
            const double db = static_cast<double>(b);
            const double d  = da - db;
            const double ad = std::fabs(d);
            r_rp += db * db;
            r_ep += d * d;
            sum_ap += da * da;
            dot += da * db;
            sum_ae += ad;
            if (ad > max_ae) max_ae = ad;
        }
        sum_rp += r_rp;
        sum_ep += r_ep;
        const double row_db = (r_ep < 1e-30) ? 140.0 : 10.0 * std::log10((r_rp + 1e-30) / (r_ep + 1e-30));
        if (row_db < wrow) wrow = row_db;
    }

    m.snr_db       = (sum_ep < 1e-30) ? 140.0 : 10.0 * std::log10((sum_rp + 1e-30) / (sum_ep + 1e-30));
    m.worst_row_db = (rows > 0u) ? wrow : m.snr_db;
    m.cosine       = dot / (std::sqrt(sum_ap * sum_rp) + 1e-30);
    m.mae          = sum_ae / static_cast<double>(n);
    m.max_abs_err  = max_ae;
    m.rms_ref      = std::sqrt(sum_rp / static_cast<double>(n));
    m.rms_act      = std::sqrt(sum_ap / static_cast<double>(n));
    return m;
}

inline ReconcileMetrics audit_f32_stats(const float *actual, size_t n) {
    ReconcileMetrics m{};
    m.numel = n;
    if (!actual || n == 0u) return m;
    m.crc32c = crc32c_sw(actual, n * sizeof(float));
    m.fnv1a  = fnv1a_64(actual, n * sizeof(float));
    double sum_ap = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float a = actual[i];
        if (std::isnan(a)) { ++m.nan_count; continue; }
        if (std::isinf(a)) { ++m.inf_count; continue; }
        sum_ap += static_cast<double>(a) * static_cast<double>(a);
    }
    m.rms_act = std::sqrt(sum_ap / static_cast<double>(n));
    return m;
}

struct ReconcileRecord {
    std::string      tag;
    int32_t          step     = -1;
    int32_t          block_id = -1;
    size_t           rows     = 0u;
    size_t           cols     = 0u;
    ReconcileMetrics metrics;
    bool             has_ref  = false;
};

class ReconcileHook {
public:
    void set_dump_dir(const std::string &dir) { dump_dir_ = dir; }
    void set_ref_dir(const std::string &dir)  { ref_dir_ = dir; }
    void set_enabled(bool en)                 { enabled_ = en; }
    bool enabled() const                      { return enabled_; }

    ReconcileMetrics record(const std::string &tag, int32_t step, int32_t block_id,
                            const float *data, size_t rows, size_t cols,
                            const float *inline_ref = nullptr) {
        ReconcileRecord rec{};
        rec.tag      = tag;
        rec.step     = step;
        rec.block_id = block_id;
        rec.rows     = rows;
        rec.cols     = cols;

        std::vector<float> loaded_ref;
        const float *ref_ptr = inline_ref;
        if (!ref_ptr && !ref_dir_.empty()) {
            const std::string rp = make_file_path(ref_dir_, tag, step, block_id);
            std::ifstream f(rp, std::ios::binary | std::ios::ate);
            if (f) {
                const auto fsz = f.tellg();
                if (fsz == static_cast<std::streamoff>(rows * cols * sizeof(float))) {
                    loaded_ref.resize(rows * cols);
                    f.seekg(0);
                    if (f.read(reinterpret_cast<char *>(loaded_ref.data()), fsz)) {
                        ref_ptr = loaded_ref.data();
                    }
                }
            }
        }

        if (ref_ptr) {
            rec.metrics = compare_f32_arrays(data, ref_ptr, rows, cols);
            rec.has_ref = true;
        } else {
            rec.metrics = audit_f32_stats(data, rows * cols);
            rec.has_ref = false;
        }

        if (enabled_ && !dump_dir_.empty() && data && rows * cols > 0u) {
            const std::string dp = make_file_path(dump_dir_, tag, step, block_id);
            std::ofstream out(dp, std::ios::binary);
            if (out) {
                out.write(reinterpret_cast<const char *>(data),
                          static_cast<std::streamsize>(rows * cols * sizeof(float)));
            }
        }

        records_.push_back(rec);
        return rec.metrics;
    }

    const std::vector<ReconcileRecord> &records() const { return records_; }
    void clear() { records_.clear(); }

    uint32_t total_nans() const {
        uint32_t s = 0u;
        for (const auto &r : records_) s += r.metrics.nan_count + r.metrics.inf_count;
        return s;
    }

    void print_summary(FILE *fp = stdout) const {
        std::fprintf(fp, "[RECONCILE] checkpoints=%zu total_nan_inf=%u\n", records_.size(), total_nans());
        for (const auto &r : records_) {
            if (r.has_ref) {
                std::fprintf(fp, "  %-28s step=%2d blk=%2d [%zux%zu] cos=%.7f snr=%.2fdB wrow=%.2fdB max=%.3e nan=%u crc=0x%08x\n",
                             r.tag.c_str(), r.step, r.block_id, r.rows, r.cols,
                             r.metrics.cosine, r.metrics.snr_db, r.metrics.worst_row_db,
                             r.metrics.max_abs_err, r.metrics.nan_count, r.metrics.crc32c);
            } else {
                std::fprintf(fp, "  %-28s step=%2d blk=%2d [%zux%zu] rms=%.5f nan=%u crc=0x%08x fnv=0x%016llx\n",
                             r.tag.c_str(), r.step, r.block_id, r.rows, r.cols,
                             r.metrics.rms_act, r.metrics.nan_count, r.metrics.crc32c,
                             static_cast<unsigned long long>(r.metrics.fnv1a));
            }
        }
    }

private:
    static std::string make_file_path(const std::string &dir, const std::string &tag,
                                      int32_t step, int32_t block_id) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "s%d_b%d_%s.f32", step, block_id, tag.c_str());
        if (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) return dir + buf;
        return dir + "/" + buf;
    }

    bool                         enabled_ = false;
    std::string                  dump_dir_;
    std::string                  ref_dir_;
    std::vector<ReconcileRecord> records_;
};

}

#endif
