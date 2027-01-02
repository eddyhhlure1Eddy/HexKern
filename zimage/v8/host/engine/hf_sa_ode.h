#ifndef HF_SA_ODE_H
#define HF_SA_ODE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <vector>
#include "hf_host_hotpath_neon_v5p2.h"

namespace hf {

struct SaOdeConfig {
    double              flow_shift      = 3.0;
    double              multiplier      = 1.0;
    int                 predictor_order = 3;
    int                 corrector_order = 4;
    bool                simple_order_2  = false;
    std::vector<double> sigmas;
};

inline double time_snr_shift(double shift, double t) {
    if (shift == 1.0) return t;
    return (shift * t) / (1.0 + (shift - 1.0) * t);
}

inline std::vector<double> make_imggen_shifted_sigmas(int steps = 5, double shift = 3.0) {
    std::vector<double> sigmas(static_cast<size_t>(steps + 1), 0.0);
    for (int i = 0; i < steps; ++i) {
        const double t = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
        sigmas[static_cast<size_t>(i)] = time_snr_shift(shift, t);
    }
    sigmas[static_cast<size_t>(steps)] = 0.0;
    return sigmas;
}

inline double sa_log_beta(double a, double b) {
    return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
}

inline double sa_incbeta(double x, double a, double b) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (std::fabs(d) < 1e-30) d = 1e-30;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= 200; ++m) {
        const int m2 = 2 * m;
        double aa = static_cast<double>(m) * (b - static_cast<double>(m)) * x /
                    ((qam + static_cast<double>(m2)) * (a + static_cast<double>(m2)));
        d = 1.0 + aa * d;
        if (std::fabs(d) < 1e-30) d = 1e-30;
        c = 1.0 + aa / c;
        if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + static_cast<double>(m)) * (qab + static_cast<double>(m)) * x /
             ((a + static_cast<double>(m2)) * (qap + static_cast<double>(m2)));
        d = 1.0 + aa * d;
        if (std::fabs(d) < 1e-30) d = 1e-30;
        c = 1.0 + aa / c;
        if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 3e-7) break;
    }
    return std::exp(a * std::log(x) + b * std::log(1.0 - x) - sa_log_beta(a, b)) / a * h;
}

inline double sa_beta_cdf(double x, double a, double b) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    return (x < (a + 1.0) / (a + b + 2.0)) ? sa_incbeta(x, a, b) : (1.0 - sa_incbeta(1.0 - x, b, a));
}

inline double sa_beta_ppf(double u, double a, double b) {
    if (u <= 0.0) return 0.0;
    if (u >= 1.0) return 1.0;
    double x = 0.5;
    const double lb = sa_log_beta(a, b);
    for (int i = 0; i < 30; ++i) {
        const double f = sa_beta_cdf(x, a, b) - u;
        if (std::fabs(f) < 1e-10) break;
        const double df = std::exp((a - 1.0) * std::log(x) + (b - 1.0) * std::log(1.0 - x) - lb);
        x -= f / df;
        if (x <= 0.0) x = 1e-10;
        if (x >= 1.0) x = 1.0 - 1e-10;
    }
    return x;
}

inline std::vector<double> make_imggen_beta_sigmas(int steps = 5, double shift = 3.0,
                                                   double alpha = 0.6, double beta = 0.6) {
    std::vector<double> res;
    res.reserve(static_cast<size_t>(steps + 1));
    int last_t = -1;
    for (int i = 0; i < steps; ++i) {
        const double u = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
        const int t_idx = static_cast<int>(std::floor(sa_beta_ppf(u, alpha, beta) * 999.0 + 0.5));
        if (t_idx != last_t) {
            res.push_back(time_snr_shift(shift, (static_cast<double>(t_idx) + 1.0) / 1000.0));
            last_t = t_idx;
        }
    }
    res.push_back(0.0);
    if (res.size() > 1u && res[0] >= 1.0) {
        res[0] = time_snr_shift(shift, 1.0 - 1e-4);
    }
    return res;
}

inline std::vector<double> offset_first_sigma_for_snr(const std::vector<double> &sigmas,
                                                      double shift = 3.0,
                                                      double percent_offset = 1e-4) {
    std::vector<double> out = sigmas;
    if (out.size() > 1u && out[0] >= 1.0) {
        out[0] = time_snr_shift(shift, 1.0 - percent_offset);
    }
    return out;
}

inline double const_sigma_to_half_log_snr(double sigma) {
    if (sigma <= 0.0) return 1e9;
    if (sigma >= 1.0) return -1e9;
    return std::log((1.0 - sigma) / sigma);
}

inline std::vector<double> sa_ode_exp_coeffs(double s, double t, int order) {
    const double h = t - s;
    const double exp_nh = std::exp(-h);
    std::vector<double> prod(static_cast<size_t>(order), 0.0);
    double tp = 1.0, sp = 1.0;
    for (int p = 0; p < order; ++p) {
        prod[static_cast<size_t>(p)] = tp - sp * exp_nh;
        tp *= t;
        sp *= s;
    }

    std::vector<double> fact(static_cast<size_t>(order), 1.0);
    for (int p = 1; p < order; ++p) fact[static_cast<size_t>(p)] = fact[static_cast<size_t>(p - 1)] * static_cast<double>(p);

    std::vector<double> out(static_cast<size_t>(order), 0.0);
    for (int p = 0; p < order; ++p) {
        double acc = 0.0;
        for (int q = 0; q <= p; ++q) {
            const double sign = (((p - q) & 1) == 0) ? 1.0 : -1.0;
            const double coeff = sign * (fact[static_cast<size_t>(p)] / fact[static_cast<size_t>(q)]);
            acc += coeff * prod[static_cast<size_t>(q)];
        }
        out[static_cast<size_t>(p)] = acc;
    }
    return out;
}

inline std::vector<double> solve_linear_system(std::vector<double> A, std::vector<double> b, int n) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double max_v = std::fabs(A[static_cast<size_t>(col * n + col)]);
        for (int r = col + 1; r < n; ++r) {
            const double v = std::fabs(A[static_cast<size_t>(r * n + col)]);
            if (v > max_v) { max_v = v; piv = r; }
        }
        if (piv != col) {
            for (int c = col; c < n; ++c) {
                std::swap(A[static_cast<size_t>(col * n + c)], A[static_cast<size_t>(piv * n + c)]);
            }
            std::swap(b[static_cast<size_t>(col)], b[static_cast<size_t>(piv)]);
        }
        const double diag = A[static_cast<size_t>(col * n + col)];
        for (int r = col + 1; r < n; ++r) {
            const double fac = A[static_cast<size_t>(r * n + col)] / diag;
            A[static_cast<size_t>(r * n + col)] = 0.0;
            for (int c = col + 1; c < n; ++c) {
                A[static_cast<size_t>(r * n + c)] -= fac * A[static_cast<size_t>(col * n + c)];
            }
            b[static_cast<size_t>(r)] -= fac * b[static_cast<size_t>(col)];
        }
    }
    std::vector<double> x(static_cast<size_t>(n), 0.0);
    for (int r = n - 1; r >= 0; --r) {
        double acc = b[static_cast<size_t>(r)];
        for (int c = r + 1; c < n; ++c) acc -= A[static_cast<size_t>(r * n + c)] * x[static_cast<size_t>(c)];
        x[static_cast<size_t>(r)] = acc / A[static_cast<size_t>(r * n + r)];
    }
    return x;
}

inline std::vector<double> sa_ode_b_coeffs(double sigma_next,
                                           const std::vector<double> &curr_lambdas,
                                           double lambda_s, double lambda_t,
                                           bool simple_order_2 = false,
                                           bool is_corrector = false) {
    const int n = static_cast<int>(curr_lambdas.size());
    const double alpha_t = sigma_next * std::exp(lambda_t);
    if (simple_order_2 && n == 2) {
        const double h = lambda_t - lambda_s;
        if (is_corrector) {
            const double b1 = alpha_t * (0.5 * h);
            const double b2 = alpha_t * (-std::expm1(-h)) - b1;
            return {b2, b1};
        } else {
            const double b2 = alpha_t * (0.5 * h * h) / (curr_lambdas[0] - lambda_s);
            const double b1 = alpha_t * (-std::expm1(-h)) - b2;
            return {b2, b1};
        }
    }
    const std::vector<double> rhs = sa_ode_exp_coeffs(lambda_s, lambda_t, n);

    std::vector<double> vt(static_cast<size_t>(n * n), 1.0);
    for (int j = 0; j < n; ++j) {
        double pwr = 1.0;
        for (int p = 0; p < n; ++p) {
            vt[static_cast<size_t>(p * n + j)] = pwr;
            pwr *= curr_lambdas[static_cast<size_t>(j)];
        }
    }
    std::vector<double> lag = solve_linear_system(std::move(vt), rhs, n);
    for (double &v : lag) v *= alpha_t;
    return lag;
}

class SaOdeScheduler {
public:
    explicit SaOdeScheduler(const SaOdeConfig &cfg) : cfg_(cfg) {
        raw_sigmas_ = cfg.sigmas.empty() ? make_imggen_shifted_sigmas(5, cfg.flow_shift) : cfg.sigmas;
        sigmas_     = offset_first_sigma_for_snr(raw_sigmas_, cfg.flow_shift, 1e-4);
        lambdas_.resize(sigmas_.size());
        for (size_t i = 0; i < sigmas_.size(); ++i) {
            lambdas_[i] = const_sigma_to_half_log_snr(sigmas_[i]);
        }
        lower_order_to_end_ = (!sigmas_.empty() && sigmas_.back() == 0.0);
        max_used_order_     = std::max(cfg_.predictor_order, cfg_.corrector_order);
    }

    int num_steps() const {
        return (sigmas_.size() > 1u) ? static_cast<int>(sigmas_.size() - 1u) : 0;
    }

    double sigma(int step_idx) const { return sigmas_[static_cast<size_t>(step_idx)]; }
    double timestep(int step_idx) const { return sigmas_[static_cast<size_t>(step_idx)] * cfg_.multiplier; }
    const std::vector<double> &sigmas() const { return sigmas_; }
    const std::vector<double> &lambdas() const { return lambdas_; }

    using VelocityFn = std::function<bool(int step_idx, double sigma_i,
                                          const std::vector<float> &x_in,
                                          std::vector<float> &v_out)>;

    bool run(const std::vector<float> &x_init, const VelocityFn &eval_velocity,
             std::vector<float> &x_final) const {
        const size_t N = x_init.size();
        const int steps = num_steps();
        if (steps <= 0) {
            x_final = x_init;
            return true;
        }

        hotpath_v5p2::SaOdeRingStateV5p2 st;
        st.init_from(x_init.data(), N);
        std::vector<float> v_out(N, 0.0f);

        for (int i = 0; i < steps; ++i) {
            const double sig_i = sigmas_[static_cast<size_t>(i)];
            const double sig_n = sigmas_[static_cast<size_t>(i + 1)];

            if (!eval_velocity(i, sig_i, st.x_pred, v_out)) return false;

            float *den_slot = st.push_slot();
            hotpath_v5p2::sa_ode_denoised_neon_f64w(st.x_pred.data(), v_out.data(), sig_i, den_slot, N);

            const int cur_hist = static_cast<int>(std::min<uint32_t>(st.ring_count, static_cast<uint32_t>(max_used_order_)));
            int pred_ord = std::min(cfg_.predictor_order, cur_hist);
            int corr_ord = (i == 0 || sig_n == 0.0) ? 0 : std::min(cfg_.corrector_order, cur_hist);

            if (lower_order_to_end_) {
                pred_ord = std::min(pred_ord, static_cast<int>(sigmas_.size()) - 2 - i);
                corr_ord = std::min(corr_ord, static_cast<int>(sigmas_.size()) - 1 - i);
            }

            if (corr_ord <= 0) {
                hotpath_v5p2::stream_copy_f32_neon(st.x_state.data(), st.x_pred.data(), N);
            } else {
                std::vector<double> cur_lam(static_cast<size_t>(corr_ord));
                for (int j = 0; j < corr_ord; ++j) {
                    cur_lam[static_cast<size_t>(j)] = lambdas_[static_cast<size_t>(i - corr_ord + 1 + j)];
                }
                const auto b = sa_ode_b_coeffs(sig_i, cur_lam,
                                               lambdas_[static_cast<size_t>(i - 1)],
                                               lambdas_[static_cast<size_t>(i)],
                                               cfg_.simple_order_2, true);
                const double ratio = sig_i / sigmas_[static_cast<size_t>(i - 1)];
                const float *ptrs[4] = {};
                for (int j = 0; j < corr_ord; ++j) {
                    ptrs[j] = st.recent_ptr(static_cast<uint32_t>(corr_ord), static_cast<uint32_t>(j));
                }
                hotpath_v5p2::sa_ode_linear_combine_neon_f64w(
                    st.x_state.data(), ratio, ptrs, b.data(), corr_ord, st.x_state.data(), N);
            }

            if (sig_n == 0.0) {
                hotpath_v5p2::stream_copy_f32_neon(st.x_pred.data(), st.recent_ptr(1u, 0u), N);
            } else {
                std::vector<double> cur_lam(static_cast<size_t>(pred_ord));
                for (int j = 0; j < pred_ord; ++j) {
                    cur_lam[static_cast<size_t>(j)] = lambdas_[static_cast<size_t>(i - pred_ord + 1 + j)];
                }
                const auto b = sa_ode_b_coeffs(sig_n, cur_lam,
                                               lambdas_[static_cast<size_t>(i)],
                                               lambdas_[static_cast<size_t>(i + 1)],
                                               cfg_.simple_order_2, false);
                const double ratio = sig_n / sig_i;
                const float *ptrs[4] = {};
                for (int j = 0; j < pred_ord; ++j) {
                    ptrs[j] = st.recent_ptr(static_cast<uint32_t>(pred_ord), static_cast<uint32_t>(j));
                }
                hotpath_v5p2::sa_ode_linear_combine_neon_f64w(
                    st.x_state.data(), ratio, ptrs, b.data(), pred_ord, st.x_pred.data(), N);
            }
        }

        x_final = std::move(st.x_pred);
        return true;
    }

private:
    SaOdeConfig         cfg_;
    std::vector<double> raw_sigmas_;
    std::vector<double> sigmas_;
    std::vector<double> lambdas_;
    bool                lower_order_to_end_ = true;
    int                 max_used_order_     = 4;
};

}

#endif
