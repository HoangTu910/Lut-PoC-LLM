#pragma once

#include "eva_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <vector>

namespace evakv {

// ============================================================================
// ICLR'26 NLI: Calibration-Free Non-Uniform Linear Interpolation SFU
// 259 SRAM Entries + 10 Hardware Comparators (handles [-150, +150] outliers!)
// Breakpoints are placed using curvature-optimal density |f''(x)|^(1/3), the
// asymptotic optimal solution of NLI's O(MN^2) dynamic programming solver.
// ============================================================================
struct NliTable259 {
    std::array<float, NLI_ENTRIES> xs{};
    std::array<float, NLI_ENTRIES> ys{};
    std::array<float, NLI_ENTRIES - 1> slopes{}; // precomputed (y[i+1]-y[i])/(x[i+1]-x[i]) -> 0 div!
    float x_min = 0.0f;
    float x_max = 1.0f;

    void build_optimal(double xmin, double xmax, const std::function<double(double)>& fn) {
        x_min = static_cast<float>(xmin);
        x_max = static_cast<float>(xmax);

        constexpr int GRID = 4096;
        const double h = (xmax - xmin) / static_cast<double>(GRID);
        std::vector<double> cum(GRID + 1, 0.0);

        for (int i = 1; i <= GRID; ++i) {
            const double xc = xmin + (static_cast<double>(i) - 0.5) * h;
            const double f_m = fn(xc - 0.5 * h);
            const double f_0 = fn(xc);
            const double f_p = fn(xc + 0.5 * h);
            const double d2 = std::abs(f_p - 2.0 * f_0 + f_m) / (0.25 * h * h);
            // Curvature-optimal breakpoint density |f''(x)|^(1/3) + small floor for flat tails
            const double density = std::cbrt(d2) + 1e-3;
            cum[static_cast<size_t>(i)] = cum[static_cast<size_t>(i - 1)] + density * h;
        }
        const double total_mass = cum[GRID];

        xs[0] = static_cast<float>(xmin);
        xs[NLI_ENTRIES - 1] = static_cast<float>(xmax);
        int g = 0;
        for (int k = 1; k < NLI_ENTRIES - 1; ++k) {
            const double target = (static_cast<double>(k) / static_cast<double>(NLI_ENTRIES - 1)) * total_mass;
            while (g < GRID - 1 && cum[static_cast<size_t>(g + 1)] < target) {
                ++g;
            }
            const double c0 = cum[static_cast<size_t>(g)];
            const double c1 = cum[static_cast<size_t>(g + 1)];
            const double alpha = (c1 > c0 + 1e-15) ? (target - c0) / (c1 - c0) : 0.0;
            const double xk = xmin + (static_cast<double>(g) + alpha) * h;
            xs[static_cast<size_t>(k)] = static_cast<float>(xk);
        }

        // Enforce strict monotonicity after float rounding
        for (int k = 1; k < NLI_ENTRIES; ++k) {
            if (xs[static_cast<size_t>(k)] <= xs[static_cast<size_t>(k - 1)]) {
                xs[static_cast<size_t>(k)] = std::nextafter(xs[static_cast<size_t>(k - 1)], x_max);
            }
        }

        for (int k = 0; k < NLI_ENTRIES; ++k) {
            ys[static_cast<size_t>(k)] = static_cast<float>(fn(static_cast<double>(xs[static_cast<size_t>(k)])));
        }
        for (int k = 0; k < NLI_ENTRIES - 1; ++k) {
            const float dx = xs[static_cast<size_t>(k + 1)] - xs[static_cast<size_t>(k)];
            slopes[static_cast<size_t>(k)] = (dx > 1e-12f)
                ? (ys[static_cast<size_t>(k + 1)] - ys[static_cast<size_t>(k)]) / dx
                : 0.0f;
        }
    }

    // 10-comparator hardware binary search (ceil(log2(258)) = 9 <= 10 stages)
    inline float eval(float x) const {
        if (x <= x_min) return ys[0];
        if (x >= x_max) return ys[NLI_ENTRIES - 1];

        int lo = 0;
        int hi = NLI_ENTRIES - 2; // segment index in [0..257]
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (xs[static_cast<size_t>(mid)] <= x) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        return ys[static_cast<size_t>(lo)] +
               (x - xs[static_cast<size_t>(lo)]) * slopes[static_cast<size_t>(lo)];
    }
};

// ============================================================================
// Calibration-Free NLI SFU + SPARTA 64-Bin Top-p Dynamic KV Pruner
// ============================================================================
class NliSfuUnit {
public:
    NliSfuUnit() {
        exp_tbl_.build_optimal(-150.0, 0.0, [](double x) { return std::exp(x); });
        recip_tbl_.build_optimal(1.0, 2.0, [](double m) { return 1.0 / m; });
        rsqrt_tbl_.build_optimal(1.0, 4.0, [](double m) { return 1.0 / std::sqrt(m); });
        silu_tbl_.build_optimal(-150.0, 150.0, [](double x) {
            return (x < -40.0) ? 0.0 : (x / (1.0 + std::exp(-x)));
        });
    }

    float nli_exp_neg(float x, EvaTelemetry* tel = nullptr) const {
        if (tel) tel->nli_sfu_ops++;
        if (x >= 0.0f) return 1.0f;
        if (x <= -150.0f) return 0.0f;
        return exp_tbl_.eval(x);
    }

    float nli_recip(float x, EvaTelemetry* tel = nullptr) const {
        if (tel) tel->nli_sfu_ops++;
        if (x <= 1e-12f) return 0.0f;
        int exp2 = 0;
        const float m = std::frexp(x, &exp2) * 2.0f; // [1.0, 2.0)
        return std::ldexp(recip_tbl_.eval(m), -(exp2 - 1));
    }

    float nli_rsqrt(float x, EvaTelemetry* tel = nullptr) const {
        if (tel) tel->nli_sfu_ops++;
        if (x <= 1e-12f) return 0.0f;
        int exp2 = 0;
        float m = std::frexp(x, &exp2) * 2.0f;
        int e = exp2 - 1;
        if ((e & 1) != 0) { m *= 2.0f; e -= 1; }
        return std::ldexp(rsqrt_tbl_.eval(m), -(e / 2));
    }

    float nli_silu(float x, EvaTelemetry* tel = nullptr) const {
        if (tel) tel->nli_sfu_ops++;
        if (x <= -150.0f) return 0.0f;
        if (x >= 150.0f) return x;
        return silu_tbl_.eval(x);
    }

    void rmsnorm(const std::vector<float>& x, const std::vector<float>& gamma,
                 std::vector<float>& out, float eps, bool use_nli, EvaTelemetry* tel = nullptr) const {
        const size_t d = x.size();
        out.resize(d);
        float sum_sq = 0.0f;
        for (size_t i = 0; i < d; ++i) sum_sq += x[i] * x[i];
        const float mean_sq = sum_sq / static_cast<float>(d) + eps;
        const float inv_rms = use_nli ? nli_rsqrt(mean_sq, tel) : (1.0f / std::sqrt(mean_sq));
        for (size_t i = 0; i < d; ++i) out[i] = x[i] * inv_rms * gamma[i];
    }

    void softmax(const std::vector<float>& logits, std::vector<float>& probs,
                 bool use_nli, EvaTelemetry* tel = nullptr) const {
        const size_t n = logits.size();
        probs.resize(n);
        if (n == 0) return;
        float max_v = logits[0];
        for (size_t i = 1; i < n; ++i) max_v = std::max(max_v, logits[i]);
        float sum_exp = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float e = use_nli ? nli_exp_neg(logits[i] - max_v, tel) : std::exp(logits[i] - max_v);
            probs[i] = e;
            sum_exp += e;
        }
        const float inv_sum = use_nli ? nli_recip(sum_exp, tel) : (1.0f / sum_exp);
        for (size_t i = 0; i < n; ++i) probs[i] *= inv_sum;
    }

    void swiglu(const std::vector<float>& gate, const std::vector<float>& up,
                std::vector<float>& out, bool use_nli, EvaTelemetry* tel = nullptr) const {
        const size_t n = gate.size();
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const float s = use_nli ? nli_silu(gate[i], tel) : (gate[i] / (1.0f + std::exp(-gate[i])));
            out[i] = s * up[i];
        }
    }

    // SPARTA (HPCA'27) 64-Bin Top-p Dynamic KV Pruner: O(L) single-pass histogram, zero sort!
    static void sparta_top_p_prune(std::vector<float>& probs,
                                   std::vector<uint8_t>& active_mask,
                                   float top_p,
                                   int sink_tokens,
                                   EvaTelemetry* tel = nullptr) {
        const size_t n = probs.size();
        active_mask.assign(n, 1u);
        if (top_p >= 0.9999f || static_cast<int>(n) <= sink_tokens + 4) {
            if (tel) tel->kv_v_tokens_total += static_cast<uint64_t>(n);
            return;
        }

        // Pass 1: 64-bin sqrt-spaced histogram over [0, 1]
        std::array<float, SPARTA_TOPP_BINS> bin_mass{};
        auto prob_to_bin = [](float p) -> int {
            const float clamped = std::clamp(p, 0.0f, 1.0f);
            return std::clamp(static_cast<int>(std::sqrt(clamped) * static_cast<float>(SPARTA_TOPP_BINS - 1)),
                              0, SPARTA_TOPP_BINS - 1);
        };
        for (size_t t = 0; t < n; ++t) {
            bin_mass[static_cast<size_t>(prob_to_bin(probs[t]))] += probs[t];
        }

        // Pass 2: Top-down scan to find threshold bin capturing >= top_p probability mass
        float cum = 0.0f;
        int cut_bin = 0;
        for (int b = SPARTA_TOPP_BINS - 1; b >= 0; --b) {
            cum += bin_mass[static_cast<size_t>(b)];
            if (cum >= top_p) {
                cut_bin = b;
                break;
            }
        }

        // Pass 3: Mark active tokens (always keep sink tokens) & renormalize
        float kept_sum = 0.0f;
        uint64_t pruned = 0;
        for (size_t t = 0; t < n; ++t) {
            if (static_cast<int>(t) < sink_tokens || prob_to_bin(probs[t]) >= cut_bin) {
                active_mask[t] = 1u;
                kept_sum += probs[t];
            } else {
                active_mask[t] = 0u;
                probs[t] = 0.0f;
                pruned++;
            }
        }
        if (kept_sum > 1e-12f) {
            const float inv = 1.0f / kept_sum;
            for (size_t t = 0; t < n; ++t) {
                if (active_mask[t]) probs[t] *= inv;
            }
        }
        if (tel) {
            tel->kv_v_tokens_total += static_cast<uint64_t>(n);
            tel->kv_v_tokens_pruned += pruned;
        }
    }

    static void apply_rope_head(std::vector<float>& vec, int head_offset, int head_dim, int pos, float rope_theta) {
        for (int p = 0; p < head_dim; p += 2) {
            const float freq = 1.0f / std::pow(rope_theta, static_cast<float>(p) / static_cast<float>(head_dim));
            const float angle = static_cast<float>(pos) * freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const float x0 = vec[static_cast<size_t>(head_offset + p)];
            const float x1 = vec[static_cast<size_t>(head_offset + p + 1)];
            vec[static_cast<size_t>(head_offset + p)]     = x0 * c - x1 * s;
            vec[static_cast<size_t>(head_offset + p + 1)] = x0 * s + x1 * c;
        }
    }

private:
    NliTable259 exp_tbl_;
    NliTable259 recip_tbl_;
    NliTable259 rsqrt_tbl_;
    NliTable259 silu_tbl_;
};

} // namespace evakv
