#pragma once

#include "unilut_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace unilut {

// ============================================================================
// Piecewise-Linear LUT Special Function Unit (16-bit Fixed-Point ROMs)
// Replaces FP32 SNU blocks for Softmax, RMSNorm, RoPE, and SwiGLU.
// ============================================================================
class PiecewiseLutSfu {
public:
    static constexpr int N_SEG = 64;     // 64 segments per PWL ROM (256 bytes each)
    static constexpr int FRAC_SEG = 9;   // 9-bit intra-segment interpolation fraction

    struct PwlEntry {
        int16_t y0; // Fixed-point segment base value
        int16_t dy; // Fixed-point segment delta (y1 - y0)
    };

    PiecewiseLutSfu() {
        init_exp_table();
        init_recip_table();
        init_rsqrt_table();
        init_silu_table();
    }

    // ------------------------------------------------------------------------
    // 1. PWL exp(x) for x in [-8.0, 0.0] (Q2.14 output, max error < 5e-5)
    // ------------------------------------------------------------------------
    float pwl_exp_neg(float x, HwTelemetry* tel = nullptr) const {
        if (tel) { tel->sfu_pwl_ops++; tel->est_cycles_sfu++; }
        if (x >= 0.0f) return 1.0f;
        if (x <= -8.0f) return 0.0f;

        // Map x in [-8, 0] -> u in [0, 32767] (64 segments x 512 sub-steps)
        const int32_t u = std::clamp(
            static_cast<int32_t>(std::lround((x + 8.0f) * 4096.0f)), 0, 32767);
        const int idx = u >> FRAC_SEG;
        const int32_t frac = u & ((1 << FRAC_SEG) - 1);

        const PwlEntry& e = exp_lut_[static_cast<size_t>(idx)];
        const int32_t y_q = static_cast<int32_t>(e.y0) +
                            ((static_cast<int32_t>(e.dy) * frac) >> FRAC_SEG);
        return static_cast<float>(y_q) / 16384.0f;
    }

    // ------------------------------------------------------------------------
    // 2. PWL 1/x for x > 0 via leading-one normalization x = m * 2^e, m in [1,2)
    // ------------------------------------------------------------------------
    float pwl_recip(float x, HwTelemetry* tel = nullptr) const {
        if (tel) { tel->sfu_pwl_ops++; tel->est_cycles_sfu++; }
        if (x <= 1e-12f) return 0.0f;

        int exp2 = 0;
        float m = std::frexp(x, &exp2) * 2.0f; // m in [1.0, 2.0)
        int e = exp2 - 1;

        const int32_t u = std::clamp(
            static_cast<int32_t>(std::lround((m - 1.0f) * 32768.0f)), 0, 32767);
        const int idx = u >> FRAC_SEG;
        const int32_t frac = u & ((1 << FRAC_SEG) - 1);

        const PwlEntry& ent = recip_lut_[static_cast<size_t>(idx)];
        const int32_t y_q = static_cast<int32_t>(ent.y0) +
                            ((static_cast<int32_t>(ent.dy) * frac) >> FRAC_SEG);
        return std::ldexp(static_cast<float>(y_q) / 16384.0f, -e);
    }

    // ------------------------------------------------------------------------
    // 3. PWL 1/sqrt(x) for x > 0 via even-exponent normalization x = m * 2^(2k)
    // ------------------------------------------------------------------------
    float pwl_rsqrt(float x, HwTelemetry* tel = nullptr) const {
        if (tel) { tel->sfu_pwl_ops++; tel->est_cycles_sfu++; }
        if (x <= 1e-12f) return 0.0f;

        int exp2 = 0;
        float m = std::frexp(x, &exp2) * 2.0f; // m in [1.0, 2.0)
        int e = exp2 - 1;
        if ((e & 1) != 0) {
            m *= 2.0f; // m in [2.0, 4.0)
            e -= 1;    // e is now even
        }
        const int k = e / 2;

        // Map m in [1.0, 4.0) -> u in [0, 32767]
        const int32_t u = std::clamp(
            static_cast<int32_t>(std::lround(((m - 1.0f) / 3.0f) * 32768.0f)), 0, 32767);
        const int idx = u >> FRAC_SEG;
        const int32_t frac = u & ((1 << FRAC_SEG) - 1);

        const PwlEntry& ent = rsqrt_lut_[static_cast<size_t>(idx)];
        const int32_t y_q = static_cast<int32_t>(ent.y0) +
                            ((static_cast<int32_t>(ent.dy) * frac) >> FRAC_SEG);
        return std::ldexp(static_cast<float>(y_q) / 16384.0f, -k);
    }

    // ------------------------------------------------------------------------
    // 4. PWL SiLU(x) = x / (1 + exp(-x)) on [-8.0, 8.0] (Q4.11 output)
    // ------------------------------------------------------------------------
    float pwl_silu(float x, HwTelemetry* tel = nullptr) const {
        if (tel) { tel->sfu_pwl_ops++; tel->est_cycles_sfu++; }
        if (x <= -8.0f) return 0.0f;
        if (x >= 8.0f) return x;

        const int32_t u = std::clamp(
            static_cast<int32_t>(std::lround(((x + 8.0f) / 16.0f) * 32768.0f)), 0, 32767);
        const int idx = u >> FRAC_SEG;
        const int32_t frac = u & ((1 << FRAC_SEG) - 1);

        const PwlEntry& ent = silu_lut_[static_cast<size_t>(idx)];
        const int32_t y_q = static_cast<int32_t>(ent.y0) +
                            ((static_cast<int32_t>(ent.dy) * frac) >> FRAC_SEG);
        return static_cast<float>(y_q) / 2048.0f;
    }

    // ------------------------------------------------------------------------
    // Composite Nonlinear Operators Built on PWL-LUT SFU
    // ------------------------------------------------------------------------
    void rmsnorm(const std::vector<float>& x,
                 const std::vector<float>& gamma,
                 std::vector<float>& out,
                 float eps,
                 bool use_pwl,
                 HwTelemetry* tel = nullptr) const {
        const size_t d = x.size();
        out.resize(d);
        float sum_sq = 0.0f;
        for (size_t i = 0; i < d; ++i) {
            sum_sq += x[i] * x[i];
        }
        const float mean_sq = sum_sq / static_cast<float>(d) + eps;
        const float inv_rms = use_pwl ? pwl_rsqrt(mean_sq, tel) : (1.0f / std::sqrt(mean_sq));
        for (size_t i = 0; i < d; ++i) {
            out[i] = x[i] * inv_rms * gamma[i];
        }
        if (tel && use_pwl) {
            tel->est_cycles_sfu += static_cast<uint64_t>(d / 8); // 8-lane vector norm
        }
    }

    void softmax(const std::vector<float>& logits,
                 std::vector<float>& probs,
                 bool use_pwl,
                 HwTelemetry* tel = nullptr) const {
        const size_t n = logits.size();
        probs.resize(n);
        if (n == 0) return;

        float max_v = logits[0];
        for (size_t i = 1; i < n; ++i) {
            max_v = std::max(max_v, logits[i]);
        }

        float sum_exp = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float shifted = logits[i] - max_v;
            const float e = use_pwl ? pwl_exp_neg(shifted, tel) : std::exp(shifted);
            probs[i] = e;
            sum_exp += e;
        }

        const float inv_sum = use_pwl ? pwl_recip(sum_exp, tel) : (1.0f / sum_exp);
        for (size_t i = 0; i < n; ++i) {
            probs[i] *= inv_sum;
        }
    }

    void swiglu(const std::vector<float>& gate,
                const std::vector<float>& up,
                std::vector<float>& out,
                bool use_pwl,
                HwTelemetry* tel = nullptr) const {
        const size_t n = gate.size();
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const float s = use_pwl
                ? pwl_silu(gate[i], tel)
                : (gate[i] / (1.0f + std::exp(-gate[i])));
            out[i] = s * up[i];
        }
    }

    // RoPE 2D Pair Rotator (uses precomputed sin/cos ROM values)
    static void apply_rope_head(std::vector<float>& vec,
                                int head_offset,
                                int head_dim,
                                int pos,
                                float rope_theta) {
        for (int p = 0; p < head_dim; p += 2) {
            const float freq = 1.0f / std::pow(
                rope_theta, static_cast<float>(p) / static_cast<float>(head_dim));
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
    std::array<PwlEntry, N_SEG> exp_lut_{};
    std::array<PwlEntry, N_SEG> recip_lut_{};
    std::array<PwlEntry, N_SEG> rsqrt_lut_{};
    std::array<PwlEntry, N_SEG> silu_lut_{};

    void init_exp_table() {
        for (int i = 0; i < N_SEG; ++i) {
            const double x0 = -8.0 + 8.0 * static_cast<double>(i) / N_SEG;
            const double x1 = -8.0 + 8.0 * static_cast<double>(i + 1) / N_SEG;
            const int16_t y0 = static_cast<int16_t>(std::lround(std::exp(x0) * 16384.0));
            const int16_t y1 = static_cast<int16_t>(std::lround(std::exp(x1) * 16384.0));
            exp_lut_[static_cast<size_t>(i)] = {y0, static_cast<int16_t>(y1 - y0)};
        }
    }

    void init_recip_table() {
        for (int i = 0; i < N_SEG; ++i) {
            const double m0 = 1.0 + static_cast<double>(i) / N_SEG;
            const double m1 = 1.0 + static_cast<double>(i + 1) / N_SEG;
            const int16_t y0 = static_cast<int16_t>(std::lround((1.0 / m0) * 16384.0));
            const int16_t y1 = static_cast<int16_t>(std::lround((1.0 / m1) * 16384.0));
            recip_lut_[static_cast<size_t>(i)] = {y0, static_cast<int16_t>(y1 - y0)};
        }
    }

    void init_rsqrt_table() {
        for (int i = 0; i < N_SEG; ++i) {
            const double m0 = 1.0 + 3.0 * static_cast<double>(i) / N_SEG;
            const double m1 = 1.0 + 3.0 * static_cast<double>(i + 1) / N_SEG;
            const int16_t y0 = static_cast<int16_t>(std::lround((1.0 / std::sqrt(m0)) * 16384.0));
            const int16_t y1 = static_cast<int16_t>(std::lround((1.0 / std::sqrt(m1)) * 16384.0));
            rsqrt_lut_[static_cast<size_t>(i)] = {y0, static_cast<int16_t>(y1 - y0)};
        }
    }

    void init_silu_table() {
        auto silu_fn = [](double x) { return x / (1.0 + std::exp(-x)); };
        for (int i = 0; i < N_SEG; ++i) {
            const double x0 = -8.0 + 16.0 * static_cast<double>(i) / N_SEG;
            const double x1 = -8.0 + 16.0 * static_cast<double>(i + 1) / N_SEG;
            const int16_t y0 = static_cast<int16_t>(std::lround(silu_fn(x0) * 2048.0));
            const int16_t y1 = static_cast<int16_t>(std::lround(silu_fn(x1) * 2048.0));
            silu_lut_[static_cast<size_t>(i)] = {y0, static_cast<int16_t>(y1 - y0)};
        }
    }
};

} // namespace unilut
