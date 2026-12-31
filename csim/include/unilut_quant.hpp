#pragma once

#include "unilut_config.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace unilut {

using Vec2f = std::array<float, V_DIM>;
using Vec2i8 = std::array<int8_t, V_DIM>;

// ============================================================================
// 2D Vector Codebook + Quantized INT8 BPCSU (0 DSP Chebyshev Search)
// ============================================================================
struct Codebook2D {
    std::vector<Vec2f> centroids_fp;   // FP32 centroids (for offline LUT build & residual)
    std::vector<Vec2i8> centroids_i8;  // INT8 quantized centroids for BPCSU hardware
    float quant_scale = 1.0f;          // max(|C|) / 127.0
    bool is_antipodal = false;         // true if C[i + N/2] == -C[i] (Mirror Consolidation)

    void quantize_for_bpcsu() {
        float max_abs = 1e-6f;
        for (const auto& c : centroids_fp) {
            max_abs = std::max(max_abs, std::max(std::abs(c[0]), std::abs(c[1])));
        }
        quant_scale = max_abs / 127.0f;
        const float inv_scale = 1.0f / quant_scale;
        centroids_i8.resize(centroids_fp.size());
        for (size_t i = 0; i < centroids_fp.size(); ++i) {
            for (int d = 0; d < V_DIM; ++d) {
                int q = static_cast<int>(std::lround(centroids_fp[i][d] * inv_scale));
                centroids_i8[i][d] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }
    }

    // Hardware BPCSU INT8 Chebyshev nearest-centroid search (0 DSPs)
    // Uses shared codebook INT8 scale to map input pair -> INT8, then computes
    // d_inf = max(|x0 - c0|, |x1 - c1|) across parallel dPE lanes.
    uint8_t bpcsu_search(const Vec2f& x, HwTelemetry* tel = nullptr) const {
        const float inv_scale = 1.0f / quant_scale;
        const int x0 = std::clamp(static_cast<int>(std::lround(x[0] * inv_scale)), -127, 127);
        const int x1 = std::clamp(static_cast<int>(std::lround(x[1] * inv_scale)), -127, 127);

        int best_dist = std::numeric_limits<int>::max();
        uint8_t best_idx = 0;

        if (is_antipodal) {
            // Mirror-aware parallel search over N/2 canonical pairs (+c and -c)
            const size_t half = centroids_i8.size() / 2;
            for (size_t r = 0; r < half; ++r) {
                const int c0 = static_cast<int>(centroids_i8[r][0]);
                const int c1 = static_cast<int>(centroids_i8[r][1]);

                const int d_pos = std::max(std::abs(x0 - c0), std::abs(x1 - c1));
                if (d_pos < best_dist) {
                    best_dist = d_pos;
                    best_idx = static_cast<uint8_t>(r);
                }
                const int d_neg = std::max(std::abs(x0 + c0), std::abs(x1 + c1));
                if (d_neg < best_dist) {
                    best_dist = d_neg;
                    best_idx = static_cast<uint8_t>(r + half);
                }
            }
            if (tel) {
                tel->bpcsu_int8_chebyshev_ops += static_cast<uint64_t>(half * 2);
                tel->est_cycles_bpcsu += static_cast<uint64_t>(
                    (half + static_cast<size_t>(BPCSU_LANES) - 1) / static_cast<size_t>(BPCSU_LANES));
            }
        } else {
            const size_t n = centroids_i8.size();
            for (size_t i = 0; i < n; ++i) {
                const int c0 = static_cast<int>(centroids_i8[i][0]);
                const int c1 = static_cast<int>(centroids_i8[i][1]);
                const int dist = std::max(std::abs(x0 - c0), std::abs(x1 - c1));
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = static_cast<uint8_t>(i);
                }
            }
            if (tel) {
                tel->bpcsu_int8_chebyshev_ops += static_cast<uint64_t>(n);
                tel->est_cycles_bpcsu += static_cast<uint64_t>(
                    (n + static_cast<size_t>(BPCSU_LANES) - 1) / static_cast<size_t>(BPCSU_LANES));
            }
        }
        return best_idx;
    }
};

// ============================================================================
// Offline Deterministic K-Means++ / Lloyd 2D Codebook Trainer
// ============================================================================
inline float sq_dist_2d(const Vec2f& a, const Vec2f& b) {
    const float d0 = a[0] - b[0];
    const float d1 = a[1] - b[1];
    return d0 * d0 + d1 * d1;
}

inline Codebook2D train_codebook_2d(const std::vector<Vec2f>& samples,
                                    int num_centroids,
                                    int max_iters = 30,
                                    float trim_percentile = 1.0f) {
    Codebook2D cb;
    cb.is_antipodal = false;
    cb.centroids_fp.assign(static_cast<size_t>(num_centroids), Vec2f{0.0f, 0.0f});
    if (samples.empty()) {
        cb.quantize_for_bpcsu();
        return cb;
    }

    // Optional percentile trimming so top-p% extreme outliers (handled by Bypass Lane)
    // do not hijack VQ centroids or blow up INT8 table dynamic range.
    std::vector<Vec2f> train_pts;
    if (trim_percentile < 0.999f && samples.size() > static_cast<size_t>(num_centroids * 2)) {
        std::vector<float> norms(samples.size());
        for (size_t i = 0; i < samples.size(); ++i) {
            norms[i] = samples[i][0] * samples[i][0] + samples[i][1] * samples[i][1];
        }
        std::vector<float> sorted_n = norms;
        const size_t cut_idx = std::min(
            sorted_n.size() - 1,
            static_cast<size_t>(std::floor(static_cast<double>(trim_percentile) * static_cast<double>(sorted_n.size()))));
        std::nth_element(sorted_n.begin(), sorted_n.begin() + static_cast<std::ptrdiff_t>(cut_idx), sorted_n.end());
        const float thresh2 = sorted_n[cut_idx];

        train_pts.reserve(samples.size());
        for (size_t i = 0; i < samples.size(); ++i) {
            if (norms[i] <= thresh2) train_pts.push_back(samples[i]);
        }
    }
    const std::vector<Vec2f>& pts = train_pts.size() >= static_cast<size_t>(num_centroids)
                                        ? train_pts
                                        : samples;

    const size_t n = pts.size();
    const size_t k = static_cast<size_t>(num_centroids);

    // Deterministic k-means++ seeding (probability proportional to D(x)^2).
    // Unlike farthest-point (argmax), k-means++ allocates centroids proportional to
    // probability mass instead of letting isolated heavy-tailed outliers steal clusters.
    std::mt19937 rng(12345u + static_cast<uint32_t>(num_centroids));
    cb.centroids_fp[0] = pts[rng() % n];
    std::vector<double> min_d2(n, std::numeric_limits<double>::max());

    for (size_t c = 1; c < k; ++c) {
        double sum_d2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double d2 = static_cast<double>(sq_dist_2d(pts[i], cb.centroids_fp[c - 1]));
            if (d2 < min_d2[i]) min_d2[i] = d2;
            sum_d2 += min_d2[i];
        }
        if (sum_d2 <= 1e-12) {
            cb.centroids_fp[c] = pts[c % n];
            continue;
        }
        std::uniform_real_distribution<double> udist(0.0, sum_d2);
        const double target = udist(rng);
        double cum = 0.0;
        size_t chosen = n - 1;
        for (size_t i = 0; i < n; ++i) {
            cum += min_d2[i];
            if (cum >= target) {
                chosen = i;
                break;
            }
        }
        cb.centroids_fp[c] = pts[chosen];
    }

    // Lloyd iterations
    std::vector<size_t> assign(n, 0);
    std::vector<Vec2f> sums(k, Vec2f{0.0f, 0.0f});
    std::vector<size_t> counts(k, 0);

    for (int iter = 0; iter < max_iters; ++iter) {
        std::fill(sums.begin(), sums.end(), Vec2f{0.0f, 0.0f});
        std::fill(counts.begin(), counts.end(), 0);

        bool changed = false;
        for (size_t i = 0; i < n; ++i) {
            float best_d2 = std::numeric_limits<float>::max();
            size_t best_c = 0;
            for (size_t c = 0; c < k; ++c) {
                const float d2 = sq_dist_2d(pts[i], cb.centroids_fp[c]);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_c = c;
                }
            }
            if (assign[i] != best_c) {
                assign[i] = best_c;
                changed = true;
            }
            sums[best_c][0] += pts[i][0];
            sums[best_c][1] += pts[i][1];
            counts[best_c]++;
        }

        for (size_t c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                const float inv = 1.0f / static_cast<float>(counts[c]);
                cb.centroids_fp[c][0] = sums[c][0] * inv;
                cb.centroids_fp[c][1] = sums[c][1] * inv;
            }
        }
        if (!changed && iter > 2) break;
    }

    cb.quantize_for_bpcsu();
    return cb;
}

// Antipodal Mirror Codebook Trainer: trains K/2 canonical centroids in upper
// half-plane, then mirrors C[r + K/2] = -C[r] for lossless 2x LUT compression.
inline Codebook2D train_antipodal_codebook_2d(const std::vector<Vec2f>& samples,
                                              int num_centroids,
                                              int max_iters = 25) {
    assert(num_centroids % 2 == 0);
    const int half = num_centroids / 2;

    std::vector<Vec2f> folded;
    folded.reserve(samples.size());
    for (const auto& s : samples) {
        if (s[0] < 0.0f || (s[0] == 0.0f && s[1] < 0.0f)) {
            folded.push_back(Vec2f{-s[0], -s[1]});
        } else {
            folded.push_back(s);
        }
    }

    Codebook2D half_cb = train_codebook_2d(folded, half, max_iters);

    Codebook2D full_cb;
    full_cb.is_antipodal = true;
    full_cb.centroids_fp.resize(static_cast<size_t>(num_centroids));
    for (int r = 0; r < half; ++r) {
        full_cb.centroids_fp[static_cast<size_t>(r)] = half_cb.centroids_fp[static_cast<size_t>(r)];
        full_cb.centroids_fp[static_cast<size_t>(r + half)] = Vec2f{
            -half_cb.centroids_fp[static_cast<size_t>(r)][0],
            -half_cb.centroids_fp[static_cast<size_t>(r)][1]
        };
    }
    full_cb.quantize_for_bpcsu();
    return full_cb;
}

// ============================================================================
// NF4 4-bit Nonlinear Quantizer Helpers (Linear 2D-LUT Compression)
// ============================================================================
inline uint8_t quantize_nf4(float norm_val) {
    uint8_t best = 0;
    float best_err = std::numeric_limits<float>::max();
    for (uint8_t i = 0; i < 16; ++i) {
        const float err = std::abs(norm_val - NF4_LEVELS[i]);
        if (err < best_err) {
            best_err = err;
            best = i;
        }
    }
    return best;
}

// ============================================================================
// Compressed Linear 2D-LUT Group (Supports both 4.50 b/p UniLUT & 10.0 b/p LUT-LLM)
// ============================================================================
struct LinearLutGroup {
    // --- Mode A: UniLUT-LLM 4-bit Mirror-Consolidated 2D-LUT (320 B/group) ---
    // 32 canonical rows x 16 weight cols packed 2x4-bit per byte = 256 bytes
    std::array<uint8_t, CA_LIN_HALF * CW_LIN / 2> lut_nf4_packed{};
    std::array<uint16_t, CA_LIN_HALF> row_scale_bf16{}; // 32 x 2 B = 64 bytes

    // --- Mode B: LUT-LLM Baseline Full INT8 2D-LUT (1024 B/group) ---
    std::array<int8_t, CA_LIN * CW_LIN> lut_int8{};
    float table_scale_int8 = 1.0f;

    // Packed 4-bit weight indices for G weight vectors (G/2 bytes = 256 B @ G=512)
    std::vector<uint8_t> w_idx_packed;

    // Lookup one weight index (4-bit) from packed array
    uint8_t get_w_idx(int local_vec_idx) const {
        const uint8_t packed = w_idx_packed[static_cast<size_t>(local_vec_idx >> 1)];
        return (local_vec_idx & 1) ? static_cast<uint8_t>((packed >> 4) & 0x0Fu)
                                   : static_cast<uint8_t>(packed & 0x0Fu);
    }

    // Hardware 2D-PSum lookup: returns dequantized dot product for (a_idx, w_idx)
    float lookup(uint8_t a_idx, uint8_t w_idx, bool use_4bit_mirror) const {
        if (use_4bit_mirror) {
            const bool neg = (a_idx >= CA_LIN_HALF);
            const uint8_t row = neg ? static_cast<uint8_t>(a_idx - CA_LIN_HALF) : a_idx;
            const size_t flat = static_cast<size_t>(row) * CW_LIN + w_idx;
            const uint8_t packed = lut_nf4_packed[flat >> 1];
            const uint8_t q4 = (flat & 1u) ? static_cast<uint8_t>((packed >> 4) & 0x0Fu)
                                           : static_cast<uint8_t>(packed & 0x0Fu);
            const float scale = bf16_to_float(row_scale_bf16[row]);
            const float val = NF4_LEVELS[q4] * scale;
            return neg ? -val : val;
        } else {
            const size_t flat = static_cast<size_t>(a_idx) * CW_LIN + w_idx;
            return static_cast<float>(lut_int8[flat]) * table_scale_int8;
        }
    }

    size_t table_bytes(bool use_4bit_mirror) const {
        return use_4bit_mirror
            ? (lut_nf4_packed.size() + row_scale_bf16.size() * sizeof(uint16_t)) // 256 + 64 = 320 B
            : (lut_int8.size() * sizeof(int8_t));                                // 1024 B
    }

    size_t index_bytes() const {
        return w_idx_packed.size(); // G / 2 = 256 B @ G=512
    }
};

// Complete Quantized Linear Projection W [out_dim x in_dim]
struct CompressedLinearLayer {
    int out_dim = 0;
    int in_dim = 0;
    int group_size = G_LIN_DEFAULT;
    Codebook2D act_codebook;
    std::vector<LinearLutGroup> groups;

    // Build compressed 2D-LUTs offline from FP32 weight W (row-major out_dim x in_dim)
    // and calibrated antipodal activation codebook C_A.
    void build_from_fp32(const std::vector<float>& W,
                         int M, int D,
                         const Codebook2D& cb_a,
                         int G = G_LIN_DEFAULT) {
        assert(D % V_DIM == 0);
        out_dim = M;
        in_dim = D;
        group_size = G;
        act_codebook = cb_a;

        const int pairs_per_row = D / V_DIM;
        const int total_w_vecs = M * pairs_per_row;
        const int num_groups = (total_w_vecs + G - 1) / G;
        groups.clear();
        groups.resize(static_cast<size_t>(num_groups));

        for (int g = 0; g < num_groups; ++g) {
            const int start = g * G;
            const int end = std::min(start + G, total_w_vecs);
            const int count = end - start;

            std::vector<Vec2f> w_vecs;
            w_vecs.reserve(static_cast<size_t>(count));
            for (int idx = start; idx < end; ++idx) {
                const int r = idx / pairs_per_row;
                const int p = idx % pairs_per_row;
                const size_t base = static_cast<size_t>(r) * static_cast<size_t>(D)
                                  + static_cast<size_t>(p * V_DIM);
                w_vecs.push_back(Vec2f{W[base], W[base + 1]});
            }

            // Train per-group weight codebook C_W (16 centroids)
            Codebook2D cb_w = train_codebook_2d(w_vecs, CW_LIN, 20);

            LinearLutGroup& grp = groups[static_cast<size_t>(g)];
            grp.w_idx_packed.assign(static_cast<size_t>((count + 1) / 2), 0u);

            // Encode each weight vector to its 4-bit centroid index
            for (int i = 0; i < count; ++i) {
                float best_d2 = std::numeric_limits<float>::max();
                uint8_t best_j = 0;
                for (uint8_t j = 0; j < CW_LIN; ++j) {
                    const float d2 = sq_dist_2d(w_vecs[static_cast<size_t>(i)], cb_w.centroids_fp[j]);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_j = j;
                    }
                }
                if (i & 1) {
                    grp.w_idx_packed[static_cast<size_t>(i >> 1)] |= static_cast<uint8_t>(best_j << 4);
                } else {
                    grp.w_idx_packed[static_cast<size_t>(i >> 1)] |= static_cast<uint8_t>(best_j & 0x0Fu);
                }
            }

            // Precompute exact FP32 2D dot-product table T[CA_LIN][CW_LIN]
            std::array<float, CA_LIN * CW_LIN> exact_t{};
            float max_abs_all = 1e-6f;
            for (int a = 0; a < CA_LIN; ++a) {
                for (int w = 0; w < CW_LIN; ++w) {
                    const float dp = cb_a.centroids_fp[static_cast<size_t>(a)][0] *
                                     cb_w.centroids_fp[static_cast<size_t>(w)][0] +
                                     cb_a.centroids_fp[static_cast<size_t>(a)][1] *
                                     cb_w.centroids_fp[static_cast<size_t>(w)][1];
                    exact_t[static_cast<size_t>(a * CW_LIN + w)] = dp;
                    max_abs_all = std::max(max_abs_all, std::abs(dp));
                }
            }

            // Populate Mode B: LUT-LLM Full INT8 2D-LUT (64 x 16 x 1B = 1024 B)
            grp.table_scale_int8 = max_abs_all / 127.0f;
            const float inv_all = 1.0f / grp.table_scale_int8;
            for (size_t i = 0; i < exact_t.size(); ++i) {
                int q = static_cast<int>(std::lround(exact_t[i] * inv_all));
                grp.lut_int8[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }

            // Populate Mode A: UniLUT-LLM 4-bit Mirror-Consolidated LUT (32 x 16 x 4b + 32 BF16)
            grp.lut_nf4_packed.fill(0u);
            for (int r = 0; r < CA_LIN_HALF; ++r) {
                float row_max = 1e-6f;
                for (int w = 0; w < CW_LIN; ++w) {
                    row_max = std::max(row_max, std::abs(exact_t[static_cast<size_t>(r * CW_LIN + w)]));
                }
                const uint16_t s_bf16 = float_to_bf16(row_max);
                grp.row_scale_bf16[static_cast<size_t>(r)] = s_bf16;
                const float s_eff = std::max(bf16_to_float(s_bf16), 1e-7f);

                for (int w = 0; w < CW_LIN; ++w) {
                    const float norm_v = std::clamp(
                        exact_t[static_cast<size_t>(r * CW_LIN + w)] / s_eff, -1.0f, 1.0f);
                    const uint8_t q4 = quantize_nf4(norm_v);
                    const size_t flat = static_cast<size_t>(r * CW_LIN + w);
                    if (flat & 1u) {
                        grp.lut_nf4_packed[flat >> 1] |= static_cast<uint8_t>(q4 << 4);
                    } else {
                        grp.lut_nf4_packed[flat >> 1] |= static_cast<uint8_t>(q4 & 0x0Fu);
                    }
                }
            }
        }
    }
};

// ============================================================================
// QLUT Non-Uniform CDF Binner for Softmax Weights S in [0, 1]
// ============================================================================
struct QlutCdfBinner {
    std::array<float, CS_BINS> bin_centers{};
    std::array<float, CS_BINS - 1> bin_edges{};

    // Calibrate non-uniform quantile bins from empirical Softmax weight samples
    void calibrate(const std::vector<float>& s_samples) {
        if (s_samples.size() < static_cast<size_t>(CS_BINS * 4)) {
            // Fallback: quadratic non-uniform spacing dense near 0 + tail coverage
            for (int b = 0; b < CS_BINS; ++b) {
                const float t0 = static_cast<float>(b) / CS_BINS;
                const float t1 = static_cast<float>(b + 1) / CS_BINS;
                const float e0 = t0 * t0;
                const float e1 = t1 * t1;
                bin_centers[static_cast<size_t>(b)] = 0.5f * (e0 + e1);
                if (b < CS_BINS - 1) bin_edges[static_cast<size_t>(b)] = e1;
            }
            return;
        }

        std::vector<float> sorted = s_samples;
        std::sort(sorted.begin(), sorted.end());
        const size_t n = sorted.size();

        // Hybrid quantile + tail protection: reserve top 6 bins for high attention weights [0.25, 1.0]
        // and allocate lower 26 bins by empirical CDF quantiles so sink/local weights never saturate.
        constexpr int LOW_BINS = CS_BINS - 6;
        float max_low = 0.25f;
        std::vector<float> low_vals;
        low_vals.reserve(n);
        for (float v : sorted) {
            if (v <= max_low) low_vals.push_back(v);
        }
        if (low_vals.size() < static_cast<size_t>(LOW_BINS * 2)) {
            low_vals = sorted;
            max_low = sorted.back();
        }

        const size_t nl = low_vals.size();
        for (int b = 0; b < LOW_BINS; ++b) {
            const size_t i0 = (static_cast<size_t>(b) * nl) / LOW_BINS;
            const size_t i1 = std::min(nl - 1, ((static_cast<size_t>(b + 1) * nl) / LOW_BINS));
            const size_t im = (i0 + i1) / 2;
            bin_centers[static_cast<size_t>(b)] = low_vals[im];
            if (b < LOW_BINS - 1) {
                bin_edges[static_cast<size_t>(b)] = low_vals[i1];
            }
        }
        bin_edges[LOW_BINS - 1] = max_low;

        // Upper 6 bins uniformly span (max_low, 1.0]
        const float tail_step = (1.0f - max_low) / 6.0f;
        for (int tb = 0; tb < 6; ++tb) {
            const int b = LOW_BINS + tb;
            const float lo = max_low + static_cast<float>(tb) * tail_step;
            const float hi = lo + tail_step;
            bin_centers[static_cast<size_t>(b)] = 0.5f * (lo + hi);
            if (b < CS_BINS - 1) {
                bin_edges[static_cast<size_t>(b)] = hi;
            }
        }
    }

    // 5-stage hardware binary comparator tree (CS_BINS = 32 -> 5 comparisons)
    uint8_t encode(float s) const {
        int lo = 0;
        int hi = CS_BINS - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s <= bin_edges[static_cast<size_t>(mid)]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return static_cast<uint8_t>(lo);
    }
};

// ============================================================================
// On-Chip Resident Bank B: Static 4 KB T_QK and 4 KB T_SV 2D-LUTs (Zero HBM!)
// ============================================================================
struct AttentionLutBank {
    Codebook2D cb_q;
    Codebook2D cb_k;
    Codebook2D cb_v;
    QlutCdfBinner s_binner;

    // Resident Bank B Tables (4 KB each in BRAM/URAM) + compact per-row/per-bin BF16 scales
    // Per-row/per-bin scaling preserves full 8-bit INT8 resolution across small-norm Q rows
    // and low-probability Softmax bins (total scale registers = 128 B + 64 B = 192 B on-chip).
    std::array<int8_t, CQ_ATTN * CK_ATTN> t_qk_i8{};        // 64 x 64 x 1 B = 4,096 B
    std::array<uint16_t, CQ_ATTN> scale_qk_row_bf16{};      // 64 x 2 B = 128 B

    std::array<int8_t, CS_BINS * CV_ATTN * V_DIM> t_sv_i8{}; // 32 x 64 x 2 x 1 B = 4,096 B
    std::array<uint16_t, CS_BINS> scale_sv_bin_bf16{};       // 32 x 2 B = 64 B

    void build_tables() {
        // Build T_QK[i, j] = C_Q[i] . C_K[j] with per-row BF16 scaling
        for (int i = 0; i < CQ_ATTN; ++i) {
            std::array<float, CK_ATTN> row_fp{};
            float row_max = 1e-6f;
            for (int j = 0; j < CK_ATTN; ++j) {
                const float dp = cb_q.centroids_fp[static_cast<size_t>(i)][0] *
                                 cb_k.centroids_fp[static_cast<size_t>(j)][0] +
                                 cb_q.centroids_fp[static_cast<size_t>(i)][1] *
                                 cb_k.centroids_fp[static_cast<size_t>(j)][1];
                row_fp[static_cast<size_t>(j)] = dp;
                row_max = std::max(row_max, std::abs(dp));
            }
            const float s = row_max / 127.0f;
            scale_qk_row_bf16[static_cast<size_t>(i)] = float_to_bf16(s);
            const float inv_s = 1.0f / std::max(bf16_to_float(scale_qk_row_bf16[static_cast<size_t>(i)]), 1e-9f);
            for (int j = 0; j < CK_ATTN; ++j) {
                int q = static_cast<int>(std::lround(row_fp[static_cast<size_t>(j)] * inv_s));
                t_qk_i8[static_cast<size_t>(i * CK_ATTN + j)] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
        }

        // Build T_SV[b, j, d] = bin_center[b] * C_V[j, d] with per-bin BF16 scaling
        for (int b = 0; b < CS_BINS; ++b) {
            const float sb = s_binner.bin_centers[static_cast<size_t>(b)];
            std::array<float, CV_ATTN * V_DIM> bin_fp{};
            float bin_max = 1e-7f;
            for (int j = 0; j < CV_ATTN; ++j) {
                for (int d = 0; d < V_DIM; ++d) {
                    const float val = sb * cb_v.centroids_fp[static_cast<size_t>(j)][d];
                    const size_t local = static_cast<size_t>(j * V_DIM + d);
                    bin_fp[local] = val;
                    bin_max = std::max(bin_max, std::abs(val));
                }
            }
            const float s = bin_max / 127.0f;
            scale_sv_bin_bf16[static_cast<size_t>(b)] = float_to_bf16(s);
            const float inv_s = 1.0f / std::max(bf16_to_float(scale_sv_bin_bf16[static_cast<size_t>(b)]), 1e-9f);
            for (int j = 0; j < CV_ATTN; ++j) {
                for (int d = 0; d < V_DIM; ++d) {
                    const size_t local = static_cast<size_t>(j * V_DIM + d);
                    const size_t idx = static_cast<size_t>((b * CV_ATTN + j) * V_DIM + d);
                    int q = static_cast<int>(std::lround(bin_fp[local] * inv_s));
                    t_sv_i8[idx] = static_cast<int8_t>(std::clamp(q, -127, 127));
                }
            }
        }
    }

    inline float lookup_qk(uint8_t q_idx, uint8_t k_idx) const {
        const int8_t q = t_qk_i8[static_cast<size_t>(q_idx) * CK_ATTN + k_idx];
        return static_cast<float>(q) * bf16_to_float(scale_qk_row_bf16[q_idx]);
    }

    inline Vec2f lookup_sv(uint8_t s_bin, uint8_t v_idx) const {
        const size_t base = (static_cast<size_t>(s_bin) * CV_ATTN + v_idx) * V_DIM;
        const float s = bf16_to_float(scale_sv_bin_bf16[s_bin]);
        return Vec2f{
            static_cast<float>(t_sv_i8[base]) * s,
            static_cast<float>(t_sv_i8[base + 1]) * s
        };
    }
};

// ============================================================================
// Sparse Outlier Residual Record (6 Bytes per Top-p% Pair: 2B idx + 2x BF16)
// ============================================================================
struct SparsePairResidual {
    uint16_t pair_idx = 0;
    uint16_t d0_bf16 = 0;
    uint16_t d1_bf16 = 0;
};

// Extract top-p% highest residual-error v=2 pairs for the Sparse Bypass Lane
inline std::vector<SparsePairResidual> extract_top_p_residuals(
    const float* vec,
    int head_dim,
    const std::vector<uint8_t>& centroid_indices,
    const Codebook2D& cb,
    float outlier_ratio) {
    std::vector<SparsePairResidual> out;
    const int n_pairs = head_dim / V_DIM;
    if (outlier_ratio <= 0.0f || n_pairs <= 0) return out;

    const int k = std::clamp(
        static_cast<int>(std::ceil(static_cast<float>(n_pairs) * outlier_ratio)),
        1, n_pairs);

    struct PairErr {
        int pair_idx;
        float err2;
        float d0;
        float d1;
    };
    std::vector<PairErr> errs;
    errs.reserve(static_cast<size_t>(n_pairs));

    for (int p = 0; p < n_pairs; ++p) {
        const Vec2f& c = cb.centroids_fp[centroid_indices[static_cast<size_t>(p)]];
        const float d0 = vec[p * V_DIM]     - c[0];
        const float d1 = vec[p * V_DIM + 1] - c[1];
        errs.push_back({p, d0 * d0 + d1 * d1, d0, d1});
    }

    std::partial_sort(errs.begin(), errs.begin() + k, errs.end(),
                      [](const PairErr& a, const PairErr& b) { return a.err2 > b.err2; });

    out.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        if (errs[static_cast<size_t>(i)].err2 > 1e-10f) {
            out.push_back(SparsePairResidual{
                static_cast<uint16_t>(errs[static_cast<size_t>(i)].pair_idx),
                float_to_bf16(errs[static_cast<size_t>(i)].d0),
                float_to_bf16(errs[static_cast<size_t>(i)].d1)
            });
        }
    }
    return out;
}

} // namespace unilut
