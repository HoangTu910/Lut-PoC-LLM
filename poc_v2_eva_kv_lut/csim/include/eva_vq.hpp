#pragma once

#include "eva_config.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace evakv {

using Vec2f = std::array<float, V_DIM>;

// ============================================================================
// Bit-Exact N-Bit Packing Helpers (Supports 4-bit and 5-bit VQ Indices)
// ============================================================================
inline void set_nbits(std::vector<uint8_t>& buf, size_t idx, int nbits, uint8_t val) {
    const size_t bit_pos = idx * static_cast<size_t>(nbits);
    const size_t byte_pos = bit_pos >> 3;
    const unsigned shift = static_cast<unsigned>(bit_pos & 7u);
    const uint32_t mask = (1u << nbits) - 1u;

    uint32_t cur = static_cast<uint32_t>(buf[byte_pos]);
    if (byte_pos + 1 < buf.size()) {
        cur |= static_cast<uint32_t>(buf[byte_pos + 1]) << 8;
    }
    cur &= ~(mask << shift);
    cur |= (static_cast<uint32_t>(val) & mask) << shift;
    buf[byte_pos] = static_cast<uint8_t>(cur & 0xFFu);
    if (byte_pos + 1 < buf.size()) {
        buf[byte_pos + 1] = static_cast<uint8_t>((cur >> 8) & 0xFFu);
    }
}

inline uint8_t get_nbits(const std::vector<uint8_t>& buf, size_t idx, int nbits) {
    const size_t bit_pos = idx * static_cast<size_t>(nbits);
    const size_t byte_pos = bit_pos >> 3;
    const unsigned shift = static_cast<unsigned>(bit_pos & 7u);
    const uint32_t mask = (1u << nbits) - 1u;

    uint32_t cur = static_cast<uint32_t>(buf[byte_pos]);
    if (byte_pos + 1 < buf.size()) {
        cur |= static_cast<uint32_t>(buf[byte_pos + 1]) << 8;
    }
    return static_cast<uint8_t>((cur >> shift) & mask);
}

// ============================================================================
// 2D Codebook + Deterministic K-Means++ Trainer (BF16 Hardware Storage)
// ============================================================================
inline float sq_dist_2d(const Vec2f& a, const Vec2f& b) {
    const float d0 = a[0] - b[0];
    const float d1 = a[1] - b[1];
    return d0 * d0 + d1 * d1;
}

struct Codebook2D {
    std::vector<Vec2f> centroids; // Stored as BF16-rounded values on-chip

    uint8_t encode(const Vec2f& x) const {
        float best_d2 = std::numeric_limits<float>::max();
        uint8_t best_k = 0;
        for (size_t k = 0; k < centroids.size(); ++k) {
            const float d2 = sq_dist_2d(x, centroids[k]);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k = static_cast<uint8_t>(k);
            }
        }
        return best_k;
    }

    size_t bf16_bytes() const {
        return centroids.size() * static_cast<size_t>(V_DIM) * sizeof(uint16_t);
    }
};

inline Codebook2D train_codebook_2d(const std::vector<Vec2f>& samples,
                                    int num_centroids,
                                    int max_iters = 30,
                                    float trim_percentile = 1.0f) {
    Codebook2D cb;
    cb.centroids.assign(static_cast<size_t>(num_centroids), Vec2f{0.0f, 0.0f});
    if (samples.empty()) return cb;

    std::vector<Vec2f> trimmed;
    if (trim_percentile < 0.999f && samples.size() > static_cast<size_t>(num_centroids * 2)) {
        std::vector<float> norms(samples.size());
        for (size_t i = 0; i < samples.size(); ++i) {
            norms[i] = samples[i][0] * samples[i][0] + samples[i][1] * samples[i][1];
        }
        std::vector<float> sn = norms;
        const size_t cut = std::min(sn.size() - 1,
            static_cast<size_t>(std::floor(static_cast<double>(trim_percentile) * static_cast<double>(sn.size()))));
        std::nth_element(sn.begin(), sn.begin() + static_cast<std::ptrdiff_t>(cut), sn.end());
        const float thresh = sn[cut];
        trimmed.reserve(samples.size());
        for (size_t i = 0; i < samples.size(); ++i) {
            if (norms[i] <= thresh) trimmed.push_back(samples[i]);
        }
    }
    const std::vector<Vec2f>& pts = trimmed.size() >= static_cast<size_t>(num_centroids) ? trimmed : samples;
    const size_t n = pts.size();
    const size_t k = static_cast<size_t>(num_centroids);

    // Deterministic k-means++ seeding
    std::mt19937 rng(202607u + static_cast<uint32_t>(num_centroids));
    cb.centroids[0] = pts[rng() % n];
    std::vector<double> min_d2(n, std::numeric_limits<double>::max());

    for (size_t c = 1; c < k; ++c) {
        double sum_d2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double d2 = static_cast<double>(sq_dist_2d(pts[i], cb.centroids[c - 1]));
            if (d2 < min_d2[i]) min_d2[i] = d2;
            sum_d2 += min_d2[i];
        }
        if (sum_d2 <= 1e-12) {
            cb.centroids[c] = pts[c % n];
            continue;
        }
        std::uniform_real_distribution<double> udist(0.0, sum_d2);
        const double target = udist(rng);
        double cum = 0.0;
        size_t chosen = n - 1;
        for (size_t i = 0; i < n; ++i) {
            cum += min_d2[i];
            if (cum >= target) { chosen = i; break; }
        }
        cb.centroids[c] = pts[chosen];
    }

    // Lloyd iterations
    std::vector<size_t> assign(n, 0), counts(k, 0);
    std::vector<Vec2f> sums(k, Vec2f{0.0f, 0.0f});
    for (int iter = 0; iter < max_iters; ++iter) {
        std::fill(sums.begin(), sums.end(), Vec2f{0.0f, 0.0f});
        std::fill(counts.begin(), counts.end(), 0);
        bool changed = false;
        for (size_t i = 0; i < n; ++i) {
            float best_d2 = std::numeric_limits<float>::max();
            size_t best_c = 0;
            for (size_t c = 0; c < k; ++c) {
                const float d2 = sq_dist_2d(pts[i], cb.centroids[c]);
                if (d2 < best_d2) { best_d2 = d2; best_c = c; }
            }
            if (assign[i] != best_c) { assign[i] = best_c; changed = true; }
            sums[best_c][0] += pts[i][0];
            sums[best_c][1] += pts[i][1];
            counts[best_c]++;
        }
        for (size_t c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                const float inv = 1.0f / static_cast<float>(counts[c]);
                cb.centroids[c][0] = sums[c][0] * inv;
                cb.centroids[c][1] = sums[c][1] * inv;
            }
        }
        if (!changed && iter > 2) break;
    }

    // Round stored on-chip codebook to BF16 for hardware bit-accuracy
    for (auto& c : cb.centroids) {
        c[0] = round_to_bf16(c[0]);
        c[1] = round_to_bf16(c[1]);
    }
    return cb;
}

// ============================================================================
// EVA (ISCA'26) VQ Weight Projection Layer (2.56 b/p @ Kw=32 | 2.06 b/p @ Kw=16)
// Stores ONLY shared Weight Codebook WC + per-row BF16 rho + packed VQ indices!
// ============================================================================
struct EvaLinearLayer {
    int out_dim = 0;
    int in_dim = 0;
    int kw = KW_LIN_DEFAULT;
    int bits_per_idx = 5;

    Codebook2D wc;                     // Shared Weight Codebook [kw x 2] (BF16)
    std::vector<uint16_t> row_rho_bf16; // Per-row RMS scale [out_dim] (BF16)
    std::vector<uint8_t> idx_packed;   // Bit-packed 4-bit or 5-bit weight indices
    size_t exact_idx_bytes = 0;

    void build_from_fp32(const std::vector<float>& W, int M, int D, int num_centroids) {
        assert(D % V_DIM == 0);
        out_dim = M;
        in_dim = D;
        kw = num_centroids;
        bits_per_idx = (kw <= 16) ? 4 : 5;

        const int pairs_per_row = D / V_DIM;
        const size_t total_vecs = static_cast<size_t>(M) * static_cast<size_t>(pairs_per_row);

        // Step 1: Per-row RMS normalization (equalizes row dynamic range before VQ)
        row_rho_bf16.resize(static_cast<size_t>(M));
        std::vector<Vec2f> norm_vecs;
        norm_vecs.reserve(total_vecs);

        for (int r = 0; r < M; ++r) {
            const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(D);
            double sum_sq = 0.0;
            for (int c = 0; c < D; ++c) {
                const double wv = static_cast<double>(W[row_off + static_cast<size_t>(c)]);
                sum_sq += wv * wv;
            }
            const float rho = std::max(static_cast<float>(std::sqrt(sum_sq / static_cast<double>(D))), 1e-6f);
            row_rho_bf16[static_cast<size_t>(r)] = float_to_bf16(rho);
            const float inv_rho = 1.0f / bf16_to_float(row_rho_bf16[static_cast<size_t>(r)]);

            for (int p = 0; p < pairs_per_row; ++p) {
                const size_t base = row_off + static_cast<size_t>(p * V_DIM);
                norm_vecs.push_back(Vec2f{W[base] * inv_rho, W[base + 1] * inv_rho});
            }
        }

        // Step 2: Train shared Weight Codebook WC on all normalized sub-vectors
        wc = train_codebook_2d(norm_vecs, kw, 25, 1.0f);

        // Step 3: Bit-pack VQ indices
        exact_idx_bytes = (total_vecs * static_cast<size_t>(bits_per_idx) + 7u) / 8u;
        idx_packed.assign(exact_idx_bytes + 1u, 0u);
        for (size_t i = 0; i < total_vecs; ++i) {
            const uint8_t idx = wc.encode(norm_vecs[i]);
            set_nbits(idx_packed, i, bits_per_idx, idx);
        }
    }

    inline uint8_t get_idx(int row, int pair_idx) const {
        const size_t flat = static_cast<size_t>(row) * static_cast<size_t>(in_dim / V_DIM)
                          + static_cast<size_t>(pair_idx);
        return get_nbits(idx_packed, flat, bits_per_idx);
    }

    size_t codebook_and_scale_bytes() const {
        return wc.bf16_bytes() + row_rho_bf16.size() * sizeof(uint16_t);
    }
};

// ============================================================================
// 8-Bank Conflict-Free Output Codebook (OC) SRAM (EVA ISCA'26)
// Partitions sub-vectors across NUM_OC_BANKS by bank_id = s % NUM_OC_BANKS.
// ============================================================================
struct BankedOutputCodebook {
    int n_subvecs = 0;
    int kw = 0;
    std::array<std::vector<float>, NUM_OC_BANKS> banks;

    void allocate(int num_subvecs, int codebook_size) {
        n_subvecs = num_subvecs;
        kw = codebook_size;
        const int per_bank = (num_subvecs + NUM_OC_BANKS - 1) / NUM_OC_BANKS;
        for (int b = 0; b < NUM_OC_BANKS; ++b) {
            banks[static_cast<size_t>(b)].assign(static_cast<size_t>(per_bank * kw), 0.0f);
        }
    }

    inline void write(int s, int k, float val) {
        const int b = s % NUM_OC_BANKS;
        const int local_s = s / NUM_OC_BANKS;
        banks[static_cast<size_t>(b)][static_cast<size_t>(local_s * kw + k)] = round_to_bf16(val);
    }

    inline float read(int s, uint8_t k) const {
        const int b = s % NUM_OC_BANKS;
        const int local_s = s / NUM_OC_BANKS;
        return banks[static_cast<size_t>(b)][static_cast<size_t>(local_s * kw + k)];
    }
};

// ============================================================================
// Sparse Outlier Residual Record (6 Bytes per Top-1% Pair: 2B idx + 2x BF16)
// ============================================================================
struct SparsePairResidual {
    uint16_t pair_idx = 0;
    uint16_t d0_bf16 = 0;
    uint16_t d1_bf16 = 0;
};

inline std::vector<SparsePairResidual> extract_sparse_residuals_norm(
    const std::vector<float>& vec_whitened,
    float rho,
    const std::vector<uint8_t>& indices,
    const Codebook2D& cb,
    float outlier_ratio) {
    std::vector<SparsePairResidual> out;
    const int n_pairs = static_cast<int>(vec_whitened.size()) / V_DIM;
    if (outlier_ratio <= 0.0f || n_pairs <= 0) return out;

    const int k = std::clamp(
        static_cast<int>(std::ceil(static_cast<float>(n_pairs) * outlier_ratio)), 1, n_pairs);

    struct PairErr { int p; float err2, d0, d1; };
    std::vector<PairErr> errs;
    errs.reserve(static_cast<size_t>(n_pairs));

    for (int p = 0; p < n_pairs; ++p) {
        const Vec2f& c = cb.centroids[indices[static_cast<size_t>(p)]];
        const float d0 = vec_whitened[static_cast<size_t>(p * V_DIM)]     - rho * c[0];
        const float d1 = vec_whitened[static_cast<size_t>(p * V_DIM + 1)] - rho * c[1];
        errs.push_back({p, d0 * d0 + d1 * d1, d0, d1});
    }

    std::partial_sort(errs.begin(), errs.begin() + k, errs.end(),
                      [](const PairErr& a, const PairErr& b) { return a.err2 > b.err2; });

    out.reserve(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        if (errs[static_cast<size_t>(i)].err2 > 1e-10f) {
            out.push_back(SparsePairResidual{
                static_cast<uint16_t>(errs[static_cast<size_t>(i)].p),
                float_to_bf16(errs[static_cast<size_t>(i)].d0),
                float_to_bf16(errs[static_cast<size_t>(i)].d1)
            });
        }
    }
    return out;
}

} // namespace evakv
