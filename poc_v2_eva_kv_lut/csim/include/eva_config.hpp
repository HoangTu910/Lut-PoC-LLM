#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace evakv {

// ============================================================================
// Core Hardware & EVA-KV-LUT Architectural Constants (PoC v2 — R1)
// ============================================================================
constexpr int V_DIM = 2;              // Sub-vector dim (aligned to 2D RoPE pairs)
constexpr int KW_LIN_DEFAULT = 32;    // EVA Weight Codebook size (5-bit idx -> 2.50 b/p base)
constexpr int CK_PRE_ROPE = 16;       // Pre-RoPE Key centroids (4-bit idx -> 2.00 b/elem)
constexpr int CV_PRE_ROPE = 16;       // Value centroids (4-bit idx -> 2.00 b/elem)
constexpr int NUM_OC_BANKS = 8;       // Conflict-free banked Output Codebook SRAM banks
constexpr int NLI_ENTRIES = 259;      // ICLR'26 NLI SRAM entries (10 hardware comparators)
constexpr int SPARTA_TOPP_BINS = 64;  // HPCA'27 SPARTA 64-bin Top-p dynamic KV pruner

// ============================================================================
// Bit-Accurate BF16 Helpers (C++17 & Vitis HLS friendly, zero UB)
// ============================================================================
inline uint16_t float_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_float(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float round_to_bf16(float f) {
    return bf16_to_float(float_to_bf16(f));
}

// ============================================================================
// Model & Accelerator Configuration (Supports Ablations & Edge Presets)
// ============================================================================
struct EvaModelConfig {
    int d_model = 256;
    int n_heads = 4;
    int n_kv_heads = 2;
    int head_dim = 64;
    int d_ff = 512;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-5f;

    // v2 Architectural Knobs
    int kw_lin = KW_LIN_DEFAULT;      // 32 (2.56 b/p) or 16 (2.06 b/p)
    bool use_pre_rope_vq = true;      // true: Pre-RoPE SO(2) folding; false: Post-RoPE ablation
    bool use_nli_sfu = true;          // true: NLI 259-entry; false: FP32 SFU
    float top_p_prune = 0.98f;        // SPARTA 64-bin Top-p threshold (1.0 = no pruning)
    float outlier_ratio = 0.01f;      // 1% Sparse Outlier Bypass Lane (<5% DSP)
    int sink_tokens = 4;              // First 4 tokens protected in BF16 Sink Buffer
};

// ============================================================================
// Hardware Telemetry & Analytical Performance Counters (v2 EVA-KV-LUT)
// ============================================================================
struct EvaTelemetry {
    // Compute ops
    uint64_t gemm_core_macs_linear = 0;   // EVA X * WC (tiny GEMM)
    uint64_t gemm_core_macs_attn = 0;     // Q * C_K and H * C_V (tiny GEMM)
    uint64_t add_tree_lookups_linear = 0; // Add-Only OC lookups (0 multipliers!)
    uint64_t add_tree_lookups_attn = 0;   // Banked OC QK lookups + SV histogram adds
    uint64_t bypass_mac_ops = 0;          // 1% Sparse Outlier + Sink BF16 MACs
    uint64_t nli_sfu_ops = 0;             // NLI 259-entry 10-comparator ops
    uint64_t oc_bank_conflicts = 0;       // Verified 0 with 8-bank sub-vector partitioning

    // Top-p KV pruning stats
    uint64_t kv_v_tokens_total = 0;
    uint64_t kv_v_tokens_pruned = 0;

    // Off-chip HBM/DDR traffic (bytes)
    uint64_t hbm_bytes_lin_indices = 0;
    uint64_t hbm_bytes_lin_codebook = 0;
    uint64_t hbm_bytes_kv_indices = 0;    // 2.0 b/elem Pre-RoPE K/V indices + per-token rho
    uint64_t hbm_bytes_kv_sparse = 0;     // 1% Sparse outlier COO records
    uint64_t hbm_bytes_kv_sink = 0;       // 4 Sink tokens BF16

    // Reference baselines
    uint64_t ref_fp16_lin_bytes = 0;
    uint64_t ref_lutllm_lin_bytes = 0;    // 10.00 b/p LUT-LLM
    uint64_t ref_v1_unilut_lin_bytes = 0; //  4.50 b/p v1 UniLUT-LLM
    uint64_t ref_fp16_kv_bytes = 0;       // 16.00 b/e FP16 KV

    void reset() { *this = EvaTelemetry{}; }

    uint64_t total_lin_bytes() const { return hbm_bytes_lin_indices + hbm_bytes_lin_codebook; }
    uint64_t total_kv_bytes() const { return hbm_bytes_kv_indices + hbm_bytes_kv_sparse + hbm_bytes_kv_sink; }

    double linear_bpp() const {
        return (ref_fp16_lin_bytes > 0)
            ? (static_cast<double>(total_lin_bytes()) / (static_cast<double>(ref_fp16_lin_bytes) / 2.0)) * 8.0
            : 0.0;
    }

    double kv_bpe() const {
        return (ref_fp16_kv_bytes > 0)
            ? (static_cast<double>(total_kv_bytes()) / (static_cast<double>(ref_fp16_kv_bytes) / 2.0)) * 8.0
            : 0.0;
    }

    double kv_prune_pct() const {
        return (kv_v_tokens_total > 0)
            ? (static_cast<double>(kv_v_tokens_pruned) / static_cast<double>(kv_v_tokens_total)) * 100.0
            : 0.0;
    }

    void print_report(const std::string& label) const {
        const double bpp = linear_bpp();
        const double bpe = kv_bpe();
        const double red_lutllm = (ref_lutllm_lin_bytes > 0)
            ? (1.0 - static_cast<double>(total_lin_bytes()) / static_cast<double>(ref_lutllm_lin_bytes)) * 100.0 : 0.0;
        const double red_v1 = (ref_v1_unilut_lin_bytes > 0)
            ? (1.0 - static_cast<double>(total_lin_bytes()) / static_cast<double>(ref_v1_unilut_lin_bytes)) * 100.0 : 0.0;
        const double kv_comp = (total_kv_bytes() > 0)
            ? static_cast<double>(ref_fp16_kv_bytes) / static_cast<double>(total_kv_bytes()) : 0.0;

        std::cout << "\n================ EVA-KV-LUT Telemetry [" << label << "] ================\n";
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  [Unified Compute & Conflict-Free Banked OC]\n";
        std::cout << "    Codebook GEMM Core MACs (Lin/Attn) : " << gemm_core_macs_linear
                  << " / " << gemm_core_macs_attn << "\n";
        std::cout << "    Add-Only Tree Lookups (Lin/Attn)   : " << add_tree_lookups_linear
                  << " / " << add_tree_lookups_attn << " (0 mults)\n";
        std::cout << "    1% Sparse & Sink Bypass MACs       : " << bypass_mac_ops << " (BF16)\n";
        std::cout << "    NLI 259-Entry SFU Ops              : " << nli_sfu_ops << " (10 comparators)\n";
        std::cout << "    OC SRAM Bank Conflicts             : " << oc_bank_conflicts << " (8-bank partitioned)\n";
        std::cout << "    SPARTA 64-Bin Top-p V-Prune Rate   : " << kv_prune_pct() << "% V-tokens skipped\n";
        std::cout << "  [Off-Chip HBM/DDR Traffic]\n";
        std::cout << "    Linear HBM Traffic                 : " << total_lin_bytes()
                  << " B  (" << bpp << " bit/param)\n";
        std::cout << "      -> vs LUT-LLM (10.0 b/p)         : -" << red_lutllm << "% HBM traffic\n";
        std::cout << "      -> vs PoC v1  ( 4.5 b/p)         : -" << red_v1 << "% HBM traffic\n";
        std::cout << "    KV-Cache Effective Read Traffic    : " << total_kv_bytes()
                  << " B  (" << bpe << " bit/elem | " << kv_comp << "x vs FP16)\n";
        std::cout << "      - 2-bit Pre-RoPE Idx + rho       : " << hbm_bytes_kv_indices << " B\n";
        std::cout << "      - 1% Sparse Outliers             : " << hbm_bytes_kv_sparse << " B\n";
        std::cout << "      - Sink Token BF16 Buffer         : " << hbm_bytes_kv_sink << " B\n";
        std::cout << "=========================================================================\n";
    }
};

// ============================================================================
// Numerical Accuracy Metrics
// ============================================================================
struct AccuracyMetrics {
    double mse = 0.0;
    double rmse = 0.0;
    double max_abs_err = 0.0;
    double cosine_sim = 1.0;
    double sqnr_db = 100.0;
};

inline AccuracyMetrics compute_accuracy(const std::vector<float>& ref,
                                        const std::vector<float>& approx) {
    AccuracyMetrics m;
    const size_t n = std::min(ref.size(), approx.size());
    if (n == 0) return m;

    double sum_sq_err = 0.0, sum_sq_ref = 0.0, sum_sq_app = 0.0, dot = 0.0, max_e = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double a = static_cast<double>(approx[i]);
        const double e = r - a;
        sum_sq_err += e * e;
        sum_sq_ref += r * r;
        sum_sq_app += a * a;
        dot += r * a;
        max_e = std::max(max_e, std::abs(e));
    }
    m.mse = sum_sq_err / static_cast<double>(n);
    m.rmse = std::sqrt(m.mse);
    m.max_abs_err = max_e;
    const double denom = std::sqrt(sum_sq_ref * sum_sq_app);
    m.cosine_sim = (denom > 1e-12) ? (dot / denom) : 1.0;
    m.sqnr_db = (sum_sq_err > 1e-15 && sum_sq_ref > 1e-15)
        ? 10.0 * std::log10(sum_sq_ref / sum_sq_err) : 100.0;
    return m;
}

} // namespace evakv
