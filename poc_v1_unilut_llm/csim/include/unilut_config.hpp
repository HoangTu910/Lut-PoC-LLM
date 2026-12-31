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

namespace unilut {

constexpr int V_DIM = 2;
constexpr int CA_LIN = 64;
constexpr int CA_LIN_HALF = CA_LIN / 2;
constexpr int CW_LIN = 16;
constexpr int G_LIN_DEFAULT = 512;

constexpr int CQ_ATTN = 64;
constexpr int CK_ATTN = 64;
constexpr int CV_ATTN = 64;
constexpr int CS_BINS = 32;

constexpr int NUM_MUX_CLUSTERS = 8;
constexpr int BPCSU_LANES = 16;

constexpr std::array<float, 16> NF4_LEVELS = {{
    -1.0000f, -0.7230f, -0.5251f, -0.3949f,
    -0.2844f, -0.1848f, -0.0911f,  0.0000f,
     0.0796f,  0.1609f,  0.2461f,  0.3379f,
     0.4407f,  0.5626f,  0.7230f,  1.0000f
}};

inline uint16_t float_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    bits += rounding_bias;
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

struct ModelConfig {
    int d_model = 256;
    int n_heads = 4;
    int n_kv_heads = 2;
    int head_dim = 64;
    int d_ff = 512;
    int max_seq_len = 256;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-5f;

    int group_size = G_LIN_DEFAULT;
    bool use_4bit_mirror_lut = true;
    bool use_aa_covq_attn = true;
    bool use_pwl_sfu = true;
    float outlier_ratio = 0.02f;
    int sink_tokens = 4;
};

struct HwTelemetry {
    uint64_t lut_lookups_linear = 0;
    uint64_t lut_lookups_attn_qk = 0;
    uint64_t lut_lookups_attn_sv = 0;
    uint64_t bpcsu_int8_chebyshev_ops = 0;
    uint64_t bypass_mac_ops = 0;
    uint64_t sfu_pwl_ops = 0;
    uint64_t fp32_fallback_mac_ops = 0;

    uint64_t hbm_bytes_linear_lut = 0;
    uint64_t hbm_bytes_linear_idx = 0;
    uint64_t hbm_bytes_kv_idx = 0;
    uint64_t hbm_bytes_kv_sparse = 0;
    uint64_t hbm_bytes_kv_sink = 0;

    uint64_t ref_fp16_linear_bytes = 0;
    uint64_t ref_lutllm_linear_bytes = 0;
    uint64_t ref_fp16_kv_bytes = 0;

    uint64_t bank_mode_switches = 0;
    uint64_t est_cycles_bpcsu = 0;
    uint64_t est_cycles_psum = 0;
    uint64_t est_cycles_bypass = 0;
    uint64_t est_cycles_sfu = 0;

    void reset() { *this = HwTelemetry{}; }

    uint64_t total_unilut_linear_bytes() const { return hbm_bytes_linear_lut + hbm_bytes_linear_idx; }
    uint64_t total_unilut_kv_bytes() const { return hbm_bytes_kv_idx + hbm_bytes_kv_sparse + hbm_bytes_kv_sink; }
    uint64_t total_lut_lookups() const { return lut_lookups_linear + lut_lookups_attn_qk + lut_lookups_attn_sv; }

    void print_report(const std::string& label) const {
        const double lin_bytes_unilut = static_cast<double>(total_unilut_linear_bytes());
        const double lin_bytes_fp16 = static_cast<double>(ref_fp16_linear_bytes);
        const double lin_bytes_lutllm = static_cast<double>(ref_lutllm_linear_bytes);
        const double kv_bytes_unilut = static_cast<double>(total_unilut_kv_bytes());
        const double kv_bytes_fp16 = static_cast<double>(ref_fp16_kv_bytes);

        const double lin_bpp = (lin_bytes_fp16 > 0.0) ? (lin_bytes_unilut / (lin_bytes_fp16 / 2.0)) * 8.0 : 0.0;
        const double kv_bpe = (kv_bytes_fp16 > 0.0) ? (kv_bytes_unilut / (kv_bytes_fp16 / 2.0)) * 8.0 : 0.0;
        const double lin_red_vs_lutllm = (lin_bytes_lutllm > 0.0) ? (1.0 - lin_bytes_unilut / lin_bytes_lutllm) * 100.0 : 0.0;
        const double kv_comp_vs_fp16 = (kv_bytes_unilut > 0.0) ? (kv_bytes_fp16 / kv_bytes_unilut) : 0.0;

        const uint64_t total_attn_mac_equiv =
            (lut_lookups_attn_qk + lut_lookups_attn_sv) * static_cast<uint64_t>(V_DIM)
            + bypass_mac_ops + fp32_fallback_mac_ops;
        const double attn_dsp_offload_pct = (total_attn_mac_equiv > 0)
            ? (1.0 - static_cast<double>(bypass_mac_ops + fp32_fallback_mac_ops)
                     / static_cast<double>(total_attn_mac_equiv)) * 100.0 : 0.0;

        std::cout << "\n================ Hardware Telemetry [" << label << "] ================\n";
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  [Compute Operations]\n";
        std::cout << "    Linear 2D-LUT Lookups     : " << lut_lookups_linear << "\n";
        std::cout << "    Attention QK^T Lookups    : " << lut_lookups_attn_qk << "\n";
        std::cout << "    Attention SV Lookups      : " << lut_lookups_attn_sv << "\n";
        std::cout << "    BPCSU INT8 Chebyshev Ops  : " << bpcsu_int8_chebyshev_ops << " (0 DSP)\n";
        std::cout << "    Sparse Bypass MAC Ops     : " << bypass_mac_ops << " (BF16/INT8)\n";
        std::cout << "    PWL-LUT SFU Ops           : " << sfu_pwl_ops << " (16-bit Q-LUT)\n";
        std::cout << "    Attention MAC Offload     : " << attn_dsp_offload_pct << "% executed on 2D-LUT (no FP32 DSP)\n";
        std::cout << "  [Off-Chip HBM Traffic & Footprint]\n";
        std::cout << "    Linear HBM Traffic        : " << total_unilut_linear_bytes()
                  << " B  (" << lin_bpp << " bit/param | " << lin_red_vs_lutllm << "% vs LUT-LLM 10.0 b/p)\n";
        std::cout << "      - 2D-LUT Table + Scales : " << hbm_bytes_linear_lut << " B\n";
        std::cout << "      - Weight Indices        : " << hbm_bytes_linear_idx << " B\n";
        std::cout << "    KV-Cache HBM Traffic      : " << total_unilut_kv_bytes()
                  << " B  (" << kv_bpe << " bit/elem  | " << kv_comp_vs_fp16 << "x compression vs FP16)\n";
        std::cout << "      - 6-bit K/V Indices     : " << hbm_bytes_kv_idx << " B\n";
        std::cout << "      - Sparse Outlier Buffer : " << hbm_bytes_kv_sparse << " B\n";
        std::cout << "      - Sink Token BF16 Buf   : " << hbm_bytes_kv_sink << " B\n";
        std::cout << "  [Dual-Mode Unified Pipeline]\n";
        std::cout << "    Ping-Pong Bank Switches   : " << bank_mode_switches << " (1-cycle switch, 0 flush)\n";
        std::cout << "    Est. Cycles (BPCSU/PSum)  : " << est_cycles_bpcsu << " / " << est_cycles_psum << "\n";
        std::cout << "    Est. Cycles (Bypass/SFU)  : " << est_cycles_bypass << " / " << est_cycles_sfu << "\n";
        std::cout << "=====================================================================\n";
    }
};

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

} // namespace unilut
