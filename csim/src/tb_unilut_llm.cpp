#include "golden_ref.hpp"
#include "unilut_config.hpp"
#include "unilut_engine.hpp"
#include "unilut_quant.hpp"
#include "unilut_sfu.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace unilut;

namespace {

// Generate realistic LLM token hidden states containing:
//  - Gaussian base activations
//  - Persistent heavy-tailed outlier channels (top ~2% channels at 5x-7x amplitude)
//  - Strong attention-sink signature on initial tokens (pos < 4)
std::vector<std::vector<float>> generate_llm_sequence(int seq_len,
                                                      int d_model,
                                                      uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> base_dist(0.0f, 0.8f);
    std::normal_distribution<float> out_dist(0.0f, 4.5f);

    // Select ~2% persistent outlier channels strictly aligned to v=2 pairs
    const int n_out_pairs = std::max(1, (d_model / V_DIM) / 50); // 2 pairs = 4 ch (~1.6% of 256)
    std::vector<int> out_ch;
    for (int i = 0; i < n_out_pairs; ++i) {
        const int pair_base = ((i * 19 + 3) % (d_model / V_DIM)) * V_DIM;
        out_ch.push_back(pair_base);
        out_ch.push_back(pair_base + 1);
    }

    std::vector<std::vector<float>> seq(static_cast<size_t>(seq_len),
                                        std::vector<float>(static_cast<size_t>(d_model), 0.0f));
    for (int t = 0; t < seq_len; ++t) {
        for (int d = 0; d < d_model; ++d) {
            seq[static_cast<size_t>(t)][static_cast<size_t>(d)] = base_dist(rng);
        }
        // Inject persistent channel outliers
        for (int c : out_ch) {
            seq[static_cast<size_t>(t)][static_cast<size_t>(c)] += out_dist(rng);
        }
        // Inject attention-sink high-magnitude signature on first 4 tokens
        if (t < 4) {
            for (int d = 0; d < d_model; d += 8) {
                seq[static_cast<size_t>(t)][static_cast<size_t>(d)] += 3.5f;
            }
        }
    }
    return seq;
}

bool test_pwl_sfu() {
    std::cout << "\n[Test 1] Piecewise-Linear LUT SFU (16-bit Fixed-Point) Verification\n";
    PiecewiseLutSfu sfu;
    HwTelemetry tel;

    double max_err_exp = 0.0;
    for (int i = 0; i <= 800; ++i) {
        const float x = -8.0f + 0.01f * static_cast<float>(i);
        const float ref = std::exp(x);
        const float app = sfu.pwl_exp_neg(x, &tel);
        max_err_exp = std::max(max_err_exp, static_cast<double>(std::abs(ref - app)));
    }

    double max_rel_recip = 0.0;
    for (int i = 1; i <= 500; ++i) {
        const float x = 0.05f * static_cast<float>(i);
        const float ref = 1.0f / x;
        const float app = sfu.pwl_recip(x, &tel);
        max_rel_recip = std::max(max_rel_recip, static_cast<double>(std::abs(ref - app) / ref));
    }

    double max_rel_rsqrt = 0.0;
    for (int i = 1; i <= 500; ++i) {
        const float x = 0.05f * static_cast<float>(i);
        const float ref = 1.0f / std::sqrt(x);
        const float app = sfu.pwl_rsqrt(x, &tel);
        max_rel_rsqrt = std::max(max_rel_rsqrt, static_cast<double>(std::abs(ref - app) / ref));
    }

    double max_err_silu = 0.0;
    for (int i = -800; i <= 800; ++i) {
        const float x = 0.01f * static_cast<float>(i);
        const float ref = x / (1.0f + std::exp(-x));
        const float app = sfu.pwl_silu(x, &tel);
        max_err_silu = std::max(max_err_silu, static_cast<double>(std::abs(ref - app)));
    }

    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  PWL_EXP   max abs error : " << max_err_exp   << "  (target < 5.0e-3)\n";
    std::cout << "  PWL_RECIP max rel error : " << max_rel_recip << "  (target < 1.0e-3)\n";
    std::cout << "  PWL_RSQRT max rel error : " << max_rel_rsqrt << "  (target < 1.0e-3)\n";
    std::cout << "  PWL_SILU  max abs error : " << max_err_silu  << "  (target < 5.0e-3)\n";

    const bool ok = (max_err_exp < 5e-3) && (max_rel_recip < 1e-3) &&
                    (max_rel_rsqrt < 1e-3) && (max_err_silu < 5e-3);
    std::cout << "  => Status: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

bool test_linear_lut_compression(UniLutEngine& engine,
                                 const TransformerWeights& weights,
                                 const ModelConfig& cfg,
                                 const std::vector<std::vector<float>>& x_norms) {
    std::cout << "\n[Test 2] Compressed Linear 2D-LUT (UniLUT 4.50 b/p vs LUT-LLM 10.00 b/p)\n";

    std::vector<float> flat_ref, flat_int8, flat_nf4;
    const size_t start_t = std::min<size_t>(static_cast<size_t>(cfg.sink_tokens), x_norms.size());
    const size_t end_t = std::min<size_t>(start_t + 16, x_norms.size());
    const size_t n_tok = (end_t > start_t) ? (end_t - start_t) : 1;

    double bpp_int8 = 0.0;
    double bpp_nf4 = 0.0;

    for (size_t t = start_t; t < start_t + n_tok && t < x_norms.size(); ++t) {
        const auto& sample_x = x_norms[t];

        std::vector<float> y_ref, y_int8, y_nf4;
        GoldenTransformerBlock::gemv_fp32(weights.w_q, cfg.d_model, cfg.d_model, sample_x, y_ref);

        // Run LUT-LLM INT8 10.0 bit/param mode
        engine.telemetry().reset();
        engine.set_config_knobs(false, true, true, cfg.outlier_ratio, cfg.sink_tokens);
        engine.exec_linear_mode(engine.lin_q(), sample_x, y_int8);
        bpp_int8 = (static_cast<double>(engine.telemetry().total_unilut_linear_bytes())
                    / static_cast<double>(cfg.d_model * cfg.d_model)) * 8.0;

        // Run UniLUT-LLM 4-bit Mirror 4.50 bit/param mode
        engine.telemetry().reset();
        engine.set_config_knobs(true, true, true, cfg.outlier_ratio, cfg.sink_tokens);
        engine.exec_linear_mode(engine.lin_q(), sample_x, y_nf4);
        bpp_nf4 = (static_cast<double>(engine.telemetry().total_unilut_linear_bytes())
                   / static_cast<double>(cfg.d_model * cfg.d_model)) * 8.0;

        flat_ref.insert(flat_ref.end(), y_ref.begin(), y_ref.end());
        flat_int8.insert(flat_int8.end(), y_int8.begin(), y_int8.end());
        flat_nf4.insert(flat_nf4.end(), y_nf4.begin(), y_nf4.end());
    }

    const AccuracyMetrics m_int8 = compute_accuracy(flat_ref, flat_int8);
    const AccuracyMetrics m_nf4  = compute_accuracy(flat_ref, flat_nf4);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  LUT-LLM INT8 Mode : " << std::setprecision(2) << bpp_int8
              << " bit/param | CosSim = " << std::setprecision(4) << m_int8.cosine_sim
              << " | SQNR = " << std::setprecision(2) << m_int8.sqnr_db << " dB\n";
    std::cout << "  UniLUT 4b Mirror  : " << std::setprecision(2) << bpp_nf4
              << " bit/param | CosSim = " << std::setprecision(4) << m_nf4.cosine_sim
              << " | SQNR = " << std::setprecision(2) << m_nf4.sqnr_db << " dB\n";

    const double storage_saving = (1.0 - bpp_nf4 / bpp_int8) * 100.0;
    std::cout << "  Storage Saving    : " << std::setprecision(1) << storage_saving
              << "% reduction vs LUT-LLM (target >= 50%)\n";

    const bool ok = (bpp_nf4 <= 4.60) && (m_nf4.cosine_sim > 0.90);
    std::cout << "  => Status: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

bool test_aa_covq_attention_isolated(UniLutEngine& engine,
                                     const CalibrationTraces& eval_traces) {
    std::cout << "\n[Test 3A] Isolated RoPE-Aware AA-CoVQ Attention (4 KB T_QK / T_SV + Sparse Bypass)\n";
    engine.reset_kv_cache();
    engine.telemetry().reset();
    engine.set_config_knobs(true, true, true, 0.02f, 4);

    std::vector<float> flat_ref, flat_app;
    const size_t n = eval_traces.q_post_rope.size();
    for (size_t t = 0; t < n; ++t) {
        std::vector<float> out;
        engine.exec_attention(eval_traces.q_post_rope[t],
                              eval_traces.k_post_rope[t],
                              eval_traces.v_proj[t],
                              static_cast<int>(t),
                              out);
        flat_ref.insert(flat_ref.end(), eval_traces.attn_out[t].begin(), eval_traces.attn_out[t].end());
        flat_app.insert(flat_app.end(), out.begin(), out.end());
    }

    const AccuracyMetrics m = compute_accuracy(flat_ref, flat_app);
    const double kv_comp = static_cast<double>(engine.telemetry().ref_fp16_kv_bytes) /
                           static_cast<double>(engine.telemetry().total_unilut_kv_bytes());
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  Isolated AA-CoVQ Attention vs FP32 Golden:\n";
    std::cout << "    Cosine Similarity : " << m.cosine_sim << "  (target > 0.96)\n";
    std::cout << "    SQNR              : " << std::setprecision(2) << m.sqnr_db << " dB\n";
    std::cout << "    KV Compression    : " << kv_comp << "x vs FP16 (target >= 3.0x)\n";

    const bool ok = (m.cosine_sim > 0.96) && (kv_comp >= 3.0);
    std::cout << "  => Status: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

AccuracyMetrics run_sequence_eval(UniLutEngine& engine,
                                  const std::vector<std::vector<float>>& test_seq,
                                  const std::vector<std::vector<float>>& golden_outs) {
    engine.reset_kv_cache();
    engine.telemetry().reset();

    std::vector<float> flat_ref, flat_app;
    const size_t total = test_seq.size();
    flat_ref.reserve(total * test_seq[0].size());
    flat_app.reserve(total * test_seq[0].size());

    for (size_t t = 0; t < total; ++t) {
        std::vector<float> out = engine.forward_token(test_seq[t], static_cast<int>(t));
        flat_ref.insert(flat_ref.end(), golden_outs[t].begin(), golden_outs[t].end());
        flat_app.insert(flat_app.end(), out.begin(), out.end());
    }
    return compute_accuracy(flat_ref, flat_app);
}

void print_qwen17b_roofline_projection() {
    std::cout << "\n[Test 5] Analytical Roofline Projection: Qwen 3 1.7B (28 Layers, D=2048, Hq=16, Hkv=8, dh=128)\n";
    std::cout << "-------------------------------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(14) << "Context Len"
              << std::setw(18) << "FP16 KV (MB)"
              << std::setw(18) << "UniLUT KV (MB)"
              << std::setw(16) << "KV Comp Ratio"
              << std::setw(18) << "LUT-LLM Lin (GB)"
              << std::setw(16) << "UniLUT Lin (GB)" << "\n";
    std::cout << "-------------------------------------------------------------------------------------------------\n";

    // Qwen 3 1.7B linear params per layer: Q(2048x2048) + K(1024x2048) + V(1024x2048) + O(2048x2048)
    // + Gate/Up/Down(3 x 6144x2048) = ~50.33M params/layer -> 1.409B linear params across 28 layers
    const double linear_params = 28.0 * (2.0 * 2048.0 * 2048.0 + 2.0 * 1024.0 * 2048.0 + 3.0 * 6144.0 * 2048.0);
    const double lutllm_lin_gb = (linear_params * 1.25) / 1e9;   // 10.0 bit/param
    const double unilut_lin_gb = (linear_params * 0.5625) / 1e9; //  4.5 bit/param

    const int ctx_lens[4] = {256, 1024, 2048, 4096};
    for (int L : ctx_lens) {
        // 28 layers x 2 (K,V) x 8 kv_heads x 128 head_dim x L
        const double kv_elems = 28.0 * 2.0 * 8.0 * 128.0 * static_cast<double>(L);
        const double fp16_kv_mb = (kv_elems * 2.0) / 1e6;
        // 4 sink tokens in BF16 + (L-4) tokens at 3.0 b/e indices + 2% sparse pairs (6B/pair = 0.48 b/e)
        const double sink_bytes = 28.0 * 2.0 * 8.0 * 128.0 * 4.0 * 2.0;
        const double non_sink_elems = 28.0 * 2.0 * 8.0 * 128.0 * static_cast<double>(L - 4);
        const double unilut_kv_bytes = sink_bytes + non_sink_elems * ((3.0 + 0.48) / 8.0);
        const double unilut_kv_mb = unilut_kv_bytes / 1e6;

        std::ostringstream ratio_ss;
        ratio_ss << std::fixed << std::setprecision(2) << (fp16_kv_mb / unilut_kv_mb) << "x";

        std::cout << std::left << std::setw(14) << L
                  << std::fixed << std::setprecision(2)
                  << std::setw(18) << fp16_kv_mb
                  << std::setw(18) << unilut_kv_mb
                  << std::setw(16) << ratio_ss.str()
                  << std::setw(18) << lutllm_lin_gb
                  << std::setw(16) << unilut_lin_gb << "\n";
    }
    std::cout << "-------------------------------------------------------------------------------------------------\n";
}

} // namespace

int main() {
    std::cout << "=====================================================================\n";
    std::cout << "   UniLUT-LLM PoC v0.1 — Bit-Accurate C-Simulation & Verification\n";
    std::cout << "   Dual-Mode 2D-LUT Engine | 4.5b Linear | RoPE AA-CoVQ | PWL SFU\n";
    std::cout << "=====================================================================\n";

    ModelConfig cfg;
    cfg.d_model = 256;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.d_ff = 512;
    cfg.group_size = G_LIN_DEFAULT; // Exact G = 512 -> exact 4.50 b/p vs 10.00 b/p
    cfg.outlier_ratio = 0.02f;
    cfg.sink_tokens = 4;

    bool all_pass = true;

    // 1. Verify Piecewise-Linear LUT SFU
    const bool t1_pass = test_pwl_sfu();
    all_pass &= t1_pass;

    // 2. Initialize Transformer weights & generate calibration + test token sequences
    TransformerWeights weights;
    weights.init_random(cfg, 2026);

    const int calib_len = 64;
    const int prefill_len = 32;
    const int decode_steps = 32;
    const int eval_len = prefill_len + decode_steps;

    const auto calib_seq = generate_llm_sequence(calib_len, cfg.d_model, 101);
    const auto eval_seq  = generate_llm_sequence(eval_len, cfg.d_model, 202);

    // Capture calibration traces from FP32 Golden Reference
    CalibrationTraces traces;
    GoldenTransformerBlock golden(cfg, weights);
    for (int t = 0; t < calib_len; ++t) {
        (void)golden.forward_token(calib_seq[static_cast<size_t>(t)], t, &traces);
    }

    // Build UniLUT-LLM Accelerator (offline codebooks, 4-bit mirror LUTs, 4 KB Bank B tables)
    std::cout << "\n[Setup] Calibrating antipodal Linear C_A, RoPE AA-CoVQ (C_Q/C_K/C_V), QLUT CDF Binner...\n";
    UniLutEngine engine(cfg, weights);
    engine.calibrate_and_compile(traces);
    std::cout << "  Bank B Static Resident Tables: T_QK = "
              << sizeof(engine.attn_bank().t_qk_i8) << " B, T_SV = "
              << sizeof(engine.attn_bank().t_sv_i8) << " B (Total = 8 KB on-chip BRAM)\n";

    // 3. Verify Linear 2D-LUT Compression (4.50 b/p vs 10.00 b/p)
    const bool t2_pass = test_linear_lut_compression(engine, weights, cfg, traces.x_attn_norm);
    all_pass &= t2_pass;

    // 4. Compute FP32 Golden Reference outputs + eval traces on Prefill (32) + Decode (32)
    golden.reset_kv_cache();
    CalibrationTraces eval_traces;
    std::vector<std::vector<float>> golden_outs(static_cast<size_t>(eval_len));
    for (int t = 0; t < eval_len; ++t) {
        golden_outs[static_cast<size_t>(t)] = golden.forward_token(
            eval_seq[static_cast<size_t>(t)], t, &eval_traces);
    }

    // 4B. Verify Isolated RoPE-Aware AA-CoVQ Attention against FP32 Golden Attention
    const bool t3a_pass = test_aa_covq_attention_isolated(engine, eval_traces);
    all_pass &= t3a_pass;

    // 5. End-to-End UniLUT-LLM vs LUT-LLM Baseline (10.0 b/p INT8 + FP32 Attn) & FP32 Golden
    std::cout << "\n[Test 3B] End-to-End Transformer Block: Prefill (" << prefill_len
              << ") + Decode (" << decode_steps << " tokens)\n";
    engine.set_config_knobs(false, false, false, 0.0f, 0);
    const AccuracyMetrics m_lutllm = run_sequence_eval(engine, eval_seq, golden_outs);

    engine.set_config_knobs(true, true, true, 0.02f, 4);
    const AccuracyMetrics m_e2e = run_sequence_eval(engine, eval_seq, golden_outs);
    const double delta_vs_lutllm = m_lutllm.cosine_sim - m_e2e.cosine_sim;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  LUT-LLM Baseline (10.0 b/p + FP32 Attn) : CosSim = " << m_lutllm.cosine_sim
              << " | SQNR = " << std::setprecision(2) << m_lutllm.sqnr_db << " dB\n";
    std::cout << "  UniLUT-LLM Default (4.5 b/p + AA-CoVQ)  : CosSim = " << std::setprecision(4) << m_e2e.cosine_sim
              << " | SQNR = " << std::setprecision(2) << m_e2e.sqnr_db << " dB\n";
    std::cout << "  Delta vs LUT-LLM Baseline               : " << std::setprecision(4) << delta_vs_lutllm
              << " CosSim  (target < 0.0100)\n";
    std::cout << "  RMSE / MaxAbsErr vs FP32 Golden         : " << m_e2e.rmse
              << " / " << m_e2e.max_abs_err << "\n";
    engine.telemetry().print_report("UniLUT-LLM Default (4.5b Linear + AA-CoVQ p=2% + Sink=4)");

    // Pass criteria:
    //  1) End-to-end CosSim > 0.90 under zero-shot PTQ on random Gaussian weights (CW=16)
    //  2) Degradation vs LUT-LLM (10.0 b/p + FP32 Attention) < 0.0100 CosSim
    const bool e2e_ok = (m_e2e.cosine_sim > 0.90) && (delta_vs_lutllm < 0.0100);
    std::cout << "  => End-to-End Status: " << (e2e_ok ? "PASS" : "FAIL") << "\n";
    all_pass &= e2e_ok;

    // 6. Automated Ablation Matrix (Section 4.9 of literature-review.md)
    std::cout << "\n[Test 4] Ablation Study (Outlier Ratio p, 4-bit vs 8-bit Linear LUT, AA-CoVQ vs FP32 Attn)\n";
    std::cout << "-----------------------------------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(42) << "Configuration"
              << std::setw(11) << "CosSim"
              << std::setw(11) << "SQNR(dB)"
              << std::setw(13) << "Lin (b/p)"
              << std::setw(13) << "KV (b/e)"
              << std::setw(12) << "Attn Offload" << "\n";
    std::cout << "-----------------------------------------------------------------------------------------------------\n";

    struct AblationCase {
        std::string name;
        bool use_4b;
        bool use_aa;
        bool use_pwl;
        float p_out;
        int n_sink;
    };

    const std::vector<AblationCase> cases = {
        {"LUT-LLM Baseline (INT8 Lin + FP32 Attn)",  false, false, false, 0.00f, 0},
        {"UniLUT (4b Lin + AA-CoVQ, p=0%, sink=0)",  true,  true,  true,  0.00f, 0},
        {"UniLUT Default (4b + AA-CoVQ, p=2%, s=4)", true,  true,  true,  0.02f, 4},
        {"UniLUT (4b Lin + AA-CoVQ, p=6%, sink=4)",  true,  true,  true,  0.06f, 4},
        {"UniLUT (4b Lin + AA-CoVQ, p=10%, s=4)",    true,  true,  true,  0.10f, 4},
        {"UniLUT (INT8 Lin + AA-CoVQ, p=2%, s=4)",   false, true,  true,  0.02f, 4}
    };

    for (const auto& ac : cases) {
        engine.set_config_knobs(ac.use_4b, ac.use_aa, ac.use_pwl, ac.p_out, ac.n_sink);
        const AccuracyMetrics am = run_sequence_eval(engine, eval_seq, golden_outs);
        const HwTelemetry& t = engine.telemetry();

        const double lin_bpp = (static_cast<double>(t.total_unilut_linear_bytes())
                                / (static_cast<double>(t.ref_fp16_linear_bytes) / 2.0)) * 8.0;
        const double kv_bpe  = (static_cast<double>(t.total_unilut_kv_bytes())
                                / (static_cast<double>(t.ref_fp16_kv_bytes) / 2.0)) * 8.0;
        const uint64_t total_attn_mac =
            (t.lut_lookups_attn_qk + t.lut_lookups_attn_sv) * static_cast<uint64_t>(V_DIM)
            + t.bypass_mac_ops + t.fp32_fallback_mac_ops;
        const double offload_pct = (total_attn_mac > 0)
            ? (1.0 - static_cast<double>(t.bypass_mac_ops + t.fp32_fallback_mac_ops)
                     / static_cast<double>(total_attn_mac)) * 100.0
            : 0.0;

        std::cout << std::left << std::setw(42) << ac.name
                  << std::fixed << std::setprecision(4) << std::setw(11) << am.cosine_sim
                  << std::setprecision(2) << std::setw(11) << am.sqnr_db
                  << std::setw(13) << lin_bpp
                  << std::setw(13) << kv_bpe
                  << std::setprecision(1) << offload_pct << "%\n";
    }
    std::cout << "-----------------------------------------------------------------------------------------------------\n";

    // 7. Analytical Roofline Scaling Projection to Qwen 3 1.7B (1K-4K Context)
    print_qwen17b_roofline_projection();

    std::cout << "\nSummary: Test1(SFU)=" << (t1_pass ? "PASS" : "FAIL")
              << " | Test2(Linear4.5b)=" << (t2_pass ? "PASS" : "FAIL")
              << " | Test3A(AttnAA)=" << (t3a_pass ? "PASS" : "FAIL")
              << " | Test3B(E2E)=" << (e2e_ok ? "PASS" : "FAIL") << "\n";
    std::cout << "Overall C-Simulation Result: " << (all_pass ? "ALL TESTS PASSED" : "FAILED") << "\n";
    return all_pass ? 0 : 1;
}
