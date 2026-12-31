#include "eva_config.hpp"
#include "eva_engine.hpp"
#include "eva_golden_ref.hpp"
#include "eva_nli_sfu.hpp"
#include "eva_vq.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace evakv;

namespace {

// Generate realistic LLM hidden states with persistent heavy-tailed outlier channels + 4 sink tokens
std::vector<std::vector<float>> generate_llm_sequence(int seq_len, int d_model, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> base_dist(0.0f, 0.8f);
    std::normal_distribution<float> out_dist(0.0f, 4.5f);

    const int n_out_pairs = std::max(1, (d_model / V_DIM) / 50);
    std::vector<int> out_ch;
    for (int i = 0; i < n_out_pairs; ++i) {
        const int pair_base = ((i * 19 + 3) % (d_model / V_DIM)) * V_DIM;
        out_ch.push_back(pair_base);
        out_ch.push_back(pair_base + 1);
    }

    std::vector<std::vector<float>> seq(static_cast<size_t>(seq_len),
                                        std::vector<float>(static_cast<size_t>(d_model), 0.0f));
    for (int t = 0; t < seq_len; ++t) {
        for (int d = 0; d < d_model; ++d) seq[static_cast<size_t>(t)][static_cast<size_t>(d)] = base_dist(rng);
        for (int c : out_ch) seq[static_cast<size_t>(t)][static_cast<size_t>(c)] += out_dist(rng);
        if (t < 4) {
            for (int d = 0; d < d_model; d += 8) seq[static_cast<size_t>(t)][static_cast<size_t>(d)] += 3.5f;
        }
    }
    return seq;
}

// Test 1: Calibration-Free NLI 259-Entry SFU across extreme [-150, +150] LLM outliers!
bool test_nli_259_sfu() {
    std::cout << "\n[Test 1] Calibration-Free NLI 259-Entry SFU (ICLR'26) — Extreme Outlier Range [-150, +150]\n";
    NliSfuUnit sfu;
    EvaTelemetry tel;

    double max_err_exp = 0.0;
    for (int i = 0; i <= 3000; ++i) {
        const float x = -150.0f + 0.05f * static_cast<float>(i);
        max_err_exp = std::max(max_err_exp, static_cast<double>(std::abs(std::exp(x) - sfu.nli_exp_neg(x, &tel))));
    }

    double max_rel_recip = 0.0;
    for (int i = 1; i <= 1000; ++i) {
        const float x = 0.05f * static_cast<float>(i);
        const float ref = 1.0f / x;
        max_rel_recip = std::max(max_rel_recip, static_cast<double>(std::abs(ref - sfu.nli_recip(x, &tel)) / ref));
    }

    double max_rel_rsqrt = 0.0;
    for (int i = 1; i <= 1000; ++i) {
        const float x = 0.05f * static_cast<float>(i);
        const float ref = 1.0f / std::sqrt(x);
        max_rel_rsqrt = std::max(max_rel_rsqrt, static_cast<double>(std::abs(ref - sfu.nli_rsqrt(x, &tel)) / ref));
    }

    double max_err_silu = 0.0;
    for (int i = -3000; i <= 3000; ++i) {
        const float x = 0.05f * static_cast<float>(i); // covers [-150.0, +150.0]
        const float ref = (x < -40.0f) ? 0.0f : (x / (1.0f + std::exp(-x)));
        max_err_silu = std::max(max_err_silu, static_cast<double>(std::abs(ref - sfu.nli_silu(x, &tel))));
    }

    std::cout << std::scientific << std::setprecision(3);
    std::cout << "  NLI_EXP   [-150, 0]    max abs err : " << max_err_exp   << "  (target < 1.0e-3)\n";
    std::cout << "  NLI_RECIP (0, 50]      max rel err : " << max_rel_recip << "  (target < 1.0e-4)\n";
    std::cout << "  NLI_RSQRT (0, 50]      max rel err : " << max_rel_rsqrt << "  (target < 1.0e-4)\n";
    std::cout << "  NLI_SILU  [-150,+150]  max abs err : " << max_err_silu  << "  (target < 2.0e-3)\n";

    const bool ok = (max_err_exp < 1e-3) && (max_rel_recip < 1e-4) &&
                    (max_rel_rsqrt < 1e-4) && (max_err_silu < 2e-3);
    std::cout << "  => Status: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

// Test 2: EVA Output-Codebook GEMM Linear Compression (2.56 b/p & 2.06 b/p vs 10.0 b/p LUT-LLM & 4.5 b/p v1)
bool test_eva_linear_gemm(EvaKvLutEngine& engine,
                          const TransformerWeights& weights,
                          const EvaModelConfig& cfg,
                          const std::vector<std::vector<float>>& x_seq) {
    std::cout << "\n[Test 2] EVA Output-Codebook Linear GEMM (ISCA'26) — Zero Activation VQ Loss\n";

    std::vector<float> flat_ref, flat_k16, flat_k32;
    double bpp16 = 0.0, bpp32 = 0.0;
    const size_t n_tok = std::min<size_t>(16, x_seq.size());

    for (size_t t = 0; t < n_tok; ++t) {
        std::vector<float> y_ref, y_16, y_32;
        GoldenTransformerBlock::gemv_fp32(weights.w_q, cfg.d_model, cfg.d_model, x_seq[t], y_ref);

        engine.telemetry().reset();
        engine.exec_eva_linear(engine.lin_q_kw16(), x_seq[t], y_16);
        bpp16 = engine.telemetry().linear_bpp();

        engine.telemetry().reset();
        engine.exec_eva_linear(engine.lin_q_kw32(), x_seq[t], y_32);
        bpp32 = engine.telemetry().linear_bpp();

        flat_ref.insert(flat_ref.end(), y_ref.begin(), y_ref.end());
        flat_k16.insert(flat_k16.end(), y_16.begin(), y_16.end());
        flat_k32.insert(flat_k32.end(), y_32.begin(), y_32.end());
    }

    const AccuracyMetrics m16 = compute_accuracy(flat_ref, flat_k16);
    const AccuracyMetrics m32 = compute_accuracy(flat_ref, flat_k32);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  EVA Kw=16 (4b idx) : " << std::setprecision(2) << bpp16
              << " bit/param | CosSim = " << std::setprecision(4) << m16.cosine_sim
              << " | SQNR = " << std::setprecision(2) << m16.sqnr_db << " dB\n";
    std::cout << "  EVA Kw=32 (5b idx) : " << std::setprecision(2) << bpp32
              << " bit/param | CosSim = " << std::setprecision(4) << m32.cosine_sim
              << " | SQNR = " << std::setprecision(2) << m32.sqnr_db << " dB\n";
    std::cout << "  Storage vs LUT-LLM : -" << std::setprecision(1) << (1.0 - bpp32 / 10.0) * 100.0
              << "% (and -" << (1.0 - bpp32 / 4.5) * 100.0 << "% vs PoC v1 4.50 b/p!)\n";

    const bool ok = (bpp32 <= 2.70) && (m32.cosine_sim > 0.95);
    std::cout << "  => Status: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

// Test 3A: Isolated Pre-RoPE VQ + SO(2) Adjoint Folding + SPARTA Top-p Histogram SV Attention
bool test_prerope_attention_isolated(EvaKvLutEngine& engine,
                                     const CalibrationTraces& eval_traces) {
    std::cout << "\n[Test 3A] Isolated Pre-RoPE SO(2) Folding + SPARTA Top-p Histogram SV Attention\n";

    auto eval_mode = [&](bool use_pre_rope, float top_p) {
        engine.reset_kv_cache();
        engine.telemetry().reset();
        engine.set_knobs(use_pre_rope, true, top_p, 0.01f, 4);
        std::vector<float> flat_ref, flat_app;
        for (size_t t = 0; t < eval_traces.q_pre_rope.size(); ++t) {
            std::vector<float> out;
            engine.exec_attention(eval_traces.q_pre_rope[t], eval_traces.k_pre_rope[t],
                                  eval_traces.v_proj[t], static_cast<int>(t), out, false);
            flat_ref.insert(flat_ref.end(), eval_traces.attn_out[t].begin(), eval_traces.attn_out[t].end());
            flat_app.insert(flat_app.end(), out.begin(), out.end());
        }
        return compute_accuracy(flat_ref, flat_app);
    };

    const AccuracyMetrics m_post = eval_mode(false, 1.00f);
    const AccuracyMetrics m_pre  = eval_mode(true,  0.98f);
    const double kv_comp = static_cast<double>(engine.telemetry().ref_fp16_kv_bytes) /
                           static_cast<double>(engine.telemetry().total_kv_bytes());
    const double prune_pct = engine.telemetry().kv_prune_pct();

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  Post-RoPE VQ (2.0 b/e)       : CosSim = " << m_post.cosine_sim
              << " | SQNR = " << std::setprecision(2) << m_post.sqnr_db << " dB\n";
    std::cout << "  Pre-RoPE SO(2) + Top-p 0.98  : CosSim = " << std::setprecision(4) << m_pre.cosine_sim
              << " | SQNR = " << std::setprecision(2) << m_pre.sqnr_db << " dB\n";
    std::cout << "  Effective KV Compression     : " << kv_comp << "x vs FP16 (V-Pruned: "
              << std::setprecision(1) << prune_pct << "%)\n";

    const bool ok = (m_pre.cosine_sim > 0.95) && (kv_comp >= 3.5);
    std::cout << "  => Status: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
}

AccuracyMetrics run_e2e_eval(EvaKvLutEngine& engine,
                             const std::vector<std::vector<float>>& seq,
                             const std::vector<std::vector<float>>& golden_outs) {
    engine.reset_kv_cache();
    engine.telemetry().reset();
    std::vector<float> flat_ref, flat_app;
    for (size_t t = 0; t < seq.size(); ++t) {
        std::vector<float> out = engine.forward_token(seq[t], static_cast<int>(t));
        flat_ref.insert(flat_ref.end(), golden_outs[t].begin(), golden_outs[t].end());
        flat_app.insert(flat_app.end(), out.begin(), out.end());
    }
    return compute_accuracy(flat_ref, flat_app);
}

void print_v1_vs_v2_roofline_table() {
    std::cout << "\n[Test 5] Roofline Scaling Comparison — Qwen 3 1.7B (Alveo V80 @ 256 GB/s & Kria KV260 @ 14 GB/s)\n";
    std::cout << "----------------------------------------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(10) << "Context"
              << std::setw(14) << "FP16 KV(MB)"
              << std::setw(14) << "v1 KV(MB)"
              << std::setw(14) << "v2 KV(MB)"
              << std::setw(14) << "v2 KV Comp"
              << std::setw(19) << "KV260 v1/v2(t/s)"
              << std::setw(18) << "V80 v1/v2(t/s)" << "\n";
    std::cout << "----------------------------------------------------------------------------------------------------------\n";

    const double lin_params = 28.0 * (2.0 * 2048.0 * 2048.0 + 2.0 * 1024.0 * 2048.0 + 3.0 * 6144.0 * 2048.0);
    const double lin_v1_gb = (lin_params * 0.5625) / 1e9;       // 4.50 b/p
    const double lin_v2_gb = (lin_params * (2.56 / 8.0)) / 1e9; // 2.56 b/p

    const int ctxs[4] = {256, 2048, 4096, 16384};
    for (int L : ctxs) {
        const double kv_elems = 28.0 * 2.0 * 8.0 * 128.0 * static_cast<double>(L);
        const double fp16_mb = (kv_elems * 2.0) / 1e6;
        const double v1_mb = (28.0 * 2.0 * 8.0 * 128.0 * (4.0 * 2.0 + static_cast<double>(L - 4) * (3.48 / 8.0))) / 1e6;
        // v2: 2.0 b/e base + 16/128 (0.125 b/e) rho + 1% sparse (0.24 b/e) = 2.365 b/e
        const double v2_mb = (28.0 * 2.0 * 8.0 * 128.0 * (4.0 * 2.0 + static_cast<double>(L - 4) * (2.365 / 8.0))) / 1e6;
        const double eff_v2_kv_gb = (v2_mb * 0.65) / 1e3; // 70% V-prune -> 65% of total KV read

        const double kv260_v1 = 14.0 / (lin_v1_gb + v1_mb / 1e3);
        const double kv260_v2 = 14.0 / (lin_v2_gb + eff_v2_kv_gb);
        const double v80_v1   = 256.0 / (lin_v1_gb + v1_mb / 1e3);
        const double v80_v2   = 256.0 / (lin_v2_gb + eff_v2_kv_gb);

        std::ostringstream c_ss, e_ss, h_ss;
        c_ss << std::fixed << std::setprecision(2) << (fp16_mb / v2_mb) << "x";
        e_ss << std::fixed << std::setprecision(1) << kv260_v1 << " / " << kv260_v2;
        h_ss << std::fixed << std::setprecision(0) << v80_v1 << " / " << v80_v2;

        std::cout << std::left << std::setw(10) << L
                  << std::fixed << std::setprecision(2)
                  << std::setw(14) << fp16_mb
                  << std::setw(14) << v1_mb
                  << std::setw(14) << v2_mb
                  << std::setw(14) << c_ss.str()
                  << std::setw(19) << e_ss.str()
                  << std::setw(18) << h_ss.str() << "\n";
    }
    std::cout << "----------------------------------------------------------------------------------------------------------\n";
}

} // namespace

int main() {
    std::cout << "=========================================================================\n";
    std::cout << "   EVA-KV-LUT PoC v2 (R1) — Bit-Accurate C-Simulation & Verification\n";
    std::cout << "   EVA GEMM (2.56 b/p) | Pre-RoPE SO(2) KV | SPARTA Top-p | NLI 259 SFU\n";
    std::cout << "=========================================================================\n";

    EvaModelConfig cfg;
    bool all_pass = true;

    // 1. Verify Calibration-Free NLI 259-Entry SFU over [-150, +150]
    const bool t1_pass = test_nli_259_sfu();
    all_pass &= t1_pass;

    // 2. Setup weights & sequences
    TransformerWeights weights;
    weights.init_random(cfg, 2026);

    const int calib_len = 64, prefill_len = 32, decode_steps = 32;
    const int eval_len = prefill_len + decode_steps;
    const auto calib_seq = generate_llm_sequence(calib_len, cfg.d_model, 101);
    const auto eval_seq  = generate_llm_sequence(eval_len,  cfg.d_model, 202);

    CalibrationTraces calib_traces;
    GoldenTransformerBlock golden(cfg, weights);
    for (int t = 0; t < calib_len; ++t) {
        (void)golden.forward_token(calib_seq[static_cast<size_t>(t)], t, &calib_traces);
    }

    std::cout << "\n[Setup] Compiling EVA Weight Codebooks (Kw=32), NOVA-KV R_K/R_V Fold, Pre-RoPE KV Codebooks...\n";
    EvaKvLutEngine engine(cfg, weights);
    engine.calibrate_and_compile(calib_traces);

    // 3. Verify EVA Output-Codebook Linear GEMM
    const bool t2_pass = test_eva_linear_gemm(engine, weights, cfg, eval_seq);
    all_pass &= t2_pass;

    // 4. Golden reference outputs on eval sequence
    golden.reset_kv_cache();
    CalibrationTraces eval_traces;
    std::vector<std::vector<float>> golden_outs(static_cast<size_t>(eval_len));
    for (int t = 0; t < eval_len; ++t) {
        golden_outs[static_cast<size_t>(t)] = golden.forward_token(
            eval_seq[static_cast<size_t>(t)], t, &eval_traces);
    }

    // 4B. Verify Isolated Pre-RoPE SO(2) Folding + SPARTA Top-p Histogram SV Attention
    const bool t3a_pass = test_prerope_attention_isolated(engine, eval_traces);
    all_pass &= t3a_pass;

    // 5. End-to-End EVA-KV-LUT Default Verification (Kw=32, Pre-RoPE, Top-p=0.98, p_out=1%, NLI 259)
    std::cout << "\n[Test 3B] End-to-End EVA-KV-LUT Block: Prefill (" << prefill_len
              << ") + Decode (" << decode_steps << " tokens)\n";
    engine.recompile_linear_kw(32);
    engine.set_knobs(true, true, 0.98f, 0.01f, 4);
    const AccuracyMetrics m_e2e = run_e2e_eval(engine, eval_seq, golden_outs);
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  End-to-End Output vs FP32 Golden:\n";
    std::cout << "    Cosine Similarity : " << m_e2e.cosine_sim << "  (target > 0.96)\n";
    std::cout << "    SQNR              : " << std::setprecision(2) << m_e2e.sqnr_db << " dB\n";
    std::cout << "    RMSE / MaxAbsErr  : " << std::setprecision(4) << m_e2e.rmse
              << " / " << m_e2e.max_abs_err << "\n";
    engine.telemetry().print_report("EVA-KV-LUT Default (2.56b EVA + Pre-RoPE KV + Top-p 0.98 + NLI)");

    const bool t3b_pass = (m_e2e.cosine_sim > 0.96) && (engine.telemetry().linear_bpp() <= 2.70);
    std::cout << "  => End-to-End Status: " << (t3b_pass ? "PASS" : "FAIL") << "\n";
    all_pass &= t3b_pass;

    // 6. Automated Ablation Matrix
    std::cout << "\n[Test 4] EVA-KV-LUT Ablation Study (Kw, Pre-RoPE vs Post-RoPE, Top-p, Sparse Outlier p)\n";
    std::cout << "---------------------------------------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(42) << "Configuration"
              << std::setw(10) << "CosSim"
              << std::setw(10) << "SQNR(dB)"
              << std::setw(11) << "Lin(b/p)"
              << std::setw(11) << "KV(b/e)"
              << std::setw(12) << "V-Pruned" << "\n";
    std::cout << "---------------------------------------------------------------------------------------------------------\n";

    struct AblCase { std::string name; int kw; bool pre; float topp; float pout; int sink; };
    const std::vector<AblCase> cases = {
        {"EVA-KV Default (Kw=32, Pre, p=1%, tp=.98)", 32, true,  0.98f, 0.01f, 4},
        {"EVA-KV Dense V (Kw=32, Pre, p=1%, tp=1.0)", 32, true,  1.00f, 0.01f, 4},
        {"EVA-KV Aggr Prune (Kw=32, Pre, tp=0.92)",   32, true,  0.92f, 0.01f, 4},
        {"EVA-KV Post-RoPE (Kw=32, Post, tp=0.98)",   32, false, 0.98f, 0.01f, 4},
        {"EVA-KV No Bypass (Kw=32, Pre, p=0%, s=0)",  32, true,  0.98f, 0.00f, 0},
        {"EVA-KV Ultra-Compact (Kw=16, 2.06 b/p)",    16, true,  0.98f, 0.01f, 4}
    };

    for (const auto& ac : cases) {
        engine.recompile_linear_kw(ac.kw);
        engine.set_knobs(ac.pre, true, ac.topp, ac.pout, ac.sink);
        const AccuracyMetrics am = run_e2e_eval(engine, eval_seq, golden_outs);
        const EvaTelemetry& t = engine.telemetry();
        std::cout << std::left << std::setw(42) << ac.name
                  << std::fixed << std::setprecision(4) << std::setw(10) << am.cosine_sim
                  << std::setprecision(2) << std::setw(10) << am.sqnr_db
                  << std::setw(11) << t.linear_bpp()
                  << std::setw(11) << t.kv_bpe()
                  << std::setprecision(1) << t.kv_prune_pct() << "%\n";
    }
    std::cout << "---------------------------------------------------------------------------------------------------------\n";

    // 7. v1 vs v2 Roofline Scaling Table
    print_v1_vs_v2_roofline_table();

    std::cout << "\nSummary: Test1(NLI259)=" << (t1_pass ? "PASS" : "FAIL")
              << " | Test2(EVA2.5b)=" << (t2_pass ? "PASS" : "FAIL")
              << " | Test3A(PreRoPE)=" << (t3a_pass ? "PASS" : "FAIL")
              << " | Test3B(E2E)=" << (t3b_pass ? "PASS" : "FAIL") << "\n";
    std::cout << "Overall C-Simulation Result: " << (all_pass ? "ALL TESTS PASSED" : "FAILED") << "\n";
    return all_pass ? 0 : 1;
}
