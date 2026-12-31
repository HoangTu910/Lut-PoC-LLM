#pragma once

#include "eva_config.hpp"
#include "eva_golden_ref.hpp"
#include "eva_nli_sfu.hpp"
#include "eva_vq.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace evakv {

// ============================================================================
// Compressed Pre-RoPE KV-Cache Entry (2.0 bit/elem base + BF16 rho + 1% sparse)
// ============================================================================
struct EvaKvEntry {
    bool is_sink = false;
    int pos = 0;

    // Attention Sink BF16 buffer (first N_sink tokens)
    std::vector<uint16_t> k_sink_post_bf16;
    std::vector<uint16_t> v_sink_whitened_bf16;

    // Pre-RoPE VQ Key (4-bit index / 2 elems = 2.00 bit/elem)
    uint16_t rho_k_bf16 = 0;
    std::vector<uint8_t> k_pre_indices;
    std::vector<SparsePairResidual> k_pre_sparse;

    // Post-RoPE VQ Key (for Pre-RoPE vs Post-RoPE ablation at identical 2.0 b/e)
    uint16_t rho_k_post_bf16 = 0;
    std::vector<uint8_t> k_post_indices;
    std::vector<SparsePairResidual> k_post_sparse;

    // Whitened VQ Value (4-bit index / 2 elems = 2.00 bit/elem)
    uint16_t rho_v_bf16 = 0;
    std::vector<uint8_t> v_indices;
    std::vector<SparsePairResidual> v_sparse;
};

// ============================================================================
// EVA-KV-LUT Unified Accelerator Engine (PoC v2 — R1)
// ============================================================================
class EvaKvLutEngine {
public:
    EvaKvLutEngine(const EvaModelConfig& cfg, const TransformerWeights& weights)
        : cfg_(cfg), w_(weights) {
        reset_kv_cache();
    }

    // Calibrate NOVA-KV whitening (R_K, R_V), Pre-RoPE K/V codebooks, and compile
    // EVA VQ Linear layers (with R_V^-1 folded offline into W_O!).
    void calibrate_and_compile(const CalibrationTraces& traces) {
        const int n_pairs = cfg_.head_dim / V_DIM;
        const int gqa_ratio = cfg_.n_heads / cfg_.n_kv_heads;

        // 1. Compute NOVA-KV Pair-Uniform Key Whitening R_K (commutes with 2D RoPE!)
        //    and Per-Channel Value Whitening R_V (folded offline into W_O!).
        rk_pair_.assign(static_cast<size_t>(cfg_.n_kv_heads), std::vector<float>(static_cast<size_t>(n_pairs), 1.0f));
        rv_chan_.assign(static_cast<size_t>(cfg_.n_kv_heads), std::vector<float>(static_cast<size_t>(cfg_.head_dim), 1.0f));

        for (int kv_h = 0; kv_h < cfg_.n_kv_heads; ++kv_h) {
            const int off = kv_h * cfg_.head_dim;
            for (int p = 0; p < n_pairs; ++p) {
                double sq = 0.0;
                size_t cnt = 0;
                for (size_t t = 0; t < traces.k_pre_rope.size(); ++t) {
                    if (static_cast<int>(t) < cfg_.sink_tokens && traces.k_pre_rope.size() > 8) continue;
                    const float a = traces.k_pre_rope[t][static_cast<size_t>(off + p * V_DIM)];
                    const float b = traces.k_pre_rope[t][static_cast<size_t>(off + p * V_DIM + 1)];
                    sq += static_cast<double>(a) * a + static_cast<double>(b) * b;
                    cnt += 2;
                }
                const float rms = (cnt > 0) ? static_cast<float>(std::sqrt(sq / static_cast<double>(cnt))) : 1.0f;
                rk_pair_[static_cast<size_t>(kv_h)][static_cast<size_t>(p)] = 1.0f / std::max(rms, 1e-3f);
            }

            for (int d = 0; d < cfg_.head_dim; ++d) {
                double sq = 0.0;
                size_t cnt = 0;
                for (size_t t = 0; t < traces.v_proj.size(); ++t) {
                    if (static_cast<int>(t) < cfg_.sink_tokens && traces.v_proj.size() > 8) continue;
                    const float v = traces.v_proj[t][static_cast<size_t>(off + d)];
                    sq += static_cast<double>(v) * v;
                    cnt++;
                }
                const float rms = (cnt > 0) ? static_cast<float>(std::sqrt(sq / static_cast<double>(cnt))) : 1.0f;
                rv_chan_[static_cast<size_t>(kv_h)][static_cast<size_t>(d)] = 1.0f / std::max(rms, 1e-3f);
            }
        }

        // 2. Fold R_V^-1 offline into W_O columns (0 runtime cost!)
        std::vector<float> w_o_folded = w_.w_o;
        for (int r = 0; r < cfg_.d_model; ++r) {
            const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(cfg_.d_model);
            for (int h = 0; h < cfg_.n_heads; ++h) {
                const int kv_h = h / gqa_ratio;
                for (int d = 0; d < cfg_.head_dim; ++d) {
                    const size_t col = static_cast<size_t>(h * cfg_.head_dim + d);
                    w_o_folded[row_off + col] /= rv_chan_[static_cast<size_t>(kv_h)][static_cast<size_t>(d)];
                }
            }
        }

        // 3. Compile EVA VQ Linear Layers (build both Kw=32 and Kw=16 for W_q ablation)
        compile_linear_layers(w_o_folded, cfg_.kw_lin);
        lin_q_kw16_.build_from_fp32(w_.w_q, cfg_.d_model, cfg_.d_model, 16);
        lin_q_kw32_.build_from_fp32(w_.w_q, cfg_.d_model, cfg_.d_model, 32);

        // 4. Train Pre-RoPE K, Post-RoPE K (ablation), and Whitened V codebooks (CK=CV=16 -> 2.0 b/e)
        std::vector<Vec2f> k_pre_samples, k_post_samples, v_samples;
        for (size_t t = 0; t < traces.k_pre_rope.size(); ++t) {
            if (static_cast<int>(t) < cfg_.sink_tokens && traces.k_pre_rope.size() > 8) continue;
            for (int kv_h = 0; kv_h < cfg_.n_kv_heads; ++kv_h) {
                const int off = kv_h * cfg_.head_dim;
                std::vector<float> k_pre_w(static_cast<size_t>(cfg_.head_dim));
                std::vector<float> k_post_w(static_cast<size_t>(cfg_.head_dim));
                std::vector<float> v_w(static_cast<size_t>(cfg_.head_dim));

                for (int p = 0; p < n_pairs; ++p) {
                    const float rk = rk_pair_[static_cast<size_t>(kv_h)][static_cast<size_t>(p)];
                    k_pre_w[static_cast<size_t>(p * V_DIM)]     = traces.k_pre_rope[t][static_cast<size_t>(off + p * V_DIM)] * rk;
                    k_pre_w[static_cast<size_t>(p * V_DIM + 1)] = traces.k_pre_rope[t][static_cast<size_t>(off + p * V_DIM + 1)] * rk;
                    k_post_w[static_cast<size_t>(p * V_DIM)]     = traces.k_post_rope[t][static_cast<size_t>(off + p * V_DIM)] * rk;
                    k_post_w[static_cast<size_t>(p * V_DIM + 1)] = traces.k_post_rope[t][static_cast<size_t>(off + p * V_DIM + 1)] * rk;
                }
                for (int d = 0; d < cfg_.head_dim; ++d) {
                    v_w[static_cast<size_t>(d)] = traces.v_proj[t][static_cast<size_t>(off + d)]
                                                * rv_chan_[static_cast<size_t>(kv_h)][static_cast<size_t>(d)];
                }

                const float rho_kp = compute_rms(k_pre_w);
                const float rho_ko = compute_rms(k_post_w);
                const float rho_v  = compute_rms(v_w);

                for (int p = 0; p < n_pairs; ++p) {
                    k_pre_samples.push_back(Vec2f{k_pre_w[static_cast<size_t>(p*2)] / rho_kp,
                                                  k_pre_w[static_cast<size_t>(p*2+1)] / rho_kp});
                    k_post_samples.push_back(Vec2f{k_post_w[static_cast<size_t>(p*2)] / rho_ko,
                                                   k_post_w[static_cast<size_t>(p*2+1)] / rho_ko});
                    v_samples.push_back(Vec2f{v_w[static_cast<size_t>(p*2)] / rho_v,
                                              v_w[static_cast<size_t>(p*2+1)] / rho_v});
                }
            }
        }

        cb_k_pre_  = train_codebook_2d(k_pre_samples,  CK_PRE_ROPE, 30, 0.99f);
        cb_k_post_ = train_codebook_2d(k_post_samples, CK_PRE_ROPE, 30, 0.99f);
        cb_v_      = train_codebook_2d(v_samples,      CV_PRE_ROPE, 30, 0.99f);

        w_o_folded_cache_ = std::move(w_o_folded);
    }

    void recompile_linear_kw(int kw) {
        if (cfg_.kw_lin == kw) return;
        cfg_.kw_lin = kw;
        compile_linear_layers(w_o_folded_cache_, kw);
    }

    void set_knobs(bool use_pre_rope, bool use_nli_sfu, float top_p_prune, float outlier_ratio, int sink_tokens) {
        cfg_.use_pre_rope_vq = use_pre_rope;
        cfg_.use_nli_sfu = use_nli_sfu;
        cfg_.top_p_prune = top_p_prune;
        cfg_.outlier_ratio = outlier_ratio;
        cfg_.sink_tokens = sink_tokens;
    }

    void reset_kv_cache() {
        kv_cache_.clear();
        kv_cache_.resize(static_cast<size_t>(cfg_.n_kv_heads));
    }

    EvaTelemetry& telemetry() { return tel_; }
    const EvaTelemetry& telemetry() const { return tel_; }
    const EvaLinearLayer& lin_q_kw16() const { return lin_q_kw16_; }
    const EvaLinearLayer& lin_q_kw32() const { return lin_q_kw32_; }

    // ------------------------------------------------------------------------
    // Mode 1: EVA Output-Codebook Linear GEMM (X * WC -> 8-Bank OC -> Add-Only)
    // ------------------------------------------------------------------------
    void exec_eva_linear(const EvaLinearLayer& layer,
                         const std::vector<float>& x_in,
                         std::vector<float>& y_out) {
        const int n_subvecs = layer.in_dim / V_DIM;
        const int kw = layer.kw;

        // Stage 1: Unified Codebook GEMM Core computes OC_lin[s, k] = x_s . WC[k]
        // (Full BF16 activations -> ZERO activation VQ loss!)
        oc_lin_.allocate(n_subvecs, kw);
        for (int s = 0; s < n_subvecs; ++s) {
            const float x0 = round_to_bf16(x_in[static_cast<size_t>(s * V_DIM)]);
            const float x1 = round_to_bf16(x_in[static_cast<size_t>(s * V_DIM + 1)]);
            for (int k = 0; k < kw; ++k) {
                const Vec2f& c = layer.wc.centroids[static_cast<size_t>(k)];
                oc_lin_.write(s, k, x0 * c[0] + x1 * c[1]);
            }
        }
        tel_.gemm_core_macs_linear += static_cast<uint64_t>(n_subvecs) * static_cast<uint64_t>(kw) * V_DIM;

        // Stage 2: Conflict-Free Banked OC SRAM Lookup + Add-Only Reduction Tree (0 mults/weight!)
        y_out.assign(static_cast<size_t>(layer.out_dim), 0.0f);
        for (int r = 0; r < layer.out_dim; ++r) {
            float acc = 0.0f;
            for (int s = 0; s < n_subvecs; ++s) {
                const uint8_t idx = layer.get_idx(r, s);
                acc += oc_lin_.read(s, idx);
            }
            y_out[static_cast<size_t>(r)] = acc * bf16_to_float(layer.row_rho_bf16[static_cast<size_t>(r)]);
        }

        // Exact HBM & baseline accounting
        tel_.add_tree_lookups_linear += static_cast<uint64_t>(layer.out_dim) * static_cast<uint64_t>(n_subvecs);
        tel_.hbm_bytes_lin_indices += static_cast<uint64_t>(layer.exact_idx_bytes);
        tel_.hbm_bytes_lin_codebook += static_cast<uint64_t>(layer.codebook_and_scale_bytes());

        const uint64_t params = static_cast<uint64_t>(layer.out_dim) * static_cast<uint64_t>(layer.in_dim);
        tel_.ref_fp16_lin_bytes += params * 2ull;
        tel_.ref_lutllm_lin_bytes += (params * 10ull) / 8ull;     // 10.00 b/p LUT-LLM
        tel_.ref_v1_unilut_lin_bytes += (params * 9ull) / 16ull;  //  4.50 b/p v1 UniLUT-LLM
    }

    // ------------------------------------------------------------------------
    // Mode 2 & 3: Pre-RoPE SO(2) Adjoint Folding QK^T + SPARTA Top-p Histogram SV
    // ------------------------------------------------------------------------
    void exec_attention(const std::vector<float>& q_pre,
                        const std::vector<float>& k_pre,
                        const std::vector<float>& v_raw,
                        int pos,
                        std::vector<float>& attn_out,
                        bool keep_rv_folded_for_wo = true) {
        const int gqa_ratio = cfg_.n_heads / cfg_.n_kv_heads;
        const int n_pairs = cfg_.head_dim / V_DIM;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
        const bool is_sink = (pos < cfg_.sink_tokens);

        // Compute Post-RoPE Q (used for Sink tokens and Post-RoPE ablation)
        std::vector<float> q_post = q_pre;
        for (int h = 0; h < cfg_.n_heads; ++h) {
            NliSfuUnit::apply_rope_head(q_post, h * cfg_.head_dim, cfg_.head_dim, pos, cfg_.rope_theta);
        }

        // Compute Post-RoPE K (used for Sink tokens and Post-RoPE ablation)
        std::vector<float> k_post = k_pre;
        for (int kv_h = 0; kv_h < cfg_.n_kv_heads; ++kv_h) {
            NliSfuUnit::apply_rope_head(k_post, kv_h * cfg_.head_dim, cfg_.head_dim, pos, cfg_.rope_theta);
        }

        // Step 1: Online Pre-RoPE KV Encoder (2.0 b/e + BF16 rho + 1% Sparse Outliers)
        for (int kv_h = 0; kv_h < cfg_.n_kv_heads; ++kv_h) {
            const int off = kv_h * cfg_.head_dim;
            EvaKvEntry ent;
            ent.is_sink = is_sink;
            ent.pos = pos;

            // Whitened V
            std::vector<float> v_w(static_cast<size_t>(cfg_.head_dim));
            for (int d = 0; d < cfg_.head_dim; ++d) {
                v_w[static_cast<size_t>(d)] = v_raw[static_cast<size_t>(off + d)]
                                            * rv_chan_[static_cast<size_t>(kv_h)][static_cast<size_t>(d)];
            }

            if (is_sink) {
                ent.k_sink_post_bf16.resize(static_cast<size_t>(cfg_.head_dim));
                ent.v_sink_whitened_bf16.resize(static_cast<size_t>(cfg_.head_dim));
                for (int d = 0; d < cfg_.head_dim; ++d) {
                    ent.k_sink_post_bf16[static_cast<size_t>(d)] = float_to_bf16(k_post[static_cast<size_t>(off + d)]);
                    ent.v_sink_whitened_bf16[static_cast<size_t>(d)] = float_to_bf16(v_w[static_cast<size_t>(d)]);
                }
            } else {
                // Whitened Pre-RoPE K
                std::vector<float> kp_w(static_cast<size_t>(cfg_.head_dim));
                std::vector<float> ko_w(static_cast<size_t>(cfg_.head_dim));
                for (int p = 0; p < n_pairs; ++p) {
                    const float rk = rk_pair_[static_cast<size_t>(kv_h)][static_cast<size_t>(p)];
                    kp_w[static_cast<size_t>(p*2)]     = k_pre[static_cast<size_t>(off + p*2)] * rk;
                    kp_w[static_cast<size_t>(p*2 + 1)] = k_pre[static_cast<size_t>(off + p*2 + 1)] * rk;
                    ko_w[static_cast<size_t>(p*2)]     = k_post[static_cast<size_t>(off + p*2)] * rk;
                    ko_w[static_cast<size_t>(p*2 + 1)] = k_post[static_cast<size_t>(off + p*2 + 1)] * rk;
                }

                // Pre-RoPE K encode (4-bit idx -> 2.0 b/e)
                const float rho_kp = compute_rms(kp_w);
                ent.rho_k_bf16 = float_to_bf16(rho_kp);
                const float rho_kp_eff = bf16_to_float(ent.rho_k_bf16);
                ent.k_pre_indices.resize(static_cast<size_t>(n_pairs));
                for (int p = 0; p < n_pairs; ++p) {
                    ent.k_pre_indices[static_cast<size_t>(p)] = cb_k_pre_.encode(
                        Vec2f{kp_w[static_cast<size_t>(p*2)] / rho_kp_eff,
                              kp_w[static_cast<size_t>(p*2+1)] / rho_kp_eff});
                }
                ent.k_pre_sparse = extract_sparse_residuals_norm(
                    kp_w, rho_kp_eff, ent.k_pre_indices, cb_k_pre_, cfg_.outlier_ratio);

                // Post-RoPE K encode (ablation at identical 2.0 b/e)
                const float rho_ko = compute_rms(ko_w);
                ent.rho_k_post_bf16 = float_to_bf16(rho_ko);
                const float rho_ko_eff = bf16_to_float(ent.rho_k_post_bf16);
                ent.k_post_indices.resize(static_cast<size_t>(n_pairs));
                for (int p = 0; p < n_pairs; ++p) {
                    ent.k_post_indices[static_cast<size_t>(p)] = cb_k_post_.encode(
                        Vec2f{ko_w[static_cast<size_t>(p*2)] / rho_ko_eff,
                              ko_w[static_cast<size_t>(p*2+1)] / rho_ko_eff});
                }
                ent.k_post_sparse = extract_sparse_residuals_norm(
                    ko_w, rho_ko_eff, ent.k_post_indices, cb_k_post_, cfg_.outlier_ratio);

                // Value encode (4-bit idx -> 2.0 b/e)
                const float rho_v = compute_rms(v_w);
                ent.rho_v_bf16 = float_to_bf16(rho_v);
                const float rho_v_eff = bf16_to_float(ent.rho_v_bf16);
                ent.v_indices.resize(static_cast<size_t>(n_pairs));
                for (int p = 0; p < n_pairs; ++p) {
                    ent.v_indices[static_cast<size_t>(p)] = cb_v_.encode(
                        Vec2f{v_w[static_cast<size_t>(p*2)] / rho_v_eff,
                              v_w[static_cast<size_t>(p*2+1)] / rho_v_eff});
                }
                ent.v_sparse = extract_sparse_residuals_norm(
                    v_w, rho_v_eff, ent.v_indices, cb_v_, cfg_.outlier_ratio);
            }
            kv_cache_[static_cast<size_t>(kv_h)].push_back(std::move(ent));
        }

        const int seq_len = static_cast<int>(kv_cache_[0].size());
        attn_out.assign(static_cast<size_t>(cfg_.d_model), 0.0f);

        // Packed 4-bit KV index bytes per vector: n_pairs * 4 / 8 + 2B BF16 rho
        const uint64_t kv_4b_plus_rho_bytes = static_cast<uint64_t>((n_pairs + 1) / 2) + 2ull;

        // Precompute RoPE frequencies for pairs [0..n_pairs-1]
        std::vector<float> rope_freqs(static_cast<size_t>(n_pairs));
        for (int p = 0; p < n_pairs; ++p) {
            rope_freqs[static_cast<size_t>(p)] = 1.0f / std::pow(
                cfg_.rope_theta, static_cast<float>(p * 2) / static_cast<float>(cfg_.head_dim));
        }

        // Step 2: Per-Head Unified Codebook GEMM QK^T -> NLI Softmax -> SPARTA Top-p -> Histogram SV
        for (int h = 0; h < cfg_.n_heads; ++h) {
            const int kv_h = h / gqa_ratio;
            const int q_off = h * cfg_.head_dim;
            const auto& head_kv = kv_cache_[static_cast<size_t>(kv_h)];

            std::vector<float> scores(static_cast<size_t>(seq_len), 0.0f);
            std::vector<float> probs(static_cast<size_t>(seq_len), 0.0f);

            // Fold R_K^-1 into Query pairs (commutes with 2D RoPE!)
            std::vector<Vec2f> q_tilde(static_cast<size_t>(n_pairs));
            std::vector<Vec2f> q_tilde_perp(static_cast<size_t>(n_pairs));
            std::vector<Vec2f> q_post_tilde(static_cast<size_t>(n_pairs));

            for (int p = 0; p < n_pairs; ++p) {
                const float inv_rk = 1.0f / rk_pair_[static_cast<size_t>(kv_h)][static_cast<size_t>(p)];
                const float q0 = round_to_bf16(q_pre[static_cast<size_t>(q_off + p*2)] * inv_rk);
                const float q1 = round_to_bf16(q_pre[static_cast<size_t>(q_off + p*2 + 1)] * inv_rk);
                q_tilde[static_cast<size_t>(p)] = Vec2f{q0, q1};
                q_tilde_perp[static_cast<size_t>(p)] = Vec2f{-q1, q0};

                q_post_tilde[static_cast<size_t>(p)] = Vec2f{
                    round_to_bf16(q_post[static_cast<size_t>(q_off + p*2)] * inv_rk),
                    round_to_bf16(q_post[static_cast<size_t>(q_off + p*2 + 1)] * inv_rk)
                };
            }

            // ---- Mode ATTN_QK: Build Attention Output Codebook ONCE on Unified GEMM Core ----
            if (cfg_.use_pre_rope_vq) {
                oc_qk_cos_.allocate(n_pairs, CK_PRE_ROPE);
                oc_qk_sin_.allocate(n_pairs, CK_PRE_ROPE);
                for (int p = 0; p < n_pairs; ++p) {
                    for (int k = 0; k < CK_PRE_ROPE; ++k) {
                        const Vec2f& ck = cb_k_pre_.centroids[static_cast<size_t>(k)];
                        oc_qk_cos_.write(p, k, q_tilde[static_cast<size_t>(p)][0] * ck[0] +
                                               q_tilde[static_cast<size_t>(p)][1] * ck[1]);
                        oc_qk_sin_.write(p, k, q_tilde_perp[static_cast<size_t>(p)][0] * ck[0] +
                                               q_tilde_perp[static_cast<size_t>(p)][1] * ck[1]);
                    }
                }
                tel_.gemm_core_macs_attn += static_cast<uint64_t>(n_pairs * CK_PRE_ROPE * V_DIM * 2);
            } else {
                oc_qk_cos_.allocate(n_pairs, CK_PRE_ROPE);
                for (int p = 0; p < n_pairs; ++p) {
                    for (int k = 0; k < CK_PRE_ROPE; ++k) {
                        const Vec2f& ck = cb_k_post_.centroids[static_cast<size_t>(k)];
                        oc_qk_cos_.write(p, k, q_post_tilde[static_cast<size_t>(p)][0] * ck[0] +
                                               q_post_tilde[static_cast<size_t>(p)][1] * ck[1]);
                    }
                }
                tel_.gemm_core_macs_attn += static_cast<uint64_t>(n_pairs * CK_PRE_ROPE * V_DIM);
            }

            // Evaluate QK^T across all tokens [0..seq_len-1] via Banked OC (ZERO K-Dequantization!)
            for (int t = 0; t < seq_len; ++t) {
                const EvaKvEntry& kv = head_kv[static_cast<size_t>(t)];
                tel_.ref_fp16_kv_bytes += static_cast<uint64_t>(cfg_.head_dim * 2); // K in FP16

                if (kv.is_sink) {
                    float dot = 0.0f;
                    for (int d = 0; d < cfg_.head_dim; ++d) {
                        dot += round_to_bf16(q_post[static_cast<size_t>(q_off + d)]) *
                               bf16_to_float(kv.k_sink_post_bf16[static_cast<size_t>(d)]);
                    }
                    scores[static_cast<size_t>(t)] = dot * attn_scale;
                    tel_.bypass_mac_ops += static_cast<uint64_t>(cfg_.head_dim);
                    tel_.hbm_bytes_kv_sink += static_cast<uint64_t>(cfg_.head_dim * 2);
                } else if (cfg_.use_pre_rope_vq) {
                    const float delta_pos = static_cast<float>(pos - kv.pos);
                    const float rho_k = bf16_to_float(kv.rho_k_bf16);
                    float dot_base = 0.0f;

                    for (int p = 0; p < n_pairs; ++p) {
                        const float ang = delta_pos * rope_freqs[static_cast<size_t>(p)];
                        const float c = std::cos(ang);
                        const float s = std::sin(ang);
                        const uint8_t k_idx = kv.k_pre_indices[static_cast<size_t>(p)];
                        dot_base += c * oc_qk_cos_.read(p, k_idx) + s * oc_qk_sin_.read(p, k_idx);
                    }
                    float dot = rho_k * dot_base;
                    tel_.add_tree_lookups_attn += static_cast<uint64_t>(n_pairs);
                    tel_.hbm_bytes_kv_indices += kv_4b_plus_rho_bytes;

                    // 1% Sparse Outlier Bypass: (R_{Δθ} q̃_p) · Δk̃_{t, p}
                    for (const auto& rk : kv.k_pre_sparse) {
                        const int p = static_cast<int>(rk.pair_idx);
                        const float ang = delta_pos * rope_freqs[static_cast<size_t>(p)];
                        const float c = std::cos(ang);
                        const float s = std::sin(ang);
                        const float rq0 = c * q_tilde[static_cast<size_t>(p)][0] + s * q_tilde_perp[static_cast<size_t>(p)][0];
                        const float rq1 = c * q_tilde[static_cast<size_t>(p)][1] + s * q_tilde_perp[static_cast<size_t>(p)][1];
                        dot += rq0 * bf16_to_float(rk.d0_bf16) + rq1 * bf16_to_float(rk.d1_bf16);
                    }
                    tel_.bypass_mac_ops += static_cast<uint64_t>(kv.k_pre_sparse.size() * V_DIM);
                    tel_.hbm_bytes_kv_sparse += static_cast<uint64_t>(kv.k_pre_sparse.size() * 6);
                    scores[static_cast<size_t>(t)] = dot * attn_scale;
                } else {
                    // Post-RoPE VQ ablation
                    const float rho_k = bf16_to_float(kv.rho_k_post_bf16);
                    float dot_base = 0.0f;
                    for (int p = 0; p < n_pairs; ++p) {
                        dot_base += oc_qk_cos_.read(p, kv.k_post_indices[static_cast<size_t>(p)]);
                    }
                    float dot = rho_k * dot_base;
                    for (const auto& rk : kv.k_post_sparse) {
                        const Vec2f& qp = q_post_tilde[rk.pair_idx];
                        dot += qp[0] * bf16_to_float(rk.d0_bf16) + qp[1] * bf16_to_float(rk.d1_bf16);
                    }
                    tel_.add_tree_lookups_attn += static_cast<uint64_t>(n_pairs);
                    tel_.hbm_bytes_kv_indices += kv_4b_plus_rho_bytes;
                    tel_.bypass_mac_ops += static_cast<uint64_t>(kv.k_post_sparse.size() * V_DIM);
                    tel_.hbm_bytes_kv_sparse += static_cast<uint64_t>(kv.k_post_sparse.size() * 6);
                    scores[static_cast<size_t>(t)] = dot * attn_scale;
                }
            }

            // ---- Calibration-Free NLI 259-Entry Softmax + SPARTA 64-Bin Top-p Pruner ----
            sfu_.softmax(scores, probs, cfg_.use_nli_sfu, &tel_);
            std::vector<uint8_t> active_mask;
            NliSfuUnit::sparta_top_p_prune(probs, active_mask, cfg_.top_p_prune, cfg_.sink_tokens, &tel_);

            // ---- Mode ATTN_SV: Exact Weighted Centroid Histogram H[p][k] -> H * C_V ----
            // Zero Value dequantization, zero Softmax binning error, O(Kv=16) GEMM ops!
            std::vector<std::array<float, CV_PRE_ROPE>> hist(static_cast<size_t>(n_pairs));
            for (auto& row : hist) row.fill(0.0f);
            std::vector<float> bypass_v(static_cast<size_t>(cfg_.head_dim), 0.0f);

            for (int t = 0; t < seq_len; ++t) {
                tel_.ref_fp16_kv_bytes += static_cast<uint64_t>(cfg_.head_dim * 2); // V in FP16
                if (!active_mask[static_cast<size_t>(t)]) continue; // Pruned by SPARTA 64-Bin Top-p!

                const EvaKvEntry& kv = head_kv[static_cast<size_t>(t)];
                const float pt = probs[static_cast<size_t>(t)];

                if (kv.is_sink) {
                    const float pt_bf16 = round_to_bf16(pt);
                    for (int d = 0; d < cfg_.head_dim; ++d) {
                        bypass_v[static_cast<size_t>(d)] +=
                            pt_bf16 * bf16_to_float(kv.v_sink_whitened_bf16[static_cast<size_t>(d)]);
                    }
                    tel_.bypass_mac_ops += static_cast<uint64_t>(cfg_.head_dim);
                    tel_.hbm_bytes_kv_sink += static_cast<uint64_t>(cfg_.head_dim * 2);
                } else {
                    const float w_prob = pt * bf16_to_float(kv.rho_v_bf16);
                    for (int p = 0; p < n_pairs; ++p) {
                        hist[static_cast<size_t>(p)][kv.v_indices[static_cast<size_t>(p)]] += w_prob;
                    }
                    tel_.add_tree_lookups_attn += static_cast<uint64_t>(n_pairs);
                    tel_.hbm_bytes_kv_indices += kv_4b_plus_rho_bytes;

                    // 1% Sparse Outlier Bypass: S_t * ΔV_t
                    const float pt_bf16 = round_to_bf16(pt);
                    for (const auto& rv : kv.v_sparse) {
                        bypass_v[static_cast<size_t>(rv.pair_idx * 2)]     += pt_bf16 * bf16_to_float(rv.d0_bf16);
                        bypass_v[static_cast<size_t>(rv.pair_idx * 2 + 1)] += pt_bf16 * bf16_to_float(rv.d1_bf16);
                    }
                    tel_.bypass_mac_ops += static_cast<uint64_t>(kv.v_sparse.size() * V_DIM);
                    tel_.hbm_bytes_kv_sparse += static_cast<uint64_t>(kv.v_sparse.size() * 6);
                }
            }

            // Final O(Kv=16) contraction on Unified Codebook GEMM Core: O[p] = Σ_k H[p,k] * C_V[k]
            for (int p = 0; p < n_pairs; ++p) {
                float o0 = bypass_v[static_cast<size_t>(p * 2)];
                float o1 = bypass_v[static_cast<size_t>(p * 2 + 1)];
                for (int k = 0; k < CV_PRE_ROPE; ++k) {
                    const float hk = hist[static_cast<size_t>(p)][static_cast<size_t>(k)];
                    o0 += hk * cb_v_.centroids[static_cast<size_t>(k)][0];
                    o1 += hk * cb_v_.centroids[static_cast<size_t>(k)][1];
                }
                if (!keep_rv_folded_for_wo) {
                    o0 /= rv_chan_[static_cast<size_t>(kv_h)][static_cast<size_t>(p * 2)];
                    o1 /= rv_chan_[static_cast<size_t>(kv_h)][static_cast<size_t>(p * 2 + 1)];
                }
                attn_out[static_cast<size_t>(q_off + p * 2)]     = o0;
                attn_out[static_cast<size_t>(q_off + p * 2 + 1)] = o1;
            }
            tel_.gemm_core_macs_attn += static_cast<uint64_t>(n_pairs * CV_PRE_ROPE * V_DIM);
        }
    }

    // ------------------------------------------------------------------------
    // Full EVA-KV-LUT Transformer Block Forward (Single Token: Prefill/Decode)
    // ------------------------------------------------------------------------
    std::vector<float> forward_token(const std::vector<float>& x_in, int pos) {
        std::vector<float> x_norm, q_pre, k_pre, v_raw, attn_whitened, o_proj;
        std::vector<float> ffn_norm, gate, up, act, down;

        // 1. NLI RMSNorm + EVA Linear QKV (Pre-RoPE!)
        sfu_.rmsnorm(x_in, w_.gamma_attn, x_norm, cfg_.rms_eps, cfg_.use_nli_sfu, &tel_);
        exec_eva_linear(lin_q_, x_norm, q_pre);
        exec_eva_linear(lin_k_, x_norm, k_pre);
        exec_eva_linear(lin_v_, x_norm, v_raw);

        // 2. Unified Pre-RoPE Attention (SO(2) Adjoint Folding + SPARTA Top-p + Histogram SV)
        //    R_V^-1 stays folded into W_O (zero runtime inverse multiply!)
        exec_attention(q_pre, k_pre, v_raw, pos, attn_whitened, true);

        // 3. EVA Linear W_O (folded with R_V^-1) + Residual
        exec_eva_linear(lin_o_, attn_whitened, o_proj);
        std::vector<float> h1(static_cast<size_t>(cfg_.d_model));
        for (int i = 0; i < cfg_.d_model; ++i) {
            h1[static_cast<size_t>(i)] = x_in[static_cast<size_t>(i)] + o_proj[static_cast<size_t>(i)];
        }

        // 4. NLI RMSNorm + EVA SwiGLU FFN + Residual
        sfu_.rmsnorm(h1, w_.gamma_ffn, ffn_norm, cfg_.rms_eps, cfg_.use_nli_sfu, &tel_);
        exec_eva_linear(lin_gate_, ffn_norm, gate);
        exec_eva_linear(lin_up_, ffn_norm, up);
        sfu_.swiglu(gate, up, act, cfg_.use_nli_sfu, &tel_);
        exec_eva_linear(lin_down_, act, down);

        std::vector<float> out(static_cast<size_t>(cfg_.d_model));
        for (int i = 0; i < cfg_.d_model; ++i) {
            out[static_cast<size_t>(i)] = h1[static_cast<size_t>(i)] + down[static_cast<size_t>(i)];
        }
        return out;
    }

private:
    EvaModelConfig cfg_;
    const TransformerWeights& w_;
    NliSfuUnit sfu_;
    EvaTelemetry tel_;

    // EVA Linear Projections
    EvaLinearLayer lin_q_, lin_k_, lin_v_, lin_o_, lin_gate_, lin_up_, lin_down_;
    EvaLinearLayer lin_q_kw16_, lin_q_kw32_;
    std::vector<float> w_o_folded_cache_;

    // Conflict-Free 8-Bank Output Codebook SRAMs
    BankedOutputCodebook oc_lin_;
    BankedOutputCodebook oc_qk_cos_;
    BankedOutputCodebook oc_qk_sin_;

    // NOVA-KV Whitening Scales & Pre-RoPE / Post-RoPE KV Codebooks
    std::vector<std::vector<float>> rk_pair_;
    std::vector<std::vector<float>> rv_chan_;
    Codebook2D cb_k_pre_, cb_k_post_, cb_v_;

    // Compressed KV Cache [n_kv_heads][seq_len]
    std::vector<std::vector<EvaKvEntry>> kv_cache_;

    void compile_linear_layers(const std::vector<float>& w_o_folded, int kw) {
        const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
        lin_q_.build_from_fp32(w_.w_q,       cfg_.d_model, cfg_.d_model, kw);
        lin_k_.build_from_fp32(w_.w_k,       kv_dim,       cfg_.d_model, kw);
        lin_v_.build_from_fp32(w_.w_v,       kv_dim,       cfg_.d_model, kw);
        lin_o_.build_from_fp32(w_o_folded,   cfg_.d_model, cfg_.d_model, kw);
        lin_gate_.build_from_fp32(w_.w_gate, cfg_.d_ff,    cfg_.d_model, kw);
        lin_up_.build_from_fp32(w_.w_up,     cfg_.d_ff,    cfg_.d_model, kw);
        lin_down_.build_from_fp32(w_.w_down, cfg_.d_model, cfg_.d_ff,    kw);
    }

    static float compute_rms(const std::vector<float>& v) {
        double sq = 0.0;
        for (float x : v) sq += static_cast<double>(x) * x;
        return std::max(static_cast<float>(std::sqrt(sq / std::max<double>(1.0, static_cast<double>(v.size())))), 1e-6f);
    }
};

} // namespace evakv
