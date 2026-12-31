#pragma once

#include "golden_ref.hpp"
#include "unilut_config.hpp"
#include "unilut_quant.hpp"
#include "unilut_sfu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace unilut {

// ============================================================================
// Dual-Mode Engine State (1-Cycle Ping-Pong Bank Switch)
// ============================================================================
enum class EngineMode : uint8_t {
    IDLE = 0,
    LINEAR_BANK_A = 1,   // Bank A: Streamed 4-bit Mirror Linear 2D-LUTs
    ATTN_QK_BANK_B = 2,  // Bank B: Resident 4 KB T_QK 2D-LUT
    ATTN_SV_BANK_B = 3   // Bank B: Resident 4 KB T_SV 2D-LUT
};

// ============================================================================
// Compressed KV-Cache Entry for One Token, One KV Head
// ============================================================================
struct CompressedKvEntry {
    bool is_sink = false;

    // Attention-Sink BF16 path (first N_sink tokens, stored in tiny on-chip Sink Buffer)
    std::vector<uint16_t> k_sink_bf16;
    std::vector<uint16_t> v_sink_bf16;

    // AA-CoVQ compressed path: 6-bit centroid indices (3.0 bit/elem = 5.33x vs FP16)
    std::vector<uint8_t> k_indices; // length = head_dim / 2 (each in [0..63])
    std::vector<uint8_t> v_indices; // length = head_dim / 2 (each in [0..63])

    // Sparse Outlier Bypass records (top-p% highest residual pairs)
    std::vector<SparsePairResidual> k_sparse;
    std::vector<SparsePairResidual> v_sparse;

    // FP32 fallback copy (only used when cfg.use_aa_covq_attn == false for ablation)
    std::vector<float> k_fp32_ablation;
    std::vector<float> v_fp32_ablation;
};

// ============================================================================
// UniLUT-LLM Dual-Mode Unified 2D-LUT Transformer Accelerator (C-Sim Model)
// ============================================================================
class UniLutEngine {
public:
    UniLutEngine(const ModelConfig& cfg, const TransformerWeights& weights)
        : cfg_(cfg), w_(weights) {
        reset_kv_cache();
    }

    // Calibrate offline codebooks (C_A, C_Q, C_K, C_V, QLUT CDF binner) and
    // build compressed Linear 2D-LUTs (Bank A) + resident Attention 2D-LUTs (Bank B).
    void calibrate_and_compile(const CalibrationTraces& traces) {
        auto collect_pairs = [](const std::vector<std::vector<float>>& vecs) {
            std::vector<Vec2f> pairs;
            for (const auto& v : vecs) {
                for (size_t i = 0; i + 1 < v.size(); i += V_DIM) {
                    pairs.push_back(Vec2f{v[i], v[i + 1]});
                }
            }
            return pairs;
        };

        // 1. Train antipodal mirror activation codebooks for Linear projections
        //    (Note: CA_LIN=64 has 4x more centroids than CW_LIN=16, so keeping W unscaled
        //     avoids hurting 16-centroid weight VQ while k-means++ handles activation tails.)
        Codebook2D cb_attn_in = train_antipodal_codebook_2d(collect_pairs(traces.x_attn_norm), CA_LIN);
        Codebook2D cb_o_in    = train_antipodal_codebook_2d(collect_pairs(traces.attn_out), CA_LIN);
        Codebook2D cb_ffn_in  = train_antipodal_codebook_2d(collect_pairs(traces.x_ffn_norm), CA_LIN);
        Codebook2D cb_down_in = train_antipodal_codebook_2d(collect_pairs(traces.swiglu_out), CA_LIN);

        const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;

        // 2. Build compressed 4-bit Mirror + LUT-LLM INT8 Linear 2D-LUTs
        lin_q_.build_from_fp32(w_.w_q,       cfg_.d_model, cfg_.d_model, cb_attn_in, cfg_.group_size);
        lin_k_.build_from_fp32(w_.w_k,       kv_dim,       cfg_.d_model, cb_attn_in, cfg_.group_size);
        lin_v_.build_from_fp32(w_.w_v,       kv_dim,       cfg_.d_model, cb_attn_in, cfg_.group_size);
        lin_o_.build_from_fp32(w_.w_o,       cfg_.d_model, cfg_.d_model, cb_o_in,    cfg_.group_size);

        lin_gate_.build_from_fp32(w_.w_gate, cfg_.d_ff,    cfg_.d_model, cb_ffn_in,  cfg_.group_size);
        lin_up_.build_from_fp32(w_.w_up,     cfg_.d_ff,    cfg_.d_model, cb_ffn_in,  cfg_.group_size);
        lin_down_.build_from_fp32(w_.w_down, cfg_.d_model, cfg_.d_ff,    cb_down_in, cfg_.group_size);

        // 3. Train RoPE-Aware AA-CoVQ codebooks (v=2 aligned to RoPE pairs)
        // Exclude initial sink tokens from non-sink K/V clustering to avoid distorting clusters
        auto collect_non_sink_pairs = [&](const std::vector<std::vector<float>>& vecs) {
            std::vector<Vec2f> pairs;
            for (size_t t = 0; t < vecs.size(); ++t) {
                if (static_cast<int>(t) < cfg_.sink_tokens && vecs.size() > static_cast<size_t>(cfg_.sink_tokens + 2)) {
                    continue;
                }
                for (size_t i = 0; i + 1 < vecs[t].size(); i += V_DIM) {
                    pairs.push_back(Vec2f{vecs[t][i], vecs[t][i + 1]});
                }
            }
            return pairs;
        };

        attn_bank_.cb_q = train_codebook_2d(collect_pairs(traces.q_post_rope), CQ_ATTN, 30, 0.98f);
        attn_bank_.cb_k = train_codebook_2d(collect_non_sink_pairs(traces.k_post_rope), CK_ATTN, 30, 0.98f);
        attn_bank_.cb_v = train_codebook_2d(collect_non_sink_pairs(traces.v_proj), CV_ATTN, 30, 0.98f);
        attn_bank_.s_binner.calibrate(traces.softmax_probs);
        attn_bank_.build_tables(); // Populate static 4 KB T_QK and 4 KB T_SV in Bank B
    }

    void reset_kv_cache() {
        kv_cache_.clear();
        kv_cache_.resize(static_cast<size_t>(cfg_.n_kv_heads));
        cur_mode_ = EngineMode::IDLE;
    }

    void set_config_knobs(bool use_4bit_mirror, bool use_aa_covq, bool use_pwl_sfu,
                          float outlier_ratio, int sink_tokens) {
        cfg_.use_4bit_mirror_lut = use_4bit_mirror;
        cfg_.use_aa_covq_attn = use_aa_covq;
        cfg_.use_pwl_sfu = use_pwl_sfu;
        cfg_.outlier_ratio = outlier_ratio;
        cfg_.sink_tokens = sink_tokens;
    }

    HwTelemetry& telemetry() { return tel_; }
    const HwTelemetry& telemetry() const { return tel_; }
    const CompressedLinearLayer& lin_q() const { return lin_q_; }
    const AttentionLutBank& attn_bank() const { return attn_bank_; }

    // ------------------------------------------------------------------------
    // Dual-Mode Bank A: Linear Projection via Hierarchical 2D-PSum
    // ------------------------------------------------------------------------
    void exec_linear_mode(const CompressedLinearLayer& layer,
                          const std::vector<float>& x_in,
                          std::vector<float>& y_out) {
        switch_mode(EngineMode::LINEAR_BANK_A);

        const int pairs_per_row = layer.in_dim / V_DIM;
        std::vector<uint8_t> a_idx(static_cast<size_t>(pairs_per_row));

        // Phase A1: BPCSU INT8 Chebyshev encoding of input activation (0 DSP)
        for (int p = 0; p < pairs_per_row; ++p) {
            const Vec2f pair{x_in[static_cast<size_t>(p * V_DIM)],
                             x_in[static_cast<size_t>(p * V_DIM + 1)]};
            a_idx[static_cast<size_t>(p)] = layer.act_codebook.bpcsu_search(pair, &tel_);
        }

        // Phase A2: Hierarchical 2D-PSum lookup & accumulation (NUM_MUX_CLUSTERS localized trees)
        y_out.assign(static_cast<size_t>(layer.out_dim), 0.0f);
        for (int r = 0; r < layer.out_dim; ++r) {
            float acc = 0.0f;
            for (int p = 0; p < pairs_per_row; ++p) {
                const int vec_idx = r * pairs_per_row + p;
                const int g = vec_idx / layer.group_size;
                const int loc = vec_idx % layer.group_size;
                const LinearLutGroup& grp = layer.groups[static_cast<size_t>(g)];
                const uint8_t w_idx = grp.get_w_idx(loc);
                acc += grp.lookup(a_idx[static_cast<size_t>(p)], w_idx, cfg_.use_4bit_mirror_lut);
            }
            y_out[static_cast<size_t>(r)] = acc;
        }

        // Update exact hardware telemetry & baseline comparison counters
        const uint64_t lookups = static_cast<uint64_t>(layer.out_dim) * static_cast<uint64_t>(pairs_per_row);
        tel_.lut_lookups_linear += lookups;
        tel_.est_cycles_psum += (lookups + static_cast<uint64_t>(NUM_MUX_CLUSTERS * 16) - 1)
                              / static_cast<uint64_t>(NUM_MUX_CLUSTERS * 16);

        for (const auto& grp : layer.groups) {
            tel_.hbm_bytes_linear_lut += grp.table_bytes(cfg_.use_4bit_mirror_lut);
            tel_.hbm_bytes_linear_idx += grp.index_bytes();
            // Exact LUT-LLM INT8 reference (1024 B table + index_bytes = 10.0 b/p @ G=512)
            tel_.ref_lutllm_linear_bytes += grp.table_bytes(false) + grp.index_bytes();
        }
        tel_.ref_fp16_linear_bytes += static_cast<uint64_t>(layer.out_dim) *
                                      static_cast<uint64_t>(layer.in_dim) * 2ull;
    }

    // ------------------------------------------------------------------------
    // Dual-Mode Bank B: Unified AA-CoVQ Attention (QK^T + Softmax + SV)
    // ------------------------------------------------------------------------
    void exec_attention(const std::vector<float>& q,
                        const std::vector<float>& k,
                        const std::vector<float>& v,
                        int pos,
                        std::vector<float>& attn_concat) {
        const int gqa_ratio = cfg_.n_heads / cfg_.n_kv_heads;
        const int n_pairs = cfg_.head_dim / V_DIM;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
        const bool is_sink_token = (pos < cfg_.sink_tokens);

        // Step 1: Compress K_t, V_t via BPCSU & write into Compressed KV-Cache
        for (int kv_h = 0; kv_h < cfg_.n_kv_heads; ++kv_h) {
            const float* k_ptr = k.data() + kv_h * cfg_.head_dim;
            const float* v_ptr = v.data() + kv_h * cfg_.head_dim;

            CompressedKvEntry entry;
            entry.is_sink = is_sink_token;
            entry.k_fp32_ablation.assign(k_ptr, k_ptr + cfg_.head_dim);
            entry.v_fp32_ablation.assign(v_ptr, v_ptr + cfg_.head_dim);

            if (is_sink_token) {
                entry.k_sink_bf16.resize(static_cast<size_t>(cfg_.head_dim));
                entry.v_sink_bf16.resize(static_cast<size_t>(cfg_.head_dim));
                for (int d = 0; d < cfg_.head_dim; ++d) {
                    entry.k_sink_bf16[static_cast<size_t>(d)] = float_to_bf16(k_ptr[d]);
                    entry.v_sink_bf16[static_cast<size_t>(d)] = float_to_bf16(v_ptr[d]);
                }
            } else {
                entry.k_indices.resize(static_cast<size_t>(n_pairs));
                entry.v_indices.resize(static_cast<size_t>(n_pairs));
                for (int p = 0; p < n_pairs; ++p) {
                    entry.k_indices[static_cast<size_t>(p)] = attn_bank_.cb_k.bpcsu_search(
                        Vec2f{k_ptr[p * V_DIM], k_ptr[p * V_DIM + 1]}, &tel_);
                    entry.v_indices[static_cast<size_t>(p)] = attn_bank_.cb_v.bpcsu_search(
                        Vec2f{v_ptr[p * V_DIM], v_ptr[p * V_DIM + 1]}, &tel_);
                }
                entry.k_sparse = extract_top_p_residuals(
                    k_ptr, cfg_.head_dim, entry.k_indices, attn_bank_.cb_k, cfg_.outlier_ratio);
                entry.v_sparse = extract_top_p_residuals(
                    v_ptr, cfg_.head_dim, entry.v_indices, attn_bank_.cb_v, cfg_.outlier_ratio);
            }
            kv_cache_[static_cast<size_t>(kv_h)].push_back(std::move(entry));
        }

        const int seq_len = static_cast<int>(kv_cache_[0].size());
        attn_concat.assign(static_cast<size_t>(cfg_.d_model), 0.0f);

        // Packed 6-bit index bytes per vector: ceil(n_pairs * 6 / 8)
        const uint64_t packed_6b_bytes = static_cast<uint64_t>((n_pairs * 6 + 7) / 8);

        // Step 2: Execute per-head LPSA-fused QK^T -> Softmax -> SV
        for (int h = 0; h < cfg_.n_heads; ++h) {
            const int kv_h = h / gqa_ratio;
            const float* q_ptr = q.data() + h * cfg_.head_dim;
            const auto& head_kv = kv_cache_[static_cast<size_t>(kv_h)];

            std::vector<float> scores(static_cast<size_t>(seq_len), 0.0f);
            std::vector<float> probs(static_cast<size_t>(seq_len), 0.0f);

            if (!cfg_.use_aa_covq_attn) {
                // Ablation baseline: FP32 Attention (LUT-LLM style)
                for (int t = 0; t < seq_len; ++t) {
                    float dot = 0.0f;
                    for (int d = 0; d < cfg_.head_dim; ++d) {
                        dot += q_ptr[d] * head_kv[static_cast<size_t>(t)].k_fp32_ablation[static_cast<size_t>(d)];
                    }
                    scores[static_cast<size_t>(t)] = dot * attn_scale;
                    tel_.fp32_fallback_mac_ops += static_cast<uint64_t>(cfg_.head_dim);
                }
                sfu_.softmax(scores, probs, cfg_.use_pwl_sfu, &tel_);
                for (int d = 0; d < cfg_.head_dim; ++d) {
                    float acc = 0.0f;
                    for (int t = 0; t < seq_len; ++t) {
                        acc += probs[static_cast<size_t>(t)] *
                               head_kv[static_cast<size_t>(t)].v_fp32_ablation[static_cast<size_t>(d)];
                    }
                    attn_concat[static_cast<size_t>(h * cfg_.head_dim + d)] = acc;
                    tel_.fp32_fallback_mac_ops += static_cast<uint64_t>(seq_len);
                }
                tel_.ref_fp16_kv_bytes += static_cast<uint64_t>(2 * seq_len * cfg_.head_dim * 2);
                tel_.hbm_bytes_kv_sink += static_cast<uint64_t>(2 * seq_len * cfg_.head_dim * 2);
                continue;
            }

            // ---- Mode = ATTN_QK (Bank B: 4 KB T_QK, 1-cycle switch) ----
            switch_mode(EngineMode::ATTN_QK_BANK_B);

            // Encode Query Q_h via BPCSU + extract top-p% query outlier residuals
            std::vector<uint8_t> q_idx(static_cast<size_t>(n_pairs));
            for (int p = 0; p < n_pairs; ++p) {
                q_idx[static_cast<size_t>(p)] = attn_bank_.cb_q.bpcsu_search(
                    Vec2f{q_ptr[p * V_DIM], q_ptr[p * V_DIM + 1]}, &tel_);
            }
            std::vector<SparsePairResidual> q_sparse = extract_top_p_residuals(
                q_ptr, cfg_.head_dim, q_idx, attn_bank_.cb_q, cfg_.outlier_ratio);

            for (int t = 0; t < seq_len; ++t) {
                const CompressedKvEntry& kv = head_kv[static_cast<size_t>(t)];
                tel_.ref_fp16_kv_bytes += static_cast<uint64_t>(cfg_.head_dim * 2); // K in FP16

                if (kv.is_sink) {
                    // Attention Sink Token -> BF16 Bypass Lane
                    float dot = 0.0f;
                    for (int d = 0; d < cfg_.head_dim; ++d) {
                        dot += round_to_bf16(q_ptr[d]) * bf16_to_float(kv.k_sink_bf16[static_cast<size_t>(d)]);
                    }
                    scores[static_cast<size_t>(t)] = dot * attn_scale;
                    tel_.bypass_mac_ops += static_cast<uint64_t>(cfg_.head_dim);
                    tel_.est_cycles_bypass += static_cast<uint64_t>((cfg_.head_dim + 15) / 16);
                    tel_.hbm_bytes_kv_sink += static_cast<uint64_t>(cfg_.head_dim * 2);
                } else {
                    // 1) 2D-PSum Bank B Lookup (0 DSP, per-row BF16 scaled INT8)
                    float dot = 0.0f;
                    for (int p = 0; p < n_pairs; ++p) {
                        dot += attn_bank_.lookup_qk(q_idx[static_cast<size_t>(p)],
                                                    kv.k_indices[static_cast<size_t>(p)]);
                    }
                    tel_.lut_lookups_attn_qk += static_cast<uint64_t>(n_pairs);
                    tel_.est_cycles_psum += static_cast<uint64_t>((n_pairs + 31) / 32);
                    tel_.hbm_bytes_kv_idx += packed_6b_bytes;

                    // 2) Parallel Sparse Outlier Bypass Lane: ΔQ·K̂ + Q̂·ΔK + ΔQ·ΔK
                    float corr = 0.0f;
                    for (const auto& rq : q_sparse) {
                        const Vec2f& ck = attn_bank_.cb_k.centroids_fp[kv.k_indices[rq.pair_idx]];
                        corr += bf16_to_float(rq.d0_bf16) * round_to_bf16(ck[0]) +
                                bf16_to_float(rq.d1_bf16) * round_to_bf16(ck[1]);
                    }
                    for (const auto& rk : kv.k_sparse) {
                        const Vec2f& cq = attn_bank_.cb_q.centroids_fp[q_idx[rk.pair_idx]];
                        corr += round_to_bf16(cq[0]) * bf16_to_float(rk.d0_bf16) +
                                round_to_bf16(cq[1]) * bf16_to_float(rk.d1_bf16);
                        // Cross term ΔQ·ΔK when both Q and K have an outlier at the same pair
                        for (const auto& rq : q_sparse) {
                            if (rq.pair_idx == rk.pair_idx) {
                                corr += bf16_to_float(rq.d0_bf16) * bf16_to_float(rk.d0_bf16) +
                                        bf16_to_float(rq.d1_bf16) * bf16_to_float(rk.d1_bf16);
                                break;
                            }
                        }
                    }
                    dot += corr;
                    const uint64_t sp_macs = static_cast<uint64_t>((q_sparse.size() + kv.k_sparse.size()) * V_DIM);
                    tel_.bypass_mac_ops += sp_macs;
                    if (sp_macs > 0) tel_.est_cycles_bypass += (sp_macs + 15) / 16;
                    tel_.hbm_bytes_kv_sparse += static_cast<uint64_t>(kv.k_sparse.size() * 6);

                    scores[static_cast<size_t>(t)] = dot * attn_scale;
                }
            }

            // ---- Softmax via 16-bit Piecewise-Linear LUT SFU ----
            sfu_.softmax(scores, probs, cfg_.use_pwl_sfu, &tel_);

            // ---- Mode = ATTN_SV (Bank B: 4 KB T_SV, 1-cycle switch) ----
            switch_mode(EngineMode::ATTN_SV_BANK_B);

            std::vector<float> sv_acc_lut(static_cast<size_t>(cfg_.head_dim), 0.0f);
            std::vector<float> sv_bypass_fp(static_cast<size_t>(cfg_.head_dim), 0.0f);

            for (int t = 0; t < seq_len; ++t) {
                const CompressedKvEntry& kv = head_kv[static_cast<size_t>(t)];
                const float pt = probs[static_cast<size_t>(t)];
                tel_.ref_fp16_kv_bytes += static_cast<uint64_t>(cfg_.head_dim * 2); // V in FP16

                if (kv.is_sink) {
                    const float pt_bf16 = round_to_bf16(pt);
                    for (int d = 0; d < cfg_.head_dim; ++d) {
                        sv_bypass_fp[static_cast<size_t>(d)] +=
                            pt_bf16 * bf16_to_float(kv.v_sink_bf16[static_cast<size_t>(d)]);
                    }
                    tel_.bypass_mac_ops += static_cast<uint64_t>(cfg_.head_dim);
                    tel_.est_cycles_bypass += static_cast<uint64_t>((cfg_.head_dim + 15) / 16);
                    tel_.hbm_bytes_kv_sink += static_cast<uint64_t>(cfg_.head_dim * 2);
                } else {
                    // 1) QLUT 5-stage CDF bin encoding of Softmax probability S_t
                    const uint8_t s_bin = attn_bank_.s_binner.encode(pt);

                    // 2) 2D-PSum Bank B Lookup for T_SV[s_bin][v_idx] (0 DSP, per-bin BF16 scaled INT8)
                    for (int p = 0; p < n_pairs; ++p) {
                        const Vec2f sv_val = attn_bank_.lookup_sv(s_bin, kv.v_indices[static_cast<size_t>(p)]);
                        sv_acc_lut[static_cast<size_t>(p * V_DIM)]     += sv_val[0];
                        sv_acc_lut[static_cast<size_t>(p * V_DIM + 1)] += sv_val[1];
                    }
                    tel_.lut_lookups_attn_sv += static_cast<uint64_t>(n_pairs);
                    tel_.est_cycles_psum += static_cast<uint64_t>((n_pairs + 31) / 32);
                    tel_.hbm_bytes_kv_idx += packed_6b_bytes;

                    // 3) Parallel Sparse Outlier Bypass Lane: S_t * ΔV_t
                    const float pt_bf16 = round_to_bf16(pt);
                    for (const auto& rv : kv.v_sparse) {
                        sv_bypass_fp[static_cast<size_t>(rv.pair_idx * V_DIM)] +=
                            pt_bf16 * bf16_to_float(rv.d0_bf16);
                        sv_bypass_fp[static_cast<size_t>(rv.pair_idx * V_DIM + 1)] +=
                            pt_bf16 * bf16_to_float(rv.d1_bf16);
                    }
                    const uint64_t sp_macs = static_cast<uint64_t>(kv.v_sparse.size() * V_DIM);
                    tel_.bypass_mac_ops += sp_macs;
                    if (sp_macs > 0) tel_.est_cycles_bypass += (sp_macs + 15) / 16;
                    tel_.hbm_bytes_kv_sparse += static_cast<uint64_t>(kv.v_sparse.size() * 6);
                }
            }

            // Merge 2D-PSum accumulator + Bypass Lane residual
            for (int d = 0; d < cfg_.head_dim; ++d) {
                attn_concat[static_cast<size_t>(h * cfg_.head_dim + d)] =
                    sv_acc_lut[static_cast<size_t>(d)] + sv_bypass_fp[static_cast<size_t>(d)];
            }
        }
    }

    // ------------------------------------------------------------------------
    // Full UniLUT-LLM Transformer Block Forward (Single Token: Prefill/Decode)
    // ------------------------------------------------------------------------
    std::vector<float> forward_token(const std::vector<float>& x_in, int pos) {
        // Phase 1: RMSNorm (PWL-SFU) + QKV Projections (Bank A Linear)
        std::vector<float> x_norm;
        sfu_.rmsnorm(x_in, w_.gamma_attn, x_norm, cfg_.rms_eps, cfg_.use_pwl_sfu, &tel_);

        std::vector<float> q, k, v;
        exec_linear_mode(lin_q_, x_norm, q);
        exec_linear_mode(lin_k_, x_norm, k);
        exec_linear_mode(lin_v_, x_norm, v);

        // Phase 2: RoPE on v=2 frequency pairs
        for (int h = 0; h < cfg_.n_heads; ++h) {
            PiecewiseLutSfu::apply_rope_head(q, h * cfg_.head_dim, cfg_.head_dim, pos, cfg_.rope_theta);
        }
        for (int h = 0; h < cfg_.n_kv_heads; ++h) {
            PiecewiseLutSfu::apply_rope_head(k, h * cfg_.head_dim, cfg_.head_dim, pos, cfg_.rope_theta);
        }

        // Phase 3: Unified AA-CoVQ Attention (Bank B 4 KB T_QK / T_SV + Sparse Bypass)
        std::vector<float> attn_concat;
        exec_attention(q, k, v, pos, attn_concat);

        // Phase 4: O_proj (Bank A Linear) + Residual
        std::vector<float> o_proj;
        exec_linear_mode(lin_o_, attn_concat, o_proj);
        std::vector<float> h1(static_cast<size_t>(cfg_.d_model));
        for (int i = 0; i < cfg_.d_model; ++i) {
            h1[static_cast<size_t>(i)] = x_in[static_cast<size_t>(i)] + o_proj[static_cast<size_t>(i)];
        }

        // Phase 5: Post-Attention RMSNorm + SwiGLU FFN (Bank A Linear + PWL-SFU)
        std::vector<float> ffn_norm;
        sfu_.rmsnorm(h1, w_.gamma_ffn, ffn_norm, cfg_.rms_eps, cfg_.use_pwl_sfu, &tel_);

        std::vector<float> gate, up, act, down;
        exec_linear_mode(lin_gate_, ffn_norm, gate);
        exec_linear_mode(lin_up_, ffn_norm, up);
        sfu_.swiglu(gate, up, act, cfg_.use_pwl_sfu, &tel_);
        exec_linear_mode(lin_down_, act, down);

        std::vector<float> out(static_cast<size_t>(cfg_.d_model));
        for (int i = 0; i < cfg_.d_model; ++i) {
            out[static_cast<size_t>(i)] = h1[static_cast<size_t>(i)] + down[static_cast<size_t>(i)];
        }
        return out;
    }

private:
    ModelConfig cfg_;
    const TransformerWeights& w_;
    PiecewiseLutSfu sfu_;
    HwTelemetry tel_;
    EngineMode cur_mode_ = EngineMode::IDLE;

    // Bank A Linear Layers
    CompressedLinearLayer lin_q_, lin_k_, lin_v_, lin_o_;
    CompressedLinearLayer lin_gate_, lin_up_, lin_down_;

    // Bank B Static Resident Attention 2D-LUTs (4 KB T_QK + 4 KB T_SV)
    AttentionLutBank attn_bank_;

    // Compressed KV-Cache [n_kv_heads][seq_len]
    std::vector<std::vector<CompressedKvEntry>> kv_cache_;

    void switch_mode(EngineMode next_mode) {
        if (cur_mode_ != next_mode) {
            cur_mode_ = next_mode;
            tel_.bank_mode_switches++;
        }
    }
};

} // namespace unilut
