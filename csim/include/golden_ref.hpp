#pragma once

#include "unilut_config.hpp"
#include "unilut_sfu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace unilut {

// ============================================================================
// Shared FP32 Transformer Block Weights (Llama / Qwen GQA + RoPE + SwiGLU)
// ============================================================================
struct TransformerWeights {
    std::vector<float> gamma_attn; // [d_model]
    std::vector<float> gamma_ffn;  // [d_model]

    std::vector<float> w_q;        // [d_model x d_model]
    std::vector<float> w_k;        // [kv_dim x d_model]
    std::vector<float> w_v;        // [kv_dim x d_model]
    std::vector<float> w_o;        // [d_model x d_model]

    std::vector<float> w_gate;     // [d_ff x d_model]
    std::vector<float> w_up;       // [d_ff x d_model]
    std::vector<float> w_down;     // [d_model x d_ff]

    void init_random(const ModelConfig& cfg, uint32_t seed = 42) {
        std::mt19937 rng(seed);
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;

        auto fill_mat = [&](std::vector<float>& mat, int rows, int cols) {
            mat.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
            const float std_dev = 1.0f / std::sqrt(static_cast<float>(cols));
            std::normal_distribution<float> dist(0.0f, std_dev);
            for (float& v : mat) v = dist(rng);
        };

        gamma_attn.assign(static_cast<size_t>(cfg.d_model), 1.0f);
        gamma_ffn.assign(static_cast<size_t>(cfg.d_model), 1.0f);
        std::normal_distribution<float> g_noise(1.0f, 0.05f);
        for (float& g : gamma_attn) g = std::clamp(g_noise(rng), 0.7f, 1.3f);
        for (float& g : gamma_ffn)  g = std::clamp(g_noise(rng), 0.7f, 1.3f);

        fill_mat(w_q, cfg.d_model, cfg.d_model);
        fill_mat(w_k, kv_dim, cfg.d_model);
        fill_mat(w_v, kv_dim, cfg.d_model);
        fill_mat(w_o, cfg.d_model, cfg.d_model);
        fill_mat(w_gate, cfg.d_ff, cfg.d_model);
        fill_mat(w_up, cfg.d_ff, cfg.d_model);
        fill_mat(w_down, cfg.d_model, cfg.d_ff);
    }
};

// ============================================================================
// Calibration Traces Captured from Golden FP32 Forward Pass
// ============================================================================
struct CalibrationTraces {
    std::vector<std::vector<float>> x_attn_norm;
    std::vector<std::vector<float>> q_post_rope;
    std::vector<std::vector<float>> k_post_rope;
    std::vector<std::vector<float>> v_proj;
    std::vector<float> softmax_probs;
    std::vector<std::vector<float>> attn_out;
    std::vector<std::vector<float>> x_ffn_norm;
    std::vector<std::vector<float>> swiglu_out;
};

// ============================================================================
// Golden FP32 Transformer Block Reference (Exact Math, Causal KV-Cache)
// ============================================================================
class GoldenTransformerBlock {
public:
    GoldenTransformerBlock(const ModelConfig& cfg, const TransformerWeights& weights)
        : cfg_(cfg), w_(weights) {
        reset_kv_cache();
    }

    void reset_kv_cache() {
        k_cache_.clear();
        v_cache_.clear();
    }

    static void gemv_fp32(const std::vector<float>& W,
                          int out_dim, int in_dim,
                          const std::vector<float>& x,
                          std::vector<float>& y) {
        y.assign(static_cast<size_t>(out_dim), 0.0f);
        for (int r = 0; r < out_dim; ++r) {
            double acc = 0.0;
            const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(in_dim);
            for (int c = 0; c < in_dim; ++c) {
                acc += static_cast<double>(W[row_off + static_cast<size_t>(c)]) *
                       static_cast<double>(x[static_cast<size_t>(c)]);
            }
            y[static_cast<size_t>(r)] = static_cast<float>(acc);
        }
    }

    // Forward one token at sequence position `pos` (works for both Prefill & Decode)
    std::vector<float> forward_token(const std::vector<float>& x_in,
                                     int pos,
                                     CalibrationTraces* trace = nullptr) {
        const int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
        const int gqa_ratio = cfg_.n_heads / cfg_.n_kv_heads;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));

        // 1. Input RMSNorm
        std::vector<float> x_norm;
        sfu_.rmsnorm(x_in, w_.gamma_attn, x_norm, cfg_.rms_eps, false);
        if (trace) trace->x_attn_norm.push_back(x_norm);

        // 2. QKV Projections
        std::vector<float> q, k, v;
        gemv_fp32(w_.w_q, cfg_.d_model, cfg_.d_model, x_norm, q);
        gemv_fp32(w_.w_k, kv_dim, cfg_.d_model, x_norm, k);
        gemv_fp32(w_.w_v, kv_dim, cfg_.d_model, x_norm, v);

        // 3. Apply RoPE to Q and K
        for (int h = 0; h < cfg_.n_heads; ++h) {
            PiecewiseLutSfu::apply_rope_head(q, h * cfg_.head_dim, cfg_.head_dim, pos, cfg_.rope_theta);
        }
        for (int h = 0; h < cfg_.n_kv_heads; ++h) {
            PiecewiseLutSfu::apply_rope_head(k, h * cfg_.head_dim, cfg_.head_dim, pos, cfg_.rope_theta);
        }

        if (trace) {
            trace->q_post_rope.push_back(q);
            trace->k_post_rope.push_back(k);
            trace->v_proj.push_back(v);
        }

        // 4. Append K, V to FP32 KV-cache
        k_cache_.push_back(k);
        v_cache_.push_back(v);
        const int seq_len = static_cast<int>(k_cache_.size());

        // 5. GQA Causal Self-Attention
        std::vector<float> attn_concat(static_cast<size_t>(cfg_.d_model), 0.0f);
        std::vector<float> scores(static_cast<size_t>(seq_len), 0.0f);
        std::vector<float> probs(static_cast<size_t>(seq_len), 0.0f);

        for (int h = 0; h < cfg_.n_heads; ++h) {
            const int kv_h = h / gqa_ratio;
            const int q_off = h * cfg_.head_dim;
            const int kv_off = kv_h * cfg_.head_dim;

            for (int t = 0; t < seq_len; ++t) {
                double dot = 0.0;
                const auto& kt = k_cache_[static_cast<size_t>(t)];
                for (int d = 0; d < cfg_.head_dim; ++d) {
                    dot += static_cast<double>(q[static_cast<size_t>(q_off + d)]) *
                           static_cast<double>(kt[static_cast<size_t>(kv_off + d)]);
                }
                scores[static_cast<size_t>(t)] = static_cast<float>(dot) * attn_scale;
            }

            sfu_.softmax(scores, probs, false);
            if (trace) {
                for (float p : probs) trace->softmax_probs.push_back(p);
            }

            for (int d = 0; d < cfg_.head_dim; ++d) {
                double acc = 0.0;
                for (int t = 0; t < seq_len; ++t) {
                    acc += static_cast<double>(probs[static_cast<size_t>(t)]) *
                           static_cast<double>(v_cache_[static_cast<size_t>(t)][static_cast<size_t>(kv_off + d)]);
                }
                attn_concat[static_cast<size_t>(q_off + d)] = static_cast<float>(acc);
            }
        }
        if (trace) trace->attn_out.push_back(attn_concat);

        // 6. Output Projection + Residual
        std::vector<float> o_proj;
        gemv_fp32(w_.w_o, cfg_.d_model, cfg_.d_model, attn_concat, o_proj);
        std::vector<float> h1(static_cast<size_t>(cfg_.d_model));
        for (int i = 0; i < cfg_.d_model; ++i) {
            h1[static_cast<size_t>(i)] = x_in[static_cast<size_t>(i)] + o_proj[static_cast<size_t>(i)];
        }

        // 7. Post-Attention RMSNorm
        std::vector<float> ffn_norm;
        sfu_.rmsnorm(h1, w_.gamma_ffn, ffn_norm, cfg_.rms_eps, false);
        if (trace) trace->x_ffn_norm.push_back(ffn_norm);

        // 8. SwiGLU FFN + Residual
        std::vector<float> gate, up, act, down;
        gemv_fp32(w_.w_gate, cfg_.d_ff, cfg_.d_model, ffn_norm, gate);
        gemv_fp32(w_.w_up, cfg_.d_ff, cfg_.d_model, ffn_norm, up);
        sfu_.swiglu(gate, up, act, false);
        if (trace) trace->swiglu_out.push_back(act);

        gemv_fp32(w_.w_down, cfg_.d_model, cfg_.d_ff, act, down);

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
    std::vector<std::vector<float>> k_cache_;
    std::vector<std::vector<float>> v_cache_;
};

} // namespace unilut
