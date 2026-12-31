# UniLUT-LLM C-Simulation PoC (v0.1)

Standalone, zero-dependency, Vitis-HLS-compatible **C++17 bit-accurate C-simulation** implementing the **UniLUT-LLM** unified lookup-table accelerator microarchitecture ([ARCHITECTURE.md](file:///mnt/d/Code/POC/ARCHITECTURE.md)).

## Directory Structure

- `include/unilut_config.hpp` — Architectural constants (`V=2, CA=64, CW=16, G=512, CQ=CK=CV=64, CS=32`), NF4 codebook ROM, bit-exact BF16 helpers, `HwTelemetry`, and accuracy metrics.
- `include/unilut_sfu.hpp` — 16-bit fixed-point **Piecewise-Linear LUT SFU** (`pwl_exp_neg`, `pwl_recip`, `pwl_rsqrt`, `pwl_silu`) + RMSNorm, RoPE, Softmax, SwiGLU.
- `include/unilut_quant.hpp` — **INT8 Chebyshev BPCSU** (0 DSP), deterministic 2D & antipodal mirror k-means trainer, **4-bit Mirror-Consolidated Linear 2D-LUT** (4.50 bit/param vs LUT-LLM's 10.00 bit/param), **RoPE-Aware AA-CoVQ** 4 KB `T_QK` & `T_SV` tables, **QLUT CDF Binner**, and Top-$p\%$ sparse residual extractor.
- `include/golden_ref.hpp` — Clean FP32 golden Transformer block reference (GQA + RoPE + RMSNorm + SwiGLU + causal KV-cache).
- `include/unilut_engine.hpp` — **Dual-Mode Unified 2D-LUT Engine** (ping-pong Bank A/B 1-cycle mode switching, Hierarchical 2D-PSum, Compressed KV-Cache, Sparse Outlier & Attention-Sink Bypass Lane).
- `src/tb_unilut_llm.cpp` — End-to-end verification testbench, unit tests, ablation suite, and Qwen 3 1.7B context-scaling roofline report.

## How to Build & Run

### Option 1: GNU Make (`g++` / `clang++`)
```bash
cd /mnt/d/Code/POC/csim
make run
```

### Option 2: CMake
```bash
cd /mnt/d/Code/POC/csim
cmake -S . -B build && cmake --build build
./build/unilut_csim
```

### Option 3: AMD Vitis HLS 2024.2 C-Simulation
```bash
cd /mnt/d/Code/POC/csim
vitis_hls -f run_csim.tcl
```

## What the Simulation Verifies

1. **Test 1 — PWL-LUT SFU:** Validates max absolute/relative error of 16-bit fixed-point `exp`, `1/x`, `1/sqrt(x)`, and `SiLU` against FP32 (`< 1e-3` to `5e-3`).
2. **Test 2 — Linear 2D-LUT Compression:** Compares **UniLUT-LLM (4.50 bit/param)** against **LUT-LLM INT8 (10.00 bit/param)** on `W_q` (verifies 55% storage reduction + Cosine Similarity / SQNR).
3. **Test 3 — End-to-End Transformer Block (Prefill 32 + Decode 32):** Runs a full causal GQA + RoPE + SwiGLU block with heavy-tailed channel outliers & attention-sink tokens against the FP32 golden reference and prints full hardware telemetry (LUT lookups, 0-DSP BPCSU ops, HBM traffic, KV-cache compression, ping-pong bank switches).
4. **Test 4 — Automated Ablation Study:** Sweeps `p in {0%, 1%, 2%, 5%}`, `4-bit vs INT8` linear tables, and `AA-CoVQ vs FP32` attention.
5. **Test 5 — Qwen 3 1.7B Roofline Projection:** Projects KV-cache and linear HBM footprint across context lengths `256` to `4,096`.
