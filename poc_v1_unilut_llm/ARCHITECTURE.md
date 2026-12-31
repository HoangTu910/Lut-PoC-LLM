# UniLUT-LLM: Overall Microarchitecture Specification (PoC v1)

> Derived from [literature-review.md](file:///mnt/d/Code/POC/literature-review.md) (Part 4: **UniLUT-LLM**, resolving Research Gaps **G1** and **G2**).
> Target: Unified FPGA Lookup-Table Accelerator for Linear Projections ($XW$), RoPE-Aware Self-Attention ($QK^T$, $SV$), KV-Cache Compression, and Piecewise-LUT Nonlinear Operators in 1B–3B Edge/Data-Center LLMs (Qwen 3 1.7B, Llama-3.2 1B/3B, BitNet-b1.58-3B).

---

## 1. Design Motivation & System Targets

From the quantitative audit of the 8 surveyed papers in [literature-review.md](file:///mnt/d/Code/POC/literature-review.md), two critical walls limit existing LUT-based LLM accelerators:

1. **High-Precision Attention Wall (G1):** LUT-LLM consumes **4,930 DSPs (45.5% of Alveo V80)** for FP32 attention and FP32 Chebyshev centroid search, restricting evaluation to short contexts ($\le 384$ tokens); TENET's 4 HP cores + SNU consume **62.7% area and 69.5% power** on ASIC.
2. **Off-Chip Co-VQ Storage Paradox (G2):** LUT-LLM's INT8 2D-LUT ($G=512, v=2, c_a=64, c_w=16$) costs **10.0 bit/param** ($1.0\text{ B}$ table + $0.25\text{ B}$ index), causing 32B-scale decode throughput to fall to $0.8\times$ A100 INT4.
3. **FPGA CLB Congestion:** LUT-LLM saturates **80.2% CLB** at only 52.7% LUT utilization due to flat high-fanout register-to-MUX broadcasts in 2D-PSum.

| Metric | FP16 Baseline | LUT-LLM (2026) | **UniLUT-LLM (Target)** | Improvement vs LUT-LLM |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Storage Footprint** | 16.0 bit/param | 10.0 bit/param | **4.50 bit/param** | **-55.0% HBM traffic** |
| **KV-Cache Footprint ($v=2, c_k=c_v=64$)** | 16.0 bit/elem | 16.0 bit/elem (FP16/32) | **3.00 bit/elem** (+~0.4b sparse outlier) | **~4.7x–5.3x KV compression** |
| **Attention Compute Engine** | FP16/FP32 MAC | FP32 Dataflow (4,930 DSP) | **Shared 2D-LUT + Sparse Bypass** | **60%–75% DSP reduction** |
| **BPCSU Distance Arithmetic** | N/A | FP32 Chebyshev | **INT8 Quantized Chebyshev** | **0 DSP in BPCSU** |
| **Nonlinear SFU (Softmax/RMSNorm/SiLU)** | FP32 | FP32 | **16-bit Q4.12 Piecewise-LUT SFU** | Eliminates FP32 SNU |
| **CLB Utilization (Alveo V80 / U280)** | N/A | 80.2% (congested) | **< 65%–70%** (Hierarchical MUX) | Relieves routing bottleneck |

---

## 2. Top-Level System Microarchitecture

See [UniLUT-LLM-Architecture.html](file:///mnt/d/Code/POC/poc_v1_unilut_llm/UniLUT-LLM-Architecture.html) for interactive SVG diagrams, bit-level memory layouts, and the live roofline calculator.

---

## 3. PoC v1 Implementation

- C-Simulation directory: [csim/](file:///mnt/d/Code/POC/poc_v1_unilut_llm/csim/README.md)
- Build & Run: `cd /mnt/d/Code/POC/poc_v1_unilut_llm/csim && make run`
- Vitis HLS C-Sim: `cd /mnt/d/Code/POC/poc_v1_unilut_llm/csim && vitis_hls -f run_csim.tcl`
