# EVA-KV-LUT C-Simulation PoC (v2 — R1 from Literature Review v2.0)

Standalone C++17 / Vitis-HLS-compatible bit-accurate C-simulation for **EVA-KV-LUT** ([ARCHITECTURE.md](file:///mnt/d/Code/POC/poc_v2_eva_kv_lut/ARCHITECTURE.md), [EVA-KV-LUT-Architecture.html](file:///mnt/d/Code/POC/poc_v2_eva_kv_lut/EVA-KV-LUT-Architecture.html)).

## Key Mechanisms Implemented & Verified
1. **EVA Output-Codebook Linear GEMM (ISCA'26):** Eliminates off-chip 2D-LUT tables & BPCSU activation loss (`2.56 bit/param` @ `Kw=32`, `2.06 b/p` @ `Kw=16` vs `10.0 b/p` LUT-LLM & `4.50 b/p` PoC v1).
2. **Pre-RoPE VQ + NOVA-KV Whitening + SO(2) Adjoint Folding:** Quantizes Keys Pre-RoPE to `2.0 bit/elem` and computes `QK^T` via `OC_cos` / `OC_sin` without ever dequantizing Keys.
3. **SPARTA 64-Bin Top-p Pruner (HPCA'27) + Exact Centroid Histogram `SV`:** Single-pass `O(L)` Top-p pruning + exact weighted histogram `H × C_V` in `O(Kv=16)` MACs (zero Value dequantization, zero Softmax binning error).
4. **Calibration-Free NLI 259-Entry SFU (ICLR'26):** Curvature-optimal non-uniform breakpoints + 10-comparator binary search immune to `±150` LLM activation outliers.

## Build & Run
```bash
# Native C++17 C-Simulation
cd /mnt/d/Code/POC/poc_v2_eva_kv_lut/csim
make run

# Vitis HLS (Alveo V80 or Low-Cost Kria KV260)
vitis_hls -f run_csim.tcl
vitis_hls -f run_csim_kv260.tcl
```
