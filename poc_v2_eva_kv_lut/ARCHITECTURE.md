# EVA-KV-LUT: Overall Architecture & Microarchitecture Specification (PoC v2)

> Derived from [literature-review-2.html](file:///mnt/d/Code/POC/literature-review-2.html) (Direction **R1 — Score 24.0/25**, Section 4 & Section 5).
> Strategic upgrade over v1 ([poc_v1_unilut_llm/](file:///mnt/d/Code/POC/poc_v1_unilut_llm/ARCHITECTURE.md)) integrating four 2026 breakthroughs: **EVA Output-Codebook GEMM (ISCA'26)**, **Pre-RoPE VQ + NOVA-KV Matrix Folding (2026)**, **SPARTA 64-Bin Top-p Dynamic KV Pruning (HPCA'27)**, and **Calibration-Free NLI 259-Entry Nonlinear LUT SFU (ICLR'26)**.

---

## 1. Evolution: LUT-LLM (2026) → v1 UniLUT-LLM → v2 EVA-KV-LUT

| Metric | LUT-LLM (2026) | PoC v1: UniLUT-LLM | **PoC v2: EVA-KV-LUT** | Gain vs v1 / LUT-LLM |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Storage Footprint** | 10.00 bit/param | 4.50 bit/param | **2.56 bit/param** (`Kw=32`) / **2.06 b/p** (`Kw=16`) | **-43% vs v1 / -74% vs LUT-LLM** |
| **Linear Activation Quant Error** | BPCSU 64-centroid VQ | BPCSU 64-centroid VQ | **None (BF16/FP16 EVA GEMM)** | Eliminates Act VQ loss! |
| **KV-Cache Compression** | 16.0 b/e (FP16) | 3.0 b/e + 0.48b sparse (Post-RoPE) | **2.0 b/e Pre-RoPE VQ + ρ + 1% sparse** | **~6.5×–7.2× vs FP16** |
| **RoPE Handling in Attention** | FP32 Dataflow (4,930 DSP) | Post-RoPE 4 KB `T_QK` | **Pre-RoPE SO(2) Adjoint Folding → `OC_cos/sin`** | -35% K-VQ error; zero position drift |
| **Value Attention (`SV`)** | FP32 MACs | QLUT 32-bin `T_SV` | **Exact Weighted Centroid Histogram + `H × C_V`** | Zero `S` binning error; $O(K_v)$ MACs! |
| **Long-Context KV Pruning** | None (≤384 tok) | None (dense L) | **SPARTA 64-Bin Top-p Histogram** | -60%–85% V-Cache reads @ 4K–16K |
| **Nonlinear SFU** | FP32 | 64-seg Uniform PWL (`[-8, 8]`) | **NLI 259-Entry Calibration-Free (`[-150, +150]`)** | Immune to ±100 LLM outliers |
| **DSP Utilization (Alveo V80)** | 4,930 DSP (45.5%) | ~640–1,280 DSP | **~480–1,100 DSP (<10% V80)** | **78%–90% DSP reduction** |

---

## 2. Four Core Microarchitectural Subsystems

### 2.1. Unified Codebook GEMM Core (Dual-Mode: EVA Linear ↔ Pre-RoPE Attention)
Replaces v1's BPCSU + off-chip 2D-LUT tables with a compact BF16/INT8 systolic Codebook GEMM array time-shared across three modes:

1. **Mode `LINEAR` (EVA GEMV → GEMM):**
   - Stores only per-layer Weight Codebook $WC \in \mathbb{R}^{K_w \times 2}$ ($K_w = 32 \Rightarrow 128\text{ B}$), per-row BF16 scale $\rho_r$, and packed 5-bit VQ weight indices (`2.50 bit/param`).
   - Computes $OC_{\text{lin}}[s, k] = x_s \cdot WC[k]$ once per input activation vector $X \in \mathbb{R}^D$, writing into the **Conflict-Free Banked OC SRAM**.
   - **Add-Only Reduction Tree** looks up $OC_{\text{lin}}[s, idx_w[r, s]]$ for each output row $r$ with **0 multipliers** and scales by $\rho_r$.
2. **Mode `ATTN_QK` (Pre-RoPE VQ + SO(2) Adjoint Folding, Zero Dequantization):**
   - Keys are quantized **Pre-RoPE** with NOVA-KV pair-uniform whitening $R_K$ ($\alpha_p I_2$ commutes exactly with 2D RoPE rotations!) and per-token scale $\rho_{k,t}$ into **4-bit indices (`2.00 bit/elem`)**.
   - Using $SO(2)$ orthogonality $(R_{\theta_p, m} q_p) \cdot (R_{\theta_p, t} k_{\text{pre},p}) = \cos(\Delta\theta_p)(q_p \cdot k_{\text{pre},p}) + \sin(\Delta\theta_p)(q_p^\perp \cdot k_{\text{pre},p})$ with $\Delta = m - t$ and $q_p^\perp = (-q_{p,1}, q_{p,0})$:
   - Unified Codebook GEMM Core computes `OC_cos[p, k] = q̃_p · C_K[k]` and `OC_sin[p, k] = q̃_p^⊥ · C_K[k]` **once per query head**, then evaluates all $L$ past tokens directly by Banked OC lookup without ever dequantizing $K$!
3. **Mode `ATTN_SV` (SPARTA 64-Bin Top-p Pruned Exact Centroid Histogram):**
   - Values are quantized with NOVA-KV whitening $R_V$ (inverse $R_V^{-1}$ folded offline into $W_O$!) into **4-bit indices (`2.00 bit/elem`)** + per-token scale $\rho_{v,t}$.
   - **Add-Only Reduction Tree** accumulates exact weighted centroid histograms over Top-p active tokens:
     $$H[p, k] = \sum_{t \in \text{Active},\; idx_v[t, p]=k} S_t \cdot \rho_{v,t}$$
   - Unified Codebook GEMM Core evaluates $\sum_k H[p, k] C_V[k]$ in **$O(K_v = 16)$ MACs** independent of sequence length $L$ — **zero Value dequantization, zero Softmax binning error**!

### 2.2. Conflict-Free Banked Output-Codebook (OC) SRAM & Hierarchical MUX Epilogue
- Partitions `OC[s, 0..Kw-1]` across `8` physical BRAM/URAM banks by `bank_id = s % 8` so 8 parallel sub-vector lookups occur every cycle with **zero bank conflicts** (cutting local SRAM bandwidth by $d = 8\times$ as in EVA).
- Feeds 8 SLR-localized **Add-Only Reduction Tree** clusters with RapidStream cross-SLR pipeline registers, keeping **CLB < 65%**.

### 2.3. Online Pre-RoPE KV Encoder & 1% Sparse Outlier / Sink Bypass Lane
- Encodes new tokens' Pre-RoPE $K_t$ and $V_t$ online to 4-bit centroid indices (`2.0 bit/elem`) + per-token BF16 norm $\rho_t$.
- Protects the first $N_{\text{sink}} = 4$ attention-sink tokens in a tiny BF16 Sink Buffer and extracts top-**1%** highest residual pairs $(\Delta K, \Delta V)$ for the compact BF16 Bypass Lane (`<5% DSP`).

### 2.4. Calibration-Free NLI 259-Entry Nonlinear SFU + 64-Bin Top-p Pruner
- **NLI (ICLR'26):** Uses **259 non-uniform curvature-optimal breakpoints** (`258` segments, searched via **10 hardware comparators**) covering `[-150.0, +150.0]` with zero calibration and immunity to $\pm 100$ LLM activation outliers.
- **SPARTA 64-Bin Top-p Pruner (HPCA'27):** Single-pass $O(L)$ 64-bin probability histogram finds threshold $\tau_p$ capturing cumulative mass $P_{\text{top}} \in \{0.95, 0.98\}$ without sorting, skipping 60%–85% of V-cache HBM reads at 4K–16K context.

---

## 3. Interactive Visual Spec & C-Simulation
- Interactive Architecture & Microarchitecture HTML Document: [EVA-KV-LUT-Architecture.html](file:///mnt/d/Code/POC/poc_v2_eva_kv_lut/EVA-KV-LUT-Architecture.html)
- Standalone C++17 / Vitis-HLS C-Simulation: [csim/README.md](file:///mnt/d/Code/POC/poc_v2_eva_kv_lut/csim/README.md)
