# UniLUT-LLM: Overall Microarchitecture Specification (PoC v0.1)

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

```mermaid
flowchart TB
    subgraph HBM["Off-Chip Memory (HBM2 / HBM2E / DDR4)"]
        direction LR
        HBM_LIN["Compressed Linear 2D-LUTs (4-bit Mirror) + 4-bit Weight Indices (4.50 b/p)"]
        HBM_KV["Compressed KV Cache: 6-bit Centroid Indices (3.0 b/elem) + Sparse Outlier/Sink Buffer"]
        HBM_CB["Codebooks (C_A, C_Q, C_K, C_V) & RMSNorm Gamma"]
    end

    subgraph CTRL["Global Scheduler & Dual-Mode FSM (LPSA Chunk-Fused)"]
        FSM["Mode Controller: LINEAR | ATTN_QK | ATTN_SV | SFU"]
        DMA["Multi-Channel AXI4 Burst DMA + Prefetcher"]
    end

    subgraph UNIFIED["Dual-Mode Unified 2D-LUT Engine (Time-Shared Linear & Attention)"]
        direction TB
        subgraph BPCSU["Quantized BPCSU (INT8 Chebyshev, 0 DSP)"]
            DPE["Parallel dPE Lanes (L=16 x 4 INT8 Sub+Abs+Max)"]
            RTREE["2-Level Argmin Reduction Tree -> 6-bit Centroid Index"]
            DPE --> RTREE
        end

        subgraph BANKS["Dual Ping-Pong On-Chip LUT Banks (1-Cycle Mode Switch)"]
            BANK_A["Bank A (URAM/BRAM): Streamed Linear 4-bit Mirror 2D-LUT (32x16 x 4b + BF16 row scale)"]
            BANK_B["Bank B (BRAM, Static Resident): 4 KB T_QK (64x64 INT8) & 2 KB T_SV (32x64 INT8)"]
        end

        subgraph PSUM["Hierarchical 2D-PSum Array (SLR/URAM-Localized MUX Tree)"]
            ROW_REG["Sign-Flip & Dequant Row Buffer (4b NF4 -> INT8/INT16 + Mirror Sign XOR)"]
            MUX_L1["Level-1 Local MUX Clusters (8:1 / 4:1 per URAM Column)"]
            MUX_L2["Level-2 Pipeline Stage + Cascaded INT32 SIMD Adders"]
            ROW_REG --> MUX_L1 --> MUX_L2
        end

        RTREE -->|"Act/Q/K/V/S Indices"| BANKS
        BANKS -->|"Selected LUT Rows"| ROW_REG
    end

    subgraph BYPASS["Sparse Outlier & Sink Bypass Lane (~32-64 DSPs)"]
        OUT_DET["Top-p% Residual & Magnitude Detector (p = 1%-2%)"]
        SINK_BUF["On-Chip Attention Sink Buffer (First 4 Tokens, BF16)"]
        SP_MAC["Compact BF16/INT8 Sparse MAC Array"]
        OUT_DET --> SP_MAC
        SINK_BUF --> SP_MAC
    end

    subgraph SFU["Piecewise-Linear LUT SFU (16-bit Q4.12 Fixed-Point)"]
        PWL_NORM["RMSNorm Unit (PWL 1/sqrt(x) LUT)"]
        PWL_ROPE["RoPE 2D Pair Rotator (Sin/Cos LUT)"]
        PWL_SM["Softmax + QLUT CDF Binner (PWL exp & 1/x LUT -> 5-bit S_idx)"]
        PWL_ACT["SwiGLU Unit (PWL SiLU LUT)"]
    end

    HBM_LIN <--> DMA
    HBM_KV <--> DMA
    HBM_CB --> DMA

    DMA --> BPCSU
    DMA --> BANK_A
    DMA --> OUT_DET
    FSM -.->|"1-Cycle Bank Mux"| BANKS
    FSM -.->|"Mode Select"| PSUM

    MUX_L2 -->|"2D-LUT Partial Sum"| ADD_MERGE(("Final Accumulator"))
    SP_MAC -->|"Outlier + Sink Residual"| ADD_MERGE
    ADD_MERGE --> SFU
    SFU -->|"Next Stage Activations / S_idx"| BPCSU
    RTREE -->|"6-bit K/V Indices"| DMA
```

---

## 3. Detailed Microarchitectural Subsystems

### 3.1. Quantized BPCSU (Block-Parallel Centroid Search Unit)

Unlike LUT-LLM (which executes Chebyshev search in FP32, consuming DSPs), UniLUT-LLM quantizes incoming $v=2$ subvectors and codebook centroids to **symmetric INT8** per head/group:

- **Input Quantizer:** Computes shared per-token/per-group scale $s_x = \max(|x|) / 127$ (1 cycle shift/compare tree), maps $x_q = \text{clip}(\text{round}(x / s_x), -127, 127)$.
- **Distance Processing Element (`dPE`):** For $v=2$ vector $(x_0, x_1)$ and centroid $(c_0, c_1)$:
  $$d_{\infty}(x, c) = \max\big(|x_0 - c_0|,\; |x_1 - c_1|\big)$$
  Synthesizes purely into **LUT6 + CARRY8** (two 8-bit subtractors, abs, and 8-bit comparator — **0 DSP slices**).
- **Mirror-Aware Search (Linear Mode):** Since linear activation codebooks are antipodally symmetric ($C_A[i + 32] = -C_A[i]$), BPCSU searches only the **32 canonical half-space centroids** using `|x|` sign-folding or searches 32 pairs $(c_i, -c_i)$ in parallel, halving comparator hardware while producing `(sign_bit, idx_5b)`.
- **Pipeline Depth:** With $l=16$ parallel `dPE` lanes × 4 centroids/lane = 64 centroids evaluated in 4 cycles + 2-level reduction tree = **6 cycles latency**, `II = 1`, fully overlapped with HBM burst prefetch.

---

### 3.2. Compressed Linear 2D-LUT Format (Solving G2: 10.0 → 4.50 bit/param)

For a linear projection $Y = XW$ partitioned into groups of $G = 512$ weight subvectors of dimension $v = 2$ ($1,024$ parameters per group), with $c_a = 64$ antipodal activation centroids ($32$ positive/canonical pairs) and $c_w = 16$ weight centroids:

1. **Antipodal Mirror Consolidation (2× Lossless Compression):**
   - Enforce $C_A[r + 32] = -C_A[r]$ for $r \in [0, 31]$.
   - Precomputed table satisfies $T[r + 32, j] = -T[r, j]$. Only rows $r \in [0, 31]$ are stored in HBM.
   - Lookup: `row = idx_a & 0x1F; neg = (idx_a >> 5) & 1; val = neg ? -T[row][idx_w] : T[row][idx_w];`.
2. **Row-Wise 4-bit Nonlinear Quantization (2× Compression):**
   - Each row $r \in [0, 31]$ has 16 entries $T[r, 0..15]$.
   - Normalize by row max $S_r = \max_j |T[r, j]|$ (stored as **BF16**, 2 bytes/row) and map normalized entries in $[-1, +1]$ to the nearest of 16 nonlinear levels (`NF4_LEVELS[16]`, denser near 0 for Gaussian dot products).
   - Two 4-bit indices pack into 1 byte: $32 \times 16 \times 0.5\text{ B} = 256\text{ B}$ table + $32 \times 2\text{ B} = 64\text{ B}$ row scales = **320 B/group**.
3. **Exact Storage Audit (per $G \cdot v = 1,024$ parameters):**
   - 4-bit Mirror Table: $256\text{ B} / 1,024 = 0.25\text{ B/param} = \mathbf{2.00\text{ bit/param}}$
   - Row BF16 Scales: $64\text{ B} / 1,024 = 0.0625\text{ B/param} = \mathbf{0.50\text{ bit/param}}$
   - 4-bit Weight Indices ($c_w=16, v=2$): $512 \times 0.5\text{ B} / 1,024 = 0.25\text{ B/param} = \mathbf{2.00\text{ bit/param}}$
   - **Total Linear Footprint:** **$0.5625\text{ B/param} = 4.50\text{ bit/param}$** (vs **10.0 bit/param** in LUT-LLM → **55.0% reduction**; vs **16.0 bit/param** FP16 → **71.9% reduction**).

---

### 3.3. RoPE-Aware AA-CoVQ Attention & KV-Cache Engine (Solving G1)

#### A. $QK^T$ via RoPE-Aligned 2D-LUT
- Standard RoPE rotates adjacent pairs $(2g, 2g+1)$ by angle $m\theta_g$:
  $$R_{m\theta_g}\begin{bmatrix}x_{2g}\\ x_{2g+1}\end{bmatrix} = \begin{bmatrix}\cos(m\theta_g) & -\sin(m\theta_g)\\ \sin(m\theta_g) & \cos(m\theta_g)\end{bmatrix}\begin{bmatrix}x_{2g}\\ x_{2g+1}\end{bmatrix}$$
- Because $R_{m\theta_g} \in SO(2)$ is norm-preserving ($\|R_{m\theta_g}x\|_2 = \|x\|_2$), setting VQ vector dimension **$v = 2$ aligned to RoPE pairs** yields rotationally invariant circular distributions after RoPE!
- Separate calibrated codebooks $C_Q \in \mathbb{R}^{64 \times 2}$ and $C_K \in \mathbb{R}^{64 \times 2}$ (optionally split into low-frequency and high-frequency bands) produce a static on-chip 2D-LUT:
  $$T_{QK}[i, j] = \text{quant}_{\text{INT8}}\big(C_Q[i] \cdot C_K[j]\big), \quad \text{size} = 64 \times 64 \times 1\text{ B} = \mathbf{4\text{ KB}}$$
- **KV-Cache Compression:** Each cached Key vector of dimension $d_{\text{head}}$ stores only $d_{\text{head}}/2$ indices of 6 bits = **$3.0\text{ bit/elem}$** (**5.33× compression** vs FP16).

#### B. $SV$ via QLUT Non-Uniform CDF Binning + Value VQ
- Softmax attention weights $S_t \in [0, 1]$ follow a sharply skewed distribution (most tokens near $0$, a few local/sink tokens near $0.1\text{--}1.0$).
- Reviving **QLUT (2017)**, UniLUT-LLM partitions $S \in [0, 1]$ into $c_s = 32$ **non-uniform CDF probability-median bins** (dense resolution near $[0, 0.05]$ and high-value tail, mapped by a 5-stage hardware binary comparator tree in the SFU).
- Paired with Value codebook $C_V \in \mathbb{R}^{64 \times 2}$ (3.0 bit/elem KV-cache), the static on-chip 2D-LUT is:
  $$T_{SV}[b, j, d] = \text{quant}_{\text{INT8}}\big(\text{bin\_val}[b] \cdot C_V[j, d]\big), \quad d \in \{0, 1\}$$
  Size = $32 \times 64 \times 2 \times 1\text{ B} = \mathbf{4\text{ KB}}$ (resident in Bank B BRAM, zero HBM traffic!).

#### C. Sparse Outlier & Attention-Sink Bypass Lane
To eliminate accuracy collapse from heavy-tailed LLM activation outliers and attention sinks without FP32 attention arrays:
1. **Attention Sink Protection:** The first $N_{\text{sink}} = 4$ tokens per sequence have their K/V stored in BF16 in a tiny on-chip Sink Buffer ($4 \times d_{\text{head}} \times 2\text{ B} \times 2 = 2\text{ KB}$ per KV-head) and evaluated directly on the Bypass Lane.
2. **Exact Residual Decomposition (Zero Divergence in 2D-PSum):**
   - For non-sink tokens, let $O_Q$ and $O_K$ be the top $p\%$ ($p = 2\%$) $v=2$ pairs with highest residual error $\|x^{(g)} - \hat{x}^{(g)}\|_2$.
   - Decompose $Q = \hat{Q} + \Delta Q$ and $K_t = \hat{K}_t + \Delta K_t$ where $\Delta Q, \Delta K_t$ are sparse (only $p\%$ non-zero pairs stored as `(pair_idx, dx0_bf16, dx1_bf16)`):
     $$Q \cdot K_t = \underbrace{\hat{Q} \cdot \hat{K}_t}_{\text{Unified 2D-LUT Engine}} + \underbrace{\Delta Q \cdot \hat{K}_t + \hat{Q} \cdot \Delta K_t + \Delta Q \cdot \Delta K_t}_{\text{Sparse Bypass Lane (} \approx 2p \text{ MACs)}}$$
   - The 2D-LUT engine runs at 100% uniform throughput with zero branches, while the parallel **Sparse Bypass Lane** (only **~32–64 DSPs** across the chip vs 4,930 in LUT-LLM) accumulates the exact residual corrections!

---

### 3.4. Dual Ping-Pong Banking & Hierarchical 2D-PSum (Solving CLB 80.2% Congestion)

To achieve **1-cycle switching** between Linear and Attention modes while keeping CLB < 65%–70%:

1. **Dual Ping-Pong Bank Organization:**
   - **Bank A (URAM, Ping-Pong Pair A0/A1):** Streams compressed 4-bit Linear 2D-LUTs from HBM (prefetches next group into A1 while A0 computes).
   - **Bank B (BRAM, Static Resident):** Holds the 4 KB $T_{QK}$ and 4 KB $T_{SV}$ tables permanently on-chip. Mode switch (`LINEAR <-> ATTN_QK <-> ATTN_SV`) simply flips a 2-bit bank-select register at the input of the 2D-PSum row buffer (**1 clock cycle, zero pipeline flush** for chunk boundaries).
2. **Hierarchical SLR/URAM-Localized MUX Tree (CLB Mitigation):**
   - In LUT-LLM, flat 1-cycle fanout from replicated row registers to $G$-wide Value-Copy MUXes saturates routing channels (80.2% CLB).
   - UniLUT-LLM partitions the 2D-PSum array into **$N_{\text{cluster}} = 8$ localized clusters** pinned to adjacent URAM columns within a single SLR:
     - **Stage 1 (Local Fanout $\le 8$):** Each cluster holds a local copy of the active 16-entry dequantized row and feeds 8:1/4:1 LUT6 MUXes (`MUXF7/MUXF8`).
     - **Stage 2 (Registered Pipelined Tree):** Partial sums reduce locally in INT16→INT32 carry chains before crossing SLR/cluster boundaries via registered AXI-Stream pipelines (`tapa::stream` / RapidStream pipeline registers).
   - Cuts max register fanout by **8×** and eliminates cross-SLR high-fanout nets, projecting **CLB < 65%** and $F_{\max} \ge 275\text{--}300\text{ MHz}$.

---

### 3.5. Piecewise-Linear LUT SFU (16-bit Q4.12 Fixed-Point)

Replaces FP32 Softmax/RMSNorm/SiLU hardware with uniform-segment piecewise-linear (PWL) LUTs:
- Format: Signed **Q4.12** (`int16_t`, range $[-8.0, +7.9998]$, step $2^{-12} \approx 2.44 \times 10^{-4}$) or **Q8.8** where dynamic range requires.
- Segment evaluation: $f(x) \approx y_k + \big((x - x_k) \cdot m_k\big) \gg 12$ using 64-entry `(y_k, m_k)` BRAM/LUTRAM tables (**256 bytes per function**):
  - `PWL_EXP`: $e^x$ on $x \in [-8, 0]$ (after max-subtraction $x_i - \max(x)$ in Softmax — guarantees $x \le 0$ and zero overflow!).
  - `PWL_RECIP`: $1/x$ via leading-one normalization $x = m \cdot 2^e, m \in [1, 2) \implies 1/x = (1/m) \cdot 2^{-e}$ (64-entry LUT on $[1, 2)$).
  - `PWL_RSQRT`: $1/\sqrt{x}$ via even-exponent normalization $x = m \cdot 2^{2k}, m \in [1, 4) \implies 1/\sqrt{x} = (1/\sqrt{m}) \cdot 2^{-k}$ (64-entry LUT on $[1, 4)$).
  - `PWL_SILU`: $\text{SiLU}(x) = x \cdot \sigma(x)$ on $[-8, 8]$ with linear saturation outside (64-entry LUT).

---

## 4. Execution Schedule (LPSA-Style Fused Decode Flow)

For a single autoregressive decode step (token $t$, context length $L$, 1 Transformer layer):

```mermaid
sequenceDiagram
    participant DMA as HBM DMA
    participant SFU as PWL-LUT SFU
    participant BPCSU as Quantized BPCSU
    participant ENGINE as Unified 2D-PSum (Bank A / B)
    participant BYPASS as Sparse Bypass Lane
    participant KV as Compressed KV Cache

    Note over SFU,ENGINE: Phase 1 — Input RMSNorm & QKV Linear Projection (Mode = LINEAR, Bank A)
    SFU->>BPCSU: RMSNorm(x) via PWL_RSQRT
    DMA-->>ENGINE: Stream 4-bit Mirror W_QKV 2D-LUTs -> Bank A (ping-pong)
    BPCSU->>ENGINE: 6-bit X centroid indices (INT8 Chebyshev)
    ENGINE->>SFU: Q, K, V outputs

    Note over SFU,KV: Phase 2 — RoPE & KV-Cache Compression (Mode = ATTN_ENCODE)
    SFU->>BPCSU: Apply RoPE(Q, K) on v=2 frequency pairs
    BPCSU->>KV: Write 6-bit K_t, V_t centroid indices + top-2% sparse residuals (or BF16 if t < 4)

    Note over BPCSU,BYPASS: Phase 3 — Fused Attention QK^T -> Softmax -> SV (Mode = ATTN_QK / ATTN_SV, Bank B, 1-cycle switch)
    KV->>ENGINE: Stream 6-bit K indices [0..t]
    ENGINE->>SFU: Lookup Bank B (4 KB T_QK) -> Base QK^T scores
    KV->>BYPASS: Stream Sink BF16 + Sparse ΔK/ΔQ
    BYPASS->>SFU: Add Outlier/Sink residuals -> Exact QK^T
    SFU->>ENGINE: PWL_EXP + PWL_RECIP Softmax -> QLUT 5-bit CDF bin indices S_idx
    KV->>ENGINE: Stream 6-bit V indices [0..t]
    ENGINE->>SFU: Lookup Bank B (4 KB T_SV) + Bypass -> Context Vector O_attn

    Note over DMA,SFU: Phase 4 — O_proj, Post-RMSNorm, SwiGLU FFN (Mode = LINEAR, Bank A)
    DMA-->>ENGINE: Stream 4-bit Mirror W_O, W_Gate, W_Up, W_Down -> Bank A
    ENGINE->>SFU: PWL_SILU(Gate) * Up -> Down -> Residual Add
```

---

## 5. Analytical Roofline & Resource Model

For a single linear layer ($M \times D$) and decode attention step at context length $L$ ($H_q$ query heads, $H_{kv}$ KV heads, head dim $d_h$):

- **Linear HBM Bytes (UniLUT-LLM vs LUT-LLM):**
  $$\text{Bytes}_{\text{lin, UniLUT}} = M \cdot D \cdot \left(\frac{(c_a/2)c_w \cdot 0.5 + (c_a/2)\cdot 2}{G \cdot v} + \frac{\log_2 c_w}{8v}\right) = 0.5625 \cdot M D \text{ bytes}$$
  vs LUT-LLM's $1.25 \cdot M D$ bytes (**2.22× lower decode memory traffic**).
- **Attention Decode KV-Cache HBM Bytes (per layer, per token):**
  $$\text{Bytes}_{\text{KV, UniLUT}} = 2 \cdot H_{kv} \cdot L \cdot d_h \cdot \left(\frac{\log_2 c_k}{8v} + p \cdot \frac{6}{2}\cdot\frac{1}{v}\right) \approx 2 \cdot H_{kv} \cdot L \cdot d_h \cdot 0.435\text{ bytes}$$
  (3.0 bit/elem base indices + ~0.48 bit/elem sparse outlier records at $p=2\%$) vs FP16's $2 \cdot H_{kv} \cdot L \cdot d_h \cdot 2.0$ bytes (**4.60× lower KV-cache HBM traffic**).
- **DSP Budget Projection (Alveo V80 Target, 10,848 total DSPs):**
  - LUT-LLM baseline: **4,930 DSPs (45.5%)**
  - UniLUT-LLM projection:
    - BPCSU: **0 DSPs** (INT8 Chebyshev in LUT+CARRY8)
    - 2D-PSum Linear + Attention: **0 DSPs** (LUT/BRAM/URAM + INT32 adders)
    - Sparse Outlier & Sink Bypass Lane (64 parallel BF16/INT8 MACs): **~128–256 DSPs**
    - PWL-LUT SFU (16-bit interpolation + RoPE rotations + final scale multipliers): **~512–1,024 DSPs**
    - **Total Projected DSPs:** **~640–1,280 DSPs (5.9%–11.8% of V80)** — achieving **74%–87% DSP reduction** vs LUT-LLM!

---

## 6. PoC Implementation Roadmap

| Phase | Deliverable | Location / Tooling | Verification Goal |
| :---: | :--- | :--- | :--- |
| **Step 1 (Current)** | **Bit-Accurate C++17 / HLS-Ready C-Simulation PoC** | [csim/](file:///mnt/d/Code/POC/csim/README.md) (`g++` / `vitis_hls -f run_csim.tcl`) | Functional equivalence vs FP32 Golden Ref, SQNR/CosSim, Ablation sweeps ($p$, 4b vs 8b LUT, AA-CoVQ), HBM/DSP/Cycle telemetry |
| **Step 2** | PyTorch Co-VQ & AA-CoVQ Calibration/STE Trainer | Qwen 3 1.7B / Llama-3.2 1B | Export real trained codebooks + compressed 4-bit tables; verify PPL & LongBench (1K–4K) |
| **Step 3** | Vitis HLS + TAPA Dataflow Kernel Synthesis | `ap_int`/`ap_fixed`, `#pragma HLS PIPELINE/ARRAY_PARTITION` | C/RTL Co-Sim, verify `II=1`, 0 DSP in BPCSU/2D-PSum |
| **Step 4** | RapidStream + Vivado 2024.2 P&R (Alveo U280 / V80) | Post-P&R Timing, CLB%, `xbutil`/PMBus Power | Validate CLB < 65–70%, DSP < 15%, real tok/s & tok/J |
