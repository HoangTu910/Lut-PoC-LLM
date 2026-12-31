# UniLUT-LLM C-Simulation PoC (v1)

Standalone C++17 / Vitis-HLS-compatible bit-accurate C-simulation for **UniLUT-LLM** (from `literature-review.md` v1).

## Build & Run
```bash
cd /mnt/d/Code/POC/poc_v1_unilut_llm/csim
make run
```
Or via AMD Vitis HLS 2024.2:
```bash
cd /mnt/d/Code/POC/poc_v1_unilut_llm/csim
vitis_hls -f run_csim.tcl
```
