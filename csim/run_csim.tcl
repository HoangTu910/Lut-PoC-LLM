# AMD Vitis HLS 2024.2 C-Simulation Script for UniLUT-LLM PoC
# Usage: vitis_hls -f run_csim.tcl

open_project -reset prj_unilut_csim
add_files -tb src/tb_unilut_llm.cpp -cflags "-std=c++17 -O3 -Iinclude"

open_solution -reset "sol_alveo_v80" -flow_target vitis
# Target AMD Alveo V80 (Versal HBM xcvh1582) or switch to xcu280-fsvh2892-2L-e for U280
set_part {xcvh1582-vsva3697-2MP-e-S}
create_clock -period 4.0 -name default

csim_design -clean
exit
