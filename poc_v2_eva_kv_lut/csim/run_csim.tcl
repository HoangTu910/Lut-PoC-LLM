# AMD Vitis HLS 2024.2 C-Simulation Script for EVA-KV-LUT PoC v2 (Alveo V80)
# Usage: vitis_hls -f run_csim.tcl

open_project -reset prj_eva_kv_lut_v80
add_files -tb src/tb_eva_kv_lut.cpp -cflags "-std=c++17 -O3 -Iinclude"

open_solution -reset "sol_alveo_v80" -flow_target vitis
set_part {xcvh1582-vsva3697-2MP-e-S}
create_clock -period 4.0 -name default

csim_design -clean
exit
