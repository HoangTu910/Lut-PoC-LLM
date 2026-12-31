# AMD Vitis HLS 2024.2 C-Simulation Script for EVA-KV-LUT PoC v2 (Low-Cost Kria KV260)
# Usage: vitis_hls -f run_csim_kv260.tcl

open_project -reset prj_eva_kv_lut_kv260
add_files -tb src/tb_eva_kv_lut.cpp -cflags "-std=c++17 -O3 -Iinclude"

open_solution -reset "sol_kria_kv260" -flow_target vitis
set_part {xck26-sfvc784-2LV-c}
create_clock -period 4.0 -name default

csim_design -clean
exit
