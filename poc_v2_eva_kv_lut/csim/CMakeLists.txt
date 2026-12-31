cmake_minimum_required(VERSION 3.16)
project(eva_kv_lut_csim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(eva_kv_lut_csim src/tb_eva_kv_lut.cpp)
target_include_directories(eva_kv_lut_csim PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(eva_kv_lut_csim PRIVATE -O3 -Wall -Wextra -Werror)
