cmake_minimum_required(VERSION 3.16)
project(unilut_llm_csim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(unilut_csim src/tb_unilut_llm.cpp)
target_include_directories(unilut_csim PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(unilut_csim PRIVATE -O3 -Wall -Wextra -Werror)
