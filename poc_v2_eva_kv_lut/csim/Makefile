CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Werror -Iinclude
TARGET   := build/eva_kv_lut_csim
SRC      := src/tb_eva_kv_lut.cpp
HEADERS  := include/eva_config.hpp include/eva_nli_sfu.hpp include/eva_vq.hpp include/eva_golden_ref.hpp include/eva_engine.hpp

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf build
