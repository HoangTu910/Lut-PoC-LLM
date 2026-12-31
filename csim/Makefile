CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Werror -Iinclude
TARGET   := build/unilut_csim
SRC      := src/tb_unilut_llm.cpp
HEADERS  := include/unilut_config.hpp include/unilut_sfu.hpp include/unilut_quant.hpp include/golden_ref.hpp include/unilut_engine.hpp

.PHONY: all run clean

all: $(TARGET)

$(TARGET): $(SRC) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf build
