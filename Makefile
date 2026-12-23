# Build the NPP batch box filter project.
# Requires a CUDA toolkit (nvcc headers, NPP and CUDA runtime libraries)
# and a C++17 compiler.
CXX := g++
CUDA_PATH := /usr/local/cuda
CXXFLAGS := -O2 -std=c++17 -Wall -Wextra -I$(CUDA_PATH)/include
LDFLAGS := -L$(CUDA_PATH)/lib64 -lnppif -lnppc -lcudart
TARGET := npp_batch_filter
SRC := src/main.cpp

.PHONY: all build run clean

all: build

build: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

run: build
	./$(TARGET) --input-dir data --output-dir output --radius 2

clean:
	rm -f $(TARGET)
	rm -rf output
