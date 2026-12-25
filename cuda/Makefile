# RTX 5090 = sm_120 (CUDA >= 13.4: the code uses the cuda:: C++ runtime API of its CCCL, 3.4). Override ARCH for other GPUs, e.g. make ARCH=sm_89 (4070).
ARCH ?= sm_120
NVCC ?= nvcc
HOSTCXX ?= $(shell command -v g++-14 || echo g++)
# model depth (must match train/model.py ModelConfig for the JAX tools); width 128 x 4 layers = 1.17M params
L ?= 4
FLAGS = -O3 -std=c++20 -arch=$(ARCH) -ccbin $(HOSTCXX) --expt-relaxed-constexpr -lineinfo -Xcompiler -O3,-march=native \
        -DPMCTS_L=$(L)
LIBS = -lcublasLt -lcublas
B = build

all: $(B)/test_chess $(B)/test_model $(B)/test_pmcts $(B)/train $(B)/uci

HDRS = $(wildcard *.cuh) zobrist.h
# changing L rebuilds everything
CFG = $(B)/config.l$(L)

$(B)/%: %.cu $(HDRS) $(CFG) | $(B)
	$(NVCC) $(FLAGS) -o $@ $< $(LIBS)

$(CFG): | $(B)
	rm -f $(B)/config.*
	touch $@

$(B):
	mkdir -p $(B)

clean:
	rm -rf $(B)
.PHONY: all clean
