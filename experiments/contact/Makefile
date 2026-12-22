ARCH ?= sm_120
NVCC ?= nvcc
contact: contact.cu
	$(NVCC) -arch=$(ARCH) -std=c++17 -O3 --fmad=false -lineinfo $< -o $@
cpu: contact.cu
	$(CXX) -std=c++17 -O3 -ffp-contract=off -DCPU_ONLY -x c++ $< -o $@
