ARCH ?= sm_120
NVCC ?= nvcc
wave: wave.cu ../contact/contact.cu offline.hpp
	$(NVCC) -arch=$(ARCH) -std=c++17 -O3 --fmad=false -lineinfo wave.cu -o $@
offline: wave.cu ../contact/contact.cu offline.hpp
	$(CXX) -std=c++17 -O3 -ffp-contract=off -DCPU_ONLY -x c++ wave.cu -o $@
