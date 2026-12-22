NVCC ?= nvcc
CXXFLAGS = -std=c++17 -O3
NVFLAGS = $(CXXFLAGS) -arch=sm_120
all: build/world.so build/inventory
build:
	mkdir -p $@
build/world.so: candidates.cu candidates.h dynamics.h spin.h world.cpp | build
	$(NVCC) $(NVFLAGS) -Xcompiler -fPIC -shared candidates.cu world.cpp -o $@
build/inventory: inventory.cpp | build
	$(CXX) $(CXXFLAGS) -march=native -fopenmp $< -lcrypto -o $@
build/test_dynamics: test_dynamics.cpp dynamics.h | build
	$(CXX) $(CXXFLAGS) $< -o $@
build/test_candidates: test_candidates.cpp candidates.cu candidates.h dynamics.h | build
	$(NVCC) $(NVFLAGS) candidates.cu test_candidates.cpp -o $@

OPTIX ?= $(firstword $(wildcard $(HOME)/.cache/flashvoro/optix-dev-*/include))
VASTVORO ?= $(HOME)/VastVoro
FULL30 ?= data/full30
stress: build/stress_120.so build/stress.ptx build/stress_inventory build/stress_pack
build/stress_sky.h: $(FULL30)/sky.json | build
	PYTHONPATH="$(VASTVORO)/matrixcity/small_city" python3 -c 'import sky100; print(sky100.cuda_source(.2,model="$<"))' > $@
build/stress.ptx: stress_ray.cu stress_params.h ball.h build/stress_sky.h Makefile | build
	$(NVCC) -I$(OPTIX) -Ibuild --ptx -arch=compute_89 -DFIND_AND_GATHER=1 -O3 -std=c++17 -o $@ $<
build/stress_inventory: stress_inventory.cpp | build
	$(CXX) $(CXXFLAGS) -march=native -fopenmp $< -lcrypto -o $@
build/stress_pack: stress_pack.cpp | build
	$(CXX) $(CXXFLAGS) -march=native -fopenmp $< -o $@
build/test_stress_pack: test_stress_pack.cpp stress_pack.cpp | build
	$(CXX) $(CXXFLAGS) -march=native -fopenmp $< -lcrypto -o $@
build/test_stress_trace: test_stress_trace.cu stress_params.h stress_optix.cpp stress_optix.h stress_render.cuh ball.h build/stress.ptx | build
	$(NVCC) $(NVFLAGS) -I$(OPTIX) test_stress_trace.cu stress_optix.cpp -ldl -o $@
build/two_pass.ptx: stress_ray.cu stress_params.h ball.h build/stress_sky.h | build
	$(NVCC) -I$(OPTIX) -Ibuild --ptx -arch=compute_89 -DFIND_AND_GATHER=0 -O3 -std=c++17 -o $@ $<
build/stress_%.so: stress.cu stress_params.h stress_optix.cpp stress_optix.h stress_render.cuh ball.h | build
	$(NVCC) $(NVFLAGS) -DPPT_HZ=$* -Xcompiler=-fPIC -shared -I$(OPTIX) stress.cu stress_optix.cpp -ldl -o $@
build/visibility.so: test_stress_visibility.cu stress.cu stress_params.h stress_optix.cpp stress_optix.h stress_render.cuh ball.h | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fPIC -shared -I$(OPTIX) test_stress_visibility.cu stress_optix.cpp -ldl -o $@

district: build/district.ptx build/district.so
build/district.ptx: district_ray.cu district_params.h ball.h build/stress_sky.h | build
	$(NVCC) -I$(OPTIX) -Ibuild --ptx -arch=compute_89 -O3 -std=c++17 -o $@ $<
build/district.so: district.cu district_render.cuh district_params.h ball.h stress_optix.h stress_optix.cpp | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fPIC,-fopenmp -shared -I$(OPTIX) district.cu stress_optix.cpp -ldl -o $@
build/district_crossover.so: district_crossover.cu district.cu district_render.cuh district_params.h ball.h stress_optix.h stress_optix.cpp | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fPIC,-fopenmp -shared -I$(OPTIX) district_crossover.cu stress_optix.cpp -ldl -o $@

crossing: build/crossing.ptx build/crossing.so
build/crossing.ptx: district_ray.cu district_params.h ball.h build/stress_sky.h | build
	$(NVCC) -DSOUTH_APPROACH -I$(OPTIX) -Ibuild --ptx -arch=compute_89 -O3 -std=c++17 -o $@ $<
build/crossing.so: crossing.cu district.cu district_render.cuh district_params.h ball.h stress_optix.h stress_optix.cpp | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fPIC,-fopenmp -shared -I$(OPTIX) crossing.cu stress_optix.cpp -ldl -o $@

event: build/event.ptx build/event.so build/event_fused.so
build/event.ptx: district_ray.cu district_params.h ball.h build/stress_sky.h | build
	$(NVCC) -DEVENT_STREET -I$(OPTIX) -Ibuild --ptx -arch=compute_89 -O3 -std=c++17 -o $@ $<
build/event.so: event.cu event_rail.cuh district.cu district_render.cuh district_params.h ball.h stress_optix.h stress_optix.cpp | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fPIC,-fopenmp -shared -I$(OPTIX) event.cu stress_optix.cpp -ldl -o $@
build/event_fused.so: event.cu event_fused.cuh event_rail.cuh district.cu district_render.cuh district_params.h ball.h stress_optix.h stress_optix.cpp | build
	$(NVCC) $(NVFLAGS) -DFUSED_ROADS -Xcompiler=-fPIC,-fopenmp -shared -I$(OPTIX) event.cu stress_optix.cpp -ldl -o $@

overhead: build/overhead_cache build/overhead
build/overhead_cache: overhead_cache.cu | build
	$(NVCC) $(NVFLAGS) $< -o $@
build/overhead: overhead.cu overhead_image.cuh overhead_paired.cuh event.cu event_rail.cuh event_fused.cuh district.cu district_render.cuh district_params.h ball.h stress_optix.h stress_optix.cpp | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fopenmp -I$(OPTIX) overhead.cu stress_optix.cpp -ldl -o $@
build/overhead_reuse: overhead_reuse.cu overhead_reuse.cuh build/overhead | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fopenmp -I$(OPTIX) $< stress_optix.cpp -ldl -o $@
build/overhead_query: overhead_query.cu build/overhead | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fopenmp -I$(OPTIX) $< stress_optix.cpp -ldl -o $@
build/overhead_grain: overhead_grain.cu overhead_grain.cuh overhead_reuse.cuh build/overhead | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fopenmp -I$(OPTIX) $< stress_optix.cpp -ldl -o $@
build/overhead_predict: overhead_predict.cu overhead_query.cu build/overhead | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fopenmp -I$(OPTIX) $< stress_optix.cpp -ldl -o $@
build/overhead_queues: overhead_queues.cu overhead_query.cu build/overhead | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fopenmp -I$(OPTIX) $< stress_optix.cpp -ldl -o $@
.PHONY: overhead overhead-all
overhead-all: overhead build/overhead_query build/overhead_reuse build/overhead_grain build/overhead_predict build/overhead_queues build/overhead_causal
build/overhead_causal: overhead_causal.cu overhead_queues.cu overhead_query.cu build/overhead | build
	$(NVCC) $(NVFLAGS) -Xcompiler=-fopenmp -I$(OPTIX) $< stress_optix.cpp -ldl -o $@
