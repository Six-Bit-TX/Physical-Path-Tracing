#pragma once
#include <cstddef>

// OptiX 9, CUDA device 0. Submit from one thread on the default stream.
namespace stress_optix {
struct Scene;

// AABBs are device arrays of [xmin, ymin, zmin, xmax, ymax, zmax] in
// primitive-index order. The static build completes before create returns.
Scene* create(const char* ptxPath, const float* staticDeviceAabbs, unsigned n);
// Rebuild the moving set, or remove it with n=0. Changes, launches and
// subsequent device writes to the AABB array are ordered by the stream.
void buildDynamic(Scene*, const float* dynamicDeviceAabbs, unsigned n,
                  unsigned frozen=0);
// Writes the current traversable handle into the first field of the host
// params and stages a copy before returning. The launch is asynchronous.
void launch(Scene*, void* hostParams, unsigned size, unsigned width, unsigned height);
void destroy(Scene*);

// Current CUDA allocations owned by this component, excluding caller-owned
// AABBs and OptiX driver allocations. Total includes scratch, IAS and SBT.
std::size_t bytes(const Scene*);
std::size_t staticBytes(const Scene*);
std::size_t dynamicBytes(const Scene*);
std::size_t scratchBytes(const Scene*);
}
