// Timing diagnostic. Keep two independent physics states in one CUDA
// context and give them the same renderer in alternating short intervals.
// A switch is allowed only between frames. step() refreshes the host
// telemetry before draw(), and the renderer rebuilds the moved-site BVH.
#include "district.cu"
namespace {
World parked{};
std::vector<void*> parkedBuffers;
int parkedStep=0;
}
extern "C" void exchange_worlds(){
    std::swap(w,parked);
    std::swap(t,parkedStep);
    workspace.swap(parkedBuffers);
}
extern "C" int close_both(){
    try{discard(parkedBuffers);}GUARD
}
