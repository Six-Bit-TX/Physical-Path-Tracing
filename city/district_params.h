#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "ball.h"

namespace district_display {
constexpr int W=1280,H=720,NPIX=W*H;
constexpr float support=.36f,guard=support+.002f; // world metres, extra margin for float boxes

struct alignas(16) Hit {
    float p,q; // projected center, squared half-chord
    int id,moved;
};
struct Params {
    unsigned long long handle; // stress_optix::launch writes this first field
    const float3 *xyz,*positions; // immutable and live centers indexed by particle id
    const half *nd,*rgb; // checkpoint normal + density, 4 color triplets
    const unsigned char* detached;
    const int* ids; // live GAS primitive -> particle id, including settled particles
    float3 eye,forward,right,up;
    orb::Sphere primary,incoming;
    int intact;
    Hit* hits;
    int capacity,pitch;
    int *overflow,*retryIn,*retryOut;
    float3 *image,*bare;
};
} // namespace district_display
