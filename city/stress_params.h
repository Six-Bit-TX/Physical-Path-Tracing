#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "ball.h"
constexpr int W=1280, H=720, NPIX=W*H;
struct Pose {float3 p; int id; float4 q;}; // world metres, original anchor index, world orientation
struct Hit {float p,q; int k,body;}; // projected centre, chord^2/4, CSR site id, -1 or pose index
// Recover a fixed-view optical path without caching any lit color.
// A changed support invalidates all possibly intersecting camera rays.
constexpr int RECORDS=32, SIDE=2, TILES=(W/SIDE)*(H/SIDE);
struct Segment {float4 chord; float4 material;};
struct Paths {
    Segment* layers;
    unsigned *dirty,*limit;
    int side;
    unsigned char* count;
    int* reused;
    int mode; // 0 retrace, 1 record, 2 invalidate and reuse
};
struct Params {
    // The first field must be the handle for the host ABI.
    unsigned long long handle;
    const short4 *cells; // x,y,z,count
    const unsigned *first;
    const float3 *xyz;  // all original checkpoint coordinates, world = 12.5 * xyz + (512,-205,4)
    const half *nd,*rgb; // [N,4] and [N,12] half, original units
    const half *host_rgb; // Remaining coefficients in mapped host RAM
    int gpu_sites;
    const int *broken; // length #anchors, -1 intact else released
    const Pose *poses; // dynamic GAS primitive -> pose
    float3 eye,forward,right,up; // world metres. d=normalize(forward + right*u + up*v)
    orb::Sphere ball;
#ifdef TRAVERSE_CITY
    // Animated sites are keyed by packed index, independently of the
    // metre bins that accelerate the static checkpoint.
    const unsigned *removed;
    orb::Sphere incoming;
    int cropTest; // diagnostic only, keep just the original observer volume
    float east,north;
#endif
    int intact; // if 1 ignore all damage and don't use ball
    int capacity;
    Paths paths;
    Hit *hits; // capacity*NPIX entries
    int *overflow; // maximum required ray list size and count of retries
    int *retryIn,*retryOut;
    int pitch;
    float3 *image, *bare; // full & damage-only. if intact, image only.
};
