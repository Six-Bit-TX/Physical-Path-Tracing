#pragma once

// Include after district.cu for mix(). One block per district. The block
// size is the number K of equal, 5 m diameter balls (8, 16, ..., 1024).
// Their offscreen approach has elastic longitudinal contacts and no drag.
namespace rail {
constexpr int units = 120000;   // coordinate units per metre at 120 Hz
constexpr int capacity = 1024;

// Ball i is physically at y = q/units - 5*(K-1-i). Removing the diameters
// turns a touching pair into two points at the same q. Speed v is in mm/s,
// so each tick adds exactly v to q. Index 0 is at the back of the queue.
struct Ball { int q, v; };
struct Launch {
    int tick;                  // 1-based end of the handoff tick, 0 while pending
    float y, speed;            // state at that boundary, before street dynamics
    int contacts;
    unsigned hash;             // XOR of fingerprints of (struck ball, contact tick)
};

__device__ unsigned contact(int i, int tick){
    return mix(unsigned(i)*0x9e3779b9u + unsigned(tick));
}

__global__ void init(Ball* rods, Launch* shots, int suppress){
    int d=blockIdx.x, i=threadIdx.x, k=blockDim.x;
    // Seed gaps between centres beyond one diameter in [35,145] mm.
    // The largest possible relative motion is under 29 mm/tick.
    __shared__ int gaps[capacity];
    gaps[i]=(i==k-1) ? 0 : 120*(35+int(mix((d<<10)|i)%111));
    __syncthreads();
    for(int stride=1;stride<k;stride*=2){
        int extra=i+stride<k ? gaps[i+stride] : 0;
        __syncthreads();
        gaps[i]+=extra;
        __syncthreads();
    }
    int speed=2+18*i/(k-1);
    if(i==0){
        if(d!=suppress) speed=(d%2 ? 3240 : 1480) + (d<2 ? 0 : int(mix(d)%240));
        shots[d]={};
    }
    rods[d*k+i]={-8*units-gaps[i],speed};
}

// In one dimension, two equal masses exchange velocities on contact.
// Their free rays cross, while material IDs remain in spatial order. All
// rays except the rear one are in nondecreasing speed order, so those rays
// never meet each other. A query at the street can test the last crossing
// first. Only if it matters do we resolve all K-1 supporting contact times.
__global__ void query(const Ball* rods, Launch* shots, const int* deadlines){
    int d=blockIdx.x, i=threadIdx.x, k=blockDim.x;
    const Ball* row=rods+d*k;
    Ball rear=row[0], front=row[k-1];
    int relative=rear.v-front.v;
    if(relative<=0)return;
    int tick=(front.q-rear.q+relative-1)/relative;
    if(tick>deadlines[d])return;

    __shared__ unsigned bits[capacity];
    unsigned stamp=0;
    if(i){
        Ball b=row[i];
        int dv=rear.v-b.v;
        stamp=contact(i,(b.q-rear.q+dv-1)/dv);
    }
    bits[i]=stamp;
    for(int s=k/2;s;s/=2){
        __syncthreads();
        if(i<s)bits[i]^=bits[i+s];
    }
    if(i==0)shots[d]={tick,float(rear.q+tick*rear.v)/units,float(rear.v)/1000.f,k-1,bits[0]};
}

// Independent forward integrator. At most one adjacent pair can touch
// on a tick. Exchanging both predicted coordinates and velocities keeps
// the fraction of the tick after impact, including exact touches.
__device__ bool passed(Ball left, Ball right){
    return left.q>right.q || (left.q==right.q && left.v>right.v);
}

__global__ void step(Ball* rods, Launch* shots, int t){
    int d=blockIdx.x, i=threadIdx.x, k=blockDim.x;
    Launch& launch=shots[d];
    // After handoff all remaining velocities are ordered. The trailing
    // balls coast forever and are never in the street's collision domain.
    if(launch.tick)return;
    Ball b=rods[d*k+i];
    __shared__ Ball predicted[2][capacity];
    #pragma unroll
    for(int j=1;j<=4;j++){
        Ball* row=predicted[j&1];
        b.q+=b.v;
        row[i]=b;
        __syncthreads();
        if(i && passed(row[i-1],b)){
            b=row[i-1];
            atomicAdd(&launch.contacts,1);
            atomicXor(&launch.hash,contact(i,t+j));
            if(i==k-1){
                launch.tick=t+j;
                launch.y=float(b.q)/units;
                launch.speed=float(b.v)/1000.f;
            }
        }else if(i+1<k && passed(b,row[i+1])){
            b=row[i+1];
        }
    }
    rods[d*k+i]=b;
}
} // namespace rail
