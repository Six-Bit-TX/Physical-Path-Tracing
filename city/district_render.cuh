#pragma once
#include "district_params.h"
#include "stress_optix.h"
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

// Include from one CUDA translation unit. The caller owns the immutable
// checkpoint sites and both solvers' physical states for the session.
namespace district_display {
namespace detail {
constexpr int block=256;
struct Box {float3 lo,hi;};
static_assert(sizeof(Box)==24 && sizeof(Hit)==16 && sizeof(uchar3)==3);

inline void requireCuda(cudaError_t status) {
    if(status!=cudaSuccess)
        throw std::runtime_error(std::string("District renderer: ")+cudaGetErrorString(status));
}
template<class T> struct Device {
    T* p{};
    size_t count{};
    T* reserve(size_t n) {
        if(n>count) {
            if(p) requireCuda(cudaFree(p));
            p=nullptr;
            count=0;
            requireCuda(cudaMalloc(&p,n*sizeof(T)));
            count=n;
        }
        return p;
    }
    ~Device() { if(p) cudaFree(p); }
};

// Both GASes use the same support radius. Each live primitive follows its
// actual site, even after the particle leaves the original district.
__global__ void boxes(int n,const float3* xyz,const int* ids,Box* out) {
    int i=blockIdx.x*block+threadIdx.x;
    if(i>=n)return;
    float3 p=xyz[ids?ids[i]:i];
    float3 margin=make_float3(guard,guard,guard);
    out[i]={orb::sub(p,margin),orb::add(p,margin)};
}

// Native-resolution contrast filter. Reflect out-of-bounds samples, then
// weight each second difference by its opposite neighbors' RGB contrast.
__device__ inline float3 sample(const float3* image,int i) {
    float3 c=image[i];
    return make_float3(__saturatef(c.x),__saturatef(c.y),__saturatef(c.z));
}
__device__ inline float3 smooth(float3 center,float3 a,float3 b) {
    float contrast=(a.x+a.y+a.z-b.x-b.y-b.z)*(255.f/288.f);
    float weight=.18f/(1.f+contrast*contrast);
    return orb::mul(orb::sub(orb::add(a,b),orb::mul(center,2.f)),weight);
}
__device__ inline unsigned char byte(float x) {
    return static_cast<unsigned char>(__float2uint_rn(255.f*__saturatef(x)));
}
__global__ void finish(const float3* rgb,const float3* bare,uchar3* output) {
    int i=blockIdx.x*block+threadIdx.x;
    if (i>=NPIX) return;
    const float3* image=blockIdx.y ? bare : rgb;
    int x=i%W;
    float3 c=sample(image,i);
    float3 a=smooth(c,sample(image,i+(x==0 ? 1 : -1)),sample(image,i+(x==W-1 ? -1 : 1)));
    float3 b=smooth(c,sample(image,i+(i<W ? W : -W)),sample(image,i+(i>=NPIX-W ? -W : W)));
    float3 y=orb::add(orb::add(c,a),b);
    output[blockIdx.y*NPIX+i]=make_uchar3(byte(y.x),byte(y.y),byte(y.z));
}

struct Session {
    Params params{};
    int n{};
    stress_optix::Scene* scene{};
    Device<float3> image,bare;
    Device<Box> moved;
    Device<Hit> hits;
    Device<int> overflow,lists[2];
    Device<uchar3> output;
    unsigned char* stage{};
    ~Session(){
        stress_optix::destroy(scene);
        if(stage) cudaFreeHost(stage);
    }
};
static Session* current{};
}

inline void release() {
    delete detail::current;
    detail::current=nullptr;
}

inline void init(const char* ptx,int n,const float3* xyz,const half* nd,const half* rgb) {
    using namespace detail;
    if(current || !ptx || n<=0 || !xyz || !nd || !rgb)
        throw std::runtime_error("Invalid district renderer initialization");
    requireCuda(cudaSetDevice(0));
    auto s=std::make_unique<Session>();
    auto& p=s->params;
    s->n=n;
    p.xyz=xyz;
    p.nd=nd;
    p.rgb=rgb;
    {
        Device<Box> fixed;
        fixed.reserve(n);
        boxes<<<(n+block-1)/block,block>>>(n,xyz,nullptr,fixed.p);
        requireCuda(cudaGetLastError());
        s->scene=stress_optix::create(ptx,reinterpret_cast<const float*>(fixed.p),n);
    }
    p.image=s->image.reserve(NPIX);
    p.bare=s->bare.reserve(NPIX);
    p.overflow=s->overflow.reserve(2);
    for(auto& list:s->lists)list.reserve(NPIX);
    p.hits=s->hits.reserve(size_t(128)*NPIX);
    s->output.reserve(2*NPIX);
    requireCuda(cudaMallocHost(&s->stage,6*NPIX));
    current=s.release();
}

inline void show(const float* cam12,orb::Sphere primary,orb::Sphere incoming,int intact,
                 const unsigned char* detached,const float3* positions,int released,
                 const int* ids,unsigned char* rgbOut,unsigned char* bareOut) {
    using namespace detail;
    if(!current || !cam12 || !rgbOut || released<0 || released>current->n ||
       (!intact && (!detached || (released && (!positions || !ids)))))
        throw std::runtime_error("Invalid district renderer state or view");
    auto& s=*current;
    auto& p=s.params;
    p.intact=intact;
    p.primary=primary;
    p.incoming=incoming;
    p.detached=detached;
    p.positions=positions;
    p.ids=ids;
    std::memcpy(&p.eye,cam12,sizeof(float3));
    std::memcpy(&p.forward,cam12+3,sizeof(float3));
    std::memcpy(&p.right,cam12+6,sizeof(float3));
    std::memcpy(&p.up,cam12+9,sizeof(float3));
    if(intact) released=0;
    if(released) {
        if(size_t(released)>s.moved.count)
            s.moved.reserve(std::max({size_t(released),s.moved.count*5/4,size_t(65536)}));
        boxes<<<(released+block-1)/block,block>>>(released,positions,ids,s.moved.p);
        requireCuda(cudaGetLastError());
    }
    stress_optix::buildDynamic(s.scene,reinterpret_cast<const float*>(s.moved.p),released);

    // Dense clusters can exceed the initial capacity. Compact the affected
    // ray indices and grow their individual lists until no support is lost.
    int retries=0;
    p.retryIn=nullptr;
    p.retryOut=s.lists[0].p;
    p.pitch=NPIX;
    p.capacity=128;
    for(;;) {
        requireCuda(cudaMemsetAsync(p.overflow,0,2*sizeof(int),0));
        stress_optix::launch(s.scene,&p,sizeof(p),retries?p.pitch:W,retries?1:H);
        int need[2]{};
        requireCuda(cudaMemcpy(need,p.overflow,sizeof(need),cudaMemcpyDeviceToHost));
        if(!need[1]) break;
        p.pitch=need[1];
        p.capacity=std::max({need[0],p.capacity*2,int(std::min(size_t(1024),s.hits.count/p.pitch))});
        p.hits=s.hits.reserve(size_t(p.capacity)*p.pitch);
        p.retryIn=p.retryOut;
        p.retryOut=s.lists[(++retries)&1].p;
    }
    bool pair=!intact && bareOut;
    finish<<<dim3((NPIX+block-1)/block,pair?2:1),block>>>(p.image,p.bare,s.output.p);
    requireCuda(cudaGetLastError());
    constexpr size_t frameBytes=3*NPIX;
    requireCuda(cudaMemcpy(s.stage,s.output.p,frameBytes*(pair?2:1),cudaMemcpyDeviceToHost));
    std::memcpy(rgbOut,s.stage,frameBytes);
    if(pair) std::memcpy(bareOut,s.stage+frameBytes,frameBytes);
}
} // namespace district_display
