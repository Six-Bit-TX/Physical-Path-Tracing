#pragma once
#include "stress_params.h"
#include "stress_optix.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>

// Include from a single CUDA translation unit. The caller owns cells, first,
// broken and the per-view poses. Optical data and BVHs live for the session.
namespace display {
namespace detail {
constexpr size_t sites=1440672488;
constexpr int anchors=112428921;
constexpr int block=256;
constexpr float guard=.362f;  // .36 m support + margin for float world coordinates
struct Box { float3 lo,hi; };
static_assert(sizeof(Box)==24 && sizeof(Hit)==16 && sizeof(uchar3)==3);
using Clock=std::chrono::steady_clock;
inline double ms(Clock::time_point a,Clock::time_point b) {
    return std::chrono::duration<double,std::milli>(b-a).count();
}
inline void requireCuda(cudaError_t status) {
    if (status!=cudaSuccess)
        throw std::runtime_error(std::string("MatrixCity renderer: ")+cudaGetErrorString(status));
}

template<class T> struct Device {
    T* p{};
    size_t count{};
    void clear() {
        if (p) requireCuda(cudaFree(p));
        p=nullptr;
        count=0;
    }
    T* reserve(size_t n) {
        if (n>count) {
            clear();
            requireCuda(cudaMalloc(&p,n*sizeof(T)));
            count=n;
        }
        return p;
    }
    ~Device() { if (p) cudaFree(p); }
};
struct Host {
    unsigned char* p{};
    explicit Host(size_t bytes) { requireCuda(cudaMallocHost(&p,bytes)); }
    ~Host() { if (p) cudaFreeHost(p); }
};

// Read the next piece while the previous transfer is in flight. Each array
// starts and ends at a synchronization boundary so no staging slot escapes.
template<class T> void readTable(const char* dir,const char* name,Device<T>& dest,size_t n,
                                Host* tail=nullptr,size_t tailBytes=0) {
    auto path=std::filesystem::path(dir)/name;
    const size_t bytes=n*sizeof(T);
    if (std::filesystem::file_size(path)!=bytes+tailBytes)
        throw std::runtime_error("Unexpected byte count for "+path.string());
    std::unique_ptr<FILE,decltype(&std::fclose)> file(std::fopen(path.c_str(),"rb"),&std::fclose);
    if (!file) throw std::runtime_error("Cannot open "+path.string());
#ifdef TRAVERSE_CITY
    // The encounter is on the eastern side of the sorted checkpoint.
    // Keep the high-x suffix on the GPU and the prefix in mapped RAM.
    if (tailBytes && (!tail || std::fread(tail->p,1,tailBytes,file.get())!=tailBytes))
        throw std::runtime_error("Short host read from "+path.string());
    tailBytes=0;
#endif
    auto output=reinterpret_cast<unsigned char*>(dest.reserve(n));
    constexpr size_t chunk=128u<<20;
    Host stage(2*chunk);
    for (size_t at=0;at<bytes;at+=chunk) {
        auto page=stage.p+(at/chunk%2)*chunk;
        const size_t take=std::min(chunk,bytes-at);
        if (std::fread(page,1,take,file.get())!=take)
            throw std::runtime_error("Short read from "+path.string());
        requireCuda(cudaStreamSynchronize(0));
        requireCuda(cudaMemcpyAsync(output+at,page,take,cudaMemcpyHostToDevice,0));
    }
    requireCuda(cudaStreamSynchronize(0));
    if (tailBytes && (!tail || std::fread(tail->p,1,tailBytes,file.get())!=tailBytes))
        throw std::runtime_error("Short host read from "+path.string());
}

// Quantize only the local bounding box for moving geometry. All support
// intersections, positions and colors still use full checkpoint precision.
__device__ inline unsigned quant(float lo,float hi,float origin) {
    unsigned a=unsigned(__float2int_rd(__saturatef(lo-origin)*31.f));
    unsigned b=unsigned(__float2int_ru(__saturatef(hi-origin)*31.f));
    return a|(b<<5);
}
__global__ void stationaryBoxes(const float3* xyz,const short4* cells,const unsigned* first,
                                Box* boxes,unsigned* bounds) {
    int lane=threadIdx.x%32;
    int id=blockIdx.x*(block/32)+threadIdx.x/32;
    if (id>=anchors) return;
    float3 lo=make_float3(1.e10f,1.e10f,1.e10f),hi=orb::mul(lo,-1.f);
    unsigned end=first[id+1];
    for (unsigned k=first[id]+lane;k<end;k+=32) {
        float3 p=orb::add(orb::mul(xyz[k],12.5f),make_float3(512,-205,4));
        lo=make_float3(fminf(p.x,lo.x),fminf(p.y,lo.y),fminf(p.z,lo.z));
        hi=make_float3(fmaxf(p.x,hi.x),fmaxf(p.y,hi.y),fmaxf(p.z,hi.z));
    }
    for (int s=16;s;s>>=1) {
        lo.x=fminf(lo.x,__shfl_down_sync(~0u,lo.x,s));
        lo.y=fminf(lo.y,__shfl_down_sync(~0u,lo.y,s));
        lo.z=fminf(lo.z,__shfl_down_sync(~0u,lo.z,s));
        hi.x=fmaxf(hi.x,__shfl_down_sync(~0u,hi.x,s));
        hi.y=fmaxf(hi.y,__shfl_down_sync(~0u,hi.y,s));
        hi.z=fmaxf(hi.z,__shfl_down_sync(~0u,hi.z,s));
    }
    if (lane==0) {
        short4 c=cells[id];
        bounds[id]=quant(lo.x,hi.x,c.x)|(quant(lo.y,hi.y,c.y)<<10)|(quant(lo.z,hi.z,c.z)<<20);
        float3 margin=make_float3(guard,guard,guard);
        boxes[id]={orb::sub(lo,margin),orb::add(hi,margin)};
    }
}
__device__ inline float3 corner(unsigned w) {
    return make_float3(float(w&31),float((w>>10)&31),float((w>>20)&31));
}
__device__ inline float3 absolute(float3 p) {
    return make_float3(fabsf(p.x),fabsf(p.y),fabsf(p.z));
}
__global__ void movingBoxes(const Pose* poses,int n,const unsigned* bounds,Box* boxes) {
    int i=blockIdx.x*block+threadIdx.x;
    if (i>=n) return;
    using namespace orb;
    Pose b=poses[i];
#ifdef TRAVERSE_CITY
    float3 margin=make_float3(guard,guard,guard);
    boxes[i]={orb::sub(b.p,margin),orb::add(b.p,margin)};
#else
    unsigned packed=bounds[b.id];
    float3 lo=corner(packed),hi=corner(packed>>5);
    float3 mid=sub(mul(add(lo,hi),1.f/62.f),make_float3(.5f,.5f,.5f));
    float3 c=add(b.p,rotate(mid,b.q,1.f));
    float3 h=mul(sub(hi,lo),1.f/62.f);
    // Half-widths of an oriented box in world axes are |R|*h. The optical
    // radius is isotropic, so it can be added after the rotation.
    float3 e=make_float3(guard,guard,guard);
    e=add(e,absolute(rotate(make_float3(h.x,0,0),b.q,1.f)));
    e=add(e,absolute(rotate(make_float3(0,h.y,0),b.q,1.f)));
    e=add(e,absolute(rotate(make_float3(0,0,h.z),b.q,1.f)));
    boxes[i]={sub(c,e),add(c,e)};
#endif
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

// A sparse set of invalidated pixels can put one long ray in every
// warp. Pack those paths at the start of the launch and cache hits at
// the end. Both sets retain their exact original image coordinates.
__global__ void orderRays(Paths path,int* order,int* count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int tile=((i/W)/path.side)*(W/path.side)+(i%W)/path.side;
    bool replay=path.dirty[tile]>path.limit[i] && path.count[i]<=RECORDS;
    unsigned lanes=__ballot_sync(~0u,replay);
    int group=replay?1:0;
    // Allocate contiguous spans in each of the two work queues.
    unsigned mask=replay?lanes:~lanes;
    unsigned lower=mask&((1u<<(threadIdx.x&31))-1);
    int base=0;
    if(!lower)base=atomicAdd(count+group,__popc(mask));
    int slot=__shfl_sync(mask,base,__ffs(mask)-1)+__popc(lower);
    order[replay?NPIX-1-slot:slot]=i;
}
static_assert(NPIX%block==0);
struct Session {
    Params params{};
    int frozen=0;
    stress_optix::Scene* scene{};
    Device<float3> xyz,image,bare;
    Device<half> nd,rgb;
    std::unique_ptr<Host> hostRgb;
    Device<unsigned> bounds;
    Device<Box> moved;
    Device<Hit> hits;
    Device<int> overflow,lists[3];
    Device<uchar3> output;
    Host stage{6*NPIX};
    ~Session() { stress_optix::destroy(scene); }

    void resize(int capacity) {
        params.hits=hits.reserve(size_t(capacity)*NPIX);
        params.capacity=capacity;
    }
};
static Session* current{};
}

inline void release() {
    delete detail::current;
    detail::current=nullptr;
}

inline void init(const char* pack,const char* ptx,const short4* gpu_cells,
                 const unsigned* gpu_first,const int* gpu_broken) {
    using namespace detail;
    if (current) throw std::runtime_error("Renderer already initialized");
    requireCuda(cudaSetDevice(0));
    auto s=std::make_unique<Session>();
    auto& p=s->params;
    p.cells=gpu_cells;
    p.first=gpu_first;
    p.broken=gpu_broken;
    readTable(pack,"xyz.bin",s->xyz,sites);
    p.xyz=s->xyz.p;
    {
        Device<Box> fixed;
        fixed.reserve(anchors);
        s->bounds.reserve(anchors);
        stationaryBoxes<<<(anchors+block/32-1)/(block/32),block>>>(p.xyz,p.cells,p.first,
                                                                   fixed.p,s->bounds.p);
        requireCuda(cudaGetLastError());
        s->scene=stress_optix::create(ptx,reinterpret_cast<const float*>(fixed.p),anchors);
    }
    readTable(pack,"nd.bin",s->nd,sites*4);
    // The x-sorted checkpoint prefix fits in VRAM alongside the physics,
    // static and dynamic BVHs and ray buffers. The shader can fetch any
    // coefficient past the split directly from pinned RAM using UVA.
#ifdef TRAVERSE_CITY
    constexpr size_t resident=448ul<<20;
#else
    constexpr size_t resident=960ul<<20;
#endif
    constexpr size_t tailBytes=(sites-resident)*12*sizeof(half);
    s->hostRgb=std::make_unique<Host>(tailBytes);
    readTable(pack,"rgb.bin",s->rgb,resident*12,s->hostRgb.get(),tailBytes);
    half* mapped{};
    requireCuda(cudaHostGetDevicePointer(&mapped,s->hostRgb->p,0));
    p.host_rgb=mapped;
    p.gpu_sites=int(resident);
#ifdef TRAVERSE_CITY
    p.gpu_sites=int(sites-resident); // split at first GPU-resident site
#endif
    p.nd=s->nd.p;
    p.rgb=s->rgb.p;
    p.image=s->image.reserve(NPIX);
    p.bare=s->bare.reserve(NPIX);
    p.overflow=s->overflow.reserve(2);
    for(auto& l:s->lists)l.reserve(NPIX);
    s->output.reserve(2*NPIX);
#ifdef TRAVERSE_CITY
    s->resize(144);
#else
    s->resize(320);
#endif
    current=s.release();
}

inline void show(Paths paths,const float* camera12,orb::Sphere ball,int intact,const Pose* gpuPoses,int n,
                 unsigned char* rgb,unsigned char* bare,double* stats,int captured=0) {
    using namespace detail;
    if (!current || !camera12 || !rgb || !stats || n<0 || (n && !gpuPoses))
        throw std::runtime_error("Invalid renderer state or view");
    auto& s=*current;
    auto& p=s.params;
    auto t0=Clock::now();
    p.intact=intact;
    p.paths=paths;
    p.ball=ball;
    p.poses=gpuPoses;
    std::memcpy(&p.eye,camera12,12);
    std::memcpy(&p.forward,camera12+3,12);
    std::memcpy(&p.right,camera12+6,12);
    std::memcpy(&p.up,camera12+9,12);
    if (intact) n=0;
    if(intact)captured=0;
    if(captured<s.frozen)s.frozen=0;
    // Accumulate captured bodies in a stable prefix. Rebuild that GAS in
    // geometric batches. Until the next build, its tail stays in the
    // live GAS. This keeps a single settled index and bounds overlap.
    int offset=s.frozen;
    if(captured-s.frozen >= std::max(32768,s.frozen/8)){
        offset=0;s.frozen=captured;
    }
    if (n>offset) {
        if (size_t(n)>s.moved.count)
            s.moved.reserve(std::max({size_t(n),s.moved.count*5/4,size_t(65536)}));
        movingBoxes<<<(n-offset+block-1)/block,block>>>(gpuPoses+offset,n-offset,s.bounds.p,s.moved.p+offset);
        requireCuda(cudaGetLastError());
    }
    stress_optix::buildDynamic(s.scene,reinterpret_cast<const float*>(s.moved.p),n,s.frozen);
    requireCuda(cudaStreamSynchronize(0));
    auto t1=Clock::now();
    // Reuse the main hit buffer for a compact set of overflowing rays.
    // Never drop a support, even for dense piles of coincident debris.
    int retries=0;
    p.retryIn=nullptr;
    p.retryOut=s.lists[0].p;
    p.pitch=NPIX;
    p.capacity=int(std::min(size_t(512),s.hits.count/NPIX));
    if(p.paths.mode==2){
        requireCuda(cudaMemsetAsync(p.paths.reused,0,sizeof(int),0));
        requireCuda(cudaMemsetAsync(p.overflow,0,2*sizeof(int),0));
        p.retryIn=s.lists[2].p;
        orderRays<<<NPIX/block,block>>>(p.paths,p.retryIn,p.overflow);
        // Cached rays never touch the hit buffer. Divide the same storage
        // among only the unresolved prefix, with warp-aligned stride.
        int outstanding;
        requireCuda(cudaMemcpy(&outstanding,p.overflow,sizeof(int),cudaMemcpyDeviceToHost));
        p.pitch=std::max(32,(outstanding+31)&~31);
        p.capacity=int(std::min(size_t(1024),s.hits.count/p.pitch));
    }
    for (;;) {
        requireCuda(cudaMemsetAsync(p.overflow,0,2*sizeof(int),0));
        stress_optix::launch(s.scene,&p,sizeof(p),retries?p.pitch:W,retries?1:H);
        int need[2]{};
        requireCuda(cudaMemcpy(need,p.overflow,sizeof(need),cudaMemcpyDeviceToHost));
        if (!need[1]) break;
        p.pitch=need[1];
        p.capacity=std::max({need[0],p.capacity*2,int(std::min(size_t(1024),s.hits.count/p.pitch))});
        p.hits=s.hits.reserve(size_t(p.capacity)*p.pitch);
        p.retryIn=p.retryOut;
        p.retryOut=s.lists[(++retries)&1].p;
    }
    bool pair=!intact && bare;
    finish<<<dim3((NPIX+block-1)/block,pair?2:1),block>>>(p.image,p.bare,s.output.p);
    requireCuda(cudaGetLastError());
    requireCuda(cudaStreamSynchronize(0));
    auto t2=Clock::now();
    constexpr size_t frameBytes=3*NPIX;
    requireCuda(cudaMemcpy(s.stage.p,s.output.p,frameBytes*(pair?2:1),cudaMemcpyDeviceToHost));
    std::memcpy(rgb,s.stage.p,frameBytes);
    if (pair) std::memcpy(bare,s.stage.p+frameBytes,frameBytes);
    auto t3=Clock::now();
    stats[0]=n;
    stats[1]=ms(t0,t1);
    stats[2]=ms(t1,t2);
    stats[3]=ms(t2,t3);
    stats[4]=p.capacity;
    stats[5]=retries;
}
}
