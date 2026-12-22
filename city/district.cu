// Coupled 64 m districts. Both schedules use these same kernels and buffers.
// The launch index has one entry per breakable optical site. Upper stories
// lose support when their lower wall in the same square metre is struck.
#include "district_render.cuh"
#include <cmath>
#include <fstream>
#include <vector>
#include <cstdint>

namespace {
using byte=unsigned char;
using U64=unsigned long long;
#ifdef EVENT_STREET
constexpr int ticks=10240;
#else
constexpr int ticks=7200;
#endif
#ifdef OVERHEAD_CITY
constexpr int maxD=2048, delay=960, bins=64, slots=32768;
constexpr int observedDistricts=0; // used only by the coarse debris experiment
constexpr float dt=1.f/120, R=5.f, r=district_display::support, ground=.61f, cz=ground+R;
__host__ __device__ float lane(int){return 32.f;}
constexpr int intervals=640; // 1/8 m bins, from -8 m to 72 m
__host__ __device__ int edgeBin(float y){
    return y<=-8.f?0:(y>=71.875f?intervals-1:int((y+8.f)*8.f));
}
#else
constexpr int maxD=1024, delay=960, bins=64, slots=32768;
#ifdef TRAVERSE_CITY
constexpr int observedDistricts=2; // both contiguous halves of the 128 m road
#else
constexpr int observedDistricts=1;
#endif
constexpr float dt=1.f/120, R=2.5f, r=district_display::support, ground=.61f, cz=ground+R;
// The observer road skirts the front of a building. Other lanes use the crop centre.
__host__ __device__ float lane(int district){return district?32.f:26.6f;}
#endif
struct State {
    float y,v,angle;
    int count[2],broken,contact,arrivals,grain,direct,loss,first;
#ifdef OVERHEAD_CITY
    float previous;
#endif
};
struct Item {int id,parent;};
struct World {
    float3 *xyz,*pos,*vel;
    byte *free;
    State *s;
    int *ready[2],*released,*bin,*wave;
    Item *items;
    U64 *low,*high;
    int n,mode;
#ifdef OVERHEAD_CITY
    int *edges, *releasedAt;
    Item *entries;
    U64 *visits;
    // Recording only. Once asleep a site never moves again in this model.
    int *sleeping, *sleepCount;
#ifdef PPT_QUERY
    const int *history;
#endif
#ifdef PPT_QUEUES
    const int *laneOrder;
#endif
#endif
    __host__ __device__ bool paired() const {return mode==2 && n>1;}
};
World w{};
int t=0;
std::vector<void*> workspace,session;
std::vector<int> off,binsHost;
std::vector<float3> points;
std::vector<Item> list;
std::string error;
void check(cudaError_t status){
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> T* gpu(size_t n,const T* src=nullptr,bool fixed=false){
    T* ptr;
    check(cudaMalloc(&ptr,n*sizeof(T)));
    (fixed?session:workspace).push_back(ptr);
    if(src)check(cudaMemcpy(ptr,src,n*sizeof(T),cudaMemcpyHostToDevice));
    return ptr;
}
void discard(std::vector<void*>& v){for(auto p:v) check(cudaFree(p));v.clear();}
template<class T> std::vector<T> read(const std::string& name,int n){
    std::ifstream f(name,std::ios::binary);
    std::vector<T> a(n);
    if(!f.read((char*)a.data(),size_t(n)*sizeof(T)))throw std::runtime_error("Cannot load "+name);
    return a;
}
void index(){
    list.clear();
    std::vector<std::vector<Item>> table(maxD*bins);
    #pragma omp parallel for schedule(dynamic,4) num_threads(12)
    for(int d=0;d<maxD;d++){
        int parent[64*64];std::fill_n(parent,64*64,-1);
        auto column=[](float3 p){return int(p.y)*64+int(p.x);};
        for(int i=off[d];i<off[d+1];i++){
            auto p=points[i];
            if(p.z<.8f || p.z>cz+R+r)continue;
            float x=p.x-lane(d),z=p.z-cz;
            if(x*x+z*z>=(R+r)*(R+r))continue;
            parent[column(p)]=i;
            table[d*bins+int(p.y)].push_back({i,i});
        }
        for(int i=off[d];i<off[d+1];i++){
            auto p=points[i];
            if(p.z<=cz+R+r || p.z>12) continue;
            int k=parent[column(p)];
            if(k>=0)table[d*bins+int(points[k].y)].push_back({i,k});
        }
    }
    binsHost={0};
    for(auto& v:table){list.insert(list.end(),v.begin(),v.end());binsHost.push_back(list.size());}
}
__host__ __device__ unsigned mix(unsigned x){
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
// The road carries a dissipating pressure signal. Rolling and fracture losses
// feed it. An arriving signal increases resistance; 1/4 is relayed each way.
// A write is never read until 960 ticks later, even across a paired road.
__device__ void advance(World a,int i,int tick){
    State& b=a.s[i];
#ifdef OVERHEAD_CITY
    b.previous=b.y;
#endif
    int incoming=0;
    if(a.mode && tick>=delay){
        const int* src=a.wave+(tick-delay)*a.n;
#ifdef PPT_QUERY
        if(a.history)src=a.history+(tick-delay)*a.n;
#endif
        if(i)incoming+=src[i-1];
        if(i+1<a.n)incoming+=src[i+1];
        b.arrivals+=incoming>0;
    }
    // Effective rolling inertia K = 350000 v^2 J. 2 J per release;
    // the delayed, dimensionless rail pressure modulates rolling drag.
    const float energy=350000.f*b.v*b.v;
    const float loss=fminf(energy,energy*8e-6f+2.f*b.loss);
    b.loss=0;
    b.v=copysignf(sqrtf((energy-loss)/350000.f),b.v)*expf(-2e-8f*incoming);
    a.wave[tick*a.n+i]=int(16.f*loss)+incoming/4;
    b.y+=dt*b.v;
    // A feeder ball in the event experiment enters from below the road.
    if(b.y<R && b.v<0){b.y=2*R-b.y;b.v=fabsf(b.v)*.82f;}
    const float upper=(a.paired()?128.f:64.f)-R;
    if(b.y>upper){b.y=2*upper-b.y;b.v=-fabsf(b.v)*.82f;}
    b.count[(tick+1)&1]=0;
}
__global__ void roll(World a,int tick){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*(a.paired()?2:1);
    if(i>=a.n)return;
    State& b=a.s[i];float old=b.y;
    advance(a,i,tick);
    if(a.paired()){
        State& c=a.s[i+1];float prev=c.y;
        advance(a,i+1,tick);
        float overlap=b.y+c.y-(128.f-2*R);
        if(overlap>0){
            b.y-=overlap*.5f;c.y-=overlap*.5f;
            float closing=b.v+c.v;
            if(closing>0){
                b.v-=.95f*closing;c.v-=.95f*closing;
                b.contact++;c.contact++;
            }
        }
        c.angle+=(c.y-prev)/R;
    }
    b.angle+=(b.y-old)/R;
}
template<bool omitRemote=false>
__device__ void strike(World a,int tick,int d,int source,float y,float speed){
    if(y < -R-r || y>=64+R+r)return;
    State& b=a.s[d];
    int lo=a.bin[bins*d+max(0,int(y-R-r))], hi=a.bin[bins*d+min(64,int(y+R+r)+1)];
    const Item* candidates=a.items;
#ifdef OVERHEAD_CITY
    // Only a crossing of an entry face can produce a new strike after
    // tick zero. Pad the sweep to cover root and position round-off.
    if(tick && a.edges){
        float old=a.s[source].previous;
        if(source!=d)old=128.f-old;
        int base=(2*d+int(y<old))*intervals;
        lo=a.edges[base+edgeBin(fminf(old,y)-.01f)];
        hi=a.edges[base+edgeBin(fmaxf(old,y)+.01f)+1];
        candidates=a.entries;
    }
    if(a.visits && !threadIdx.x)a.visits[d]+=hi-lo;
#endif
    for(int k=lo+threadIdx.x+blockDim.x*blockIdx.x;k<hi;k+=blockDim.x*gridDim.x){
        Item e=candidates[k];
        int id=e.id;
        if(a.free[id])continue;
        float3 p=a.xyz[e.parent];
        float dx=p.x-lane(d),dy=p.y-y,dz=p.z-cz;
        if(dx*dx+dy*dy+dz*dz>=(R+r)*(R+r))continue;
        a.free[id]=1;
#ifdef OVERHEAD_CITY
        if(a.releasedAt)a.releasedAt[id]=tick+1;
#endif
        if constexpr(omitRemote){
            // Grains have no return path to the driver, support test or
            // pressure. Preserve the release and the cost to its striker.
            if(d>=observedDistricts){
                atomicAdd(&b.broken,1);
                atomicAdd(&a.s[source].loss,1);
                continue;
            }
        }
        unsigned u=mix(id);bool column=id!=e.parent;
        float f=column?.45f:1.f;
        a.pos[id]=a.xyz[id];
        float vx=dx*.82f+float(int(u&255)-128)*.009f;
        a.vel[id]={vx*f,(1.35f*speed+(int((u>>8)&255)-128)*.007f)*f,
                   column?-.2f:1.25f+.013f*((u>>16)&255)};
        int base=a.bin[d*bins];
        a.released[base+atomicAdd(&b.broken,1)]=id;
        a.ready[tick&1][base+atomicAdd(&b.count[tick&1],1)]=id;
        if(!column)atomicAdd(&b.direct,1);
        atomicAdd(&a.s[source].loss,1);
        atomicMin(&b.first,tick);
    }
}
// Separate launches for home and visitor so two contacting balls cannot
// detach a shared site twice. Charge the striker for the release.
template<bool omitRemote=false>
__global__ void fracture(World a,int tick,bool visitor){
    int d=blockIdx.y;
    State& b=a.s[visitor?d^1:d];
    strike<omitRemote>(a,tick,d,visitor?(d^1):d,visitor?128-b.y:b.y,visitor?-b.v:b.v);
}
__device__ int cell(float3 p,unsigned shift){
    int x=int(p.x/(2*r)+float(shift&255)/256);
    int y=int(p.y/(2*r)+float((shift>>8)&255)/256);
    int z=int(p.z/(2*r)+float((shift>>16)&255)/256);
#ifdef OVERHEAD_CITY
    return (z*256+y)*128+x;
#else
    return (z*128+y)*128+x;
#endif
}
__device__ float3 sub(float3 a,float3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ void add(float3& v,float3 p,float k){v.x+=k*p.x;v.y+=k*p.y;v.z+=k*p.z;}
__device__ void wall(float& x,float& v,float lo,float hi){
    if(x<lo){x=lo;v=.4f*fabsf(v);}if(x>hi){x=hi;v=-.4f*fabsf(v);}
}
__device__ void repel(int d,float3& p,float3& v,float y,float speed){
    float3 n={p.x-lane(d),p.y-y,p.z-cz};
    float q=dot3(n,n);
    if(q>1e-9f && q<(R+r)*(R+r)){
        float m=rsqrtf(q);add(p,n,(R+r)*m-1.f);
        float closing=dot3(v,n)-speed*n.y;
        if(closing<0)add(v,n,-1.3f*closing*m*m);
    }
}
// Deterministic sparse granular contact. In a shifted grid take one pair
// (min/max original id) per bucket per tick. Reject hash aliases. No
// atomics on floating point accumulators, no global bucket clears per tick.
template<int stage> __device__ void debris_district(World a,int tick,int d){
    int base=a.bin[d*bins];
    State& b=a.s[d];
    int n=b.count[tick&1];
    unsigned shift=mix(tick);
    for(int k=threadIdx.x+blockIdx.x*blockDim.x;k<n;k+=gridDim.x*blockDim.x){
        int id=a.ready[tick&1][base+k];
        float3 p=a.pos[id];
        if constexpr(stage<2){
            int code=cell(p,shift),h=d*slots+(mix(code)&(slots-1));
            U64 time=U64(tick+1)<<32;
            if constexpr(stage==0){
                atomicMax(a.low+h,time|~unsigned(id));atomicMax(a.high+h,time|unsigned(id));
            }else{
                if(unsigned(~a.low[h])!=unsigned(id))continue;
                int j=int(a.high[h]);
                if(j==id || cell(a.pos[j],shift)!=code)continue;
                float3 delta=sub(p,a.pos[j]),rel=sub(a.vel[id],a.vel[j]);
                float q=dot3(delta,delta),closing=dot3(delta,rel);
                if(q>1.e-10f && q<4*r*r && closing<0){
                    float k=-.72f*closing/q;
                    add(a.vel[id],delta,k);add(a.vel[j],delta,-k);
                    atomicAdd(&b.grain,1);
                }
            }
        }else{
            float3 v=a.vel[id];
            v.z-=9.81f*dt;
            add(p,v,dt);
            repel(d,p,v,b.y,b.v);
            if(a.paired())repel(d,p,v,128-a.s[d^1].y,-a.s[d^1].v);
            wall(p.x,v.x,r,64-r);
#ifdef OVERHEAD_CITY
            wall(p.y,v.y,r,128.f-r);
#elif defined(TRAVERSE_CITY)
            // The two visible road halves share a physical lane. A grain
            // keeps its original material ID even if it crosses the join.
            wall(p.y,v.y,r,(d<observedDistricts?128.f:64.f)-r);
#else
            wall(p.y,v.y,r,64-r);
#endif
            bool moving=true;
            if(p.z<=ground+r){
                p.z=ground+r;v.z=.28f*fabsf(v.z);v.x*=.89f;v.y*=.89f;
                if(dot3(v,v)<.0144f){moving=false;v={0,0,0};}
            }
            a.pos[id]=p;a.vel[id]=v;
            if(moving)a.ready[1-(tick&1)][base+atomicAdd(&b.count[1-(tick&1)],1)]=id;
#ifdef OVERHEAD_CITY
            else if(a.sleeping)a.sleeping[base+atomicAdd(a.sleepCount+d,1)]=id;
#endif
        }
    }
}
template<int stage> __global__ void debris(World a,int tick){
    debris_district<stage>(a,tick,blockIdx.y);
}
State host[maxD];
// Per-district, order-independent final fingerprint of every detached site.
// Untouched sites are fixed by the shared checkpoint.
__global__ void fingerprint(World a,U64* out){
    int d=blockIdx.x;
    U64 acc=0;
    for(int j=threadIdx.x;j<a.s[d].broken;j+=blockDim.x){
        int id=a.released[a.bin[d*bins]+j];
        float3 p=a.pos[id],v=a.vel[id];
        U64 h=14695981039346656037ull ^ unsigned(id);
        for(float val:{p.x,p.y,p.z,v.x,v.y,v.z})h=(h^__float_as_uint(val))*1099511628211ull;
        acc^=h;
    }
    atomicXor(out+d,acc);
}
orb::Sphere sphere(float y,float angle,bool enabled){
    return {{lane(0),y,cz,enabled?R:0.f},{-sinf(.5f*angle),0,0,cosf(.5f*angle)}};
}
} // namespace
#define GUARD catch(const std::exception& e){error=e.what();return 1;}return 0;
extern "C" const char* stress_error(){return error.c_str();}
extern "C" int load(const char* dir,const char* ptx){
    try{
        std::string prefix=std::string(dir)+"/";
        off=read<int>(prefix+"offsets.bin",maxD+1);
        points=read<float3>(prefix+"xyz.bin",off.back());
        index();
        check(cudaSetDevice(0));
        if(ptx){
            int m=off[1];
            auto nd=read<half>(prefix+"nd.bin",4*m),rgb=read<half>(prefix+"rgb.bin",12*m);
            district_display::init(ptx,m,gpu(m,points.data(),true),gpu(m*4,nd.data(),true),gpu(m*12,rgb.data(),true));
        }
    }GUARD
}
extern "C" int reset(int n,int mode){
    try{
        if(n<1 || n>maxD || (mode==2 && n>1 && n%2))throw std::runtime_error("Bad road topology");
        discard(workspace);t=0;
        int m=off[n],cap=binsHost[n*bins];
        w={};w.n=n;w.mode=mode;
        for(int i=0;i<n;i++){
            host[i]={};host[i].first=ticks;
            host[i].y=6;host[i].v=(i%2?3.24f:1.48f)+(i<2?0.f:float(mix(i)%240)*.001f);
        }
        w.s=gpu(n,host);w.xyz=gpu(m,points.data());
        w.pos=gpu<float3>(m);w.vel=gpu<float3>(m);w.free=gpu<byte>(m);
        check(cudaMemset(w.free,0,m));
        w.bin=gpu(n*bins+1,binsHost.data());w.items=gpu(cap,list.data());
        w.ready[0]=gpu<int>(cap);w.ready[1]=gpu<int>(cap);w.released=gpu<int>(cap);
        w.low=gpu<U64>(slots*n);w.high=gpu<U64>(slots*n);
        check(cudaMemset(w.low,0,slots*n*sizeof(U64)));check(cudaMemset(w.high,0,slots*n*sizeof(U64)));
        w.wave=gpu<int>(ticks*n);
        check(cudaDeviceSynchronize());
    }GUARD
}
extern "C" int step(double* out){
    try{
        if(t+4>ticks)throw std::runtime_error("End of time horizon");
        int n=w.n;
        dim3 grid(std::clamp(1024/n,2,32),n);
        for(int substep=0;substep<4;substep++,t++){
            roll<<<(n+127)/128,128>>>(w,t);
            fracture<<<grid,128>>>(w,t,false);
            if(w.paired())fracture<<<grid,128>>>(w,t,true);
            debris<0><<<grid,128>>>(w,t);
            debris<1><<<grid,128>>>(w,t);
            debris<2><<<grid,128>>>(w,t);
        }
        check(cudaGetLastError());
        check(cudaMemcpy(host,w.s,n*sizeof(State),cudaMemcpyDeviceToHost));
        auto b=host[0];
        *out++=b.y;*out++=b.v;*out++=b.angle;*out++=b.broken;*out++=b.count[t&1];
        *out++=b.grain;*out++=b.contact;*out++=b.arrivals;
        *out++=w.paired()?128-host[1].y:0;
        *out++=w.paired()?-host[1].v:0;
        *out++=w.paired()?-host[1].angle:0;
        std::fill_n(out,7,0.);
        for(int i=0;i<n;i++){
            auto& s=host[i];
            out[0]+=s.broken;out[1]+=s.count[t&1];out[2]+=s.broken>0;out[3]+=s.grain;
            out[4]+=(i%2==0?s.contact:0);out[5]+=s.direct;
        }
        out[6]=b.direct;
    }GUARD
}
extern "C" int draw(float* cam,int intact,byte* rgb,byte* bare){
    try{
        auto a=sphere(host[0].y,host[0].angle,true);
        auto b=w.paired()?sphere(128-host[1].y,-host[1].angle,true):sphere(0,0,false);
        district_display::show(cam,a,b,intact,w.free,w.pos,host[0].broken,w.released,rgb,bare);
    }GUARD
}
extern "C" int finish(U64* hashes,double* summary,int* edge){
    try{
        auto h=gpu<U64>(w.n);check(cudaMemset(h,0,w.n*sizeof(U64)));
        fingerprint<<<w.n,256>>>(w,h);
        check(cudaGetLastError());
        check(cudaMemcpy(hashes,h,w.n*sizeof(U64),cudaMemcpyDeviceToHost));
        check(cudaMemcpy2D(edge,sizeof(int),w.wave+w.n-1,w.n*sizeof(int),sizeof(int),t,cudaMemcpyDeviceToHost));
        for(int i=0;i<w.n;i++){
            auto& b=host[i];
            *summary++=b.y;*summary++=b.v;*summary++=b.angle;*summary++=b.broken;
            *summary++=b.direct;*summary++=b.count[t&1];*summary++=b.grain;
            *summary++=b.arrivals;*summary++=b.contact;*summary++=b.first;
        }
    }GUARD
}
extern "C" int close_world(){
    try{
        district_display::release();discard(workspace);discard(session);
    }GUARD
}
