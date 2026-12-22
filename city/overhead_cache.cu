// Orthographic first-hit cache for the stationary MatrixCity camera.
// Stream the CSR once. Candidates are left out of the cache even when their
// initial position misses every ray. They can move into a ray later.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/device/device_select.cuh>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Word = unsigned long long;
constexpr int width=2904, height=3400, xmin=-3152, ymin=-1936, ymax=4864;
constexpr int tile=8, nx=2*width/tile, ny=2*height/tile, roads=1024;
constexpr int sites=1440672488, chunk=1<<23;
struct Road { int x,y,flip; };
struct Site { float3 xyz; unsigned rgb, district; };
struct Color { __half coeff[12]; };
static_assert(sizeof(Road)==12 && sizeof(Site)==20 && sizeof(Color)==24);

__device__ unsigned quant(float v){
    return __float2uint_rn(255.f*__saturatef(v));
}

// Evaluate the packed affine color in the (0,0,-1) direction.
__device__ unsigned shade(const Color& c){
    const auto* a=c.coeff;
    return quant(__half2float(a[0])-__half2float(a[9]))<<16 |
           quant(__half2float(a[1])-__half2float(a[10]))<<8 |
           quant(__half2float(a[2])-__half2float(a[11]));
}

__global__ void project(const float3* xyz,const Color* color,int n,
                        const Road* road,const int* owner,Word* fixed,Site* records){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    float3 s=xyz[i];
    float3 p={s.x*12.5f+512.f,s.y*12.5f-205.f,s.z*12.5f+4.f};
    int x=__float2int_rd(p.x)-xmin, y=__float2int_rd(p.y)-ymin;
    records[i]={p,0,~0u};
    if(unsigned(x)>=2*width || unsigned(y)>=2*height)return;

    int j=owner[(y/tile)*nx+x/tile];
    if(j>=0 && p.z>=.8f && p.z<=12.f){
        Road a=road[j];
        float u=a.flip ? p.y-a.y : p.x-a.x;
        float v=a.flip ? p.x-a.x : p.y-a.y;
        if(u>=26.f && u<38.f){
            records[i]={p,shade(color[i]),unsigned(2*j+(v>=64.f))};
            return;
        }
    }
    // A .36 m sphere can hit at most one ray on this 2 m lattice.
    int px=x/2,py=height-1-y/2;
    float dx=p.x-(xmin+2*px+1),dy=p.y-(ymax-2*py-1);
    float q=.36f*.36f-dx*dx-dy*dy;
    if(q<=0)return;
    float depth=p.z+sqrtf(q);
    Word key=(Word(__float_as_uint(16.f+depth))<<32)|shade(color[i]);
    atomicMax(fixed+py*width+px,key);
}

struct Candidate {
    __device__ __host__ bool operator()(const Site& s) const { return s.district!=~0u; }
};

void check(cudaError_t e){
    if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> struct Device {
    T* p{};
    explicit Device(size_t n){check(cudaMalloc(&p,n*sizeof(T)));}
    ~Device(){cudaFree(p);}
    Device(const Device&)=delete;
};
template<class T> struct Mapping {
    const T* data;
    const size_t bytes;
    Mapping(const fs::path& path,size_t n):bytes(n*sizeof(T)){
        if(fs::file_size(path)!=bytes)throw std::runtime_error("wrong size for "+path.string());
        int fd=open(path.c_str(),O_RDONLY);
        if(fd<0)throw std::runtime_error("cannot open "+path.string());
        data=static_cast<const T*>(mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0));
        close(fd);
        if(data==MAP_FAILED)throw std::runtime_error("cannot map "+path.string());
    }
    ~Mapping(){munmap(const_cast<T*>(data),bytes);}
    Mapping(const Mapping&)=delete;
};

int main(int argc,char** argv)try{
    if(argc!=3)throw std::runtime_error("usage: overhead_cache PACK RESULTS");
    const auto start=Clock::now();
    auto elapsed=[&](){return std::chrono::duration<double>(Clock::now()-start).count();};
    fs::path pack=argv[1],out=argv[2];
    Mapping<Road> origin(out/"roads.bin",roads);
    std::vector<int> index(nx*ny,-1);
    for(int j=0;j<roads;j++){
        auto a=origin.data[j];
        if(a.x%tile || a.y%tile || unsigned(a.flip)>1)
            throw std::runtime_error("invalid road alignment");
        int i0=(a.x-xmin)/tile,k0=(a.y-ymin)/tile;
        for(int k=k0;k<k0+(a.flip?64:128)/tile;k++){
            for(int i=i0;i<i0+(a.flip?128:64)/tile;i++){
                if(unsigned(i)>=nx || unsigned(k)>=ny || index[k*nx+i]!=-1)
                    throw std::runtime_error("overlap or out-of-bounds road");
                index[k*nx+i]=j;
            }
        }
    }
    Mapping<float3> positions(pack/"xyz.bin",sites);
    Mapping<Color> colors(pack/"rgb.bin",sites);
    Device<Road> road(roads);
    Device<int> owner(index.size()),count(1);
    Device<Word> fixed(width*height);
    Device<float3> xyz(chunk);
    Device<Color> rgb(chunk);
    Device<Site> all(chunk),selected(chunk);
    check(cudaMemcpy(road.p,origin.data,origin.bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(owner.p,index.data(),index.size()*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemset(fixed.p,0,width*height*sizeof(Word)));
    size_t bytes=0;
    check(cub::DeviceSelect::If(nullptr,bytes,all.p,selected.p,count.p,chunk,Candidate{}));
    Device<char> scratch(bytes);

    std::ofstream records(out/"candidates.bin.part",std::ios::binary);
    records.exceptions(std::ios::badbit|std::ios::failbit);
    std::vector<Site> host;
    size_t total=0;
    for(int first=0;first<sites;first+=chunk){
        int n=std::min(chunk,sites-first);
        check(cudaMemcpy(xyz.p,positions.data+first,n*sizeof(float3),cudaMemcpyHostToDevice));
        check(cudaMemcpy(rgb.p,colors.data+first,n*sizeof(Color),cudaMemcpyHostToDevice));
        project<<<(n+255)/256,256>>>(xyz.p,rgb.p,n,road.p,owner.p,fixed.p,all.p);
        check(cudaGetLastError());
        // Stable select preserves the input ordering across chunk boundaries.
        check(cub::DeviceSelect::If(scratch.p,bytes,all.p,selected.p,count.p,n,Candidate{}));
        int m;
        check(cudaMemcpy(&m,count.p,sizeof(m),cudaMemcpyDeviceToHost));
        total+=m;
        if(total*sizeof(Site)>1600000000ull)throw std::runtime_error("candidate cache exceeds 1.6 GB");
        if(m){
            host.resize(m);
            check(cudaMemcpy(host.data(),selected.p,m*sizeof(Site),cudaMemcpyDeviceToHost));
            records.write(reinterpret_cast<const char*>(host.data()),m*sizeof(Site));
        }
        if((first/chunk+1)%32==0 || first+n==sites)
            std::cout<<first+n<<" sites, "<<total<<" candidates, "<<elapsed()<<" s\n"<<std::flush;
    }
    records.close();
    std::vector<Word> top(width*height);
    check(cudaMemcpy(top.data(),fixed.p,top.size()*sizeof(Word),cudaMemcpyDeviceToHost));
    std::ofstream depths(out/"fixed.bin.part",std::ios::binary);
    depths.exceptions(std::ios::badbit|std::ios::failbit);
    depths.write(reinterpret_cast<const char*>(top.data()),top.size()*sizeof(Word));
    depths.close();
    fs::rename(out/"candidates.bin.part",out/"candidates.bin");
    fs::rename(out/"fixed.bin.part",out/"fixed.bin");
    std::cout<<"Fixed hits "<<top.size()-std::count(top.begin(),top.end(),0ull)
             <<" of "<<top.size()<<" rays, "<<elapsed()<<" s total\n";
}catch(const std::exception& e){
    std::cerr<<"overhead_cache: "<<e.what()<<"\n";
    return 1;
}
