#include "candidates.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ppt {
namespace {
static_assert(sizeof(Cell)==16, "Particle inventory ABI");
void checked(cudaError_t rc) {
    if (rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// Each interval covers all potentially interacting voxels at a particular
// integer x. Merging in y,z costs extra candidates but never drops a contact.
struct Slice {
    int loY=INT_MAX, hiY=INT_MIN, loZ=INT_MAX, hiZ=INT_MIN;
    __host__ __device__ bool accepts(int y,int z) const {
        return y>=loY && y<=hiY && z>=loZ && z<=hiZ;
    }
};

// Offline reference. Every original anchor is tested on every tick.
// An intact anchor outside contact range remains at rest exactly. Released
// anchors are filtered by the broken-bond set in the common narrow phase.
__global__ void fullStep(const short4* world,int n,const Slice* slices,int xmin,
                         Cell* output,unsigned* length,unsigned capacity) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    short4 v=world[i];
    if(!slices[int(v.x)-xmin].accepts(v.y,v.z))return;
    unsigned j=atomicAdd(length,1u);
    if(j<capacity)output[j]={v.x,v.y,v.z,int(static_cast<unsigned short>(v.w))};
}

int extent(double value) {
    if(!std::isfinite(value) || value<INT_MIN+1. || value>INT_MAX-1.)
        throw std::range_error("nonfinite or out-of-range contact envelope");
    return int(std::floor(value));
}
}

struct Candidates::Impl {
    struct Span { int first, last; };
    const Cell* world=nullptr;
    int n=0, xmin=0, xmax=0;
    std::vector<Span> rows;
    std::vector<Slice> slices;
    std::vector<Cell> result;
    short4* deviceWorld=nullptr;
    Slice* deviceSlices=nullptr;
    Cell* deviceOut=nullptr;
    unsigned* length=nullptr;
    unsigned capacity=0;

    ~Impl(){
        if(deviceWorld)cudaFree(deviceWorld);
        if(deviceSlices)cudaFree(deviceSlices);
        if(deviceOut)cudaFree(deviceOut);
        if(length)cudaFree(length);
        unmap();
    }
    void unmap(){
        if(world)munmap((void*)world,size_t(n)*sizeof(Cell));
        world=nullptr;
    }
    void read(const char* path) {
        int fd=open(path,O_RDONLY);
        if(fd<0)throw std::system_error(errno,std::generic_category(),path);
        struct stat st{};
        if(fstat(fd,&st)){
            int ec=errno; close(fd); throw std::system_error(ec,std::generic_category(),path);
        }
        if(st.st_size<=0 || st.st_size%sizeof(Cell) || st.st_size/sizeof(Cell)>INT_MAX){
            close(fd); throw std::runtime_error("invalid particle file length");
        }
        void* p=mmap(nullptr,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);
        int ec=errno;
        close(fd);
        if(p==MAP_FAILED)throw std::system_error(ec,std::generic_category(),path);
        world=static_cast<const Cell*>(p);
        n=int(st.st_size/sizeof(Cell));
        xmin=world[0].x;
        xmax=world[n-1].x;
        if(xmin<SHRT_MIN || xmax>SHRT_MAX || xmin>xmax)
            throw std::runtime_error("invalid particle bounds");
        slices.resize(xmax-xmin+1);
    }
    void index(){
        // X boundaries are obtained by binary search. No per-particle copy.
        const Cell* first=world;
        for(int x=xmin;x<=xmax;++x) {
            const Cell* next=std::upper_bound(first,world+n,x,[](int v,const Cell& c){return v<c.x;});
            rows.push_back({int(first-world),int(next-world)});
            first=next;
        }
    }
    void resizeOutput(unsigned need){
        if(deviceOut)checked(cudaFree(deviceOut));
        deviceOut=nullptr;
        capacity=std::min(unsigned(n),need);
        checked(cudaMalloc(&deviceOut,capacity*sizeof(Cell)));
    }
    void upload(){
        // Coordinates and multiplicities fit without loss. Verify the invariant
        // when packing, then release the CPU mapping used for the upload.
        checked(cudaMalloc(&deviceWorld,size_t(n)*sizeof(short4)));
        checked(cudaMalloc(&deviceSlices,slices.size()*sizeof(Slice)));
        checked(cudaMalloc(&length,sizeof(unsigned)));
        resizeOutput(65536);
        constexpr int batch=1<<20;
        std::vector<short4> chunk(std::min(batch,n));
        for(int i=0;i<n;) {
            int m=std::min(batch,n-i);
            for(int j=0;j<m;++j) {
                Cell c=world[i+j];
                if(c.x<xmin || c.x>xmax || c.y<SHRT_MIN || c.y>SHRT_MAX ||
                   c.z<SHRT_MIN || c.z>SHRT_MAX || c.count<1 || c.count>USHRT_MAX)
                    throw std::runtime_error("particle inventory exceeds lossless packing limits");
                chunk[j]=make_short4(short(c.x),short(c.y),short(c.z),short(c.count));
            }
            checked(cudaMemcpy(deviceWorld+i,chunk.data(),m*sizeof(short4),cudaMemcpyHostToDevice));
            i+=m;
        }
        unmap();
    }
    size_t bytes() const {
        return deviceWorld ? size_t(n)*sizeof(short4)+slices.size()*sizeof(Slice)+
               capacity*sizeof(Cell)+sizeof(unsigned) : 0;
    }
    void add(const Body& body){
        double r=body.r+1.25;
        int x0=std::max(xmin,extent(body.p.x-r)),x1=std::min(xmax,extent(body.p.x+r));
        int y0=extent(body.p.y-r),y1=extent(body.p.y+r);
        int z0=extent(body.p.z-r),z1=extent(body.p.z+r);
        for(int x=x0;x<=x1;++x){
            Slice& s=slices[x-xmin];
            s.loY=std::min(s.loY,y0); s.hiY=std::max(s.hiY,y1);
            s.loZ=std::min(s.loZ,z0); s.hiZ=std::max(s.hiZ,z1);
        }
    }
    void dense(std::uint64_t& visited){
        checked(cudaMemcpy(deviceSlices,slices.data(),slices.size()*sizeof(Slice),cudaMemcpyHostToDevice));
        for(;;){
            checked(cudaMemset(length,0,sizeof(unsigned)));
            fullStep<<<(unsigned(n)+255)/256,256>>>(deviceWorld,n,deviceSlices,xmin,
                                                    deviceOut,length,capacity);
            checked(cudaGetLastError());
            visited+=n;
            unsigned count;
            checked(cudaMemcpy(&count,length,sizeof(unsigned),cudaMemcpyDeviceToHost));
            if(count>capacity){
                // Replay with room for the complete union. Never truncate.
                resizeOutput(count);
                continue;
            }
            result.resize(count);
            if(count)checked(cudaMemcpy(result.data(),deviceOut,count*sizeof(Cell),cudaMemcpyDeviceToHost));
            std::sort(result.begin(),result.end(),lessCell);
            return;
        }
    }
    void sparse(std::uint64_t& visited){
        result.clear();
        for(size_t row=0;row<rows.size();++row){
            Slice s=slices[row];
            if(s.loY>s.hiY)continue;
            const Cell* first=world+rows[row].first;
            const Cell* end=world+rows[row].last;
            first=std::lower_bound(first,end,s.loY,[](const Cell& c,int y){return c.y<y;});
            for(;first!=end && first->y<=s.hiY;++first){
                ++visited;
                if(first->z>=s.loZ && first->z<=s.hiZ)result.push_back(*first);
            }
        }
    }
};

Candidates::Candidates(const char* path,bool full):state(new Impl){
    state->read(path);
    particles=state->n;
    if(full)state->upload();
    else state->index();
    gpuBytes=state->bytes();
}
Candidates::~Candidates()=default;
const std::vector<Cell>& Candidates::query(const Dynamics& sim){
    auto& c=*state;
    std::fill(c.slices.begin(),c.slices.end(),Slice{});
    c.add(sim.ball);
    for(const auto& b:sim.debris)if(!b.sleeping)c.add(b);
    if(c.deviceWorld)c.dense(visited);
    else c.sparse(visited);
    gpuBytes=c.bytes();
    ++ticks;
    returned+=c.result.size();
    return c.result;
}
} // namespace ppt
