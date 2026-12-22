#pragma once
// Generate the kernel include with python3 cinema/slice.py. All indices in
// physics memory are compact. original[body.id] recovers the city anchor ID.
#include "../build/cinema/stress_slice.cu"
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace giant {
inline constexpr int ncell=sim::N;
inline unsigned *original=nullptr;
namespace detail {
// Keep render targets, counters and collision buckets on-device first. A single
// GPU owns every buffer throughout the shot. The CPU only stages the initial
// index, then waits for a synchronized copy before reading a frame or counters.
inline size_t budget=SIZE_MAX;
inline std::vector<void*> staging;
template<class T>T* mapped(T*& ptr,size_t n){
    void* mem;
    sim::ok(cudaHostAlloc(&mem,n*sizeof(T),cudaHostAllocMapped));
    staging.push_back(mem);
    sim::ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&ptr),mem,0));
    return static_cast<T*>(mem);
}
template<class T>void reserve(T*& ptr,size_t n){
    const size_t bytes=n*sizeof(T);
    if(bytes<=budget){
        sim::alloc(ptr,n);
        budget-=bytes;
    }else{
        mapped(ptr,n);
    }
}
inline sim::Body* hostBodies=nullptr;
inline void reserveBodies(){
    auto& b=sim::w.bodies;
    if(budget>=130000000 && budget<540000000){
        hostBodies=mapped(b.storage,sim::LIM);
        reserve(b.ring,sim::BodyStore::capacity);
    }else reserve(b.storage,sim::LIM);
}
// Body indices are append-only. Retired indices remain readable and writable
// in mapped storage, even if their grains are still moving. The default stream
// orders each copy before all kernels using the new window.
inline void slideBodies(int n){
    auto& b=sim::w.bodies;
    constexpr int cap=sim::BodyStore::capacity, chunk=sim::BodyStore::chunk;
    if(!b.ring || n<b.first+cap-chunk)return;
    int next=((n+2*chunk-cap)/chunk)*chunk;
    auto transfer=[&](int k,int end,bool evict){
        while(k<end){
            int slot=k%cap, count=std::min(cap-slot,end-k);
            size_t bytes=count*sizeof(sim::Body);
            if(evict)sim::ok(cudaMemcpyAsync(hostBodies+k,b.ring+slot,bytes,cudaMemcpyDeviceToHost));
            else sim::ok(cudaMemcpyAsync(b.ring+slot,hostBodies+k,bytes,cudaMemcpyHostToDevice));
            k+=count;
        }
    };
    int oldEnd=b.first+cap;
    transfer(b.first,std::min(oldEnd,next),true);
    // A burst may have crossed oldEnd; those records were born in host RAM.
    transfer(std::max(oldEnd,next),n,false);
    b.first=next;
}
template<class T> struct Map {
    T* p; size_t bytes;
    Map(const char* name, size_t n):bytes(n*sizeof(T)){
        int fd=open(name,O_RDONLY);
        struct stat st;
        if(fd<0||fstat(fd,&st)||size_t(st.st_size)!=bytes)
            throw std::runtime_error(std::string("Missing or incorrect size: ")+name);
        p=(T*)mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        if(p==MAP_FAILED)throw std::runtime_error(name);
    }
    ~Map(){munmap(p,bytes);}
    Map(const Map&)=delete;
};
template<class T>void copy(T*& target,const std::vector<T>& host){
    reserve(target,host.size());
    sim::ok(cudaMemcpy(target,host.data(),host.size()*sizeof(T),cudaMemcpyDefault));
}
template<class T>void zero(T*& target,size_t n,int byte=0){
    reserve(target,n);sim::ok(cudaMemset(target,byte,n*sizeof(T)));
}
inline void region(){
    using namespace sim;
    constexpr int fullN=112428921,fullNT=1268251;
    Map<Tile> all("data/stress/tiles.bin",fullNT);
    Map<short4> cells("data/stress/cells.bin",fullN);
    Map<Links> links("data/stress/links.bin",fullN);
    std::vector<Tile> selected;
    std::vector<int> compactId(fullN,-1);
    std::vector<unsigned> ids(N);
    std::vector<short4> pos(N);
    std::vector<unsigned char> adj(N);
    selected.reserve(NT);
    int next=0;
    for(int i=0;i<fullNT;i++){
        auto t=all.p[i];
        if(std::abs(t.x+84)>850||t.y<-1920||t.y>1550)continue;
        int a=t.first, b=t.end;
        if(next+b-a>N)throw std::runtime_error("Unexpected anchor count");
        t.first=next;
        for(int j=a;j<b;j++){
            compactId[j]=next;
            pos[next]=cells.p[j];ids[next]=j;next++;
        }
        t.end=next;
        selected.push_back(t);
    }
    if(next!=N||selected.size()!=NT)throw std::runtime_error("Re-run cinema/slice.py");
    for(int j=0;j<N;j++){
        unsigned mask=0;
        for(int e=0;e<6;e++){
            int l=links.p[ids[j]].k[e];
            if(l<0 || compactId[l]<0)continue;
            short4 a=pos[j],b=pos[compactId[l]];
            if(a.x+(e==1)-(e==0)!=b.x||a.y+(e==3)-(e==2)!=b.y||a.z+(e==5)-(e==4)!=b.z)
                throw std::runtime_error("Unexpected edge");
            mask|=1u<<e;
        }
        adj[j]=mask;
    }
    detail::copy(w.cells,pos);
    detail::copy(w.tiles,selected);
    detail::copy(w.edges,adj);
    detail::copy(w.original,ids);original=w.original;
}
} // namespace detail
inline void start(){
    using namespace sim;
    using detail::zero;
    if(original)throw std::runtime_error("giant::start() called twice");
    zero(w.low,BINS);zero(w.high,BINS);
    detail::reserveBodies();
    zero(w.mark,NT);alloc(w.active,NT);
    zero(w.masks,LIM/32);alloc(w.activeGroups,LIM/32);
    alloc(w.ball,1);zero(w.c,1);
    zero(w.broken,N,255);
    detail::region();
    zero(w.table,TABLE,255);
    indexCells<<<(N+255)/256,256>>>(w);
    detail::reserve(w.tileOf,N);
    mapTiles<<<NT,128>>>(w);
    zero(w.input,N);zero(w.output,N);
    double r=512.;
    host={-1258.,40.,0,r,(4./3.)*3.141592653589793*r*r*r*7800,40.,-1258.};
    counters={};
    w.mode=0;
    ok(cudaMemcpy(w.ball,&host,sizeof(Ball),cudaMemcpyHostToDevice));
    ok(cudaDeviceSynchronize());
}
inline void advance(int targetTick){
    using namespace sim;
    if(!original||targetTick<counters.tick||targetTick>7200)
        throw std::runtime_error("Expected nondecreasing ticks from 0 through 7200");
    if(targetTick==counters.tick)return;
    while(counters.tick<targetTick){
        int end=w.bodies.ring ? std::min(targetTick,counters.tick+64) : targetTick;
        for(int t=counters.tick;t<end;t++)tick();
        ok(cudaGetLastError());
        ok(cudaMemcpy(&counters,w.c,sizeof(Count),cudaMemcpyDeviceToHost));
        if(counters.error||counters.tick!=end||counters.n>LIM)
            throw std::runtime_error("Invalid simulation state");
        detail::slideBodies(counters.n);
    }
    ok(cudaMemcpy(&host,w.ball,sizeof(Ball),cudaMemcpyDeviceToHost));
}
inline void release(){
    for(auto p:sim::arena)sim::ok(cudaFree(p));
    for(auto p:detail::staging)sim::ok(cudaFreeHost(p));
    detail::staging.clear();
    detail::hostBodies=nullptr;
    sim::arena.clear();sim::w={};original=nullptr;
}
} // namespace giant
