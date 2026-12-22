// Build the global breakable-particle inventory and exact full-resolution page boxes.
// g++ -O3 -march=native -fopenmp -std=c++17 inventory.cpp -lcrypto -o inventory
// ./inventory [path/to/full30/xyzr.f32] [output-directory]
//
// Binary records on x86-64, little endian. No headers or padding.
// particles.bin has one (floor(x),floor(y),floor(z),site_count) int32 record
// per occupied 1 m voxel, ordered by x, then y, then z. Count all checkpoint
// records, even coincident sites, so all source IDs remain addressable.
// bounds.bin contains one (lo_xyz,hi_xyz) float32 record for every consecutive
// group of 256 sites, including the short last group, in checkpoint units.
// local.bin is a scouting extract of world positions and original site IDs.
// Its rounded float32 metre coordinates should never be used to assign bins.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <omp.h>
#include <parallel/algorithm>
#include <openssl/evp.h>

namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using Key=uint64_t;
struct Site { float p[3],r; };
struct Local { float x,y,z; uint32_t id; };
struct Particle { int32_t x,y,z,count; };
struct Box { float low[3],high[3]; };
static_assert(sizeof(Site)==16 && sizeof(Local)==16 && sizeof(Particle)==16 && sizeof(Box)==24);
constexpr size_t group=256, stripe=1<<19, batch=16*stripe;
constexpr double origin[3]={512,-205,4};
constexpr double unit=12.5;
constexpr Key xyzMask=~Key(65535);

template<class T> void write(std::ofstream &f,const std::vector<T>& v) {
    if(!v.empty()) f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
}
static std::ofstream output(fs::path p) {
    std::ofstream f(p,std::ios::binary);
    f.exceptions(std::ios::failbit|std::ios::badbit);
    return f;
}
struct Lane {
    std::vector<Key> keys;
    std::vector<Local> local;
    float maxr=0;
    bool bad=false;
    void run(const Site* src,size_t first,size_t end,Box* boxes,size_t base) {
        keys.resize(end-first); local.clear();
        for(size_t j=first; j<end; j+=group) {
            Box b={{INFINITY,INFINITY,INFINITY},{-INFINITY,-INFINITY,-INFINITY}};
            for(size_t k=j; k<std::min(j+group,end); ++k) {
                const Site& s=src[k];
                if(!(s.r>0 && std::isfinite(s.r))) {bad=true;continue;}
                maxr=std::max(maxr,s.r);
                Key key=0;
                double world[3];
                for(int a=0;a<3;a++){
                    // Take the floor in double precision before rounding to float.
                    world[a]=double(s.p[a])*unit+origin[a];
                    if(!(world[a]>=-32768 && world[a]<32768)) {bad=true;continue;}
                    key=(key<<16)|Key(int(std::floor(world[a]))+32768);
                    float d=s.r+(std::abs(s.p[a])+s.r+1.f)*2.e-6f;
                    b.low[a]=std::min(b.low[a],s.p[a]-d);
                    b.high[a]=std::max(b.high[a],s.p[a]+d);
                }
                keys[k-first]=key<<16;
                if(std::abs(world[0]-498)<=220 && std::abs(world[1]+458)<=220 &&
                   world[2]>=-20 && world[2]<=80) {
                    local.push_back({float(world[0]),float(world[1]),float(world[2]),uint32_t(base+k)});
                }
            }
            boxes[j/group]=b;
        }
        std::sort(keys.begin(),keys.end());
        size_t w=0;
        for(size_t i=0;i<keys.size();) {
            Key k=keys[i]; size_t j=i+1;
            while(j<keys.size() && keys[j]==k && j-i<65535) ++j;
            keys[w++]=k|(j-i); i=j;
        }
        keys.resize(w);
    }
};
int main(int argc,char**argv) try {
    if(argc>3) throw std::runtime_error("usage: inventory [xyzr.f32] [output-directory]");
    const auto t0=Clock::now();
    auto seconds=[&]{return std::chrono::duration<double>(Clock::now()-t0).count();};
    fs::path source=argc>1?argv[1]:"data/full30/xyzr.f32";
    fs::path out=argc>2?argv[2]:"data";
    fs::create_directories(out);
    size_t bytes=fs::file_size(source),n=bytes/sizeof(Site);
    if(!n || n>UINT32_MAX || bytes%sizeof(Site)) throw std::runtime_error("bad source size");
    std::ifstream file(source,std::ios::binary);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    auto lf=output(out/"local.bin.part"),bf=output(out/"bounds.bin.part");
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if(!ctx || !EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)) throw std::runtime_error("sha256 init");
    omp_set_num_threads(std::min(omp_get_max_threads(),16));
    std::vector<Site> src(batch);
    std::vector<Box> boxes;
    std::array<Lane,batch/stripe> lanes;
    std::vector<Key> keys;
    keys.reserve(n/8);
    size_t local=0;
    float maxr=0;
    for(size_t i=0;i<n;i+=batch) {
        size_t m=std::min(batch,n-i);
        file.read(reinterpret_cast<char*>(src.data()),m*sizeof(Site));
        boxes.resize((m+group-1)/group);
        int stripes=int((m+stripe-1)/stripe);
        int ok=0;
        #pragma omp parallel for schedule(dynamic,1)
        for(int a=-1; a<stripes; ++a) {
            if(a<0) ok=EVP_DigestUpdate(ctx.get(),src.data(),m*sizeof(Site));
            else lanes[a].run(src.data(),a*stripe,std::min(m,(a+1)*stripe),boxes.data(),i);
        }
        if(!ok) throw std::runtime_error("sha256 update");
        for(int a=0;a<stripes;a++) {
            const auto& l=lanes[a];
            if(l.bad) throw std::runtime_error("input site invalid or outside supported range");
            keys.insert(keys.end(),l.keys.begin(),l.keys.end());
            write(lf,l.local);
            local+=l.local.size();
            maxr=std::max(maxr,l.maxr);
        }
        write(bf,boxes);
        if(i%(batch*8)==0 || i+m==n) std::cerr<<i+m<<"/"<<n<<" keys="<<keys.size()<<" local="<<local<<" elapsed="<<seconds()<<" s\n";
    }
    unsigned char hash[32]; unsigned nhash=0;
    if(!EVP_DigestFinal_ex(ctx.get(),hash,&nhash)||nhash!=32)throw std::runtime_error("sha256 final");
    std::ostringstream digest;
    for(auto c:hash) digest<<std::hex<<std::setw(2)<<std::setfill('0')<<int(c);
    lf.close();bf.close();
    fs::rename(out/"local.bin.part",out/"local.bin");
    fs::rename(out/"bounds.bin.part",out/"bounds.bin");
    __gnu_parallel::sort(keys.begin(),keys.end());
    auto pf=output(out/"particles.bin.part");
    std::vector<Particle> buffer;
    buffer.reserve(stripe);
    size_t total=0,np=0,maxcount=0;
    for(size_t i=0;i<keys.size();) {
        const Key k=keys[i]&xyzMask;
        size_t count=0;
        do {count+=keys[i++]&65535;} while(i<keys.size() && (keys[i]&xyzMask)==k);
        if(count>INT32_MAX) throw std::runtime_error("bad count");
        auto axis=[k](int shift){return int((k>>shift)&65535)-32768;};
        buffer.push_back({axis(48),axis(32),axis(16),int(count)});
        np++; total+=count; maxcount=std::max(count,maxcount);
        if(buffer.size()==stripe) {write(pf,buffer); buffer.clear();}
    }
    write(pf,buffer);pf.close();
    if(total!=n) throw std::runtime_error("cell count mismatch");
    fs::rename(out/"particles.bin.part",out/"particles.bin");
    auto meta=output(out/"meta.json.part");
    meta<<std::setprecision(16)<<"{\n"
        <<"  \"xyzr_sha256\": \""<<digest.str()<<"\",\n"
        <<"  \"cells\": "<<n<<", \"particles\": "<<np<<", \"max_particles_sites\": "<<maxcount<<",\n"
        <<"  \"maxr\": "<<maxr<<", \"unit_m\": 12.5, \"origin_m\": [512,-205,4],\n"
        <<"  \"bin_m\": 1, \"group\": "<<group<<", \"boxes\": "<<(n+group-1)/group<<",\n"
        <<"  \"local_sites\": "<<local<<", \"elapsed_s\": "<<seconds()<<"\n}\n";
    meta.close();
    fs::rename(out/"meta.json.part",out/"meta.json");
    std::cerr<<"Complete "<<np<<" particles, "<<seconds()<<" s\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"inventory: "<<e.what()<<"\n"; return 1;
}
