// g++ -O3 -march=native -std=c++17 -fopenmp stress_pack.cpp -o build/stress_pack
// build/stress_pack data/stress "$FULL30" /dev/shm/pptpack
//
// The original files live on a USB volume. Invert the CSR permutation in
// RAM once, then stream each checkpoint array in strictly ascending order.
// No coordinate, density, normal or directional RGB coefficient is rounded.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <unistd.h>

namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
static const auto start=Clock::now();
static double seconds(){return std::chrono::duration<double>(Clock::now()-start).count();}
constexpr size_t n=1440672488, batch=1<<23;
struct Site {float xyz[3], radius;};
struct Position {float xyz[3];};
struct NormalDensity {uint16_t nd[4];};
struct Affine {uint16_t v[4][4];};
struct Color {uint16_t rgb[4][3];};
static_assert(sizeof(Site)==16 && sizeof(Position)==12 && sizeof(NormalDensity)==8 &&
              sizeof(Affine)==32 && sizeof(Color)==24);

template<class T>
struct Mapping {
    T* data;
    explicit Mapping(const fs::path& path,bool create=false){
        const size_t bytes=n*sizeof(T);
        if(!create && fs::file_size(path)!=bytes)
            throw std::runtime_error("wrong input size for "+path.string());
        const int fd=open(path.c_str(),create ? (O_CREAT|O_EXCL|O_RDWR) : O_RDONLY,0644);
        if(fd<0) throw std::system_error(errno,std::generic_category(),path.string());
        if(create){
            int e=posix_fallocate(fd,0,bytes);
            if(e){close(fd);throw std::system_error(e,std::generic_category(),path.string());}
        }
        void* p=mmap(nullptr,bytes,create ? (PROT_READ|PROT_WRITE) : PROT_READ,
                     create ? MAP_SHARED : MAP_PRIVATE,fd,0);
        int e=errno;
        close(fd);
        if(p==MAP_FAILED)throw std::system_error(e,std::generic_category(),path.string());
        data=static_cast<T*>(p);
    }
    Mapping(const Mapping&)=delete;
    ~Mapping(){munmap(data,n*sizeof(T));}
};

static std::unique_ptr<uint32_t[]> invert(const uint32_t* ids){
    auto target=std::make_unique<uint32_t[]>(n);
    // One-based indices reserve zero for an unused slot. Range and uniqueness
    // of n entries from [0,n) prove that every source site appears exactly once.
    size_t bad=0;
    #pragma omp parallel for reduction(+:bad) schedule(static)
    for(size_t i=0;i<n;i++){
        const uint32_t k=ids[i];
        if(k>=n || __atomic_exchange_n(target.get()+k,uint32_t(i+1),__ATOMIC_RELAXED)!=0)
            bad++;
    }
    if(bad)throw std::runtime_error("duplicate or out-of-range CSR source IDs");
    #pragma omp parallel for schedule(static)
    for(size_t i=0;i<n;i++)target[i]--;
    return target;
}

template<class Src,class Dst,class Copy,class Check>
static void convert(const fs::path& source,const fs::path& output,
                    const uint32_t* target,Copy copy,Check check){
    if(fs::file_size(source)!=n*sizeof(Src))
        throw std::runtime_error("wrong input size for "+source.string());
    std::ifstream input(source,std::ios::binary);
    input.exceptions(std::ios::badbit|std::ios::failbit);
    Mapping<Dst> out(output,true);
    std::unique_ptr<Src[]> buf(new Src[batch]);
    for(size_t i=0;i<n;i+=batch){
        const size_t m=std::min(n-i,batch);
        input.read(reinterpret_cast<char*>(buf.get()),m*sizeof(Src));
        #pragma omp parallel for schedule(static)
        for(size_t j=0;j<m;j++)copy(buf[j],out.data[target[i+j]]);
        // Check the stored bytes for every site before releasing the source
        // buffer. The separate loop prevents verification of a local register.
        size_t bad=0;
        #pragma omp parallel for reduction(+:bad) schedule(static)
        for(size_t j=0;j<m;j++)bad+=!check(buf[j],out.data[target[i+j]]);
        if(bad)throw std::runtime_error("record check failed for "+source.string());
        if((i/batch)%16==0 || i+m==n)
            std::cerr<<source.filename()<<' '<<i+m<<'/'<<n<<" verified, "<<seconds()<<" s\n";
    }
    if(fs::file_size(output)!=n*sizeof(Dst))throw std::runtime_error("wrong output size");
}

int main(int argc,char**argv)try{
    if(argc!=4)throw std::runtime_error("usage: stress_pack INDEX_DIR FULL30_DIR OUTPUT_DIR");
    const fs::path index=argv[1],src=argv[2],out=argv[3];
    fs::create_directories(out);
    const char* files[]={"xyz.bin","nd.bin","rgb.bin"};
    for(auto f:files)if(fs::exists(out/f)||fs::exists(out/(std::string(f)+".part")))
        throw std::runtime_error("destination occupied, specify a fresh output directory");
    if(fs::space(out).available<n*(sizeof(Position)+sizeof(NormalDensity)+sizeof(Color)))
        throw std::runtime_error("insufficient space for 44 bytes per site");
    omp_set_num_threads(std::min(16,omp_get_max_threads()));
    const auto inverse=invert(Mapping<uint32_t>(index/"ids.bin").data);
    std::cerr<<n<<" unique source sites, "<<seconds()<<" s\n";
    convert<Site,Position>(src/"xyzr.f32",out/"xyz.bin.part",inverse.get(),
        [](const Site& s,Position& d){std::memcpy(d.xyz,s.xyz,12);},
        [](const Site& s,const Position& d){
            // The single shared support radius must be representable by the
            // very same float32 constant used in the tracer.
            return s.radius==float(.36/12.5) && std::abs(s.radius*12.5-.36)<1.e-7
                   && !std::memcmp(d.xyz,s.xyz,12);
        });
    convert<NormalDensity,NormalDensity>(src/"nd.f16",out/"nd.bin.part",inverse.get(),
        [](auto& s,auto& d){d=s;},
        [](auto& s,auto& d){return !std::memcmp(&s,&d,8);});
    convert<Affine,Color>(src/"affine.f16",out/"rgb.bin.part",inverse.get(),
        [](const Affine& s,Color& d){for(int i=0;i<4;i++)std::memcpy(d.rgb[i],s.v[i],6);},
        [](const Affine& s,const Color& d){
            for(int i=0;i<4;i++)for(int j=0;j<3;j++)if(d.rgb[i][j]!=s.v[i][j])return false;
            return true;
        });
    for(auto f:files)fs::rename(out/(std::string(f)+".part"),out/f);
    std::cerr<<"Verified "<<n<<" records, "<<n*44<<" bytes in "<<seconds()<<" s\n";
    return 0;
}catch(const std::exception& e){
    std::cerr<<"stress_pack: "<<e.what()<<'\n';
    return 1;
}
