// g++ -std=c++17 -O3 -march=native -fopenmp test_stress_pack.cpp -lcrypto -o build/test_stress_pack
// build/test_stress_pack data/stress /dev/shm/pptpack
//
// Reconstruct the source in original ID order from only the packed arrays
// and CSR permutation. All six SHA-256 digests go to stdout. The first three
// must match the original MatrixCity Big City full30 build.json manifest.
#define main stress_pack_main
#include "stress_pack.cpp"
#undef main
#include <iomanip>
#include <sstream>
#include <openssl/evp.h>

struct Digest {
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(),EVP_MD_CTX_free};
    Digest(){
        if(!ctx||!EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr))
            throw std::runtime_error("SHA-256 initialization failed");
    }
    std::string finish(){
        unsigned char bytes[32];unsigned count;
        if(!EVP_DigestFinal_ex(ctx.get(),bytes,&count)||count!=32)
            throw std::runtime_error("SHA-256 finalization failed");
        std::ostringstream s;
        for(auto b:bytes)s<<std::hex<<std::setfill('0')<<std::setw(2)<<int(b);
        return s.str();
    }
};

int main(int argc,char**argv)try{
    if(argc!=3)throw std::runtime_error("usage: test_stress_pack INDEX_DIR PACK_DIR");
    const fs::path index=argv[1],out=argv[2];
    const char* expected[]={
        "6d2c5379f9030ed491379dbdcbe97d72dc852f91ff4b7f5ff0731ecf5ef3bc35",
        "4be5f2f55ab9e5053e4bc2cad9039c4109fc677f81e0c48395609a700c037240",
        "010dfa32b4fe0dc708d88eb836482922fd08f608d62fcbab2310bccc0ca57618"
    };
    const char* files[]={"xyzr.f32","nd.f16","affine.f16","xyz.bin","nd.bin","rgb.bin"};
    omp_set_num_threads(std::min(8,omp_get_max_threads()));
    const auto pos=invert(Mapping<uint32_t>(index/"ids.bin").data);
    Mapping<Position> px(out/files[3]);
    Mapping<NormalDensity> pn(out/files[4]);
    Mapping<Color> pc(out/files[5]);
    constexpr size_t chunk=1<<21;
    std::unique_ptr<Site[]> x(new Site[chunk]);
    std::unique_ptr<NormalDensity[]> d(new NormalDensity[chunk]);
    std::unique_ptr<Affine[]> c(new Affine[chunk]);
    Digest hash[6];
    for(size_t i=0;i<n;i+=chunk){
        const size_t m=std::min(n-i,chunk);
        #pragma omp parallel for schedule(static)
        for(size_t j=0;j<m;j++){
            const auto t=pos[i+j];
            std::memcpy(x[j].xyz,px.data[t].xyz,12);
            x[j].radius=float(.36/12.5);
            d[j]=pn.data[t];
            for(int k=0;k<4;k++){
                for(int l=0;l<3;l++)c[j].v[k][l]=pc.data[t].rgb[k][l];
                c[j].v[k][3]=0;
            }
        }
        const void* arrays[]={x.get(),d.get(),c.get(),px.data+i,pn.data+i,pc.data+i};
        constexpr size_t stride[]={sizeof(Site),sizeof(NormalDensity),sizeof(Affine),
                                  sizeof(Position),sizeof(NormalDensity),sizeof(Color)};
        int failed=0;
        #pragma omp parallel for reduction(|:failed)
        for(int j=0;j<6;j++)
            failed|=!EVP_DigestUpdate(hash[j].ctx.get(),arrays[j],m*stride[j]);
        if(failed)throw std::runtime_error("SHA-256 update failed");
        if(!(i%(64*chunk))||i+m==n)std::cerr<<i+m<<" records hashed after "<<seconds()<<" s\n";
    }
    bool ok=true;
    for(int k=0;k<6;k++){
        const auto digest=hash[k].finish();
        std::cout<<digest<<"  "<<files[k]<<'\n';
        if(k<3&&digest!=expected[k]){
            std::cerr<<files[k]<<" differs from Big City full30\n";
            ok=false;
        }
    }
    return ok?0:1;
}catch(const std::exception& e){
    std::cerr<<"test_stress_pack: "<<e.what()<<'\n';
    return 1;
}
