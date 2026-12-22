"""Generate a RAM-only variant of the existing full30 projection preprocessor.
This streams the CSR order and preserves the official checkpoint bytes.
"""
import argparse
from pathlib import Path
import json,struct
injected=r"""
#include <cstring>
#include <memory>
#include <omp.h>

// Same CSR permutation and field selection as stress_pack.cpp. The normal
// and density array is never read by overhead_cache.cu.
template<class T> struct Resident {
    std::unique_ptr<T[]> storage;
    T* data;
    Resident():storage(new T[sites]), data(storage.get()) {}
};
template<int N, class D, class Store> void read_batch(const fs::path& path, D* dst,
                        const unsigned* perm, Store store){
    if(fs::file_size(path)!=size_t(sites)*N)throw std::runtime_error("input size");
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    std::unique_ptr<char[]> buf(new char[chunk*N]);
    for(int i=0;i<sites;i+=chunk){
        int n=std::min(sites-i,chunk);
        file.read(buf.get(),size_t(n)*N);
        #pragma omp parallel for schedule(static) num_threads(12)
        for(int k=0;k<n;k++)store(dst[perm[i+k]-1],buf.get()+k*N);
        if((i/chunk)%32==0 || i+n==sites)std::cerr<<path.filename()<<" "<<i+n<<"/"<<sites<<"\n";
    }
}
void load(const fs::path& full,const fs::path& index,Resident<float3>& xyz,Resident<Color>& rgb){
    std::unique_ptr<unsigned[]> perm(new unsigned[sites]());
    {
        Mapping<unsigned> ids(index/"ids.bin",sites);
        unsigned wrong=0;
        #pragma omp parallel for num_threads(12) reduction(+:wrong)
        for(int i=0;i<sites;i++){
            unsigned id=ids.data[i];
            if(id>=sites||__atomic_exchange_n(perm.get()+id,unsigned(i+1),__ATOMIC_RELAXED))wrong++;
        }
        if(wrong)throw std::runtime_error("CSR IDs must be a permutation");
    }
    read_batch<16>(full/"xyzr.f32",xyz.data,perm.get(),
        [](float3& p,const char* src){std::memcpy(&p,src,12);});
    read_batch<32>(full/"affine.f16",rgb.data,perm.get(),
        [](Color& c,const char* src){for(int i=0;i<4;i++)std::memcpy(c.coeff+3*i,src+8*i,6);});
}
"""
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument("city",type=Path)
    ap.add_argument("work",type=Path)
    args=ap.parse_args()
    path=args.city
    work=args.work
    work.mkdir(exist_ok=True)
    src=(path/'overhead_cache.cu').read_text()
    changes=[
    ('int main(int argc,char** argv)try{',injected+'\nint main(int argc,char** argv)try{'),
    ('argc!=3','argc!=4'),('overhead_cache PACK RESULTS','projection FULL30 RESULTS INDEX'),
    ('Mapping<float3> positions(pack/"xyz.bin",sites);','Resident<float3> positions;'),
    ('Mapping<Color> colors(pack/"rgb.bin",sites);', 'Resident<Color> colors; load(pack,argv[3],positions,colors); std::cout<<"Packing took "<<elapsed()<<" s\\n";')]
    for a,b in changes:
        assert src.count(a)==1
        src=src.replace(a,b)
    (work/'projection.cu').write_text(src)
    # Input camera geometry is recoverable from the public JSON report.
    roads=json.loads((path/'reports/overhead/roads.json').read_text())
    assert len(roads['roads'])==1024
    (work/'roads.bin').write_bytes(b''.join(struct.pack('<iii',*r) for r in roads['roads']))
