// g++ -O3 -march=native -std=c++17 -fopenmp stress_inventory.cpp -lcrypto -o build/stress_inventory
// build/stress_inventory data data/full30 data/stress
// Raw little-endian arrays. Tiles are 8-m cubes ordered by x, y, z. Each
// tile spans [begin,end) lexicographically sorted occupied metre anchors.
// first[i]..first[i+1] addresses sorted original checkpoint IDs for anchor i.
// links[i] gives face neighbors (-x,+x,-y,+y,-z,+z), -1 where absent.
#include <algorithm>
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
#include <parallel/algorithm>
#include <omp.h>
#include <openssl/evp.h>

namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using Key=uint64_t;
struct Particle { int32_t x,y,z,n; };
struct Cell { int16_t x,y,z,n; };
struct Tile { int32_t x,y,z,begin,end; };
struct Links { int32_t id[6]; };
struct Site { float p[3],r; };
static_assert(sizeof(Cell)==8 && sizeof(Particle)==16 && sizeof(Tile)==20 &&
              sizeof(Links)==24 && sizeof(Site)==16);
constexpr int side=8;
constexpr int local(int x,int y,int z){return (x&7)*64+(y&7)*8+(z&7);}
void check(bool ok,const char* reason){ if(!ok) throw std::runtime_error(reason); }
std::ifstream openFile(fs::path p){
    std::ifstream f(p,std::ios::binary);
    f.exceptions(std::ios::badbit|std::ios::failbit);
    return f;
}
template<class T> void writeArray(fs::path path,const std::vector<T>& v){
    std::ofstream f(path.string()+".part",std::ios::binary);
    f.exceptions(std::ios::badbit|std::ios::failbit);
    f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(T));
    f.close();
}
struct Grid {
    int lo[3]={32768,32768,32768},hi[3]={-32769,-32769,-32769};
    size_t ny,nz;
    std::vector<int> index,offset;
    size_t at(int x,int y,int z) const {
        return ((size_t((x-lo[0])/side)*ny)+(y-lo[1])/side)*nz+(z-lo[2])/side;
    }
    explicit Grid(const std::vector<Tile>& t,const std::vector<Cell>& c){
        for(auto &b:t){
            int p[]={b.x,b.y,b.z};
            for(int j=0;j<3;++j){
                lo[j]=std::min(lo[j],p[j]);
                hi[j]=std::max(hi[j],p[j]+side-1);
            }
        }
        ny=(hi[1]-lo[1]+1)/side;
        nz=(hi[2]-lo[2]+1)/side;
        size_t length=at(hi[0],hi[1],hi[2])+1;
        check(length<(1u<<30) && t.size()<16000000,"tile lookup too large");
        index.resize(length,-1);
        offset.resize(t.size()*512,-1);
        #pragma omp parallel for
        for(size_t i=0;i<t.size();++i){
            const Tile &b=t[i];
            index[at(b.x,b.y,b.z)]=int(i);
            for(int j=b.begin;j<b.end;++j){
                auto a=c[j];
                offset[i*512+local(a.x,a.y,a.z)]=j;
            }
        }
    }
    int find(int x,int y,int z) const {
        if(x<lo[0]||x>hi[0]||y<lo[1]||y>hi[1]||z<lo[2]||z>hi[2])return -1;
        int i=index[at(x,y,z)];
        return i<0?-1:offset[size_t(i)*512+local(x,y,z)];
    }
};
int main(int argc,char **argv) try{
    check(argc==4,"usage: stress_inventory data-directory full30-directory output-directory");
    const auto start=Clock::now();
    auto sec=[&]{return std::chrono::duration<double>(Clock::now()-start).count();};
    fs::path dir=argv[1],source=fs::path(argv[2])/"xyzr.f32",out=argv[3];
    fs::create_directories(out);
    const size_t n=fs::file_size(dir/"particles.bin")/sizeof(Particle);
    const size_t m=fs::file_size(source)/sizeof(Site);
    check(n && n<=INT32_MAX && m && m<=UINT32_MAX &&
          n*sizeof(Particle)==fs::file_size(dir/"particles.bin") &&
          m*sizeof(Site)==fs::file_size(source),"bad input size");
    omp_set_num_threads(std::min(omp_get_max_threads(),16));
    std::vector<Key> key(n);
    {
        std::vector<Particle> p(n);
        openFile(dir/"particles.bin").read((char*)p.data(),sizeof(Particle)*n);
        int bad=0;
        #pragma omp parallel for reduction(|:bad)
        for(size_t j=0;j<n;++j){
            auto a=p[j];
            if(a.x<-32768||a.x>32767||a.y<-32768||a.y>32767||
               a.z<-32768||a.z>32767||a.n<1||a.n>32767){bad=1;continue;}
            // Three biased 13-bit tile coordinates, 9-bit local index, count.
            Key tile=(Key((a.x+32768)/8)<<26)|(Key((a.y+32768)/8)<<13)|((a.z+32768)/8);
            key[j]=(tile<<25)|(Key(local(a.x,a.y,a.z))<<16)|a.n;
        }
        check(!bad,"input outside int16 range");
    }
    __gnu_parallel::sort(key.begin(),key.end());
    std::vector<Tile> tiles;
    std::vector<Cell> cells(n);
    std::vector<uint32_t> first(n+1);
    uint64_t count=0;
    for(size_t i=0;i<n;++i){
        Key k=key[i],tile=k>>25;
        auto axis=[&](int b){return int((tile>>b)&8191)*8-32768;};
        if(!i||tile!=(key[i-1]>>25))tiles.push_back({axis(26),axis(13),axis(0),int(i),int(i)});
        else check((k>>16)!=(key[i-1]>>16),"duplicate particle");
        Tile &t=tiles.back();
        t.end++;
        cells[i]={int16_t(t.x+((k>>22)&7)),int16_t(t.y+((k>>19)&7)),
                  int16_t(t.z+((k>>16)&7)),int16_t(k&65535)};
        first[i]=uint32_t(count);
        count+=cells[i].n;
    }
    check(count==m,"source and inventory counts disagree");
    first[n]=uint32_t(m);
    std::vector<Key>().swap(key);
    std::cerr<<tiles.size()<<" tiles, "<<n<<" cells, "<<m<<" source sites, "<<sec()<<" s\n";
    Grid g(tiles,cells);
    writeArray(out/"tiles.bin",tiles);
    writeArray(out/"cells.bin",cells);
    writeArray(out/"first.bin",first);
    uint64_t edges=0;
    {
        std::vector<Links> links(n);
        int bad=0;
        #pragma omp parallel for reduction(|:bad) reduction(+:edges)
        for(size_t i=0;i<n;++i){
            auto [x,y,z,num]=cells[i];
            if(g.find(x,y,z)!=int(i))bad=1;
            links[i]={{g.find(x-1,y,z),g.find(x+1,y,z),g.find(x,y-1,z),
                       g.find(x,y+1,z),g.find(x,y,z-1),g.find(x,y,z+1)}};
            for(auto j:links[i].id)edges+=j>=0;
        }
        check(!bad,"invalid anchor lookup");
        writeArray(out/"links.bin",links);
    }
    std::cerr<<edges<<" directed links, "<<sec()<<" s\n";
    std::vector<uint32_t> ids(m),next=first;
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    check(ctx && EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr),"hash init");
    constexpr size_t batch=1<<23,stripe=1<<16;
    std::vector<Site> chunk(batch);
    auto file=openFile(source);
    for(size_t i=0;i<m;i+=batch){
        size_t len=std::min(m-i,batch);
        file.read((char*)chunk.data(),len*sizeof(Site));
        int bad=0;
        #pragma omp parallel for schedule(dynamic,1) reduction(|:bad)
        for(int t=-1;t<int((len+stripe-1)/stripe);++t){
            if(t<0){
                if(!EVP_DigestUpdate(ctx.get(),chunk.data(),len*sizeof(Site)))bad=1;
                continue;
            }
            for(size_t k=t*stripe;k<std::min(len,(t+1)*stripe);++k){
                const auto &s=chunk[k];
                const double x=double(s.p[0])*12.5+512;
                const double y=double(s.p[1])*12.5-205;
                const double z=double(s.p[2])*12.5+4;
                if(!(x>=-32768 && x<32768 && y>=-32768 && y<32768 && z>=-32768 && z<32768)){
                    bad=1; continue;
                }
                int a=g.find(int(std::floor(x)),int(std::floor(y)),int(std::floor(z)));
                if(a<0){bad=1;continue;}
                uint32_t pos;
                #pragma omp atomic capture
                pos=next[a]++;
                if(pos>=first[a+1]){bad=1;continue;}
                ids[pos]=uint32_t(i+k);
            }
        }
        check(!bad,"source site does not fit inventory or digest error");
        if(!(i%(batch*16)) || i+len==m)std::cerr<<i+len<<"/"<<m<<", "<<sec()<<" s\n";
    }
    unsigned char digest[32]; unsigned length=0;
    check(EVP_DigestFinal_ex(ctx.get(),digest,&length)&&length==32,"hash final");
    std::ostringstream hash;
    for(auto x:digest)hash<<std::hex<<std::setw(2)<<std::setfill('0')<<int(x);
    auto f=openFile(dir/"meta.json");
    std::string meta((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());
    check(meta.find("\"xyzr_sha256\": \""+hash.str()+"\"")!=std::string::npos,"geometry hash mismatch");
    int bad=0;
    #pragma omp parallel for reduction(|:bad)
    for(size_t a=0;a<n;++a){
        if(next[a]!=first[a+1])bad=1;
        auto lo=ids.data()+first[a],hi=ids.data()+first[a+1];
        std::sort(lo,hi);
        if(std::adjacent_find(lo,hi)!=hi)bad=1;
    }
    check(!bad,"site fill mismatch");
    writeArray(out/"ids.bin",ids);
    for(auto name:{"cells.bin","tiles.bin","first.bin","links.bin","ids.bin"})
        fs::rename(out/(std::string(name)+".part"),out/name);
    std::cout<<"{\"tiles\":"<<tiles.size()<<",\"particles\":"<<n<<",\"sites\":"<<m
             <<",\"directed_links\":"<<edges<<",\"xyzr_sha256\":\""<<hash.str()
             <<"\",\"elapsed_s\":"<<sec()<<"}\n";
    return 0;
} catch(const std::exception &e){
    std::cerr<<"stress_inventory: "<<e.what()<<"\n";
    return 1;
}
