#include "candidates.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unistd.h>
#include <sys/mman.h>
#include <fcntl.h>

using namespace ppt;
static void require(bool ok, const char* message) {
    if(!ok)throw std::runtime_error(message);
}
static void same(const std::vector<Cell>& a,const std::vector<Cell>& b) {
    require(a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(Cell))),
            "broad phase candidate mismatch");
    for(size_t i=1;i<a.size();++i)require(lessCell(a[i-1],a[i]),"duplicate or misordered voxel");
}
static void synthetic(){
    // Reach all four packing extrema and force a result-buffer growth/replay.
    std::vector<Cell> inventory={{-32768,-32768,32767,65535}};
    for(int x=-22;x<22;++x)for(int y=-22;y<22;++y)for(int z=-22;z<22;++z)
        if((x+y+z)%5)inventory.push_back({x,y,z,1+(z+22)*1500});
    inventory.push_back({32767,32767,-32768,1});
    char path[]="/tmp/ppt-candidates-XXXXXX";
    int fd=mkstemp(path);
    require(fd>=0,"mkstemp");
    FILE* f=fdopen(fd,"wb");
    require(f && fwrite(inventory.data(),sizeof(Cell),inventory.size(),f)==inventory.size() && !fclose(f),"fwrite");
    Candidates sparse(path,false),full(path,true);
    unlink(path);
    std::mt19937 rng(242513);
    std::uniform_real_distribution<double> sample(-30.,30.);
    for(int trial=0;trial<80;++trial){
        Dynamics sim(4,.5,{sample(rng),sample(rng),sample(rng)},{1,0,0});
        if(trial<3)sim.ball.p=trial==0?center(inventory.front()):trial==1?center(inventory.back()):Vec{0,0,0};
        if(trial==2)sim.ball.r=50;
        if(trial==3)sim.ball.p={.5,.5,.5};
        if(trial==4)sim.ball.p={-.75,-1.75,-2.75};
        if(trial==5)sim.ball.p={1.e7,1.e7,1.e7};
        if(trial>5)for(int j=0;j<8;++j){
            Body b;
            b.p={sample(rng),sample(rng),sample(rng)};
            b.r=.45;
            b.sleeping=j%3==0;
            sim.debris.push_back(b);
        }
        const auto& a=sparse.query(sim);
        same(a,full.query(sim));
        if(trial==5)require(a.empty(),"expected empty query");
        for(const auto& c:inventory) {
            auto within=[&](const Body& b){
                return !b.sleeping && length2(center(c)-b.p)<=(b.r+1.25)*(b.r+1.25);
            };
            if(within(sim.ball)||std::any_of(sim.debris.begin(),sim.debris.end(),within))
                require(std::binary_search(a.begin(),a.end(),c,lessCell),"missed radius+1.25 candidate");
        }
    }
    require(full.visited==81*inventory.size(),"expected exactly one replay");
    std::puts("PASS synthetic GPU vs sparse equality, brute coverage, extremes and overflow replay");
}

static void history(const char* path, double diameter) {
    // A third solver bypasses both broad phases: hand the entire unfiltered
    // file directly to the narrow phase at each tick. Compare moving state.
    Candidates sparse(path,false),full(path,true);
    int fd=open(path,O_RDONLY);
    size_t bytes=full.particles*sizeof(Cell);
    require(fd>=0,"inventory open");
    const auto* all=static_cast<const Cell*>(mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0));
    close(fd);
    require(all!=MAP_FAILED,"inventory mmap");
    Dynamics sim(diameter,.61,{508.4307,-450.37584,.61+.5*diameter},{-13.032455,5.114207,0.});
    Dynamics check=sim;
    using Clock=std::chrono::steady_clock;
    double sparseMs=0,fullMs=0;
    auto match=[](const Body& a,const Body& b){
        require(length2(a.p-b.p)==0 && length2(a.v-b.v)==0 && length2(a.w-b.w)==0 &&
                a.q.x==b.q.x && a.q.y==b.q.y && a.q.z==b.q.z && a.q.w==b.q.w &&
                a.sleeping==b.sleeping && !std::memcmp(&a.cell,&b.cell,sizeof(Cell)),"trajectory mismatch");
    };
    for(int tick=1;tick<=1200;++tick){
        auto t0=Clock::now();
        const auto& s=sparse.query(sim);
        auto t1=Clock::now();
        const auto& f=full.query(sim);
        auto t2=Clock::now();
        sparseMs+=std::chrono::duration<double,std::milli>(t1-t0).count();
        fullMs+=std::chrono::duration<double,std::milli>(t2-t1).count();
        same(s,f);
        sim.step(s.data(),s.size());
        check.step(all,full.particles);
        match(sim.ball,check.ball);
        require(sim.debris.size()==check.debris.size() && sim.heat==check.heat &&
                sim.integrationWork==check.integrationWork,"broken particles or loss ledger mismatch");
        for(size_t i=0;i<sim.debris.size();++i)match(sim.debris[i],check.debris[i]);
    }
    munmap((void*)all,bytes);
    std::printf("PASS city diameter %.0f, %lu ticks, %lu voxels, %zu released, %lu total candidates, "
                "%lu GPU bytes; sparse %lu visits %.4f ms/tick, full %lu visits %.4f ms/tick\n",
                diameter,full.ticks,full.particles,sim.debris.size(),full.returned,full.gpuBytes,
                sparse.visited,sparseMs/sparse.ticks,full.visited,fullMs/full.ticks);
}
int main(int argc,char**argv){
    synthetic();
    if(argc>1)history(argv[1],argc>2?std::atof(argv[2]):4.);
}
