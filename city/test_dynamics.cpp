#include "dynamics.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
using namespace ppt;

static void check(const Dynamics& d){
    double scale=Dynamics::kinetic(d.ball)+d.heat;
    assert(std::abs(d.energyResidual())<1e-7*std::max(1.,scale));
    assert(length2(d.momentumResidual())<1e-14*std::max(1.,length2(d.gravityImpulse)));
    auto pose=[&](const Body& a){
        assert(a.p.z>=a.r+d.floor_z-1e-8);
        double q=length2({a.q.x,a.q.y,a.q.z})+a.q.w*a.q.w;
        assert(std::abs(q-1)<1e-10);
        if(a.sleeping)assert(length2(a.v)+length2(a.w)==0.);
    };
    pose(d.ball);
    for(auto& b:d.debris)pose(b);
    assert(d.fractureLoss<=d.heat+1e-9);
    assert(d.primaryBreaks+d.secondaryBreaks==d.debris.size());
}

static void compare(const Dynamics& a,const Dynamics& b){
    auto match=[](const Body& a,const Body& b){
        assert(length2(a.p-b.p)==0. && length2(a.v-b.v)==0. && length2(a.w-b.w)==0.);
        assert(a.q.x==b.q.x && a.q.y==b.q.y && a.q.z==b.q.z && a.q.w==b.q.w);
        assert(a.cell.x==b.cell.x && a.cell.y==b.cell.y && a.cell.z==b.cell.z);
        assert(a.sleeping==b.sleeping);
    };
    match(a.ball,b.ball);
    assert(a.debris.size()==b.debris.size());
    for(std::size_t i=0;i<a.debris.size();++i)match(a.debris[i],b.debris[i]);
    assert(a.heat==b.heat && a.integrationWork==b.integrationWork);
}

static void small(){
    // Compact and over-complete queries must yield the same dynamics.
    std::vector<Cell> city;
    for(int x=-8;x<60;++x)
        for(int y=-6;y<=6;++y)
            for(int z=0;z<=(x==9||x==13 ? 6:0);++z)city.push_back({x,y,z,9});
    Dynamics dense(4,.6,{-4.,0.,2.6},{14.,0.,0.});
    Dynamics sparse=dense;
    // Visibility can change which rotations have been integrated. Save w
    // for unobserved particles then replay them without altering physics.
    Dynamics deferred=dense;
    deferred.deferSpin=true;
    std::vector<std::vector<Vec>> history;
    for(int t=1;t<=1200;++t){
        std::vector<Cell> bins;
        for(const Cell& c:city){
            auto close=[&](const Body& a){
                return !a.sleeping && length2(a.p-center(c))<=(a.r+1.25)*(a.r+1.25);
            };
            if(close(sparse.ball)||std::any_of(sparse.debris.begin(),sparse.debris.end(),close))
                bins.push_back(c);
        }
        dense.step(city.data(),city.size());
        sparse.step(bins.data(),bins.size());
        deferred.step(bins.data(),bins.size());
        compare(dense,sparse);
        assert(deferred.debris.size()==dense.debris.size());
        history.resize(deferred.debris.size());
        for(std::size_t i=0;i<history.size();++i) {
            Body& b=deferred.debris[i];
            if(!b.sleeping)history[i].push_back(b.w);
            if(t%157==0 || t==1200 || (i%4==0 && t%3==0)){
                Body replay=b;
                for(Vec w:history[i]){replay.w=w;Dynamics::rotate(replay);}
                history[i].clear();
                b.q=replay.q;
            }
        }
        if(t%157==0 || t==1200)compare(dense,deferred);
        check(dense);
    }
    assert(dense.ball.p.x>70 && dense.secondaryBreaks>0 && dense.pavementBreaks>0);
    assert(std::any_of(dense.debris.begin(),dense.debris.end(),[](const Body& a){return a.sleeping;}));
    // A freely falling ball cannot gain energy when it bounces.
    Dynamics drop(4,0,{0.,0.,12.},{0.,0.,0.});
    for(int t=0;t<1200;++t)drop.step(nullptr,0);
    check(drop);
    assert(drop.ball.p.z<2.0001 && drop.heat>0);
    // Structures at other elevations use the same bond rule.
    Dynamics low(4,-5.,{0.,.5,-3.},{14.,0.,0.});
    Cell below{5,0,-3,20};
    for(int t=0;t<60;++t)low.step(&below,1);
    check(low);
    assert(low.primaryBreaks==1 && low.pavementBreaks==0);
    std::puts("PASS sparse/dense replay, deferred spin, secondary impacts, settling, conservation ledgers");
}

int main(int argc,char**argv){
    if(argc==1){small();return 0;}
    if(argc!=3 && argc!=8){
        std::puts("usage: test_dynamics [particles.bin diameter [floor_z x y vx vy]]");
        return 1;
    }
    int fd=open(argv[1],O_RDONLY);
    assert(fd!=-1);
    auto bytes=lseek(fd,0,SEEK_END);
    assert(bytes>0 && bytes%sizeof(Cell)==0);
    const Cell* c=(const Cell*)mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0);
    assert(c!=MAP_FAILED);
    double diam=std::atof(argv[2]),z=.61,x=508.4307,y=-450.37584,vx=-13.032455,vy=5.114207;
    if(argc==8){
        z=std::atof(argv[3]);x=std::atof(argv[4]);y=std::atof(argv[5]);
        vx=std::atof(argv[6]);vy=std::atof(argv[7]);
    }
    Dynamics d(diam,z,{x,y,z+.5*diam},{vx,vy,0});
    double ms=0;
    std::puts("time x y z vx vy vz primary secondary pavement active count cell_count max_z avg_tick_ms");
    for(int tick=1;tick<=1200;++tick){
        using Clock=std::chrono::steady_clock;
        auto start=Clock::now();
        d.step(c,bytes/sizeof(Cell));
        ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        check(d);
        if(tick%60)continue;
        int n=0,sites=0;
        double top=0.;
        for(auto& b:d.debris){
            if(!b.sleeping)++n;
            top=std::max(top,b.p.z);
            sites+=b.cell.count;
        }
        auto a=d.ball;
        std::printf("%.1f %.2f %.2f %.2f %.2f %.2f %.2f %lu %lu %lu %d %zu %d %.2f %.4f\n",
            tick/120.,a.p.x,a.p.y,a.p.z,a.v.x,a.v.y,a.v.z,d.primaryBreaks,d.secondaryBreaks,d.pavementBreaks,
            n,d.debris.size(),sites,top,ms/tick);
    }
    std::printf("work %.6e heat %.6e fracture %.6e KE %.6e residual %.6e netP %.6e\n",d.integrationWork,d.heat,
                d.fractureLoss,Dynamics::kinetic(d.ball),d.energyResidual(),std::sqrt(length2(d.momentumResidual())));
    munmap((void*)c,bytes);
    close(fd);
}
