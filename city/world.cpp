// C ABI for a shared physical world and an observation-driven rigid transform query.
#include "candidates.h"
#include "spin.h"
#include <string>
#include <cstring>
#include <cmath>
using namespace ppt;

namespace {
thread_local std::string problem;
struct Piece {
    Quat last{};
    // Spin changes matter to the physical contact solver. Absolute orientation
    // of a spherical collision proxy is only needed to transform its material.
    struct Run { Vec omega; unsigned n; int node; };
    std::vector<Run> history;
    int lastSeen=0;
    void append(Vec w,int node) {
        if(length2(w)<1.e-20) return;
        if(!history.empty() && history.back().node==node && !std::memcmp(&history.back().omega,&w,sizeof(Vec)))
            ++history.back().n;
        else history.push_back({w,1,node});
    }
    void archive() {
        // Freeze velocities already advanced by contact proxies, then combine
        // consecutive identical flight segments and discard old graph links.
        size_t kept=0;
        for(auto sample:history){
            sample.node=-1;
            if(kept && !std::memcmp(&history[kept-1].omega,&sample.omega,sizeof(Vec)))
                history[kept-1].n+=sample.n;
            else history[kept++]=sample;
        }
        history.resize(kept);
    }
    Quat resolve(uint64_t &rotated,SpinGraph& graph) {
        if(history.empty())return last;
        Body a{}; a.q=last;
        // The requested pose depends on its previous committed orientation
        // and intervening kicks. Respect their original order exactly.
        for(const auto& r:history) {
            a.w=r.node<0?r.omega:graph.query(r.node);
            if(length2(a.w-r.omega)!=0) throw std::runtime_error("contact replay mismatch");
            for(unsigned n=0;n<r.n;++n) Dynamics::rotate(a);
            rotated+=r.n;
        }
        last=a.q;
        history.clear();
        if(history.capacity()>48)history.shrink_to_fit();
        return last;
    }
};
struct Solver {
    Dynamics world;
    Candidates broad;
    SpinGraph graph;
    std::vector<Piece> pieces;
    uint64_t steps=0,replayed=0,lazy=0,requested=0,all=0,returning=0,maxBytes=0;
    double energyError=0, momentumError=0;
    bool full;
    Solver(const char* path,bool f,double d,const double *a):
        world(d,a[0],{a[1],a[2],a[0]+.5*d},{a[3],a[4],0}),broad(path,f),full(f) {
        world.deferSpin=!f;
        if(!f)world.log=&graph;
    }
    void tick(){
        if(!full && steps && steps%120==0){
            for(auto& p:pieces)p.archive();
            graph.clear();
        }
        auto& candidates=broad.query(world);
        world.step(candidates.data(),candidates.size());
        ++steps;
        if(!full)pieces.resize(world.debris.size());
        uint64_t bytes=pieces.capacity()*sizeof(Piece);
        for(size_t i=0;i<world.debris.size();++i){
            auto& b=world.debris[i];
            if(length2(b.w)>=1e-20)++lazy;
            if(!full) {
                if(length2(b.w)>=1e-20)pieces[i].append(b.w,graph.state(i+1,b.w));
                bytes+=pieces[i].history.capacity()*sizeof(Piece::Run);
            }
        }
        bytes+=graph.events.size()*sizeof(SpinGraph::Event)+graph.pairs.size()*sizeof(SpinGraph::Pair);
        maxBytes=std::max(maxBytes,bytes);
        energyError=std::max(energyError,std::abs(world.energyResidual()));
        momentumError=std::max(momentumError,std::sqrt(length2(world.momentumResidual())));
    }
};
void put(double* a,const Body& b,Quat q){
    double f[]={b.p.x,b.p.y,b.p.z,q.x,q.y,q.z,q.w,b.v.x,b.v.y,b.v.z,
                b.w.x,b.w.y,b.w.z,b.m,b.r,b.sleeping?1.:0.};
    std::memcpy(a,f,sizeof(f));
}
}
extern "C" {
const char* lastError(){return problem.c_str();}
Solver* start(const char* path,int full,double d,const double* init){
    try{return new Solver(path,full,d,init);}
    catch(const std::exception& e){problem=e.what();return nullptr;}
}
void finish(Solver* s){delete s;}
int advance(Solver* s,double* ball){
    try{
        for(int i=0;i<4;++i)s->tick();
        put(ball,s->world.ball,s->world.ball.q);
        return int(s->world.debris.size());
    }catch(const std::exception& e){problem=e.what();return -1;}
}
// Query all material that could contribute to any camera ray. The worst
// rotated within-voxel center distance is sqrt(3)/2. Expand by the original
// power sphere radius and a numerical margin. No distance/occlusion heuristics.
int observe(Solver* s,const double* planes,Cell* cells,double* bodies,int* ids){
    try {
    int n=0;
    auto& debris=s->world.debris;
    s->all+=debris.size();
    for(int i=0;i<(int)debris.size();++i){
        const auto& b=debris[i];
        cells[i]=b.cell;
        bool wanted=true;
        if(!s->full)for(int j=0;j<5;++j){
            auto v=planes+4*j;
            if(b.p.x*v[0]+b.p.y*v[1]+b.p.z*v[2]+v[3]<-1.23){wanted=false;break;}
        }
        Quat q=b.q;
        if(wanted){
            if(!s->full){
                auto& x=s->pieces[i];
                if(x.lastSeen>0 && int(s->steps)>x.lastSeen+4)++s->returning;
                x.lastSeen=int(s->steps);
                q=x.resolve(s->replayed,s->graph);
            }
            ids[n++]=i;
        }
        put(bodies+16*i,b,q);
    }
    s->requested+=n;
    return n;
    }catch(const std::exception& e){problem=e.what();return -1;}
}
void audit(Solver *s,double* out) {
    auto& w=s->world;auto& c=s->broad;
    double a[]={double(c.particles),double(c.ticks),double(c.visited),double(c.returned),
      double(c.gpuBytes),double(w.primaryBreaks),double(w.secondaryBreaks),double(w.pavementBreaks),
      double(w.impacts),w.heat,w.fractureLoss,w.integrationWork,s->energyError,s->momentumError,
      w.foundation.x,w.foundation.y,w.foundation.z,w.gravityImpulse.z,double(s->all),double(s->requested),
      double(s->returning),double(s->lazy),double(s->full?s->lazy:s->replayed),double(s->maxBytes),
      double(s->graph.recorded),double(s->graph.traced),double(s->graph.binary),
      double(s->graph.tracedBinary),double(s->graph.deepest)};
    std::memcpy(out,a,sizeof(a));
}
}
