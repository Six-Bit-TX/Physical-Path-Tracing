#pragma once
#include "dynamics.h"
#include <cstring>
#include <deque>

// Causal graph for the portion of the rigid-body state that cannot be seen
// by the sphere broad phase. Linear proxies are always live. Both incident
// angular velocities are needed to recover the tangential impulse of a pair.
namespace ppt {
struct SpinGraph final : SpinSink {
    struct Pair {
        Vec av,bv,n;
        double ra,rb,invIa,invIb,vn,jn,k;
    };
    struct Event {
        int left,right;    // indices into angular velocities, 2 slots per event
        int pair;          // -1 external torque, -2 drag, -3 committed source
        bool done;
        Vec value[2];      // after evaluating, the two exact outgoing spins
    };
    std::deque<Event> events;
    std::deque<Pair> pairs;
    std::vector<int> heads,work;
    uint64_t recorded=0,traced=0,binary=0,tracedBinary=0,deepest=0;
    int add(Event e) {
        int index=int(2*events.size());
        events.push_back(e);
        return index;
    }
    void clear(){
        heads.clear();
        events.clear();
        pairs.clear();
    }
    int state(int id,Vec w) {
        if(id>=int(heads.size()))heads.resize(id+1,-1);
        if(heads[id]<0)heads[id]=add({-1,-1,-3,true,{w,{}}});
        return heads[id];
    }
    void contact(int i,int j,const Body& a,const Body* b,Vec n,Vec impulse,
                 double vn,double jn,double k) override {
        int l=state(i,a.w);
        ++recorded;
        if(!b){
            heads[i]=add({l,-1,-1,false,{cross(n,impulse)*(2.5/(a.m*a.r)),{}}});
            return;
        }
        int r=state(j,b->w);
        int t=add({l,r,int(pairs.size()),false,{}});
        pairs.push_back({a.v,b->v,n,a.r,b->r,2.5/(a.m*a.r),2.5/(b->m*b->r),vn,jn,k});
        heads[i]=t;
        heads[j]=t+1;
        ++binary;
    }
    void scale(int i,Vec w,double scale) override {
        int l=state(i,w);
        ++recorded;
        heads[i]=add({l,-1,-2,false,{{scale,0,0},{}}});
    }
    Vec get(int pos) const {return events[pos/2].value[pos%2];}
    Vec query(int key) {
        work.clear();
        work.push_back(key/2);
        while(!work.empty()){
            deepest=std::max(deepest,uint64_t(work.size()));
            Event& e=events[work.back()];
            if(e.done){work.pop_back();continue;}
            // Travel back to the most recent solved predecessors, then
            // evaluate only this observation's reachable subgraph in order.
            if(!events[e.left/2].done){work.push_back(e.left/2);continue;}
            if(e.right>=0 && !events[e.right/2].done){work.push_back(e.right/2);continue;}
            Vec wa=get(e.left);
            if(e.pair>=0){
                auto& b=pairs[e.pair];
                Vec wb=get(e.right);
                Vec rel=b.av+cross(wa,b.n)*b.ra;
                rel-=b.bv-cross(wb,b.n)*b.rb;
                Vec jt=(rel-b.n*b.vn)*b.k;
                Vec torque=cross(b.n,b.n*b.jn+jt);
                e.value[0]=wa-torque*b.invIa;
                e.value[1]=wb-torque*b.invIb;
                ++tracedBinary;
            }else if(e.pair==-1)e.value[0]=wa-e.value[0];
            else e.value[0]=wa*e.value[0].x;
            ++traced;
            e.done=true;
            work.pop_back();
        }
        return get(key);
    }
};
}
