// GPU approach, paired street and delayed pressure. The only observation
// domain is district 0. The source is fixed before any reference run.
#define EVENT_STREET
#include "district.cu"
#include "event_rail.cuh"

namespace {
enum Schedule { FULL, REGIONAL, EVENT, ANALYTIC, PRUNED, FROZEN };
struct Run {
    int k, horizon, suppress, method, earliest, last;
    rail::Ball* rods;
    rail::Launch* shots;
    int* deadlines;
    State* outputs;
    bool sparse() const {return method==EVENT;}
    bool query() const {return sparse() || method==ANALYTIC || method==FROZEN;}
    bool local() const {return sparse() || method==PRUNED || method==FROZEN;}
};
Run run;
int reach(int horizon) {return 2*((horizon+delay-1)/delay);}

__device__ void enter(World a,int d,int tick,rail::Launch shot){
    State& b=a.s[d];
    if(!shot.tick || tick+1<shot.tick){
        // Hold a hidden placeholder. Pressure still propagates along the road.
        advance(a,d,tick);
    }else if(tick+1==shot.tick){
        advance(a,d,tick);
        b.y=shot.y;
        b.v=shot.speed;
        b.angle=(b.y+8)/R;
    }else advance(a,d,tick);
}

// Keep both members of an open road at the same deadline. Edges between
// roads can only carry wave[tick] to a reader at tick+delay.
__device__ void drive_pair(World a,int tick,const rail::Launch* shots,int d){
    State& b=a.s[d];
    float old=b.y;
    enter(a,d,tick,shots[d]);
    if(a.paired()){
        State& c=a.s[d+1];
        float prev=c.y;
        enter(a,d+1,tick,shots[d+1]);
        float overlap=b.y+c.y-(128.f-2*R);
        if(overlap>0){
            b.y-=overlap*.5f;c.y-=overlap*.5f;
            float closing=b.v+c.v;
            if(closing>0){
                b.v-=.95f*closing;c.v-=.95f*closing;
                b.contact++;c.contact++;
            }
        }
        if(tick+1>shots[d+1].tick)c.angle+=(c.y-prev)/R;
    }
    if(tick+1>shots[d].tick)b.angle+=(b.y-old)/R;
}

__global__ void drive(World a,int tick,const rail::Launch* shots,int live){
    int d=(blockIdx.x*blockDim.x+threadIdx.x)*(a.paired()?2:1);
    if(d<live)drive_pair(a,tick,shots,d);
}

void begin(){
    int n=w.n;
    rail::init<<<n,run.k>>>(run.rods,run.shots,run.suppress);
    if(run.query()){
        int cutoff[maxD];
        for(int d=0;d<n;d++)cutoff[d]=run.horizon-(run.sparse()?d/2*delay:0);
        check(cudaMemcpy(run.deadlines,cutoff,n*sizeof(int),cudaMemcpyHostToDevice));
        rail::query<<<n,run.k>>>(run.rods,run.shots,run.deadlines);
        rail::Launch pending[maxD];
        check(cudaMemcpy(pending,run.shots,n*sizeof(rail::Launch),cudaMemcpyDeviceToHost));
        run.earliest=run.horizon+1;
        for(int d=0;d<n;d++)if(pending[d].tick)
            run.earliest=std::min(run.earliest,pending[d].tick);
    }
}
}

extern "C" int event_reset(int n,int k,int horizon,int method,int suppress){
    try{
        if(k<8 || k>rail::capacity || (k&(k-1)) || horizon<4 || horizon%4 ||
           horizon>ticks || method<FULL || method>FROZEN || n<1 || n>maxD || (n>1 && n%2))
            throw std::runtime_error("Invalid event case");
        int m=(method==FULL || method==ANALYTIC)?n:std::min(n,reach(horizon));
        if(reset(m,2))return 1;
        for(int d=0;d<m;d++){host[d].y=-8;host[d].v=0;}
        check(cudaMemcpy(w.s,host,m*sizeof(State),cudaMemcpyHostToDevice));
        check(cudaMemset(w.wave,0,horizon*m*sizeof(int)));
        run={k,horizon,suppress,method};
        // Guaranteed lower/upper arrival bounds for the forward solver.
        run.earliest=(35*120*(k-1)+3458)/3459;
        run.last=(145*120*(k-1)+1459)/1460;
        run.rods=gpu<rail::Ball>(m*k);
        run.shots=gpu<rail::Launch>(m);
        run.deadlines=gpu<int>(m);
        run.outputs=gpu<State>(horizon/4*2);
        check(cudaDeviceSynchronize());
    }GUARD
}

namespace {
void pack(const State* states,double* out){
        const auto& b=states[0];
        *out++=b.y;*out++=b.v;*out++=b.angle;*out++=b.broken;*out++=b.count[0];
        *out++=b.grain;*out++=b.contact;*out++=b.arrivals;
        *out++=w.paired()?128-states[1].y:0;
        *out++=w.paired()?-states[1].v:0;
        *out++=w.paired()?-states[1].angle:0;
}
}

#ifndef FUSED_ROADS
namespace {
void frame(){
        if(t+4>run.horizon)throw std::runtime_error("Past event horizon");
        if(!t)begin(); // Includes command initialization and the GPU history query in timing.
        if(!run.query() && t<run.last)rail::step<<<w.n,run.k>>>(run.rods,run.shots,t);
        for(int substep=0;substep<4;substep++,t++){
            if(t+1<run.earliest)continue;
            int live=run.sparse()?std::min(w.n,reach(run.horizon-t)):w.n;
            dim3 grid(std::clamp(1024/live,2,32),live);
            drive<<<(live+127)/128,128>>>(w,t,run.shots,live);
            if(run.local()){
                fracture<true><<<grid,128>>>(w,t,false);
                if(w.paired())fracture<true><<<grid,128>>>(w,t,true);
                grid=dim3(32,1);
            }else{
                fracture<<<grid,128>>>(w,t,false);
                if(w.paired())fracture<<<grid,128>>>(w,t,true);
            }
            debris<0><<<grid,128>>>(w,t);
            debris<1><<<grid,128>>>(w,t);
            debris<2><<<grid,128>>>(w,t);
        }
        check(cudaGetLastError());
}
}
extern "C" int event_step(double* out){
    try{
        frame();
        check(cudaMemcpy(host,w.s,std::min(2,w.n)*sizeof(State),cudaMemcpyDeviceToHost));
        pack(host,out);
    }GUARD
}

// Identical kernel calls and 30 Hz output in the throughput experiment.
// A prerecorded command stream needs only one final CPU/GPU rendezvous.
extern "C" int event_batch(double* out){
    try{
        if(t)throw std::runtime_error("Batch requires fresh world");
        int m=std::min(2,w.n),count=run.horizon/4;
        std::vector<State> states(count*m);
        for(int f=0;f<count;f++){
            frame();
            check(cudaMemcpyAsync(run.outputs+f*m,w.s,m*sizeof(State),cudaMemcpyDeviceToDevice));
        }
        check(cudaMemcpy(states.data(),run.outputs,count*m*sizeof(State),cudaMemcpyDeviceToHost));
        for(int i=0;i<count;i++)pack(states.data()+i*m,out+i*11);
    }GUARD
}

#else
#include "event_fused.cuh"
#endif

// Untimed diagnostics, including hidden contacts in all resident districts.
extern "C" int event_end(U64* h,int* stats,int* history){
    try{
        if(t!=run.horizon)throw std::runtime_error("Incomplete observation");
        auto dst=gpu<U64>(1);
        check(cudaMemset(dst,0,sizeof(U64)));
        fingerprint<<<1,256>>>(w,dst);
        check(cudaMemcpy(h,dst,sizeof(U64),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(host,w.s,w.n*sizeof(State),cudaMemcpyDeviceToHost));
        rail::Launch shots[maxD];
        check(cudaMemcpy(shots,run.shots,w.n*sizeof(rail::Launch),cudaMemcpyDeviceToHost));
        std::fill_n(stats,5,0);
        for(int d=0;d<w.n;d++){
            auto& b=host[d];
            stats[0]+=b.broken;stats[1]+=shots[d].contacts;stats[2]+=shots[d].tick>0;
            stats[3]+=b.grain;stats[4]+=!(d%2)?b.contact:0;
            *history++=shots[d].tick;*history++=shots[d].contacts;*history++=int(shots[d].hash);
        }
    }GUARD
}
