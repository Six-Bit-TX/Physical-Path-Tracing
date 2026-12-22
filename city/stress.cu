// Forward stress transport on occupied metre bins and observation-time pose
// reconstruction. All solvers run the same contact and transport kernels.
#include "stress_params.h"
#ifndef PHYSICS_ONLY
#include "stress_render.cuh"
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
namespace sim {
constexpr int BINS=1<<23, TABLE=1<<28;
constexpr int N=112428921, NT=1268251, LIM=12000000;
#ifndef PPT_HZ
#define PPT_HZ 120
#endif
constexpr int HZ=PPT_HZ, SUBSTEPS=HZ/30;
static_assert(HZ==120 || HZ==240 || HZ==480 || HZ==960);
constexpr float X=-84, G=.61f, R=.45f, dt=1.f/HZ, grav=9.81f;
using ull=unsigned long long;
struct Tile {int x,y,z,first,end;};
struct Links {int k[6];};
struct Body {
    float3 p; int id;
    float3 v; int start;
    float3 axis; int stop; // constant spin in free flight, captured by substrate at rest
};
struct Ball {
    double y,velocity,angle,r,mass,initial,initial_y;
    double work,drag;
};
struct Count {
    int n,direct,moving,nTiles,groups;
    int tick,error;
    ull visits,tiles,contacts,sites;
    ull heat; // integer Joules lost in the bond graph
    ull stored; // strain energy sent to next tick
    ull cost; // work on the bond graph this tick
    ull collision; // work on detached grains this tick (millijoules)
    double losses,correction,exchange;
    ull pairs,obstacles,transferred;
    double strain,kinetic,momentum; // accounting reductions
};
struct World {
    short4* cells;
    Tile* tiles;
    unsigned *first,*tileOf;
    Links* links;
    int *table;
    unsigned *receipts;
    ull *low,*high;
    int *broken,*mark,*active;
    unsigned *input,*output; // incoming J or, in gather mode, (tick, outgoing J per edge)
    Body* bodies;
    int *activeGroups;
    unsigned *masks;
    Ball* ball;
    Count* c;
    Pose *poses,*mobile;
    unsigned char* held;
    float4* orientations;
    int* nposes;
    ull* digest;
    int mode;
    float3* previous;
    Paths paths;
};
struct Camera {float3 eye,dir,right,up;};
World w{};
Camera last{};
int lastTick=-1, previousCaptured=0;
Count counters{};
Ball host{};
std::string problem;
std::vector<void*> arena;
void ok(cudaError_t e){
    if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
}
template<class T> void alloc(T*& p,size_t n){
    ok(cudaMalloc(&p,n*sizeof(T)));
    arena.push_back(p);
}
template<class T> void read(T*& p,size_t n,std::string name){
    alloc(p,n);
    FILE* f=fopen(name.c_str(),"rb");
    if(!f)throw std::runtime_error("Missing "+name);
    std::vector<T> buf(std::min(n,(1ul<<25)/sizeof(T)));
    for(size_t i=0;i<n;i+=buf.size()){
        size_t k=std::min(buf.size(),n-i);
        if(fread(buf.data(),sizeof(T),k,f)!=k)throw std::runtime_error("Short "+name);
        ok(cudaMemcpy(p+i,buf.data(),k*sizeof(T),cudaMemcpyHostToDevice));
    }
    if(fgetc(f)!=EOF)throw std::runtime_error("Long "+name);
    fclose(f);
}
using namespace orb;
#define D __device__ __forceinline__
D float3 center(short4 a){return make_float3(a.x+.5f,a.y+.5f,a.z+.5f);}
D float mass(short4 a){return 38.f+4.f*min(30,int(a.w));}
D float3 delta(float3 p,Ball b){return sub(p,make_float3(X,float(b.y),G+float(b.r)));}
D float length2(float3 v){return dot(v,v);}
D float4 quat(Body a,int tick){
    float speed=sqrtf(length2(a.axis));
    float angle=.5f*dt*(min(tick,a.stop)-a.start)*speed;
    float s,c; sincosf(angle,&s,&c);
    float3 v=mul(a.axis,s/fmaxf(speed,1.e-12f));
    return make_float4(v.x,v.y,v.z,c);
}
D double mech(Body a,float m,short4 cell){
    return m*(.5*length2(a.v)+.2*R*R*length2(a.axis)*(a.stop==INT_MAX)
              +double(grav)*(a.p.z-(cell.z+.5f)));
}
// A front intersects the ball or has received a strain pulse. Tile marks
// are gathered only after the preceding tick's scatter has completed.
__global__ void findTiles(World s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=NT)return;
    Tile t=s.tiles[i];
    float d2=length2(delta(make_float3(t.x+4,t.y+4,t.z+4),*s.ball));
    float r=s.ball->r;
    if(d2<=(r+7.5f)*(r+7.5f) || s.mark[i]==s.c->tick+1){
        int k=atomicAdd(&s.c->nTiles,1);
        s.active[k]=i;
    }
}
D unsigned value(unsigned x,int epoch){return int(x>>16)==epoch ? (x&65535u) : 0u;}
// Two implementations of exactly the same simultaneous integer flux.
// The conventional gather is available as an independent control. Scatter
// reads one incoming word per anchor and pays for edges only on a pulse.
D unsigned gatherEnergy(World s,int id,int epoch){
    unsigned e=s.receipts[id]+value(s.input[id],epoch);
    for(int j:s.links[id].k)if(j>=0)e+=value(s.input[j],epoch);
    return e;
}
template<bool gather,bool local> D void evaluate(World s,int id,int epoch){
    short4 cell=s.cells[id];
    float3 p=center(cell);
    float3 d=delta(p,*s.ball);
    float r=s.ball->r;
    unsigned e=gather ? gatherEnergy(s,id,epoch) : s.input[id];
    if(e){
        if(gather)s.receipts[id]=0;
        else s.input[id]=0;
    }
    bool ground=cell.z==0;
    bool impact=ground ? d.x*d.x+d.y*d.y<=.55f*r : length2(d)<(r+R)*(r+R);
    if(!e && !impact)return;
    if(s.broken[id]<0){
        float m=mass(cell);
        float h=hash(unsigned(id));
        unsigned cost=unsigned(ceilf(m*(1.5f+5*h)*(ground?3.f:1.f)));
        float v=s.ball->velocity;
        if(ground && (v<=0.f || s.ball->mass*grav < (50000.+690000.*h)*3.141592654*r*r))impact=false;
        if(impact){
            // The drive supplies crushing work and launches a pulse whose
            // strength depends on the normal component of the impact.
            float vn=v*fmaxf(.15f,d.y/(r+R));
            unsigned offer=cost+unsigned(.12f*m*vn*vn);
            atomicAdd(&s.c->cost,ull(offer));
            e+=offer;
        }
        if(e>=cost && cell.z>=0){
            int k=atomicAdd(&s.c->n,1);
            if(k>=LIM){atomicExch(&s.c->error,1);return;}
            s.broken[id]=k;
            if(impact)atomicAdd(&s.c->direct,1);
            atomicAdd(&s.c->sites,ull(cell.w));
            e-=cost;
            atomicAdd(&s.c->heat,ull(cost));
            // Part of the surplus strain becomes translational and angular
            // ejecta energy. The support receives the opposite impulse.
            unsigned eject=e/5;
            e-=eject;
            float3 axis=unit(make_float3(hash(id+71)-.5f,hash(id+173)-.5f,hash(id+613)-.5f));
            float3 normal=unit(make_float3(hash(id+9123)-.5f,.25f,hash(id+996)));
            float3 vel=mul(normal,sqrtf(1.7f*eject/m));
            float3 spin=mul(axis,sqrtf(.75f*eject/m)/R);
            Body a{p,id,vel,epoch,spin,INT_MAX};
            s.bodies[k]=a;
            atomicOr(s.masks+(k>>5),1u<<(k&31));
            atomicAdd(&s.c->exchange,double(m)*vel.y);
        }
    }
    if(e){
        unsigned q=e/9;
        int edges=1;
        if(q){
            if(q>65535u)atomicExch(&s.c->error,2);
            if(gather)s.output[id]=((epoch+1)<<16)|q;
            else atomicAdd(s.output+id,q);
            if(local)atomicExch(s.mark+s.tileOf[id],epoch+2);
            for(int j:s.links[id].k)if(j>=0){
                ++edges;
                if(!gather)atomicAdd(s.output+j,q);
                if(local)atomicExch(s.mark+s.tileOf[j],epoch+2);
            }
            atomicAdd(&s.c->stored,ull(q*edges));
        }
        atomicAdd(&s.c->heat,ull(e-q*edges));
    }
}
template<bool gather> __global__ void dense(World s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N)evaluate<gather,false>(s,i,s.c->tick);
}
__global__ void sparse(World s){
    int epoch=s.c->tick;
    for(int j=blockIdx.x;j<s.c->nTiles;j+=gridDim.x){
        Tile tile=s.tiles[s.active[j]];
        if(!threadIdx.x)atomicAdd(&s.c->visits,ull(tile.end-tile.first));
        for(int i=tile.first+threadIdx.x;i<tile.end;i+=blockDim.x)evaluate<false,true>(s,i,epoch);
    }
}
__global__ void mapTiles(World s){
    Tile t=s.tiles[blockIdx.x];
    for(int i=t.first+threadIdx.x;i<t.end;i+=blockDim.x)s.tileOf[i]=blockIdx.x;
}
// Queue whole 32-body groups so that neighboring lanes read consecutive
// records. Captured groups cost one mask test and no body-state loads.
__global__ void compact(World s){
    int n=(min(s.c->n,LIM)+31)>>5;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
        if(s.masks[i])s.activeGroups[atomicAdd(&s.c->groups,1)]=i;
    }
}
D int awake(World s,int i){
    int group=s.activeGroups[i>>5];
    return s.masks[group]&(1u<<(i&31)) ? (group<<5)+(i&31) : -1;
}
// Address a single original cell in the stationary source. Linear probing
// is used only on hash collisions, with a coordinate check at every probe.
D unsigned key(int x,int y,int z){
    unsigned v=unsigned(x)*73856093u ^ unsigned(y)*19349663u ^ unsigned(z)*83492791u;
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;return v^(v>>16);
}
__global__ void indexCells(World s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    short4 a=s.cells[i];
    unsigned j=key(a.x,a.y,a.z)&(TABLE-1);
    while(atomicCAS(s.table+j,-1,i)!=-1)j=(j+1)&(TABLE-1);
}
D int obstacle(World s,float3 p){
    int x=__float2int_rd(p.x),y=__float2int_rd(p.y),z=__float2int_rd(p.z);
    unsigned b=key(x,y,z)&(TABLE-1);
    for(;;){
        int j=s.table[b];
        if(j<0)return -1;
        short4 a=s.cells[j];
        if(a.x==x && a.y==y && a.z==z)return s.broken[j]<0 ? j : -1;
        b=(b+1)&(TABLE-1);
    }
}
// Approximate granular collisions. Shift a 1.15 m grid every tick, select
// two distinct IDs per bucket independent of execution order. Exact distance
// and closing speed prevent false contacts. This samples dense clusters,
// it does not resolve every simultaneous pair. A full proxy receives at
// most one equal-and-opposite pair impulse per tick.
D unsigned bucket(float3 p,int t){
    return key(__float2int_rd(p.x/1.15f+hash(3*t)),
               __float2int_rd(p.y/1.15f+hash(3*t+1)),
               __float2int_rd(p.z/1.15f+hash(3*t+2)))&(BINS-1);
}
template<bool resolve> __global__ void grainContacts(World s){
    int tick=s.c->tick+1;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<32*s.c->groups;i+=blockDim.x*gridDim.x){
        int k=awake(s,i);
        if(k<0)continue;
        Body& a=s.bodies[k];
        unsigned cell=bucket(a.p,tick);
        if(!resolve){
            ull stamp=ull(tick)<<32;
            atomicMax(s.low+cell,stamp|unsigned(~a.id));
            atomicMax(s.high+cell,stamp|unsigned(a.id));
        }else if(~int(s.low[cell])==a.id){
            int other=int(s.high[cell]);
            if(other==a.id)continue;
            Body& b=s.bodies[s.broken[other]];
            float3 d=sub(b.p,a.p);
            if(length2(d)>=4*R*R)continue;
            float3 n=unit(d);
            float speed=dot(n,sub(a.v,b.v));
            if(speed<=0)continue;
            float ma=mass(s.cells[a.id]),mb=mass(s.cells[b.id]);
            float j=1.23f*speed/(1.f/ma+1.f/mb);
            float3 va=a.v,vb=b.v;
            a.v=sub(va,mul(n,j/ma));
            b.v=add(vb,mul(n,j/mb));
            double dissipated=.5*ma*(length2(va)-length2(a.v))+.5*mb*(length2(vb)-length2(b.v));
            atomicAdd(&s.c->losses,dissipated);
            atomicAdd(&s.c->pairs,1ull);
        }
    }
}
// A closing grain in an intact cell excites the next strain pulse. The
// impulse is taken up by the substrate, and the transmitted work is
// debited from the grain before the remaining loss is charged as heat.
__global__ void moveGrains(World s){
    int len=s.mode ? min(s.c->n,LIM) : 32*s.c->groups;
    Ball ball=*s.ball;
    int epoch=s.c->tick+1;
    double loss=0,imp=0,correction=0;
    ull coll=0,hits=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<len;i+=blockDim.x*gridDim.x){
        int k=s.mode ? i : awake(s,i);
        if(!s.mode)__syncwarp(); // all 32 mask readers finish before a lane can retire
        if(k<0)continue;
        Body a=s.bodies[k];
        if(a.stop<=epoch)continue;
        short4 cell=s.cells[a.id];
        float m=mass(cell);
        double before=mech(a,m,cell);
        float vy=a.v.y;
        float3 d=delta(a.p,ball);
        float r=ball.r+R;
        double work=0;
        if(length2(d)<r*r){
            float3 n=unit(d);
            float vn=ball.velocity*n.y-dot(n,a.v);
            if(vn>0){
                float j=1.15f*vn;
                a.v=add(a.v,mul(n,j));
                work=double(m)*j*n.y*ball.velocity;
                hits++;
            }
        }
        unsigned sent=0;
        int target=obstacle(s,a.p);
        if(target>=0){
            float3 n=unit(sub(center(s.cells[target]),a.p));
            float speed=dot(n,a.v);
            if(speed>0){
                a.v=sub(a.v,mul(n,1.19f*speed));
                sent=unsigned(fminf(1800.f,.24f*m*speed*speed));
                if(sent){
                    atomicAdd((s.mode==4?s.receipts:s.output)+target,sent);
                    atomicAdd(&s.c->stored,ull(sent));
                    atomicAdd(&s.c->transferred,ull(sent));
                    if(s.mode!=1 && s.mode!=4)atomicExch(s.mark+s.tileOf[target],epoch+1);
                }
                atomicAdd(&s.c->obstacles,1ull);
            }
        }
        a.p=add(a.p,mul(a.v,dt));
        a.p.z-=.5f*grav*dt*dt;
        a.v.z-=grav*dt;
        if(a.p.z<=G+R){
            a.p.z=G+R;
            a.v.z=fabsf(a.v.z)*.23f;
            // Scale sustained bed drag in seconds. Restitution is per hit.
            float drag=a.v.z>.25f?.78f:(HZ==120?.94f:powf(.94f,120.f/HZ));
            a.v.x*=drag;a.v.y*=drag;
            if(a.v.z<.23f && (length2(a.v)<.12f || length2(d)<r*r)){
                a.stop=epoch;
                a.v={};
            }
        }
        if(a.stop==INT_MAX)atomicAdd(&s.c->moving,1);
        else atomicAnd(s.masks+(k>>5),~(1u<<(k&31)));
        if(s.mode)s.orientations[k]=quat(a,epoch);
        s.bodies[k]=a;
        // Positive and negative contact work are summed in fixed-point. An
        // unsigned addition modulo 2^64 implements a signed reduction.
        long long mw=__double2ll_rn(1000.*work);
        coll+=ull(mw);
        double dissipated=before+.001*mw-mech(a,m,cell)-sent;
        loss+=fmax(0.,dissipated);
        correction+=fmax(0.,-dissipated);
        imp+=double(m)*(a.v.y-vy);
    }
    for(int offset=16;offset;offset>>=1){
        loss+=__shfl_down_sync(~0u,loss,offset);
        correction+=__shfl_down_sync(~0u,correction,offset);
        imp+=__shfl_down_sync(~0u,imp,offset);
        coll+=__shfl_down_sync(~0u,coll,offset);
        hits+=__shfl_down_sync(~0u,hits,offset);
    }
    if(!(threadIdx.x&31)){
        if(correction)atomicAdd(&s.c->correction,correction);
        if(loss)atomicAdd(&s.c->losses,loss);
        if(imp)atomicAdd(&s.c->exchange,imp);
        if(coll)atomicAdd(&s.c->collision,coll);
        if(hits)atomicAdd(&s.c->contacts,hits);
    }
}
__global__ void roll(World s){
    Ball& b=*s.ball;
    Count& c=*s.c;
    // Pure rolling on a straight level track. The no-slip constraint gives
    // effective mass 7M/5. Debit the drive work of each simultaneous contact.
    double work=double(c.cost)+.001*static_cast<long long>(c.collision);
    double v2=b.velocity*b.velocity-work/(.7*b.mass);
    if(v2<=0)c.error=3;
    b.work+=work;
    double v=sqrt(fmax(0.,v2));
    b.y+=v/HZ;
    b.angle+=v/(HZ*b.r);
    b.velocity=v*(HZ==120?.99993:pow(.99993,120./HZ));
    b.drag+=.7*b.mass*(v2-b.velocity*b.velocity);
    c.tick++;
    c.tiles+=(s.mode==1 || s.mode==4)?NT:c.nTiles;
    if(s.mode==1 || s.mode==4)c.visits+=N;
    c.strain=c.stored;
    c.nTiles=0;c.groups=0;c.stored=c.cost=c.collision=0;
}
// Project a conservative world-space sphere. For each axis, the change
// of x/z is bounded by (r + abs(x/z)*r)/(z-r). Mark both endpoints since
// the discrete observer never sees the motion between two sampled times.
D void invalidate(Paths path,float3 p,Camera cam,float k,float h){
    constexpr float margin=1.24f;
    float3 v=sub(p,cam.eye); float z=dot(v,cam.dir);
    if(z<=-margin)return;
    int side=path.side;
    int x0=0,x1=W/side-1,y0=0,y1=H/side-1;
    if(z>margin+.01f){
        float x=dot(v,cam.right)/(z*k*k),y=-dot(v,cam.up)/(z*h*h);
        float u=(1.f/k+fabsf(x))*margin/(z-margin),w=(1.f/h+fabsf(y))*margin/(z-margin);
        x0=max(0,int((.5f*(W-1)*(1.f+x-u)-1)/side));
        x1=min(x1,int((.5f*(W-1)*(1.f+x+u)+1)/side));
        y0=max(0,int((.5f*(H-1)*(1.f+y-w)-1)/side));
        y1=min(y1,int((.5f*(H-1)*(1.f+y+w)+1)/side));
    }
    for(int j=y0;j<=y1;++j)for(int i=x0;i<=x1;++i)
        atomicMin(path.dirty+j*(W/side)+i,__float_as_uint(fmaxf(0.f,z-margin)));
}
__global__ void observe(World s,Camera cam){
    float k=sqrtf(length2(cam.right)),h=sqrtf(length2(cam.up));
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<s.c->n;i+=blockDim.x*gridDim.x){
        Body a=s.bodies[i];
        if(s.paths.mode && a.stop>s.c->tick-SUBSTEPS){
            if(s.paths.mode==2){
                float3 old=a.start>=s.c->tick-SUBSTEPS?center(s.cells[a.id]):s.previous[i];
                invalidate(s.paths,old,cam,k,h);
                invalidate(s.paths,a.p,cam,k,h);
            }
            s.previous[i]=a.p;
        }
        if(s.held[i])continue;
        float3 v=sub(a.p,cam.eye);
        float z=dot(v,cam.dir);
        if(z<-1.23f || fabsf(dot(v,cam.right))>k*(k*z+1.23f*sqrtf(1+k*k))
                    || fabsf(dot(v,cam.up))>h*(h*z+1.23f*sqrtf(1+h*h)))continue;
        bool settled=a.stop<=s.c->tick;
        int j=atomicAdd(s.nposes+int(settled),1);
        if(settled)s.held[i]=1;
        // Backward material query. The last capture/flight interval leads
        // to the fracture tick and its pulse-generated spin.
        (settled?s.poses:s.mobile)[j]={a.p,a.id,s.mode?s.orientations[i]:quat(a,s.c->tick)};
    }
}
D ull mix64(ull x){
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull;
    return x^(x>>31);
}
__global__ void audit(World s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    ull a=0,b=0,c=0,d=0;
    double energy=0,mom=0;
    for(int j=i;j<N;j+=blockDim.x*gridDim.x){
        unsigned q=s.mode==4?gatherEnergy(s,j,s.c->tick):s.input[j];
        if(q)d^=mix64((ull(j)<<32)|q);
    }
    for(int j=i;j<s.c->n;j+=blockDim.x*gridDim.x){
        Body u=s.bodies[j];
        float4 q=s.mode?s.orientations[j]:quat(u,s.c->tick);
        ull key=mix64(ull(u.id)+1);
        a^=key;
        ull tag=key;
        for(int t=0;t<12;t++)tag=mix64(tag^reinterpret_cast<unsigned*>(&u)[t]);
        b^=tag;
        for(int t=0;t<4;t++)tag=mix64(tag^reinterpret_cast<unsigned*>(&q)[t]);
        c^=tag;
        short4 cell=s.cells[u.id];
        energy+=mech(u,mass(cell),cell);
        mom+=double(mass(cell))*u.v.y;
    }
    if(a)atomicXor(&s.digest[0],a);
    if(b)atomicXor(&s.digest[1],b);
    if(c)atomicXor(&s.digest[2],c);
    if(d)atomicXor(&s.digest[3],d);
    if(energy)atomicAdd(&s.c->kinetic,energy);
    if(mom)atomicAdd(&s.c->momentum,mom);
}
__global__ void clearAudit(World s){s.c->kinetic=s.c->momentum=0;}
void tick(){
    if(w.mode==1)dense<false><<<(N+255)/256,256>>>(w);
    else if(w.mode==4)dense<true><<<(N+255)/256,256>>>(w);
    else{
        findTiles<<<(NT+255)/256,256>>>(w);
        sparse<<<4096,128>>>(w);
    }
    compact<<<512,128>>>(w);
    grainContacts<false><<<1024,128>>>(w);
    grainContacts<true><<<1024,128>>>(w);
    ok(cudaMemset(&w.c->moving,0,sizeof(int)));
    moveGrains<<<1024,128>>>(w);
    roll<<<1,1>>>(w);
    std::swap(w.input,w.output);

}
#define CHECKED catch(const std::exception& e){problem=e.what();return -1;} return 0;
bool render=false;
}
extern "C" {
using namespace sim;
int tick_rate(){return HZ;}
const char* stress_error(){return problem.c_str();}
int load(const char* dir,const char* pack,const char* ptx){
    try{
        ok(cudaSetDevice(0));
        std::string base=std::string(dir)+"/";
        read(w.cells,N,base+"cells.bin");read(w.tiles,NT,base+"tiles.bin");
        read(w.links,N,base+"links.bin");read(w.first,N+1,base+"first.bin");
        alloc(w.table,TABLE);ok(cudaMemset(w.table,255,TABLE*4ul));
        indexCells<<<(N+255)/256,256>>>(w);
        alloc(w.receipts,N);
        alloc(w.low,BINS);alloc(w.high,BINS);
        alloc(w.tileOf,N);
        mapTiles<<<NT,128>>>(w);
        alloc(w.mark,NT);alloc(w.active,NT);
        alloc(w.broken,N);alloc(w.input,N);alloc(w.output,N);
        alloc(w.ball,1);alloc(w.c,1);
        alloc(w.activeGroups,LIM/32);alloc(w.masks,LIM/32);
        alloc(w.bodies,LIM);alloc(w.orientations,LIM);
        alloc(w.poses,LIM);alloc(w.mobile,LIM);alloc(w.held,LIM);alloc(w.nposes,2);alloc(w.digest,4);
        ok(cudaDeviceSynchronize());
        render=pack&&ptx;
#ifndef PHYSICS_ONLY
        if(render){
            alloc(w.previous,LIM);
            alloc(w.paths.layers,size_t(RECORDS)*NPIX);alloc(w.paths.dirty,TILES);
            alloc(w.paths.limit,NPIX);alloc(w.paths.count,NPIX);alloc(w.paths.reused,1);
            display::init(pack,ptx,w.cells,w.first,w.broken);
        }
#else
        if(render)throw std::runtime_error("Build rendering support first");
#endif
    } CHECKED
}
int reset(int diameter,int speed,int mode,double y0){
    try{
        if(mode<0||mode>4||speed<=0||diameter<=0)throw std::runtime_error("bad launch");
        w.mode=mode;lastTick=-1;previousCaptured=0;
        ok(cudaMemset(w.held,0,LIM));ok(cudaMemset(w.nposes,0,8));
#ifndef PHYSICS_ONLY
        if(render){
            auto s=display::detail::current;
            s->frozen=0;
            stress_optix::buildDynamic(s->scene,nullptr,0);
        }
#endif
        double r=diameter*.5;
        host={y0,double(speed),0,r,(4./3.)*3.141592653589793*r*r*r*7800,speed*1.,y0};
        counters={};
        ok(cudaMemset(w.masks,0,(LIM/32)*4ul));
        ok(cudaMemset(w.receipts,0,N*4ul));
        ok(cudaMemset(w.low,0,BINS*8ul));ok(cudaMemset(w.high,0,BINS*8ul));
        ok(cudaMemset(w.input,0,N*4ul)); ok(cudaMemset(w.output,0,N*4ul));
        ok(cudaMemset(w.broken,255,N*4ul));ok(cudaMemset(w.mark,0,NT*4ul));
        ok(cudaMemset(w.c,0,sizeof(Count)));ok(cudaMemset(w.digest,0,32));
        ok(cudaMemcpy(w.ball,&host,sizeof(Ball),cudaMemcpyHostToDevice));
        ok(cudaDeviceSynchronize());
    } CHECKED
}
int step(double* out){
    try{
        if(counters.tick+SUBSTEPS>=65536)throw std::runtime_error("Tick stamp exhausted");
        for(int t=0;t<SUBSTEPS;t++)tick();
        ok(cudaGetLastError());
        ok(cudaMemcpy(&host,w.ball,sizeof(Ball),cudaMemcpyDeviceToHost));
        ok(cudaMemcpy(&counters,w.c,sizeof(Count),cudaMemcpyDeviceToHost));
        Count& c=counters;
        Ball& b=host;
        if(c.error)throw std::runtime_error("physics overflow or insufficient drive: "+std::to_string(c.error));
        bool check=c.tick%HZ==0 || c.tick==SUBSTEPS;
        double de=0,dp=0;
        if(check){
            ok(cudaMemset(w.digest,0,32));clearAudit<<<1,1>>>(w);
            audit<<<1024,128>>>(w);
            ok(cudaMemcpy(&c,w.c,sizeof(Count),cudaMemcpyDeviceToHost));
            de=b.work+c.correction-c.heat-c.strain-c.losses-c.kinetic;
            dp=c.momentum-c.exchange;
        }
        double v[]={b.y,b.velocity,double(c.n),double(c.direct),double(c.n-c.direct),double(c.moving),
                    c.heat+c.losses+b.drag,b.work,double(c.tiles),double(c.visits),double(c.contacts),
                    b.angle,c.strain,de,dp,double(c.sites),double(c.pairs),double(c.obstacles),double(c.transferred),c.correction,b.drag,b.mass*(b.initial-b.velocity)-c.exchange,double(check)};
        memcpy(out,v,sizeof v);
    } CHECKED
}
int finish(ull* digest){
    try{
        ok(cudaMemset(w.digest,0,32));clearAudit<<<1,1>>>(w);
        audit<<<1024,128>>>(w);
        ok(cudaMemcpy(digest,w.digest,32,cudaMemcpyDeviceToHost));
    } CHECKED
}
int draw(const float* cam,int intact,unsigned char* rgb,unsigned char* bare,double* stats){
    try{
#ifndef PHYSICS_ONLY
        if(!render)throw std::runtime_error("missing renderer");
        Camera f; memcpy(&f,cam,sizeof(f));
        Ball b=host;
        orb::Sphere ball{make_float4(X,b.y,G+b.r,b.r),make_float4(-sin(.5*b.angle),0,0,cos(.5*b.angle))};
        int n=0,captured=0;
        bool same=lastTick==counters.tick-SUBSTEPS && !memcmp(&last,&f,sizeof(f));
        w.paths.side=b.r>=64?2:8;
        w.paths.mode=((w.mode==0 || w.mode==3) && !intact) ? (same?2:1):0;
        last=f;lastTick=intact?-1:counters.tick;
        if(w.paths.mode==2){
            ok(cudaMemset(w.paths.dirty,255,TILES*4));
        }
        if(!intact && counters.n){
            ok(cudaMemset(w.nposes,0,4));
            observe<<<std::min(4096,(counters.n+127)/128),128>>>(w,f);
            int lengths[2];
            ok(cudaMemcpy(lengths,w.nposes,8,cudaMemcpyDeviceToHost));
            captured=lengths[1];n=lengths[0]+captured;
            if(lengths[0])ok(cudaMemcpyAsync(w.poses+captured,w.mobile,
                  size_t(lengths[0])*sizeof(Pose),cudaMemcpyDeviceToDevice));
        }
        display::show(w.paths,cam,ball,intact,w.poses,n,rgb,bare,stats,captured);
        stats[0]=intact?0:n-previousCaptured;
        if(!intact)previousCaptured=captured;
        int reused=0;
        if(w.paths.mode==2)ok(cudaMemcpy(&reused,w.paths.reused,4,cudaMemcpyDeviceToHost));
        stats[6]=reused;
#else
        throw std::runtime_error("no renderer");
#endif
    } CHECKED
}
int close_world(){
    try{
#ifndef PHYSICS_ONLY
        if(render)display::release();
#endif
        for(auto p:arena)ok(cudaFree(p));
        arena.clear();
    } CHECKED
}
}
