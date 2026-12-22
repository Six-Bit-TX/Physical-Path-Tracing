// Exact specialization for the fixed-length paired MatrixCity experiment.
// The hash still chooses the minimum and maximum original IDs per bucket.
// The local numbering is monotonic within a district, which owns its buckets.
#pragma once
namespace skyview::compact {
static_assert(ticks+1<65536);
struct Keys {
    unsigned *lo,*hi;
    const int *offsets;
};
Keys allocate_keys(){
    for(int d=0;d<maxD;d++){
        if(off[d+1]-off[d]>65536)throw std::runtime_error("District exceeds local grain ID range");
    }
    return {gpu<unsigned>(slots*maxD),gpu<unsigned>(slots*maxD),gpu<int>(maxD+1,off.data())};
}
void reset_keys(Keys k){
    check(cudaMemset(k.lo,0,sizeof(unsigned)*slots*maxD));
    check(cudaMemset(k.hi,0,sizeof(unsigned)*slots*maxD));
}

__device__ void insert(Keys k,int d,int i,float3 position,int tick,unsigned shift){
    int slot=d*slots+(mix(cell(position,shift))&(slots-1));
    unsigned id=i-k.offsets[d],stamp=unsigned(tick+1)<<16;
    atomicMax(k.lo+slot,stamp|(id^65535u));
    atomicMax(k.hi+slot,stamp|id);
}

// Each nonempty subgroup reserves contiguous output slots. The order of the
// queue is immaterial because the next contact is selected by ID alone.
__device__ void append_slot(int *counter,int *dst,int id){
    unsigned mask=__activemask();
    int lane=threadIdx.x&31;
    int leader=__ffs(mask)-1;
    int rank=__popc(mask&((1u<<lane)-1u));
    int pos=0;
    if(lane==leader)pos=atomicAdd(counter,__popc(mask));
    pos=__shfl_sync(mask,pos,leader);
    dst[pos+rank]=id;
}

__device__ void collide(World a,Keys k,int d,int tick,int oldCount){
    int base=a.bin[d*bins];
    State& b=a.s[d];
    int n=b.count[tick&1];
    if(!n)return;
    int* ready=a.ready[tick&1]+base;
    unsigned shift=mix(tick);
    // Continuing particles have their keys already inserted at the end of
    // the previous tick. Append only newly detached particles in this pass.
    if(n>oldCount){
        for(int j=oldCount+threadIdx.x;j<n;j+=blockDim.x){
            int id=ready[j];insert(k,d,id,a.pos[id],tick,shift);
        }
        __syncthreads();
    }
    int first=k.offsets[d];
    for(int j=threadIdx.x;j<n;j+=blockDim.x){
        int id=ready[j];
        float3 p=a.pos[id];
        int code=cell(p,shift),h=d*slots+(mix(code)&(slots-1));
        if((~k.lo[h]&65535u)!=unsigned(id-first))continue;
        int other=first+(k.hi[h]&65535u);
        if(other==id || cell(a.pos[other],shift)!=code)continue;
        float3 delta=sub(p,a.pos[other]),rel=sub(a.vel[id],a.vel[other]);
        float q=dot3(delta,delta),closing=dot3(delta,rel);
        if(q>1.e-10f && q<4*r*r && closing<0){
            float impulse=-.72f*closing/q;
            add(a.vel[id],delta,impulse);add(a.vel[other],delta,-impulse);
            atomicAdd(&b.grain,1);
        }
    }
    // No reader of the current stamp remains after this barrier.
    __syncthreads();
    unsigned next=mix(tick+1);
    for(int j=threadIdx.x;j<n;j+=blockDim.x){
        int id=ready[j];
        float3 p=a.pos[id],v=a.vel[id];
        v.z-=9.81f*dt;
        add(p,v,dt);
        repel(d,p,v,b.y,b.v);
        repel(d,p,v,128-a.s[d^1].y,-a.s[d^1].v);
        wall(p.x,v.x,r,64-r);
        wall(p.y,v.y,r,128.f-r);
        bool moving=true;
        if(p.z<=ground+r){
            p.z=ground+r;v.z=.28f*fabsf(v.z);v.x*=.89f;v.y*=.89f;
            if(dot3(v,v)<.0144f){moving=false;v={0,0,0};}
        }
        a.pos[id]=p;a.vel[id]=v;
        if(moving){
            insert(k,d,id,p,tick+1,next);
            append_slot(&b.count[1-(tick&1)],a.ready[1-(tick&1)]+base,id);
        }else if(a.sleeping)append_slot(a.sleepCount+d,a.sleeping+base,id);
    }
    __syncthreads();
}

__global__ void packed_roads(World a,Keys keys,const rail::Launch* shots,int beginTick,int endTick){
    int d=blockIdx.y*2;
    for(int j=beginTick;j<endTick;j++){
        int old0=a.s[d].count[j&1],old1=a.s[d+1].count[j&1];
        if(!threadIdx.x)drive_pair(a,j,shots,d);
        __syncthreads();
        for(int i=d;i<=d+1;i++)strike<false>(a,j,i,i,a.s[i].y,a.s[i].v);
        __syncthreads();
        for(int i=d;i<=d+1;i++)strike<false>(a,j,i,i^1,128-a.s[i^1].y,-a.s[i^1].v);
        __syncthreads();
        collide(a,keys,d,j,old0);
        collide(a,keys,d+1,j,old1);
        // A thread might have skipped either empty district. Its next driver
        // must wait until all other warps have finished reading the old one.
        __syncthreads();
    }
}

void step(Keys k,int first,int until){
    packed_roads<<<dim3(1,maxD/2),256>>>(w,k,shots,first,until);
}
} // namespace skyview::compact
