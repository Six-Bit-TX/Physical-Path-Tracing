// Temporal replay of a fixed overhead camera. Refresh the union of the last
// frame's visible movers and this frame's new hits and irreversible changes.
// Class, RGB and depth are all part of a hit. No color threshold is applied.
#pragma once

namespace skyview::temporal {
constexpr int words=(pixels+31)/32;
static_assert(pixels%32==0);
struct Column {int px, first, end;};
struct Index {
    Ray *sorted;
    Column *columns;
    int n;
};
struct Cache {
    Index index;
    Column *head;
    U64 *intact,*movers;
    unsigned *mask;
};

Index preprocess(){
    auto a=copyback(view.original,nrays);
    std::sort(a.begin(),a.end(),[](Ray x,Ray y){
        if(x.px!=y.px)return x.px<y.px;
        if(x.key!=y.key)return x.key>y.key;
        return x.site<y.site;
    });
    std::vector<Column> c;
    for(int i=0,j;i<int(a.size());i=j){
        j=i+1;
        while(j<int(a.size()) && a[j].px==a[i].px)++j;
        c.push_back({a[i].px,i,j});
    }
    return {gpu<Ray>(a.size(),a.data()),gpu<Column>(c.size(),c.data()),int(c.size())};
}

Cache allocate(Index index){
    return {index,gpu<Column>(index.n),gpu<U64>(pixels),gpu<U64>(pixels),gpu<unsigned>(words)};
}

// Start each recording from the unbroken image, with an empty transient layer.
// The persistent full frame remains on device just as in the direct renderer.
void begin(const Image& b,Cache c){
    auto copy=[](void* dest,const void* src,size_t bytes){
        check(cudaMemcpyAsync(dest,src,bytes,cudaMemcpyDeviceToDevice));
    };
    copy(c.head,c.index.columns,sizeof(Column)*c.index.n);
    copy(c.intact,b.initial,pixels*sizeof(U64));
    copy(b.live,b.initial,pixels*sizeof(U64));
    check(cudaMemsetAsync(c.movers,0,pixels*sizeof(U64)));
    check(cudaMemsetAsync(c.mask,0,words*sizeof(unsigned)));
    resolve<<<blocks(pixels),threads>>>(b.initial,b.rgb);
}

__device__ void touch(Cache c,int px){
    atomicOr(c.mask+(px>>5),1u<<(px&31));
}

// Each initial occluder can leave once, exposing another occluder or the
// fixed layer. A previously hidden release has no effect until exposed.
__global__ void expose(World a,Cache c){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=c.index.n)return;
    Column h=c.head[i];
    if(h.first>=h.end)return;
    const Ray* traces=c.index.sorted;
    if(!a.free[traces[h.first].site])return;
    do{h.first++;}while(h.first<h.end && a.free[traces[h.first].site]);
    c.head[i].first=h.first;
    c.intact[h.px]=h.first<h.end?traces[h.first].key:0ull;
    touch(c,h.px);
}

// Sleeping grains never move again in this solver. They may permanently
// obscure an intact site. Reduce their depths into the persistent ground.
__global__ void project_grains(World a,Image b,Cache c){
    int d=blockIdx.x;
    int n=a.s[d].count[0],s=a.sleepCount[d];
    int base=a.bin[d*bins];
    for(int j=threadIdx.x;j<n+s;j+=blockDim.x){
        bool resting=j>=n;
        int i=resting?a.sleeping[base+j-n]:a.ready[0][base+j];
        float3 p=global_pos(b.road[d/2],d,a.pos[i]);
        Ray h=project(p,i,b.color[i]|(resting?0x1000000u:0x2000000u));
        if(h.px>=0){
            U64* layer=resting?b.settled:c.movers;
            atomicMax(layer+h.px,h.key);
            touch(c,h.px);
        }
    }
    __syncthreads();
    if(!threadIdx.x)a.sleepCount[d]=0;
}

__global__ void project_balls(World a,Image b,Cache c){
    int d=blockIdx.x;
    float3 p=global_pos(b.road[d/2],d,{32.f,a.s[d].y,cz});
    int u=int((p.x+3152.f)*.5f)+(threadIdx.x&7)-4;
    int v=int((4864.f-p.y)*.5f)+(threadIdx.x>>3)-4;
    float x=(-3152+2*u+1)-p.x,y=(4864-2*v-1)-p.y;
    float q=R*R-x*x-y*y;
    if(q<=0 || unsigned(u)>=width || unsigned(v)>=height)return;
    int px=v*width+u;float z=sqrtf(q);
    atomicMax(c.movers+px,hit(p.z+z,shade_ball(d&1,x,y,z)));
    touch(c,px);
}

// The mask carries over only transient winners. Every fresh hit marks its
// bit even if the underlying surface has not changed. A vacated ray then
// restores the exact maximum of the new static and accumulated rest layers.
template<bool audit>
__global__ void update(Image b,Cache c,unsigned* touched){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=words)return;
    unsigned bits=c.mask[k];
    if(!bits)return;
    if constexpr(audit)atomicAdd(touched,__popc(bits));
    unsigned next=0;
    do{
        int bit=__ffs(bits)-1;
        int px=k*32+bit;
        U64 front=c.movers[px];
        U64 ground=max(c.intact[px],b.settled[px]);
        U64 winner=max(front,ground);
        if(front>ground)next|=1u<<bit;
        c.movers[px]=0;
        b.live[px]=winner;
        b.rgb[px]=unsigned(winner)&rgbMask;
        bits&=bits-1;
    }while(bits);
    c.mask[k]=next;
}

void render(bool simple,const Image& b,Cache c,unsigned* touched=nullptr){
    expose<<<blocks(c.index.n),threads>>>(w,c);
    if(!simple)project_grains<<<maxD,128>>>(w,b,c);
    project_balls<<<maxD,64>>>(w,b,c);
    if(touched)update<true><<<blocks(words),threads>>>(b,c,touched);
    else update<false><<<blocks(words),threads>>>(b,c,nullptr);
}
} // namespace skyview::temporal
