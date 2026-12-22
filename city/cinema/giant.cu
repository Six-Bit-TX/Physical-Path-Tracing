// Instanced kilometre-scale destruction shot. One live 120Hz physical domain
// drives the same deterministic launch in every independent, translated tile.
#include "giant_sim.cuh"
#include <cstdio>
#include <cmath>
namespace film {
using namespace orb;
using sim::ok;
using ull=unsigned long long;
constexpr int L=3072, X0=-1620, Y0=-1856, CX=X0+L/2, CY=Y0+L/2;
constexpr int capacity=5000000;
// A site in the active region is indexed directly by its compact physics ID.
// x, y and z use 12 bits each, RGB uses the next 24 bits.
using Site=ull;
struct Lens {
    float3 eye,fw,right,up;
    float focal,blend,dt;
    int tick;
    int w,h;
    Sphere primary;
};
struct Storage{
    Site* sites;
    ull* top;
    ull* front;
    unsigned *map,*coarse;
    int *queue,*count;
    uchar3* pixels;
};
__constant__ Lens lens;
struct District {
    Sphere ball;
    float co,si;
};
__device__ District districts[64*32];
#define F __device__ __forceinline__
F bool inside(int x,int y){return x>=-32&&x<32&&y>=-16&&y<16;}
F int row(float y){return __float2int_rd((y-Y0)/L);}
F int col(float x){return __float2int_rd((x-X0)/L);}
F int address(int i,int j){return (j+16)*64+(i+32);}
F Sphere sphere(int i,int j){return districts[address(i,j)].ball;}
__global__ void layout(){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    int i=k%64-32,j=k/64-16;
    int n=(i||j)?int(hash(23197+k)*4.f):0;
    int co=(n==0)-(n==2),si=(n==1)-(n==3);
    auto obj=lens.primary;
    float dy=obj.cr.y-CY;
    obj.cr.x=CX+i*L-si*dy;
    obj.cr.y=CY+j*L+co*dy;
    // Rz(district angle) Rx(rolling angle) Rz(initial paint orientation).
    float s,c,v,u;
    sincosf(n*.7853981634f,&s,&c);
    sincosf((i||j)?hash(1923+k)*3.14159265f:0.f,&v,&u);
    float x=obj.quat.x,w=obj.quat.w;
    obj.quat=make_float4(x*(c*u+s*v),x*(s*u-c*v),w*(s*u+c*v),w*(c*u-s*v));
    districts[k]={obj,float(co),float(si)};
}
F unsigned pack(float3 c){
    return unsigned(255*sat(c.x)+.5f)|(unsigned(255*sat(c.y)+.5f)<<8)|(unsigned(255*sat(c.z)+.5f)<<16);
}
F float3 unpackRGB(unsigned a){return make_float3((a&255)/255.f,((a>>8)&255)/255.f,((a>>16)&255)/255.f);}
F int grid(int x,int y){return x+L*y;}
F float3 point(Site site,int idx,sim::World world,int& flags){
    if(!site){flags=-1;return make_float3(0,0,-9999);}
    flags=0;
    if(idx<sim::N){
        int k=world.broken[idx];
        if(k>=0){
            const auto& b=world.bodies[k];
            flags=1;
            if(b.stop!=INT_MAX)return b.p;
            if(b.p.z>1.8f)flags=2;
            return add(b.p,mul(b.v,lens.dt));
        }
    }
    return make_float3(X0+.5f+int(site&4095),Y0+.5f+int((site>>12)&4095),
                       -1.5f+int((site>>24)&4095));
}
struct Projected{float x,y,z,r;unsigned color;float2 twist;};
F bool project(float3 p,int flags,unsigned color,int i,Projected &a){
    float3 d=sub(p,lens.eye);
    float z=dot(d,lens.fw);
    if(z<2.f)return false;
    float k=lens.focal/z;
    float x=dot(d,lens.right)*k+.5f*(lens.w-1),y=-dot(d,lens.up)*k+.5f*(lens.h-1);
    float r=flags==2?1.04f+.60f*hash(i+387):(flags==3?3.5f:(flags?.82f:.89f));
    float rad=fmaxf(.77f,r*k);
    if(x+rad<0||x-rad>lens.w-1||y+rad<0||y-rad>lens.h-1)return false;
    float2 twist={};
    if(flags==1||flags==2){
        float3 c=unpackRGB(color);
        if(flags==2){
            float tone=hash(i+302);
            c=mix(c,make_float3(.93f,.78f,.57f),.07f+.4f*tone);
            c=mul(c,.62f+.92f*tone);
            if(rad>1.5f){
                float a=hash(i+221)*6.2831853f+(lens.tick/120.f+lens.dt)*(hash(i+73)-.5f)*5.f;
                sincosf(a,&twist.y,&twist.x);
            }
        }else c=mul(c,.84f);
        color=pack(c);
    }
    a={x,y,z,rad,color|(unsigned(flags)<<24),twist};
    return true;
}
F void paint(Storage s,Projected a,int x,int y){
    float f=(square(a.x-x)+square(a.y-y))/(a.r*a.r);
    if(f>1.f)return;
    float d=a.z+.38f*f;
    unsigned c=a.color;
    if((c>>24)==2 && a.r>1.5f){
        float u=(a.twist.x*(x-a.x)+a.twist.y*(y-a.y))/a.r;
        float v=(a.twist.x*(y-a.y)-a.twist.y*(x-a.x))/a.r;
        if(fabsf(u)>.86f||fabsf(v)>.64f-.13f*u)return;
        c=pack(mul(unpackRGB(c),1.16f-.31f*(v>.24f)-.2f*(u<-.42f)-.14f*f))|(2u<<24);
    }
    ull key=(ull(__float_as_uint(d))<<32)|c;
    ull *dst=s.front+y*lens.w+x;
    if(*dst>key)atomicMin(dst,key);
}
F void neighbors(Storage s,float3 v,unsigned rgb);
__global__ void scatter(Storage s,sim::World world,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Site a=i<n?s.sites[i]:0;
    unsigned rgb=a>>36;
    int flags;
    auto p=point(a,i,world,flags);
    int col=__float2int_rd(p.x)-X0,row=__float2int_rd(p.y)-Y0;
    if(unsigned(col)<L&&unsigned(row)<L && p.z>-2){
        ull k=(ull(__float_as_uint(p.z+4.f))<<32)|rgb;
        auto dst=s.top+grid(col,row);
        if(*dst<k)atomicMax(dst,k);
    }
    if(lens.blend<.0001f)return;
    neighbors(s,p,rgb);
    if(flags<0)return;
    Projected q;
    if(!project(p,flags,rgb,i,q))return;
    if(q.r>5.75f){
        int slot=atomicAdd(s.count,1);
        if(slot<capacity)s.queue[slot]=i;
        return;
    }
    for(int y=max(0,__float2int_ru(q.y-q.r));y<=min(lens.h-1,__float2int_rd(q.y+q.r));y++)
        for(int x=max(0,__float2int_ru(q.x-q.r));x<=min(lens.w-1,__float2int_rd(q.x+q.r));x++)
            paint(s,q,x,y);
}
__global__ void nearfield(Storage s,sim::World world){
    for(int slot=blockIdx.x;slot<min(*s.count,capacity);slot+=gridDim.x){
        int i=s.queue[slot],flags;
        Site a=s.sites[i];
        auto p=point(a,i,world,flags);
        Projected q;
        if(!project(p,flags,a>>36,i,q))continue;
        int x0=max(0,__float2int_ru(q.x-q.r)),x1=min(lens.w-1,__float2int_rd(q.x+q.r));
        int y0=max(0,__float2int_ru(q.y-q.r)),y1=min(lens.h-1,__float2int_rd(q.y+q.r));
        int w=x1-x0+1;
        for(int j=threadIdx.x;j<w*(y1-y0+1);j+=blockDim.x)
            paint(s,q,x0+j%w,y0+j/w);
    }
}
// More distant blocks share the same geometry and current fracture state.
// Splat a coarser subset to preserve parallax and the skyline in tilted shots.
F void neighbors(Storage s,float3 v,unsigned rgb){
    // One shared read per group of sixteen lanes for the eight adjacent tiles.
    int lane=threadIdx.x&15;
    v.x=__shfl_sync(0xffffffff,v.x,0,16);
    v.y=__shfl_sync(0xffffffff,v.y,0,16);
    v.z=__shfl_sync(0xffffffff,v.z,0,16);
    rgb=__shfl_sync(0xffffffff,rgb,0,16);
    if(lane>=8||v.z<2.f)return;
    int h=lane+(lane>=4);
    int i=h%3-1,j=h/3-1;
    District d=districts[address(i,j)];
    float x=v.x-CX,y=v.y-CY;
    v.x=CX+i*L+x*d.co-y*d.si;
    v.y=CY+j*L+y*d.co+x*d.si;
    Projected q;
    if(!project(v,3,rgb,0,q))return;
    for(int y=max(0,__float2int_ru(q.y-q.r));y<=min(lens.h-1,__float2int_rd(q.y+q.r));y++)
        for(int x=max(0,__float2int_ru(q.x-q.r));x<=min(lens.w-1,__float2int_rd(q.x+q.r));x++)
            paint(s,q,x,y);
}
F float height(Storage s,int x,int y){
    if(unsigned(x)>=L||unsigned(y)>=L)return -4.f;
    return __uint_as_float(s.top[grid(x,y)]>>32)-4.f;
}
F float3 water(float x,float y){
    float a=noise(make_float3(x*.004f,y*.004f,1.1f));
    float b=noise(make_float3(x*.02f,y*.072f,1.4f));
    return mix(make_float3(.042f,.145f,.207f),make_float3(.149f,.315f,.39f),.42f*a+.58f*b);
}
__global__ void develop(Storage s){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=L||y>=L)return;
    int j=grid(x,y);
    float h=height(s,x,y);
    float3 c;
    if(h<-2)c=water(x,y);
    else{
        c=unpackRGB(s.top[j]);
        float diff=height(s,x+2,y-3)-h;
        float ao=1.f-.16f*ramp(2,9,diff)-.13f*ramp(9,28,height(s,x+9,y-13)-h);
        c=mul(c,ao);
    }
    s.map[j]=pack(c);
}
__global__ void downsample(unsigned *src,unsigned *dst,int l){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=l||y>=l)return;
    float3 c={};
    for(int j=0;j<4;j++)for(int i=0;i<4;i++)c=add(c,unpackRGB(src[(4*y+j)*l*4+4*x+i]));
    dst[y*l+x]=pack(mul(c,.0625f));
}
F float3 tex(unsigned* base,int l,float x,float y){
    x=fminf(l-1.01f,fmaxf(0.f,x-.5f));y=fminf(l-1.01f,fmaxf(0.f,y-.5f));
    int a=int(x),b=int(y),j=b*l+a;
    return mix(mix(unpackRGB(base[j]),unpackRGB(base[j+1]),x-a),
               mix(unpackRGB(base[j+l]),unpackRGB(base[j+l+1]),x-a),y-b);
}
F float3 backdrop(Storage s,float3 p,float footprint,Sphere &occl){
    int j=row(p.y),i=col(p.x);
    if(!inside(i,j)){occl.cr.w=-1.f;return water(p.x,p.y);}
    auto d=districts[address(i,j)];
    occl=d.ball;
    float u=p.x-i*L-CX,v=p.y-j*L-CY;
    float x=L/2+u*d.co+v*d.si,y=L/2+v*d.co-u*d.si;
    constexpr int l1=L/4,l2=L/16;
    auto m=s.coarse;
    if(footprint<2.f)return tex(s.map,L,x,y);
    if(footprint<4.f)return mix(tex(s.map,L,x,y),tex(m,l1,x*.25f,y*.25f),ramp(2,4,footprint));
    auto m2=m+l1*l1;
    if(footprint<16.f)return mix(tex(m,l1,x*.25f,y*.25f),tex(m2,l2,x/16.f,y/16.f),ramp(4,16,footprint));
    return mix(tex(m2,l2,x/16.f,y/16.f),tex(m2+l2*l2,L/64,x/64.f,y/64.f),ramp(16,64,footprint));
}
F float3 scene(Storage s,int x,int y){
    float u=(x-.5f*(lens.w-1))/lens.focal,b=(.5f*(lens.h-1)-y)/lens.focal;
    float3 dir=unit(add(lens.fw,add(mul(lens.right,u),mul(lens.up,b))));
    float3 eye=lens.eye;
    float t=dir.z<-.00005f ? (-2-eye.z)/dir.z:1.e10f;
    float3 c=mix(make_float3(.88f,.90f,.93f),make_float3(.32f,.54f,.78f),ramp(.0f,.55f,dir.z));
    float3 p=add(eye,mul(dir,t));
    Sphere source=lens.primary;
    int flags=0;
    ull key=s.front[y*lens.w+x];
    if(t<1.e9f){
        c=backdrop(s,p,t/lens.focal,source);
    }
    if(key!=~0ull){
        float d=__uint_as_float(key>>32)/dot(dir,lens.fw);
        if(d<t){
            t=d;source=lens.primary;
            p=add(eye,mul(dir,d));
            flags=unsigned(key)>>24;
            if(flags==3)source=sphere(col(p.x),row(p.y));
            c=mix(c,unpackRGB(unsigned(key)),lens.blend);
        }
    }
    float hitT=hit(lens.primary,eye,dir);
    int ix=0,iy=0;
    if(lens.eye.z>2000.f && dir.z<-.40f){
        float a=(512.61f-eye.z)/dir.z;
        float u=eye.x+a*dir.x,v=eye.y+a*dir.y;
        float margin=fmaxf(0.f,512.f/fabsf(dir.z)-76.f);
        for(int j=row(v-margin);j<=row(v+margin);j++)for(int i=col(u-margin);i<=col(u+margin);i++){
            if((i||j)&&inside(i,j)){
                float d=hit(sphere(i,j),eye,dir);
                if(d<hitT){hitT=d;ix=i;iy=j;}
            }
        }
    }else{
        for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
            if(!i&&!j)continue;
            float d=hit(sphere(i,j),eye,dir);
            if(d<hitT){hitT=d;ix=i;iy=j;}
        }
    }
    bool ball=hitT<t;
    if(ball){
        auto obj=sphere(ix,iy);
        t=hitT;
        c=shade(obj,eye,dir,t);
        if(ix||iy){
            float a=hash(unsigned(3000+ix*71+iy));
            c=make_float3(c.z*.94f,mix(c.y,c.x,.38f*a),c.x*.94f);
        }
    }else if(t<1.e9f){
        float k=shadow(source,p);
        if(flags==2)k=.62f+.38f*k;
        c=mul(c,.17f+.83f*k*k);
    }
    float haze=1.f-expf(-.00034f*fmaxf(0.f,t-1150.f));
    c=mix(c,make_float3(.72f,.795f,.87f),haze*(1-ramp(1300.f,3800.f,eye.z))*.96f);
    c=mul(c,1.08f-.078f*(u*u+b*b));
    return make_float3(sat(c.x*1.095f-.012f),sat(c.y*1.057f-.006f),sat(c.z*1.01f+.006f));
}
__global__ void resolve(Storage s,int ss){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=lens.w/ss||y>=lens.h/ss)return;
    float3 a={};
    for(int j=0;j<ss;j++)for(int i=0;i<ss;i++)a=add(a,scene(s,x*ss+i,y*ss+j));
    a=mul(a,255.f/(ss*ss));
    s.pixels[y*(lens.w/ss)+x]=make_uchar3(a.x+.5f,a.y+.5f,a.z+.5f);
}
static Storage store{};
static int count=0,width,heightPx,ss;
static std::string error;
#define FINISH catch(const std::exception& e){error=e.what();return error.c_str();}return nullptr
extern "C" const char* start_film(int w,int h,int samples){
    try{
        size_t available,total;ok(cudaMemGetInfo(&available,&total));
        fprintf(stderr,"Free %.2f GiB\n",available/1073741824.);
        if(available<620000000ull)throw std::runtime_error("Insufficient free GPU memory");
        width=w;heightPx=h;ss=samples;
        giant::detail::budget=available-460000000;
        if(const char* limit=std::getenv("PPT_CINEMA_MB"))
            giant::detail::budget=std::min(giant::detail::budget,size_t(std::stoul(limit))*1000000);
        using giant::detail::reserve;
        reserve(store.top,L*L);reserve(store.map,L*L);reserve(store.coarse,L*L/12);
        reserve(store.front,w*h*ss*ss);reserve(store.pixels,w*h);
        reserve(store.count,1);reserve(store.queue,capacity);
        giant::start();
        constexpr int N=112428921;
        giant::detail::Map<short4> cell("data/stress/cells.bin",N);
        giant::detail::Map<unsigned> color("build/cinema/anchor.rgba",N);
        std::vector<unsigned> ids(giant::ncell);
        ok(cudaMemcpy(ids.data(),giant::original,ids.size()*sizeof(unsigned),cudaMemcpyDefault));
        std::vector<Site> sites(giant::ncell);sites.reserve(45000000);
        int k=0;
        for(int i=0;i<N;i++){
            auto a=cell.p[i];bool dyn=k<giant::ncell&&ids[k]==unsigned(i);
            if(a.x>=X0&&a.x<X0+L&&a.y>=Y0&&a.y<Y0+L&&a.z>=-1){
                if(a.z>=4094)throw std::runtime_error("Anchor height overflow");
                Site site=ull(a.x-X0)|(ull(a.y-Y0)<<12)|(ull(a.z+2)<<24)|(ull(color.p[i]&0xffffffu)<<36);
                if(dyn)sites[k]=site;
                else sites.push_back(site);
            }
            if(dyn)k++;
        }
        count=sites.size();giant::detail::copy(store.sites,sites);
        fprintf(stderr,"%zu arrays mapped in RAM, ring buffer %s\n",giant::detail::staging.size(),sim::w.bodies.ring?"enabled":"disabled");
        ok(cudaMemGetInfo(&available,&total));fprintf(stderr,"Ready, %d sites, %.2f GiB free\n",count,available/1073741824.);
    }FINISH;
}
extern "C" const char* advance_film(int tick,double* a){
    try{
        giant::advance(tick);
        auto b=sim::host;auto c=sim::counters;
        a[0]=b.y;a[1]=b.angle;a[2]=b.velocity;a[3]=c.n;a[4]=c.moving;a[5]=c.direct;a[6]=c.sites;
    }FINISH;
}
extern "C" const char* expose(float* camera,void* out){
    try{
        Lens v;
        memcpy(&v,camera,15*sizeof(float));v.w=width*ss;v.h=heightPx*ss;v.focal*=ss;
        v.tick=sim::counters.tick;
        auto b=sim::host;
        double dy=b.velocity*v.dt,angle=(b.angle+dy/512.)*.5;
        v.primary={make_float4(-84,b.y+dy,512.61f,512.f),make_float4(-sin(angle),0,0,cos(angle))};
        ok(cudaMemcpyToSymbol(lens,&v,sizeof(v)));
        layout<<<8,256>>>();
        ok(cudaMemset(store.front,255,size_t(v.w)*v.h*8));
        ok(cudaMemset(store.top,0,L*L*8));ok(cudaMemset(store.count,0,4));
        scatter<<<(count+255)/256,256>>>(store,sim::w,count);
        nearfield<<<16384,128>>>(store,sim::w);
        develop<<<dim3(L/32,L/8),dim3(32,8)>>>(store);
        unsigned* a=store.map,*b0=store.coarse;
        for(int l=L/4;l>=L/64;l/=4){
            downsample<<<dim3((l+31)/32,(l+7)/8),dim3(32,8)>>>(a,b0,l);
            a=b0;b0+=l*l;
        }
        resolve<<<dim3((width+31)/32,(heightPx+3)/4),dim3(32,4)>>>(store,ss);
        ok(cudaGetLastError());
        ok(cudaMemcpy(out,store.pixels,width*heightPx*3,cudaMemcpyDeviceToHost));
        int n=0;ok(cudaMemcpy(&n,store.count,4,cudaMemcpyDeviceToHost));
        if(n>capacity)throw std::runtime_error("detail queue overflow: "+std::to_string(n));
    }FINISH;
}
}  // namespace film
