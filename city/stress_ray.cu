// OptiX traces one custom box per rigid particle. The shader intersects the
// original supports in that particle and integrates the 1D power diagram.
// Normal observations and the ball-free diagnostic share these ray queries.
#include <optix.h>
#include <optix_device.h>
#include "stress_params.h"
#include "stress_sky.h"
#ifndef FIND_AND_GATHER
#define FIND_AND_GATHER 0
#endif
extern "C" { __constant__ Params params; }

namespace {
using namespace orb;
constexpr float R=.36f, halo=R+.002f, stop=-4.605170186f;
#define FN static __forceinline__ __device__
FN int pixel() {
    uint3 p=optixGetLaunchIndex();
    return p.y*W+p.x;
}
#ifndef TRAVERSE_CITY
FN float3 center(int id) {
    short4 a=params.cells[id];
    return make_float3(a.x+.5f,a.y+.5f,a.z+.5f);
}
#endif
FN float3 world(int k) {
    return add(mul(params.xyz[k],12.5f),make_float3(512,-205,4));
}
#ifndef TRAVERSE_CITY
FN float3 displaced(float3 xyz, float3 base, Pose b) {
    return add(b.p,rotate(sub(xyz,base),b.q,1.f));
}
#endif
FN void append(int px,unsigned slot,float p,float q,int k,int body) {
    // SoA across rays, aligned 16-byte vector within each ray.
    reinterpret_cast<int4*>(params.hits)[size_t(slot)*params.pitch+px]=
        make_int4(__float_as_int(p),__float_as_int(q),k,body);
}
FN Hit load(int px,unsigned slot) {
    int4 h=reinterpret_cast<const int4*>(params.hits)[size_t(slot)*params.pitch+px];
    return {__int_as_float(h.x),__int_as_float(h.y),h.z,h.w};
}
FN bool earlier(Hit a,Hit b) {
    // For equal projected centers, the longer chord dominates everywhere.
    // A tie in both values goes to the lowest CSR id, independent of GAS order.
    return a.p<b.p || (a.p==b.p && (a.q>b.q || (a.q==b.q && a.k<b.k)));
}
FN float4 unpack(uint2 w) {
    float2 a=__half22float2(*reinterpret_cast<half2*>(&w.x));
    float2 b=__half22float2(*reinterpret_cast<half2*>(&w.y));
    return make_float4(a.x,a.y,b.x,b.y);
}
FN float3 material(int k,float3 dir) {
    // Four triplets. The absent fourth lanes in this store are padding in
    // the checkpoint. Color is evaluated in the site's own material frame.
#ifdef TRAVERSE_CITY
    bool host=k<params.gpu_sites;
    const uint2 *c=reinterpret_cast<const uint2*>(host ? params.host_rgb : params.rgb)
                   +3ull*(host ? k : k-params.gpu_sites);
#else
    bool host=params.host_rgb && k>=params.gpu_sites;
    const uint2 *c=reinterpret_cast<const uint2*>(host ? params.host_rgb : params.rgb)
                   +3ull*(host ? k-params.gpu_sites : k);
#endif
    float4 a=unpack(c[0]),b=unpack(c[1]),e=unpack(c[2]);
    float inv=rsqrtf(dot(dir,dir));
    return make_float3(a.x+(dir.x*a.w+dir.y*b.z+dir.z*e.y)*inv,
                       a.y+(dir.x*b.x+dir.y*b.w+dir.z*e.z)*inv,
                       a.z+(dir.x*b.y+dir.y*e.x+dir.z*e.w)*inv);
}
}

extern "C" __global__ void __miss__view(){
#if FIND_AND_GATHER
    optixSetPayload_1(~0u);
#endif
}
extern "C" __global__ void __closesthit__view(){
#if FIND_AND_GATHER
    optixSetPayload_1(optixGetAttribute_0());
#else
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
#endif
}

extern "C" __global__ void __intersection__bin(){
    using namespace orb;
    int id=optixGetPrimitiveIndex(),body=-1;
    Pose b{};
#ifndef TRAVERSE_CITY
    float3 base{};
#endif
    if(optixGetInstanceId()){
        if(params.intact)return;
        body=id+int(optixGetInstanceId())-1;
        b=params.poses[body];
        id=b.id;
#ifdef TRAVERSE_CITY
    }
#else
        base=center(id);
    } else if(!params.intact && params.broken[id]>=0)return;
#endif

    const bool gather=optixGetRayFlags()&OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT;
    float3 d=optixGetWorldRayDirection();
    float near=optixGetRayTmin(),far=optixGetRayTmax();
#ifdef TRAVERSE_CITY
    int first=body>=0?id:params.first[id],end=body>=0?id+1:params.first[id+1];
#else
    int first=params.first[id],end=params.first[id+1];
#endif
    float best=1.e20f;
    unsigned n=optixGetPayload_0();
#if FIND_AND_GATHER
    float floorP=__uint_as_float(optixGetPayload_1());
#endif
    for(int k=first;k<end;++k) {
#ifdef TRAVERSE_CITY
        if(body<0 && !params.intact && (params.removed[k>>5] & (1u<<(k&31))))continue;
        float3 s=body>=0?b.p:world(k);
        if(params.cropTest){
            float3 p=body>=0?world(k):s;
            if(p.x<params.east-64 || p.x>=params.east || p.y<params.north-64 ||
               p.y>=params.north || p.z< -8 || p.z>=48)continue;
        }
#else
        float3 s=world(k);
        if(body>=0)s=displaced(s,base,b);
#endif
        float3 v=sub(s,params.eye);
        float p=dot(v,d);
        float3 o=sub(v,mul(d,p));
        float q=R*R-dot(o,o);
        if(q<=0.f || p+halo<near || p-halo>far)continue;
        if(FIND_AND_GATHER || gather){
            if(n<unsigned(params.capacity))append(pixel(),n,p,q,k,body);
            ++n;
        }
#if FIND_AND_GATHER
        if(!gather && p>floorP){
            float r=sqrtf(q);
            if(p+r>=near)best=fminf(best,fmaxf(fmaxf(0.f,floorP),p-r));
        }
#else
        else {
            float r=sqrtf(q);
            if(p+r>=near)best=fminf(best,fmaxf(near,p-r));
        }
#endif
    }
#if FIND_AND_GATHER
    // A reported distance is a traversal cutoff, not a shading event.
    // If this bin contains a support starting at t, the nearest possible
    // window ends no later than t+3R. A competitor can enter up to R later.
    // Keep the exact t as an attribute to avoid rounding the window edge.
    optixSetPayload_0(n);
    float cutoff=best+3.f*R+halo;
    if(!gather && cutoff<=far)optixReportIntersection(cutoff,0,__float_as_uint(best));
#else
    if(gather)optixSetPayload_0(n);
    else if(best<=far)optixReportIntersection(best,0);
#endif
}

extern "C" __global__ void __raygen__view(){
    using namespace orb;
    uint3 pix=optixGetLaunchIndex();
    int list=pixel();
    int idx=params.retryIn?params.retryIn[list]:list;
    pix.x=idx%W;pix.y=idx/W;
    float u=2.f*pix.x/(W-1)-1.f,v=1.f-2.f*pix.y/(H-1);
    float3 d=unit(add(add(mul(params.right,u),mul(params.up,v)),params.forward));
    Sphere ball=params.ball;
    float bt=params.intact?1.e20f:hit(ball,params.eye,d);
#ifdef TRAVERSE_CITY
    float incoming=params.intact?1.e20f:hit(params.incoming,params.eye,d);
    bool blue=incoming<bt;
    bt=fminf(bt,incoming);
#endif
    float3 bare{},rgb{};
    float logt=0.f,lit=0.f;
    Paths paths=params.paths;
    int records=0;
    int side=paths.side;
    const int tile=(pix.y/side)*(W/side)+pix.x/side;
    float lastDepth=0;
    bool replay=paths.mode==2 && paths.dirty[tile]>paths.limit[idx] && paths.count[idx]<=RECORDS;
    if(replay){
        atomicAdd(paths.reused,1);
        bare=params.bare[idx];
        for(int j=0;j<paths.count[idx];j++){
            Segment s=paths.layers[j*NPIX+idx];
            float p=s.chord.x,lo=s.chord.y,hi=s.chord.z;
            float end=fminf(hi,bt-p);
            if(lo<end){
                float light=shadow(ball,add(params.eye,mul(d,p)));
                float delta=s.chord.w*(end-lo);
                float weight=end==hi?s.material.w:__expf(lit)*(1.f-__expf(delta));
                rgb=add(rgb,mul(mul(xyz(s.material),light),weight));
                lit+=delta;
            }
        }
    }
    bool gap=true;
    float floorP=-1.e10f,search=0.f;
    while(!replay && logt>stop) {
        float begin=floorP;
        unsigned n=0;
        if(gap){
#if FIND_AND_GATHER
            unsigned dist=__float_as_uint(floorP);
            float low=fmaxf(0.f,floorP-3.f*halo);
            optixTrace(params.handle,params.eye,d,low,1.e10f,0.f,255,
                       OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,n,dist);
#else
            unsigned dist=~0u;
            optixTrace(params.handle,params.eye,d,search,1.e10f,0.f,255,
                       OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,dist);
#endif
            if(dist==~0u)break;
            begin=fmaxf(floorP,__uint_as_float(dist));
        }
        // A site in this window can compete with a center up to 2R away.
        // An entry can be a further R earlier. Include this overlap but
        // integrate each center exactly once, in (floorP, ceiling].
        float ceiling=begin+3.f*R;
        float start=fmaxf(0.f,begin-3.f*halo);
        search=ceiling+halo;
        // Fused traversal can visit distant bins before the nearest bin.
        // A speculative overflow retries only this ray with known bounds.
        if(!FIND_AND_GATHER || !gap || n>unsigned(params.capacity)) {
            n=0;
            unsigned spare=0;
            optixTrace(params.handle,params.eye,d,start,search,0.f,255,
                       OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,0,1,0,n,spare);
        }
        if(n>unsigned(params.capacity)){
            atomicMax(params.overflow,int(n));
            params.retryOut[atomicAdd(params.overflow+1,1)]=idx;
            return;
        }
        gap=true;
        constexpr Hit none{1.e10f,0.f,-1,-1};
        Hit cur=none;
        for(unsigned i=0;i<n;i++){
            Hit h=load(list,i);
            if(h.p>ceiling){
                if(h.p<=ceiling+2.f*halo)gap=false;
            }
            else if(h.p>floorP && earlier(h,cur))cur=h;
        }
        while(cur.k>=0 && logt>stop){
            // Between two power lines the one of larger p wins to
            // the right of their intersection. The earliest crossing
            // skips every intermediate line that cannot ever win.
            Hit next=none;
            float crossAt=1.e20f;
            float hi=sqrtf(cur.q),lo=-hi;
            for(unsigned i=0;i<n;++i){
                Hit h=load(list,i);
                float delta=h.p-cur.p;
                if(delta==0.f)continue;
                float split=.5f*(delta+__fdividef(cur.q-h.q,delta));
                if(delta>0.f){
                    if(split<crossAt || (split==crossAt && earlier(h,next))){
                        crossAt=split;next=h;
                    }
                    hi=fminf(hi,split);
                }else lo=fmaxf(lo,split);
            }
            Hit h=cur;
            cur=next.p<=ceiling?next:none;
            if(lo>=hi)continue;
            float3 s=world(h.k);
            float4 nd=unpack(reinterpret_cast<const uint2*>(params.nd)[h.k]);
            float3 normal=xyz(nd);
            Pose b{};
            if(h.body>=0) {
                b=params.poses[h.body];
#ifdef TRAVERSE_CITY
                s=b.p;
#else
                s=displaced(s,center(b.id),b);
                normal=rotate(normal,b.q,1.f);
#endif
            }
            float3 a=sub(s,params.eye);
#ifdef TRAVERSE_CITY
            // A free camera can approach walls closely. Clip at the lens
            // instead of dropping the entire 1.44 m neighbourhood.
            if(dot(a,a)<.0001f || dot(a,params.forward)<-R)continue;
#else
            if(dot(a,a)<16.f*R*R || dot(a,params.forward)<.1f)continue;
#endif
            float dp=dot(normal,d);
            float off=dot(normal,sub(a,mul(d,h.p)));
            if(dp>0.f)hi=fminf(hi,__fdividef(off,dp));
            else if(dp<0.f)lo=fmaxf(lo,__fdividef(off,dp));
            else if(off<0.f)continue;
#ifdef TRAVERSE_CITY
            lo=fmaxf(lo,.025f-h.p);
#else
            lo=fmaxf(lo,-h.p);
#endif
            if(lo>=hi)continue;
            float3 c=material(h.k,h.body>=0?rotate(a,b.q,-1.f):a);
            float density=-nd.w*(1.f/12.5f);
            float delta=density*(hi-lo);
            float weight=__expf(logt)*(1.f-__expf(delta));
            lastDepth=h.p;
            if(paths.mode && records<=RECORDS){
                if(records<RECORDS)paths.layers[records*NPIX+idx]={
                    make_float4(h.p,lo,hi,density),make_float4(c.x,c.y,c.z,weight)};
                records++;
            }
            bare=add(bare,mul(c,weight));
            logt+=delta;
            float end=fminf(hi,bt-h.p);
            if(!params.intact && lo<end){
                float light=shadow(ball,add(params.eye,mul(d,h.p)));
#ifdef TRAVERSE_CITY
                light*=shadow(params.incoming,add(params.eye,mul(d,h.p)));
#endif
                if(end<hi){
                    delta=density*(end-lo);
                    weight=__expf(lit)*(1.f-__expf(delta));
                }
                rgb=add(rgb,mul(mul(c,light),weight));
                lit+=delta;
            }
        }
        floorP=ceiling;
    }
    float3 sky=sky100(d);
    if(!replay){
        if(paths.mode){
            // Any competitor for an integrated segment must be no more
            // than two support radii behind its center. For a transmitted
            // ray the rest of the line is still observable.
            paths.limit[idx]=__float_as_uint(logt<=stop?
                  fmaxf(0.f,(lastDepth+2.f*halo)*dot(d,params.forward)+.01f):1.e20f);
            paths.count[idx]=records;
        }
        bare=add(bare,mul(sky,__expf(logt)));
    }
    if(params.intact) {
        params.image[idx]=bare;
    } else {
        params.bare[idx]=bare;
#ifdef TRAVERSE_CITY
        if(bt<1.e15f && lit>stop){
            sky=shade(blue?params.incoming:ball,params.eye,d,bt);
            if(blue)sky=make_float3(sky.z,sky.y,sky.x);
            sky=mul(sky,shadow(blue?ball:params.incoming,add(params.eye,mul(d,bt))));
        }
#else
        if(bt<1.e15f && lit>stop)sky=shade(ball,params.eye,d,bt);
#endif
        params.image[idx]=add(rgb,mul(sky,__expf(lit)));
    }
}
