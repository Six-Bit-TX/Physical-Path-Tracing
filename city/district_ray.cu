// One optical support per physical particle in the observed district.
// Both solvers trace fresh rays. Integrate a second, ball-free diagnostic
// over the same supports and use the original positions for pristine views.
#include <optix.h>
#include <optix_device.h>
#include "district_params.h"
#include "stress_sky.h"

using namespace district_display;
extern "C" { __constant__ Params params; }

namespace {
using namespace orb;
constexpr float stop=-4.605170186f; // log(1% transmission)
constexpr float roadEnd=64.f;
#define FN static __forceinline__ __device__
FN float primaryShadow(float3 point) {
    Sphere s=params.primary;
#ifdef EVENT_STREET
    if(s.cr.w<=0.f)return 1.f;
    float edge=fminf(s.cr.y,roadEnd-s.cr.y);
    return mix(1.f,shadow(s,point),sat((edge+s.cr.w)/(2.f*s.cr.w)));
#else
    return shadow(s,point);
#endif
}
FN float visitorShadow(float3 point) {
    Sphere s=params.incoming;
#ifdef SOUTH_APPROACH
    // The crossing fixture uses the opposite entrance. The illumination
    // still comes from the original sky, only the aperture is mirrored.
    if(s.cr.w<=0.f || s.cr.y+s.cr.w<=0.f)return 1.f;
    return mix(1.f,shadow(s,point),sat((s.cr.y+s.cr.w)/(2.f*s.cr.w)));
#else
    if(s.cr.w<=0.f || s.cr.y-s.cr.w>=roadEnd)return 1.f;
    float light=shadow(s,point);
    if(s.cr.y+s.cr.w<=roadEnd)return light;
    // Scale the analytic soft shadow by the fraction of the sphere's
    // surface inside the district during entry and exit.
    float fraction=(roadEnd-s.cr.y+s.cr.w)/(2.f*s.cr.w);
    return mix(1.f,light,fraction);
#endif
}
FN int pixel() {
    uint3 p=optixGetLaunchIndex();
    return p.y*W+p.x;
}
FN Hit load(int px,unsigned slot) {
    return params.hits[size_t(slot)*params.pitch+px];
}
FN bool earlier(Hit a,Hit b) {
    // Equal projected centers reduce to the longer chord. Break exact
    // ties by stable site id, independent of motion or traversal order.
    return a.p<b.p || (a.p==b.p && (a.q>b.q || (a.q==b.q && a.id<b.id)));
}
FN float4 unpack(uint2 w) {
    float2 a=__half22float2(*reinterpret_cast<half2*>(&w.x));
    float2 b=__half22float2(*reinterpret_cast<half2*>(&w.y));
    return make_float4(a.x,a.y,b.x,b.y);
}
FN float3 material(int id,float3 dir) {
    // Translation leaves the site's material frame unchanged.
    const uint2 *c=reinterpret_cast<const uint2*>(params.rgb)+3ull*id;
    float4 a=unpack(c[0]),b=unpack(c[1]),e=unpack(c[2]);
    float inv=rsqrtf(dot(dir,dir));
    return make_float3(a.x+(dir.x*a.w+dir.y*b.z+dir.z*e.y)*inv,
                       a.y+(dir.x*b.x+dir.y*b.w+dir.z*e.z)*inv,
                       a.z+(dir.x*b.y+dir.y*e.x+dir.z*e.w)*inv);
}
#undef FN
}

extern "C" __global__ void __miss__view(){
    optixSetPayload_1(~0u);
}
extern "C" __global__ void __closesthit__view(){
    optixSetPayload_1(optixGetAttribute_0());
}

extern "C" __global__ void __intersection__bin(){
    using namespace orb;
    int id=optixGetPrimitiveIndex();
    bool moved=optixGetInstanceId()!=0;
    if(moved) id=params.ids[id];
    else if(!params.intact && params.detached[id])return;

    float3 d=optixGetWorldRayDirection();
    float near=optixGetRayTmin(),far=optixGetRayTmax();
    float3 v=sub(moved?params.positions[id]:params.xyz[id],params.eye);
    float p=dot(v,d);
    float3 o=sub(v,mul(d,p));
    float q=support*support-dot(o,o);
    if(q<=0.f || p+guard<near || p-guard>far)return;
    unsigned n=optixGetPayload_0();
    if(n<unsigned(params.capacity))
        params.hits[size_t(n)*params.pitch+pixel()]={p,q,id,int(moved)};
    optixSetPayload_0(n+1);

    // Fused nearest-window search and gathering, as in stress_ray.cu.
    // An intersection bounds the start of the next 3R integration window.
    // Preserve an extra R behind it for overlapping competitors.
    if(optixGetRayFlags()&OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT)return;
    float floorP=__uint_as_float(optixGetPayload_1());
    if(p<=floorP)return;
    float r=sqrtf(q);
    if(p+r<near)return;
    float best=fmaxf(fmaxf(0.f,floorP),p-r);
    float cutoff=best+3.f*support+guard;
    if(cutoff<=far)optixReportIntersection(cutoff,0,__float_as_uint(best));
}

extern "C" __global__ void __raygen__view(){
    using namespace orb;
    int list=pixel();
    int idx=params.retryIn?params.retryIn[list]:list;
    float u=2.f*(idx%W)/(W-1)-1.f,v=1.f-2.f*(idx/W)/(H-1);
    float3 d=unit(add(add(mul(params.right,u),mul(params.up,v)),params.forward));
    float t0=params.intact?1.e20f:hit(params.primary,params.eye,d);
    float t1=params.intact?1.e20f:hit(params.incoming,params.eye,d);
#ifdef EVENT_STREET
    float surface=params.eye.y+t0*d.y;
    if(surface<0.f || surface>roadEnd)t0=1.e20f;
#endif
    // All eyes are inside the district. Clip the visible surface itself
    // so the visitor enters continuously through the end of the road.
#ifdef SOUTH_APPROACH
    if(params.eye.y+t1*d.y<0.f)t1=1.e20f;
#else
    if(params.eye.y+t1*d.y>roadEnd)t1=1.e20f;
#endif
    float bt=fminf(t0,t1);
    float3 bare{},rgb{};
    float logt=0.f,lit=0.f;
    bool gap=true;
    float floorP=-1.e10f;
    while(logt>stop) {
        float begin=floorP;
        unsigned n=0;
        if(gap){
            unsigned dist=__float_as_uint(floorP);
            float low=fmaxf(0.f,floorP-3.f*guard);
            optixTrace(params.handle,params.eye,d,low,1.e10f,0.f,255,
                       OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0,n,dist);
            if(dist==~0u)break;
            begin=fmaxf(floorP,__uint_as_float(dist));
        }
        // Include support overlap but integrate each center exactly once,
        // in (floorP, ceiling]. Speculative overflows retry at known bounds.
        float ceiling=begin+3.f*support;
        if(!gap || n>unsigned(params.capacity)) {
            n=0;
            unsigned spare=0;
            float start=fmaxf(0.f,begin-3.f*guard);
            optixTrace(params.handle,params.eye,d,start,ceiling+guard,0.f,255,
                       OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,0,1,0,n,spare);
        }
        if(n>unsigned(params.capacity)){
            atomicMax(params.overflow,int(n));
            params.retryOut[atomicAdd(params.overflow+1,1)]=idx;
            return;
        }
        gap=true;
        constexpr Hit none{1.e10f,0.f,-1,0};
        Hit cur=none;
        for(unsigned i=0;i<n;i++){
            Hit h=load(list,i);
            if(h.p>ceiling){
                if(h.p<=ceiling+2.f*guard)gap=false;
            }
            else if(h.p>floorP && earlier(h,cur))cur=h;
        }
        while(cur.id>=0 && logt>stop){
            // The earliest crossing with a later power line determines
            // both the upper bound of this cell and the next candidate.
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
            float3 s=h.moved?params.positions[h.id]:params.xyz[h.id];
            float3 a=sub(s,params.eye);
            if(dot(a,a)<16.f*support*support || dot(a,params.forward)<.1f)continue;
            float4 nd=unpack(reinterpret_cast<const uint2*>(params.nd)[h.id]);
            float3 normal=xyz(nd);
            float dp=dot(normal,d);
            float off=dot(normal,sub(a,mul(d,h.p)));
            if(dp>0.f)hi=fminf(hi,__fdividef(off,dp));
            else if(dp<0.f)lo=fmaxf(lo,__fdividef(off,dp));
            else if(off<0.f)continue;
            lo=fmaxf(lo,-h.p);
            if(lo>=hi)continue;
            float3 c=material(h.id,a);
            float density=-nd.w*(1.f/12.5f);
            float delta=density*(hi-lo);
            float weight=__expf(logt)*(1.f-__expf(delta));
            bare=add(bare,mul(c,weight));
            logt+=delta;
            float end=fminf(hi,bt-h.p);
            if(!params.intact && lo<end){
                float3 point=add(params.eye,mul(d,h.p));
                float light=primaryShadow(point)*visitorShadow(point);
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
    bare=add(bare,mul(sky,__expf(logt)));
    if(params.intact) {
        params.image[idx]=bare;
    } else {
        params.bare[idx]=bare;
        if(bt<1.e15f && lit>stop){
            bool incoming=t1<t0;
            Sphere ball=incoming?params.incoming:params.primary;
            float3 point=add(params.eye,mul(d,bt));
            sky=shade(ball,params.eye,d,bt);
            // Swap warm and cool channels only on the incoming ball.
            // Neutral highlights and the rotating object-space marks remain.
            if(incoming)sky=make_float3(sky.z,sky.y,sky.x);
            sky=mul(sky,incoming?primaryShadow(point):visitorShadow(point));
        }
        params.image[idx]=add(rgb,mul(sky,__expf(lit)));
    }
}
