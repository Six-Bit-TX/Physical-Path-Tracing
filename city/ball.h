#pragma once

// Analytic ball pass for the city tracer. Positions, radii and distances
// are in metres. A nonpositive radius disables the ball and its shadow.
namespace orb {
struct Sphere {
    float4 cr;    // center.xyz and radius
    float4 quat;  // unit quaternion (x,y,z,w), body to world
};

#define ORB_FN static __device__ __forceinline__
ORB_FN float3 xyz(float4 a) { return make_float3(a.x,a.y,a.z); }
ORB_FN float3 add(float3 a,float3 b) { return make_float3(a.x+b.x,a.y+b.y,a.z+b.z); }
ORB_FN float3 mul(float3 a,float k) { return make_float3(a.x*k,a.y*k,a.z*k); }
ORB_FN float3 sub(float3 a,float3 b) { return make_float3(a.x-b.x,a.y-b.y,a.z-b.z); }
ORB_FN float dot(float3 a,float3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
ORB_FN float3 cross(float3 a,float3 b) {
    return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
ORB_FN float3 unit(float3 a) { return mul(a,rsqrtf(fmaxf(1.e-16f,dot(a,a)))); }
ORB_FN float3 rotate(float3 a,float4 q,float sign) {
    float3 t=mul(cross(xyz(q),a),2.f);
    return add(a,add(mul(t,sign*q.w),cross(xyz(q),t)));
}
ORB_FN float sat(float x) { return fminf(1.f,fmaxf(0.f,x)); }
ORB_FN float square(float x) { return x*x; }
ORB_FN float mix(float a,float b,float t) { return a+(b-a)*t; }
ORB_FN float3 mix(float3 a,float3 b,float t) { return add(a,mul(sub(b,a),t)); }
ORB_FN float ramp(float a,float b,float x) {
    float t=sat((x-a)/(b-a));
    return t*t*(3.f-2.f*t);
}
ORB_FN float stripe(float x,float width,float aa) {
    return sat((width-x)/aa+.5f)-sat((-width-x)/aa+.5f);
}
ORB_FN float3 sun() { return make_float3(.36f,-.48f,.8f); }

// dir must be normalized. Work relative to the eye near the tangent,
// where subtracting two squared world distances would lose precision.
ORB_FN float hit(Sphere s,float3 eye,float3 dir) {
    float3 v=sub(xyz(s.cr),eye);
    float p=dot(v,dir);
    float3 perp=sub(v,mul(dir,p));
    float q=square(s.cr.w)-dot(perp,perp);
    if (s.cr.w<=0.f || q<=0.f) return 1.e20f;
    float h=sqrtf(q);
    if (p>h) return p-h;
    return p+h>0.f?p+h:1.e20f;
}

// Penumbra widens away from the casting sphere. Attenuate the direct
// source and add short-range ambient occlusion near its contact patch.
ORB_FN float shadow(Sphere s,float3 point) {
    if (s.cr.w<=0.f) return 1.f;
    float3 d=mul(sub(xyz(s.cr),point),1.f/s.cr.w);
    float a=dot(d,sun()),r2=dot(d,d);
    float width=.08f+.28f*fmaxf(0.f,a);
    float eclipse=1.f-ramp(1.f-width,1.f+width,r2-a*a);
    float occlusion=sat((2.2f-r2)*.8333333f);
    return (1.f-.33f*eclipse*sat(2.f*a))*(1.f-.49f*square(occlusion));
}

// Object-space value noise for chipped paint. The seed follows the ball
// even when the tracer visits a different material page or changes view.
ORB_FN float hash(unsigned x) {
    x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16;
    return float(x>>8)*(1.f/16777216.f);
}
ORB_FN float noise(float3 p) {
    const unsigned sy=313u,sz=101111u;
    int x=int(floorf(p.x)),y=int(floorf(p.y)),z=int(floorf(p.z));
    unsigned a=unsigned(x)+unsigned(y)*sy+unsigned(z)*sz;
    float u=p.x-x,v=p.y-y,w=p.z-z;
    float f=mix(mix(hash(a),hash(a+1),u),mix(hash(a+sy),hash(a+sy+1),u),v);
    a+=sz;
    float g=mix(mix(hash(a),hash(a+1),u),mix(hash(a+sy),hash(a+sy+1),u),v);
    return mix(f,g,w);
}
ORB_FN float repeated(float turns,float count) {
    return (turns*count-floorf(turns*count+.5f))*(6.28318531f/count);
}

// Enamel panels, steel hoop, machined caps and fasteners are fixed in
// body coordinates. The sky gradient and highlights stay in world space.
ORB_FN float3 shade(Sphere s,float3 eye,float3 dir,float t) {
    float3 n=unit(add(sub(eye,xyz(s.cr)),mul(dir,t)));
    float3 p=rotate(n,s.quat,-1.f);
    // Cant the hoop so rolling about any horizontal axis remains visible.
    float3 axis=make_float3(.48f,-.36f,.8f);
    float z=dot(axis,p),az=fabsf(z),sign=z<0.f?-1.f:1.f;
    float3 east=unit(cross(axis,p));
    float3 north=cross(p,east);
    float turns=atan2f(dot(p,make_float3(.6f,.8f,0.f)),
                       dot(p,make_float3(.64f,-.48f,-.6f)))*.159154943f;
    float lat=sqrtf(fmaxf(.00001f,1.f-z*z));
    float view=sat(-dot(n,dir));
    // Approximate projected pixel footprint for filtering narrow details.
    float aa=fminf(.20f,fmaxf(.0015f,.00135f*t/(s.cr.w*(.25f+.75f*view))));
    float hoop=stripe(az,.130f,aa);
    float cap=ramp(.83f-aa*.5f,.83f+aa*.5f,az);
    float trim=stripe(fabsf(az-.180f),.016f,aa);
    float rim=stripe(fabsf(az-.096f),.005f,aa)+stripe(fabsf(az-.853f),.006f,aa);
    float edge=fminf(fabsf(az-.13f),fabsf(az-.83f));
    float plate=fabsf(repeated(turns,6.f))*lat;
    float seam=stripe(plate,.004f,aa)*(1.f-cap-hoop);
    float gap=fmaxf(seam,stripe(edge,.005f,aa));
    float3 bump=mul(north,sign*(az<.5f?1.f:-1.f)*.5f*stripe(edge,.012f,aa));
    // Convex bolt heads on the central hoop and smaller end plates.
    float dx=repeated(turns,az<.5f?24.f:12.f)*lat;
    float dy=az<.5f?z:(az-.90f)*2.3f*sign;
    float radial=sqrtf(dx*dx+dy*dy);
    float bolt=stripe(radial,.024f,aa);
    gap=fmaxf(gap,stripe(radial,.034f,aa)*(1.f-bolt));
    bump=add(bump,mul(add(mul(east,dx),mul(north,dy)),29.f*bolt));
    float3 normal=unit(add(n,rotate(bump,s.quat,1.f)));
    float wear=noise(mul(p,18.f));
    float grain=mix(noise(mul(p,117.f)),.5f,sat(aa*18.f));
    float chips=ramp(.73f,.84f,.5f*(wear+grain)+.19f*sat(1.f-edge*22.f));
    float steel=sat(hoop+cap+chips);
    float3 paint=make_float3(.965f,.166f,.012f);
    float3 metal=make_float3(.041f,.052f,.065f);
    float3 base=mix(paint,metal,steel);
    base=mix(base,make_float3(.88f,.79f,.57f),trim);
    base=mix(base,make_float3(.34f,.37f,.4f),sat(bolt+rim));
    base=mul(base,(.80f+.24f*wear+.16f*grain)*(1.f-.9f*gap));

    float light=sat((dot(normal,sun())+.15f)/1.15f);
    float diffuse=(.26f+.16f*normal.z)+.74f*light;
    float3 rgb=mul(base,diffuse);
    float facing=sat(-dot(dir,normal));
    float3 r=add(dir,mul(normal,2.f*facing));
    float skyline=.22f+.11f*(r.x*r.x-r.y*r.y)+.08f*r.x;
    float sky=ramp(skyline-.12f,skyline+.12f,r.z);
    float3 env=mix(make_float3(.048f,.043f,.039f),
                   make_float3(.46f,.55f,.68f),sky);
    float f=1.f-facing;
    float fresnel=f*square(square(f));
    rgb=add(rgb,mul(env,(.064f+.17f*steel+.64f*fresnel)*(1.f-gap)));
    float shine=sat(dot(r,sun()));
    float lobe=square(square(square(square(shine))));
    float glint=.17f*lobe+1.55f*square(square(square(lobe)));
    rgb=add(rgb,mul(make_float3(1.f,.93f,.82f),glint*(1.f-gap)));
    // Approximate display transfer, matching the checkpoint's RGB domain.
    return make_float3(sqrtf(sat(rgb.x)),sqrtf(sat(rgb.y)),sqrtf(sat(rgb.z)));
}
#undef ORB_FN
} // namespace orb
