// One MatrixCity junction, an off-screen approach, and a cleared east-west
// street. The host resolves the few analytic rigid-body events. After the
// encounter A enters the +y lane indexed by the original GPU fracture solver.
#include "district.cu"

extern "C" int junction_init(const char* dir,const char* ptx){
    try{
        std::string prefix=std::string(dir)+"/";
        off=read<int>(prefix+"offsets.bin",maxD+1);
        const int n=off[1];
        points=read<float3>(prefix+"xyz.bin",n);
        std::fill(off.begin()+1,off.end(),n);
        index();
        // Before the turn both swept paths are contained in these two
        // capsules. Check all eligible solids, including those off the index.
        for(auto p:points){
            if(p.z<.8f)continue;
            float z=p.z-cz;
            float dy=p.y-std::clamp(p.y,3.25f,8.f);
            float dx=p.x-(26.6f+5.f/sqrtf(10.f)),by=fmaxf(0.f,p.y-8.f);
            if(std::min(dy*dy,dx*dx+by*by)+z*z<=(R+r)*(R+r))
                throw std::runtime_error("Junction approach is obstructed");
        }
        auto nd=read<half>(prefix+"nd.bin",4*n),rgb=read<half>(prefix+"rgb.bin",12*n);
        district_display::init(ptx,n,gpu(n,points.data(),true),gpu(n*4,nd.data(),true),gpu(n*12,rgb.data(),true));
    }GUARD
}
extern "C" int junction_turn(float x,float y,float vx,float vy){
    try{
        if(fabsf(x-lane(0))>1.e-5f || fabsf(vx)>1.e-5f || vy<=0)
            throw std::runtime_error("Outgoing A path is outside the indexed lane");
        host[0].y=y;host[0].v=vy;host[0].angle=0;
        check(cudaMemcpy(w.s,host,sizeof(State),cudaMemcpyHostToDevice));
    }GUARD
}
extern "C" int junction_draw(float* cam,const float* spheres,byte* image){
    try{
        orb::Sphere balls[2];
        std::memcpy(balls,spheres,sizeof(balls));
        district_display::show(cam,balls[0],balls[1],0,w.free,w.pos,host[0].broken,w.released,image,nullptr);
    }GUARD
}
