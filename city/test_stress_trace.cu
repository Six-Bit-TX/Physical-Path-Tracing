// GPU optics test with analytic rays. No checkpoint arrays or scene files.
// The generated sky function used by the tracer still comes from sky.json.
#include "stress_render.cuh"
#include <iostream>
#include <vector>
using namespace display::detail;

template<class T> T* supply(Device<T>& target,const std::vector<T>& src){
    target.reserve(src.size());
    requireCuda(cudaMemcpy(target.p,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice));
    return target.p;
}

int main(int argc,char**argv) try {
    const char* file=argc>1?argv[1]:"build/stress.ptx";
    auto s=std::make_unique<Session>();
    auto& p=s->params;
    Device<short4> cells;
    Device<unsigned> offsets,dirty,limit;
    Device<int> mask,reuse;
    Device<Pose> poses;
    Device<Segment> layers;
    Device<unsigned char> count;
    // Two coincident bins intentionally stress ties and overflow. All rays
    // in the center see 100 equal-power sites. Only site 0 can contribute.
    p.cells=supply(cells,{{512,-195,4,50},{512,-195,4,50}});
    p.first=supply(offsets,{0,50,100});
    p.xyz=supply(s->xyz,std::vector<float3>(100,make_float3(.04f,.84f,.04f)));
    std::vector<half> color(1200),nd(400);
    for(int i=0;i<100;i++){
        color[12*i+(i?1:0)]=1.f;
        nd[4*i+1]=-1.f;
        nd[4*i+3]=250.f;
    }
    p.nd=supply(s->nd,nd);
    p.rgb=supply(s->rgb,std::vector<half>(color.begin(),color.begin()+600));
    p.gpu_sites=50;
    s->hostRgb=std::make_unique<Host>(600*sizeof(half));
    std::memcpy(s->hostRgb->p,color.data()+600,600*sizeof(half));
    half* mapped{};
    requireCuda(cudaHostGetDevicePointer(&mapped,s->hostRgb->p,0));
    p.host_rgb=mapped;
    p.broken=supply(mask,{-1,-1});
    s->bounds.reserve(2);Device<Box> fixed;
    stationaryBoxes<<<1,block>>>(p.xyz,p.cells,p.first,fixed.reserve(2),s->bounds.p);
    requireCuda(cudaDeviceSynchronize());
    s->scene=stress_optix::create(file,reinterpret_cast<float*>(fixed.p),2);
    p.image=s->image.reserve(NPIX);p.bare=s->bare.reserve(NPIX);
    p.overflow=s->overflow.reserve(2);s->output.reserve(2*NPIX);
    for(auto& l:s->lists)l.reserve(NPIX);
    s->resize(64);
    display::detail::current=s.release();
    Paths path{layers.reserve(size_t(RECORDS)*NPIX),dirty.reserve(TILES),limit.reserve(NPIX),2,
               count.reserve(NPIX),reuse.reserve(1),1};
    requireCuda(cudaMemset(path.dirty,255,TILES*4));
    float cam[12]={512.5f,-204.5f,4.5f,0,1,0,.5f,0,0,0,0,.281f};
    std::vector<unsigned char> rgb(3*NPIX),bare(rgb.size());
    double stats[6];
    orb::Sphere off{};
    int center=3*((H/2)*W+W/2);
    auto show=[&](int n,orb::Sphere ball){
        display::show(path,cam,ball,0,poses.p,n,rgb.data(),bare.data(),stats);
    };
    auto test=[&](bool x,const char* msg){if(!x)throw std::runtime_error(msg);};
    show(0,off);
    test(stats[5]>0,"missing compact retry");
    test(rgb[center]>=254 && !rgb[center+1] && rgb==bare,"wrong power winner");
    auto original=bare;
    path.mode=2;
    orb::Sphere ball{make_float4(512.5f,-199.5f,4.5f,1),make_float4(0,0,0,1)};
    show(0,ball);
    int reused;
    requireCuda(cudaMemcpy(&reused,path.reused,sizeof(int),cudaMemcpyDeviceToHost));
    test(reused==NPIX && original==bare && rgb!=bare,"wrong path replay");
    auto saved=rgb;
    path.mode=0;show(0,ball);
    test(saved==rgb && original==bare,"replay differs from fresh lighting");
    // Only the first bin moves. The rear green site now wins at the
    // original location. Red appears at the new location.
    supply(mask,{0,-1});
    supply(poses,{{make_float3(514.5f,-194.5f,4.5f),0,make_float4(0,0,0,1)}});
    show(1,off);
    test(rgb[center+1]>=254 && !rgb[center],"static tombstone failed");
    int moved=center+3*256;
    test(rgb[moved]>=254 && !rgb[moved+1],"new rigid placement failed");
    display::show(path,cam,off,1,nullptr,0,rgb.data(),nullptr,stats);
    test(original==rgb,"intact pass changed");
    display::release();
    std::cout<<"PASS power ties, overflow, cache, mapped colors, relighting, damage and intact recall\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
