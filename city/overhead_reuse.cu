// Build with the same NVCC and OptiX flags as overhead.cu.
// overhead_reuse RESULTS check|time [repeats]
#define main overhead_direct_main
#include "overhead.cu"
#undef main
#include "overhead_reuse.cuh"

namespace skyview::temporal {
struct Pass {
    bool simple,replay;
    int mode;
    Trial trial;
    Image frame;
    Cache cache;
    const char* name;
};

Pass make_pass(int m,Index index){
    bool simple=m>=2,replay=m%2!=0;
    Trial trial=m==0?Trial{w,view.settled}:fresh(simple);
    Image frame=view;
    frame.settled=trial.settled;
    if(m){
        frame.live=gpu<U64>(pixels);
        frame.rgb=gpu<unsigned>(pixels);
    }
    const char* names[]={"sweep","sweep_reuse","coarse","coarse_reuse"};
    return {simple,replay,simple?2:1,trial,frame,replay?allocate(index):Cache{},names[m]};
}

void reset_pass(Pass& p){
    w=p.trial.world;
    view=p.frame;
    camera_reset(p.mode);
    p.trial.world=w;
}

void sample(Pass& p,int first,unsigned* touched=nullptr){
    w=p.trial.world;
    view=p.frame;
    if(!first && p.replay)begin(p.frame,p.cache);
    advance_batch(p.mode,first,first+4);
    if(p.replay)render(p.simple,p.frame,p.cache,touched);
    else{
        draw_image(p.simple,view.live);
        resolve<<<blocks(pixels),threads>>>(view.live,view.rgb);
    }
}

__global__ void compare(Image a,Image b,U64* errors){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=pixels)return;
    if(a.live[i]!=b.live[i])atomicAdd(errors,1ull);
    if(a.rgb[i]!=b.rgb[i])atomicAdd(errors+1,1ull);
}
void validate(Pass p[]){
    auto errors=gpu<U64>(4);
    auto touched=gpu<unsigned>(frames*2);
    check(cudaMemset(errors,0,4*sizeof(U64)));
    check(cudaMemset(touched,0,2*frames*sizeof(unsigned)));
    for(int i=0;i<4;i++)reset_pass(p[i]);
    for(int f=0;f<frames;f++){
        for(int i=0;i<4;i++)sample(p[i],4*f,touched+2*f+i/2);
        compare<<<blocks(pixels),threads>>>(p[0].frame,p[1].frame,errors);
        compare<<<blocks(pixels),threads>>>(p[2].frame,p[3].frame,errors+2);
        if((f+1)%512==0)std::cout<<"Verified "<<f+1<<" frames queued\n";
    }
    auto errs=copyback(errors,4);
    auto writes=copyback(touched,frames*2);
    std::ofstream file(out/"reuse_check.txt"),counts(out/"reuse_touched.csv");
    counts<<"tick,sweep_reuse,coarse_reuse\n";
    U64 touched_totals[2]={};
    for(int f=0;f<frames;f++){
        counts<<4*(f+1)<<","<<writes[2*f]<<","<<writes[2*f+1]<<"\n";
        for(int j=0;j<2;j++)touched_totals[j]+=writes[2*f+j];
    }
    U64 total=U64(pixels)*frames;
    for(int j=0;j<2;j++){
        std::string name=p[2*j+1].name;
        std::cout<<name<<" revisited "<<touched_totals[j]<<" / "<<total<<", mismatched "<<errs[2*j]<<" keys and "<<errs[2*j+1]<<" RGB values\n";
        file<<name<<" frames "<<frames<<" pixels "<<total<<" revisited "<<touched_totals[j]
            <<" key_mismatch "<<errs[2*j]<<" rgb_mismatch "<<errs[2*j+1]<<"\n";
        if(!touched_totals[j] || touched_totals[j]>total)throw std::runtime_error("Invalid touched pixel count");
    }
    if(std::accumulate(errs.begin(),errs.end(),0ull))throw std::runtime_error("Frame mismatch");
}

// Same interleaved 256-tick chunks as the overhead controls. Each run
// includes the first construction of its persistent depth/RGB buffers.
// The offline per-ray column sort is reported as a separate setup cost.
void bench(Pass p[],int repeats){
    constexpr int step=256,chunks=ticks/step;
    static_assert(ticks==step*chunks);
    cudaEvent_t markers[4*chunks+1];
    for(auto& m:markers)check(cudaEventCreate(&m));
    std::ofstream csv(out/"reuse.csv"),profile(out/"reuse_profile.csv");
    csv<<"kind,method,balls,ticks,repeat,ms,broken,contacts,grain\n"<<std::setprecision(10);
    profile<<"method,repeat,from_tick,to_tick,ms\n"<<std::setprecision(10);
    for(int rep=-1;rep<repeats;rep++){
        for(int i=0;i<4;i++)reset_pass(p[i]);
        int n=rep<0?2:chunks,k=0;
        int order[4*chunks];
        check(cudaEventRecord(markers[0]));
        for(int c=0;c<n;c++){
            for(int j=0;j<4;j++){
                int m=(j+c+rep+4)%4;
                order[k]=m;
                for(int t=c*step;t<(c+1)*step;t+=4)sample(p[m],t);
                check(cudaEventRecord(markers[++k]));
            }
        }
        check(cudaDeviceSynchronize());
        double sums[4]={};
        for(int i=0;i<k;i++){
            float dt;
            check(cudaEventElapsedTime(&dt,markers[i],markers[i+1]));
            sums[order[i]]+=dt;
            profile<<p[order[i]].name<<","<<rep<<","<<(i/4)*step<<","<<(i/4+1)*step<<","<<dt<<"\n";
        }
        for(int i=0;i<4;i++){
            auto states=copyback(p[i].trial.world.s,maxD);
            long long broken=0,contacts=0,grain=0;
            for(int d=0;d<maxD;d++){
                broken+=states[d].broken;
                contacts+=(d%2==0)?states[d].contact:0;
                grain+=states[d].grain;
            }
            std::cout<<p[i].name<<" trial "<<rep<<" "<<sums[i]<<" ms\n";
            csv<<"frames,"<<p[i].name<<","<<maxD<<","<<n*step<<","<<rep<<","<<sums[i]
               <<","<<broken<<","<<contacts<<","<<grain<<"\n";
        }
        csv.flush();profile.flush();
    }
    for(auto marker:markers)check(cudaEventDestroy(marker));
}
} // namespace skyview::temporal

int main(int argc,char** argv)try{
    using namespace skyview;
    using namespace skyview::temporal;
    std::cout<<std::unitbuf;
    if(argc<3)throw std::runtime_error("usage: overhead_reuse RESULTS check|time [repeats]");
    out=argv[1];
    std::string cmd=argv[2];
    int repeats=argc<4?6:std::stoi(argv[3]);
    check(cudaSetDevice(0));
    load_scene();
    setup_camera();
    auto start=Clock::now();
    auto index=preprocess();
    check(cudaDeviceSynchronize());
    double elapsed=ms(start);
    std::cout<<"Sorted "<<nrays<<" intersections into "<<index.n<<" rays, "<<elapsed<<" ms\n";
    if(cmd=="time"){
        std::ofstream stats(out/"reuse_setup.txt");
        stats<<"intersections "<<nrays<<" rays "<<index.n<<" sort_upload_ms "<<elapsed<<"\n";
    }
    Pass p[4];
    for(int i=0;i<4;i++)p[i]=make_pass(i,index);
    if(cmd=="check")validate(p);
    else if(cmd=="time" && repeats>0)bench(p,repeats);
    else throw std::runtime_error("Use check or time with a positive repeat count");
    discard(workspace);
    return 0;
}catch(const std::exception& e){
    std::cerr<<"overhead_reuse: "<<e.what()<<"\n";
    return 1;
}
