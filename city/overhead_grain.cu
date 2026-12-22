// nvcc -std=c++17 -O3 -arch=sm_120 -Xcompiler=-fopenmp -I<OptiX headers> overhead_grain.cu stress_optix.cpp -ldl -o build/overhead_grain
// build/overhead_grain results/overhead check
// build/overhead_grain results/overhead time 6
#define main overhead_reference_main
#include "overhead.cu"
#undef main
#include "overhead_reuse.cuh"
#include "overhead_grain.cuh"

namespace skyview::compact {
struct Method {
    const char* name;
    World state;
    Image frame;
    Keys keys;
    temporal::Cache cache;
    int *sleep,*releasedAt;
    Sample *tracks;
    U64 *hash;
    bool compressed,replay;
};
Method make(int m,temporal::Index index,bool audit){
    World a=w;
    Image b=view;
    Keys k{};
    if(m){
        auto alt=fresh(true);
        a=alt.world;
        a.vel=gpu<float3>(points.size());a.pos=gpu<float3>(points.size());
        a.ready[0]=gpu<int>(list.size());a.ready[1]=gpu<int>(list.size());
        a.released=gpu<int>(list.size());a.sleeping=gpu<int>(list.size());
        k=allocate_keys();
        b.live=gpu<U64>(pixels);b.rgb=gpu<unsigned>(pixels);b.settled=alt.settled;
    }
    int *release=audit?gpu<int>(points.size()):nullptr;
    auto tracks=audit?gpu<Sample>(size_t(maxD)*frames):nullptr;
    auto hash=audit?gpu<U64>(maxD):nullptr;
    const char* label[]={"sweep","packed","packed_reuse"};
    return {label[m],a,b,k,m==2?temporal::allocate(index):temporal::Cache{},
            a.sleeping,release,tracks,hash,m!=0,m==2};
}
void init(Method& m,bool render){
    w=m.state;view=m.frame;
    w.sleeping=render?m.sleep:nullptr;
    // Both modes 1 and 2 install the swept index. For compact contacts
    // the original 64-bit tables are absent and need no initialization.
    if(render)camera_reset(m.compressed?2:1);
    else clear(m.compressed?2:1,maxD);
    if(m.compressed)reset_keys(m.keys);
    w.releasedAt=m.releasedAt;
    if(m.releasedAt)check(cudaMemset(m.releasedAt,0,points.size()*sizeof(int)));
    m.state=w;
}
void work(Method& m,int start,int end,bool render,bool audit=false){
    w=m.state;view=m.frame;
    if(m.replay && !start)temporal::begin(m.frame,m.cache);
    for(int j=start;j<end;){
        int next=render?j+4:end;
        if(m.compressed)step(m.keys,j,next);
        else advance_batch(1,j,next);
        if(render){
            if(m.replay)temporal::render(false,m.frame,m.cache);
            else{
                draw_image(false,view.live);
                resolve<<<blocks(pixels),threads>>>(view.live,view.rgb);
            }
        }
        if(audit)record<<<maxD/128,128>>>(w,m.tracks+(j/4)*maxD);
        j=next;
    }
}

__global__ void diff(Image a,Image b,U64 *errors){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=pixels)return;
    if(a.live[i]!=b.live[i])atomicAdd(errors,1ull);
    if(a.rgb[i]!=b.rgb[i])atomicAdd(errors+1,1ull);
}

void verify_all(Method *m){
    auto errors=gpu<U64>(4);
    check(cudaMemset(errors,0,4*sizeof(U64)));
    for(int i=0;i<3;i++)init(m[i],true);
    for(int first=0;first<ticks;first+=4){
        for(int i=0;i<3;i++)work(m[i],first,first+4,true,true);
        for(int i=1;i<3;i++)diff<<<blocks(pixels),threads>>>(m[0].frame,m[i].frame,errors+2*(i-1));
        if(!((first+4)%2048))std::cout<<"Queued tick "<<first+4<<"\n";
    }
    auto counts=copyback(errors,4);
    for(int i=0;i<3;i++){
        check(cudaMemset(m[i].hash,0,maxD*sizeof(U64)));
        fingerprint<<<maxD,256>>>(m[i].state,m[i].hash);
    }
    auto pos=copyback(m[0].hash,maxD);
    auto times=copyback(m[0].releasedAt,points.size());
    auto balls=copyback(m[0].tracks,maxD*frames);
    int limit=0;
    for(int d=0;d<maxD;d++)limit=std::max(limit,off[d+1]-off[d]);
    std::ofstream checkfile(out/"grain_check.txt");
    checkfile<<"district_max "<<limit<<" reference_hash_table_bytes "<<slots*size_t(maxD)*16
             <<" packed_hash_table_bytes "<<slots*size_t(maxD)*8<<"\n";
    for(int i=1;i<3;i++){
        auto other=copyback(m[i].hash,maxD);
        auto release=copyback(m[i].releasedAt,points.size());
        auto track=copyback(m[i].tracks,maxD*frames);
        int grain_diff=0,release_diff=0,ball_diff=0;
        for(int d=0;d<maxD;d++)grain_diff+=pos[d]!=other[d];
        for(size_t d=0;d<times.size();d++)release_diff+=times[d]!=release[d];
        for(size_t d=0;d<balls.size();d++)ball_diff+=memcmp(&balls[d],&track[d],sizeof(Sample))!=0;
        for(std::ostream* stream:{static_cast<std::ostream*>(&checkfile),&std::cout})
            *stream<<m[i].name<<" frames "<<frames<<" rays "<<U64(frames)*pixels<<" key_mismatch "
                   <<counts[2*(i-1)]<<" rgb_mismatch "<<counts[2*(i-1)+1]
                   <<" fingerprints "<<maxD<<" fingerprint_mismatch "<<grain_diff
                   <<" sites "<<times.size()<<" release_mismatch "<<release_diff
                   <<" ball_samples "<<balls.size()<<" ball_mismatch "<<ball_diff<<"\n";
        if(counts[2*(i-1)] || counts[2*(i-1)+1] || grain_diff || release_diff || ball_diff)
            throw std::runtime_error("Validation failed");
    }
}
void benchmark_all(Method *m,int repeats,bool factorial=false){
    constexpr int stride=256,chunks=ticks/stride;
    static_assert(chunks*stride==ticks && stride<=delay);
    std::ofstream csv(out/(factorial?"factorial.csv":"grain.csv"));
    csv<<"kind,method,balls,ticks,repeat,ms,broken,contacts,grain\n"<<std::setprecision(10);
    cudaEvent_t stamps[4*chunks+1];
    for(auto& e:stamps)check(cudaEventCreate(&e));
    for(bool render:{false,true}){
        if(factorial && !render)continue;
        int methods=render?(factorial?4:3):2;
        for(int rep=-1;rep<repeats;rep++){
            for(int i=0;i<methods;i++)init(m[i],render);
            int n=rep<0?2:chunks,order[4*chunks],k=0;
            check(cudaEventRecord(stamps[0]));
            for(int c=0;c<n;c++){
                for(int j=0;j<methods;j++){
                    int i=(c+rep+methods+j)%methods;
                    order[k]=i;
                    work(m[i],c*stride,(c+1)*stride,render);
                    check(cudaEventRecord(stamps[++k]));
                }
            }
            check(cudaDeviceSynchronize());
            double sums[4]={};
            for(int j=0;j<k;j++){
                float elapsed;
                check(cudaEventElapsedTime(&elapsed,stamps[j],stamps[j+1]));
                sums[order[j]]+=elapsed;
            }
            for(int i=0;i<methods;i++){
                auto states=copyback(m[i].state.s,maxD);
                long long broken=0,contacts=0,grain=0;
                for(int d=0;d<maxD;d++){
                    broken+=states[d].broken;contacts+=d%2?0:states[d].contact;
                    grain+=states[d].grain;
                }
                csv<<(render?"frames":"physics")<<","<<m[i].name<<","<<maxD<<","<<n*stride<<","<<rep<<","
                   <<sums[i]<<","<<broken<<","<<contacts<<","<<grain<<"\n";
                std::cout<<(render?"frames":"physics")<<" "<<m[i].name<<" trial "<<rep<<" "<<sums[i]<<" ms, "<<grain<<" contacts\n";
            }
            csv.flush();
        }
    }
    for(auto marker:stamps)check(cudaEventDestroy(marker));
}
} // namespace skyview::compact

int main(int argc,char**argv)try{
    using namespace skyview;
    using namespace skyview::compact;
    std::cout<<std::unitbuf;
    if(argc<3)throw std::runtime_error("usage: overhead_grain RESULTS check|time|factorial [repeats]");
    out=argv[1];std::string cmd=argv[2];
    bool audit=cmd=="check";
    int repeats=argc>3?std::stoi(argv[3]):6;
    if(!audit && ((cmd!="time" && cmd!="factorial") || repeats<=0))throw std::runtime_error("Use check, time or factorial with positive repeats");
    check(cudaSetDevice(0));load_scene();setup_camera();
    auto index=temporal::preprocess();
    Method m[4]={make(0,index,audit),make(1,index,audit),make(2,index,audit)};
    if(audit)verify_all(m);
    else if(cmd=="factorial"){
        // Give the full reference the same retained image and update kernel.
        Trial t=fresh(false);
        Image b=view;
        b.settled=t.settled;b.live=gpu<U64>(pixels);b.rgb=gpu<unsigned>(pixels);
        m[3]={"sweep_reuse",t.world,b,{},temporal::allocate(index),t.world.sleeping,
              nullptr,nullptr,nullptr,false,true};
        benchmark_all(m,repeats,true);
    }
    else benchmark_all(m,repeats);
    discard(workspace);
    return 0;
}catch(const std::exception& e){
    std::cerr<<"overhead_grain: "<<e.what()<<"\n";return 1;
}
