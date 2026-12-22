// Negative control. All methods simulate the same visible lanes, but the
// local-only counterfactual silences the entire unobserved pressure network.
#define CAUSAL_MOVIE
#include "overhead_queues.cu"

namespace skyview::query::queues {
__global__ void check_frame(const U64* full,const U64* naive,const U64* ppt,
                            unsigned* out_,Box b,unsigned* diff){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=b.w || y>=b.h)return;
    int i=(b.y+y)*width+b.x+x,k=y*b.w+x;
    if(((naive[i]^full[i])&rgbMask)!=0)atomicAdd(diff,1u);
    if(full[i]!=ppt[i])atomicAdd(diff+1,1u);
    out_[k]=unsigned(full[i]);out_[k+b.w*b.h]=unsigned(naive[i]);
}
void intervention(){
    Plan p=prepare(0);
    auto crop=split(p,true),causal=split(p,false);
    for(auto& b:crop.work)b.end=b.split;
    reset_jobs();
    // Only the local-only schedule can read from lanes never advanced.
    check(cudaMemset(jobs[Region].trial.world.wave,0,maxD*ticks*sizeof(int)));
    auto image=gpu<unsigned>(2*vw*vh),counts=gpu<unsigned>(2);
    std::ofstream file(out/"causal.bin",std::ios::binary),csv(out/"causal.csv");
    file.exceptions(std::ios::badbit|std::ios::failbit);
    csv<<"tick,ball_max_m,ball_mean_m,ball_count,wrong_pixels,ppt_errors\n"<<std::setprecision(10);
    for(int f=0;f<frames;f++){
        update(p,Full,crop,f,true);
        update(p,Region,crop,f,false);
        update(p,Deadline,causal,f,false);
        check(cudaMemset(counts,0,2*sizeof(unsigned)));
        auto scene=p.frames_[f];
        check_frame<<<dim3((vw+31)/32,(vh+7)/8),dim3(32,8)>>>(jobs[Full].canvas,
            jobs[Region].canvas,jobs[Deadline].canvas,image,scene.box,counts);
        auto diff=copyback(counts,2);
        if(diff[1])throw std::runtime_error("Causal rendering changed the view");
        auto a=copyback(jobs[Full].trial.world.s,maxD),b=copyback(jobs[Region].trial.world.s,maxD);
        double maxDist=0,sum=0;
        for(int i=scene.begin;i<scene.end;i++)for(int k=0;k<2;k++){
            int d=p.ids[i]*2+k;
            double e=std::abs(double(a[d].y)-b[d].y);
            maxDist=std::max(maxDist,e);sum+=e;
        }
        if(4*(f+1)<=delay && (diff[0] || maxDist>0))
            throw std::runtime_error("Signal arrived before the known delay");
        int n=2*(scene.end-scene.begin);
        csv<<4*(f+1)<<","<<maxDist<<","<<sum/n<<","<<n<<","<<diff[0]<<","<<diff[1]<<"\n";
        if(f%4==3){
            auto pair=copyback(image,2*vw*vh);
            file.write(reinterpret_cast<char*>(pair.data()),pair.size()*4);
        }
    }
}
}
int main(int argc,char**argv)try{
    using namespace skyview;
    if(argc!=2)throw std::runtime_error("usage: overhead_causal RESULTS");
    out=argv[1];check(cudaSetDevice(0));load_scene();query::setup();
    query::queues::intervention();
    discard(workspace);
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
