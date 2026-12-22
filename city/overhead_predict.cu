// Online-only experiment. Every target includes the current query, regardless
// of prediction accuracy. A bad forecast can waste work but cannot evict or
// overwrite a previously observed result. No pilot trajectory is required.
#define OVERHEAD_EXTRA
#include "overhead_query.cu"

namespace skyview::query::live {
constexpr int lag=240, allowance=128;
const char* policy[]={"full","demand","forecast","bounded"};
struct Predictor {
    Box past[8]{},forecast{},anchor{};
    int seen=0;
    Box update(Box now){
        Box last=seen?past[(seen-1)%8]:now;
        bool cut=std::abs(now.x-last.x)>now.w/8 || std::abs(now.y-last.y)>now.h/8;
        if(cut)seen=0;
        Box prior=seen?past[std::max(0,seen-8)%8]:now;
        past[seen++%8]=now;
        int dx=now.x-prior.x,dy=now.y-prior.y;
        if(!dx && !dy){
            forecast=anchor=now;
            return now;
        }
        if(seen<=9 || (forecast.w==now.w && forecast.h==now.h) ||
           std::abs(now.x-anchor.x)>now.w/2 || std::abs(now.y-anchor.y)>now.h/2 ||
           now.x<forecast.x || now.y<forecast.y || now.x+now.w>forecast.x+forecast.w ||
           now.y+now.h>forecast.y+forecast.h){
            anchor=now;
            double factor=2.5/std::max(double(std::abs(dx))/now.w,double(std::abs(dy))/now.h);
            int x=std::lround(dx*factor),y=std::lround(dy*factor);
            forecast={now.x+std::min(0,x),now.y+std::min(0,y),
                      now.w+std::abs(x),now.h+std::abs(y)};
        }
        return forecast;
    }
};
__device__ bool sees(Box b,Road r){
    int x=(r.x+3152)/2,y=(4864-r.y)/2;
    return b.x<x+(r.flip?64:32) && b.x+b.w>x && b.y<y && b.y+b.h>y-(r.flip?32:64);
}
__global__ void catch_up(World a,const rail::Launch* src,int* clock,int tick,
                         const Road* map,Box b,Box predicted,bool guard){
    int k=blockIdx.y;
    int begin=clock[k],end=begin;
    if(sees(b,map[k]))end=tick;
    else {
        if(sees(predicted,map[k]))end=min(tick,begin+allowance);
        // Opportunistically advance the oldest histories in 16-tick blocks.
        if(guard)end=max(end,((tick-lag)/16)*16);
    }
    if(end<=begin)return;
    __syncthreads();
    march<false>(a,src,k*2,begin,end);
    if(!threadIdx.x)clock[k]=end;
}
Trial drives[Count];
void initialize(){
    reset_jobs();
    for(int m=1;m<Count;m++){
        w=drives[m].world;clear(2,maxD);
        drives[m].world=w;
        jobs[m].trial.world.history=w.wave;
    }
}
void step_live(int m,const Plan& p,int f,Predictor& predictor,bool verify){
    if(!m){execute(p,Full,f,verify);return;}
    Frame frame=p.frames_[f];
    Box b=frame.box;
    auto& job=jobs[m];auto ids=p.roads+frame.begin;
    int n=frame.end-frame.begin,now=(f+1)*4;
    w=job.trial.world;view.settled=job.trial.settled;
    roads<true,false><<<dim3(1,pairs),256>>>(drives[m].world,shots,1,now-4,now,ticks,nullptr);
    if(m==1)
        replay<<<dim3(1,n),256>>>(w,shots,ids,job.clock,now);
    else
        catch_up<<<dim3(1,pairs),256>>>(w,shots,job.clock,now,view.road,b,predictor.update(b),m==3);
    dim3 shape(32,8),grid((b.w+31)/32,(b.h+7)/8);
    grains<true><<<maxD,128>>>(w,view,view.settled);
    copyrect<<<grid,shape>>>(view.settled,job.canvas,b);
    structural<<<n,128>>>(w,view,job.canvas,starts,ids);
    sprites<<<2*n,128>>>(w,view,job.canvas,ids);
    packrect<<<grid,shape>>>(job.canvas,job.rgb,b);
}
void run(const Plan& p,int repeats,U64* errors){
    std::ofstream csv(out/("predict_"+p.name+".csv"));
    csv<<"trial,tick,method,ms\n"<<std::setprecision(10);
    std::vector<cudaEvent_t> markers(1+frames*Count);
    for(auto& e:markers)check(cudaEventCreate(&e));
    for(int trial=-1;trial<repeats;trial++){
        initialize();
        Predictor predictor[Count]{};
        check(cudaMemset(errors,0,Count*sizeof(U64)));
        check(cudaEventRecord(markers[0]));
        bool audit=trial<0;
        for(int f=0;f<frames;f++){
            Box b=p.frames_[f].box;
            for(int j=0;j<Count;j++){
                int m=audit?j:(j+f+trial)%Count;
                step_live(m,p,f,predictor[m],audit);
                if(audit && m>0){
                    validate<<<dim3((b.w+31)/32,(b.h+7)/8),dim3(32,8)>>>(jobs[0].canvas,jobs[m].canvas,b,errors+m);
                }
                if(!audit)check(cudaEventRecord(markers[1+f*Count+j]));
            }
        }
        check(cudaDeviceSynchronize());
        if(audit){
            std::ofstream file(out/("predict_"+p.name+".txt"));
            auto counts=copyback(errors,Count);
            for(int m=1;m<Count;m++){
                file<<policy[m]<<" mismatches "<<counts[m]<<" rays "<<U64(frames)*vw*vh<<"\n";
                if(counts[m])throw std::runtime_error("Prediction changed observation");
            }
            std::cout<<p.name<<" verification passed\n";
            continue;
        }
        double totals[Count]={},worst[Count]={};
        for(int f=0;f<frames;f++)for(int j=0;j<Count;j++){
            int m=(j+f+trial)%Count,k=f*Count+j;
            float elapsed;
            check(cudaEventElapsedTime(&elapsed,markers[k],markers[k+1]));
            totals[m]+=elapsed;worst[m]=std::max(worst[m],double(elapsed));
            csv<<trial<<","<<(f+1)*4<<","<<policy[m]<<","<<elapsed<<"\n";
        }
        csv.flush();
        std::cout<<p.name<<" "<<trial;
        for(int m=0;m<Count;m++)std::cout<<" "<<policy[m]<<" "<<totals[m]<<" max "<<worst[m];
        std::cout<<"\n";
    }
    for(auto e:markers)check(cudaEventDestroy(e));
}
} // live

int main(int argc,char** argv)try{
    using namespace skyview;
    using namespace skyview::query;
    std::cout<<std::unitbuf;
    if(argc<2)throw std::runtime_error("usage: overhead_predict RESULTS [repetitions] [route]");
    int count=argc>2?std::stoi(argv[2]):3;
    out=argv[1];check(cudaSetDevice(0));load_scene();setup();
    live::drives[1]=driver;live::drives[2]=fresh(true);live::drives[3]=fresh(true);
    auto errors=gpu<U64>(Count);
    for(int route:{2,1,6}){
        if(argc>3 && route!=std::stoi(argv[3]))continue;
        auto p=prepare(route);
        live::run(p,count,errors);
    }
    discard(workspace);
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
