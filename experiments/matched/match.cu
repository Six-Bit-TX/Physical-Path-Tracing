// Program for the matched finite-horizon recording study.
// Includes the exact baseline implementation, with its CLI disabled.
// The only intercepted allocation calls count requested logical bytes.
#include <cuda_runtime.h>
#include <sys/resource.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <memory>
namespace footprint {
static std::map<void*,size_t> allocation;
static size_t live=0,peak=0;
template<class T> cudaError_t reserve(T** p,size_t n){
    cudaError_t err = cudaMalloc(p,n);
    if(err==cudaSuccess){allocation[*p]=n;live+=n;peak=std::max(peak,live);}
    return err;
}
cudaError_t release(void* p){
    cudaError_t err=cudaFree(p);
    if(err==cudaSuccess){live-=allocation[p];allocation.erase(p);}
    return err;
}
long rss(){
    rusage u{};
    if(getrusage(RUSAGE_SELF,&u))throw std::runtime_error("getrusage");
    return u.ru_maxrss*1024;
}
}
#define cudaMalloc footprint::reserve
#define cudaFree footprint::release
#define CAUSAL_MOVIE
#include "overhead_queues.cu"
#undef cudaMalloc
#undef cudaFree

namespace skyview::query::matched {
using queues::Batch;
using queues::Schedule;
enum Rule {F,Rg,L,H,P,Variants};
constexpr const char* ids[]={"F","R","L","H","P"};
struct Case {const char* tag;int route,end,seed;};
constexpr Case tests[] = {
   {"shore1024",0,1024,13},{"shore4096",0,4096,13},{"shore",0,10240,13},
   {"scan",1,10240,13},{"heldout",7,10240,731},{"map",5,10240,13}};
Box shot(Case c,int f){
    if(c.route!=7) return camera(c.route,f);
    double u=double(f)/(c.end/4-1);
    return {1216+int(std::round(160*std::cos(2*M_PI*u))),
            2400-int(std::round(2008*u)),vw,vh};
}
struct Recording {
    Plan p{};
    Schedule queue{};
    double camera_ms=0,queue_ms=0;
    int epochs=0,views=0;
    long long detail=0,drivers=0;
};
// Pass input poses to every method. Scan consecutive equal boxes once,
// using the final tick of the run for the last-use calculation.
void compile(Recording& a,Rule rule,Case c){
    auto begin=Clock::now();
    auto& p=a.p;
    int count=c.end/4;
    p.frames_.reserve(count);
    p.deadlines.resize(pairs);
    std::vector<Box> poses(count);
    for(int f=0;f<count;f++)poses[f]=shot(c,f);
    for(int f=0;f<count;){
        Box b=poses[f];
        int end=f+1;
        while(end<count){
            Box t=poses[end];
            if(b.x!=t.x || b.y!=t.y || b.w!=t.w || b.h!=t.h)break;
            end++;
        }
        Frame frame{b,int(p.ids.size()),0};
        for(int i=0;i<pairs;i++)if(overlaps(b,lanes[i])){
            p.ids.push_back(i);
            if(rule!=F)p.deadlines[i]=make_int2(4*end,4*end);
        }
        frame.end=p.ids.size();
        if(frame.end==frame.begin)throw std::runtime_error("no visible streets");
        p.frames_.insert(p.frames_.end(),end-f,frame);
        a.views++;
        f=end;
    }
    p.roads=gpu<int>(p.ids.size(),p.ids.data());
    check(cudaDeviceSynchronize());
    a.camera_ms=ms(begin);
    begin=Clock::now();
    if(rule==F){
        a.detail=a.drivers=static_cast<long long>(pairs)*c.end;
        return;
    }
    auto& d=p.deadlines;
    if(rule==H || rule==P){
        for(int i=1;i<pairs;i++)d[i].y=std::max(d[i].y,d[i-1].y-delay);
        for(int i=pairs-2;i>=0;i--)d[i].y=std::max(d[i].y,d[i+1].y-delay);
    }
    for(int i=0;i<pairs;i++){
        if(rule==Rg)d[i].x=d[i].x>0?c.end:0;
        if(rule==Rg || rule==L)d[i].y=c.end;
        else if(rule==H)d[i].y=d[i].y>0?c.end:0;
        if(d[i].y<d[i].x)throw std::runtime_error("driver expires before detail");
        a.detail+=d[i].x;
        a.drivers+=d[i].y;
    }
    // Reuse queues until the first upcoming deadline. All deadlines are
    // multiples of four because demand and delay are both grid-aligned.
    std::vector<int> lane_ids;
    auto& s=a.queue;
    s.work.reserve(count);
    for(int t=0;t<c.end;){
        int next=c.end;
        Batch b{int(lane_ids.size()),0,0};
        for(int i=0;i<pairs;i++)if(d[i].x>t){
            lane_ids.push_back(i);
            next=std::min(next,d[i].x);
        }
        b.split=lane_ids.size();
        for(int i=0;i<pairs;i++)if(d[i].x<=t && d[i].y>t){
            lane_ids.push_back(i);
            next=std::min(next,d[i].y);
        }
        b.end=lane_ids.size();
        if(next<=t || next%4 || b.end==b.start)throw std::runtime_error("invalid queue");
        s.work.insert(s.work.end(),(next-t)/4,b);
        a.epochs++;
        t=next;
    }
    s.ids=gpu<int>(lane_ids.size(),lane_ids.data());
    check(cudaDeviceSynchronize());
    a.queue_ms=ms(begin);
}
// Shared preprocessing for one timed world, or six isolated worlds
// for the untimed uncropped validation run.
void common(){
    load_scene();
    setup_camera();
    auto hits=copyback(view.original,nrays);
    auto key=[](Ray a){return districts[a.site]/2;};
    std::sort(hits.begin(),hits.end(),[&](Ray a,Ray b){return key(a)<key(b);});
    std::vector<int> from(pairs+1);
    for(Ray r:hits)from[key(r)+1]++;
    std::partial_sum(from.begin(),from.end(),from.begin());
    check(cudaMemcpy(view.original,hits.data(),nrays*sizeof(Ray),cudaMemcpyHostToDevice));
    starts=gpu<int>(from.size(),from.data());
    check(cudaDeviceSynchronize());
}
Pass first(){return {{w,view.settled},view.live,view.rgb,nullptr};}
Pass another(){return {fresh(false),gpu<U64>(pixels),gpu<unsigned>(pixels),nullptr};}
void restart(Pass& job,int seed){
    w=job.trial.world;
    view.settled=job.trial.settled;
    camera_reset(1);
    for(int d=0;d<maxD;d++)host[d].v=5.f+.001f*(mix(d+seed)%6001);
    check(cudaMemcpy(w.s,host,maxD*sizeof(State),cudaMemcpyHostToDevice));
    check(cudaMemset(w.wave,0,ticks*maxD*sizeof(int)));
    check(cudaDeviceSynchronize());
    w.history=nullptr;
    w.laneOrder=nullptr;
    job.trial.world=w;
}
// Optional markers separate road-kernel time from the renderer in timing
// runs. No GPU synchronizations are inserted between the two parts.
void issue(const Recording& a,Rule rule,const Pass& j,int f,
           bool uncropped=false,cudaEvent_t road_done=nullptr){
    w=j.trial.world;
    view.settled=j.trial.settled;
    int t=f*4;
    auto& s=a.queue;
    Batch b=rule==F?Batch{0,pairs,pairs}:s.work[f];
    if(b.split-b.start==pairs){
        advance_batch(1,t,t+4);
    }else{
        if(b.split>b.start){
            w.laneOrder=s.ids+b.start;
            roads<false,false><<<dim3(1,b.split-b.start),256>>>(w,shots,1,t,t+4,ticks,nullptr);
        }
        if(b.end>b.split){
            w.laneOrder=s.ids+b.split;
            roads<true,false><<<dim3(1,b.end-b.split),256>>>(w,shots,1,t,t+4,ticks,nullptr);
        }
    }
    if(road_done)check(cudaEventRecord(road_done));
    if(uncropped)draw_image(false,j.canvas);
    else {
        jobs[0]=j;
        render_requested(a.p,0,f);
    }
}
__global__ void same_state(const State* ref,const State* test,const int* visible,int len,U64* mismatch){
    int k=blockDim.x*blockIdx.x+threadIdx.x;
    if(k>=2*len)return;
    int d=2*visible[k/2]+k%2;
    auto a=ref[d],b=test[d];
    if(__float_as_uint(a.y)!=__float_as_uint(b.y) ||
       __float_as_uint(a.v)!=__float_as_uint(b.v) ||
       __float_as_uint(a.angle)!=__float_as_uint(b.angle) ||
       __float_as_uint(a.previous)!=__float_as_uint(b.previous) ||
       a.loss!=b.loss || a.broken!=b.broken || a.grain!=b.grain ||
       a.arrivals!=b.arrivals || a.contact!=b.contact || a.direct!=b.direct ||
       a.count[0]!=b.count[0] || a.count[1]!=b.count[1] || a.first!=b.first)
           atomicAdd(mismatch,1ull);
}
__global__ void compare_packed(const U64* canvas,const unsigned* rgb,Box b,U64* mismatch){
    int x=threadIdx.x+blockIdx.x*blockDim.x,y=threadIdx.y+blockIdx.y*blockDim.y;
    if(x<b.w && y<b.h && (unsigned(canvas[(y+b.y)*width+x+b.x])&rgbMask)!=rgb[y*b.w+x])
        atomicAdd(mismatch,1ull);
}
void validate_all(Case c,const fs::path& dir){
    std::ofstream file(dir/(std::string(c.tag)+"_check.csv"));
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file<<"path,rule,ticks,seed,keys,states,key_errors,rgb_errors,state_errors,detail,drivers,epochs,views\n";
    auto gold=first();
    std::array<Pass,Variants> tests_;
    std::array<Recording,Variants> jobs_;
    for(int m=0;m<Variants;m++){
        tests_[m]=another();
        compile(jobs_[m],Rule(m),c);
        restart(tests_[m],c.seed);
    }
    restart(gold,c.seed);
    auto mismatch=gpu<U64>(3*Variants);
    check(cudaMemset(mismatch,0,3*Variants*sizeof(U64)));
    U64 rays=0,states=0;
    for(int f=0;f<c.end/4;f++){
        issue(jobs_[F],F,gold,f,true);
        auto frame=jobs_[F].p.frames_[f];Box b=frame.box;
        rays+=b.w*b.h;
        int n=frame.end-frame.begin;
        states+=2*n;
        dim3 blocks((b.w+31)/32,(b.h+7)/8);
        for(int m=0;m<Variants;m++){
            auto j=tests_[m];
            issue(jobs_[m],Rule(m),j,f);
            validate<<<blocks,dim3(32,8)>>>(gold.canvas,j.canvas,b,mismatch+3*m);
            compare_packed<<<blocks,dim3(32,8)>>>(gold.canvas,j.rgb,b,mismatch+3*m+1);
            same_state<<<(2*n+127)/128,128>>>(gold.trial.world.s,j.trial.world.s,
                jobs_[F].p.roads+frame.begin,n,mismatch+3*m+2);
        }
    }
    auto e=copyback(mismatch,3*Variants);
    for(int m=0;m<Variants;m++){
        auto& a=jobs_[m];
        file<<c.tag<<","<<ids[m]<<","<<c.end<<","<<c.seed<<","<<rays<<","<<states<<","
            <<e[3*m]<<","<<e[3*m+1]<<","<<e[3*m+2]<<","<<a.detail<<","<<a.drivers<<","
            <<a.epochs<<","<<a.views<<"\n";
    }
    file.close();
    if(std::any_of(e.begin(),e.end(),[](U64 n){return n!=0;}))
        throw std::runtime_error("an observation diverged from the uncropped reference");
    std::cout<<c.tag<<" 5 schedules matched "<<rays<<" keys, "<<states<<" states each\n";
}
struct Marks {cudaEvent_t start,step,draw;};
double delta(cudaEvent_t a,cudaEvent_t b){
    float value=0;
    check(cudaEventElapsedTime(&value,a,b));
    return value;
}
void measure(Case c,const fs::path& dir,int from,int count,double preprocessing){
    std::string prefix=std::string(c.tag)+"_"+std::to_string(from);
    std::ofstream runlog(dir/(prefix+"_timings.csv")),frameslog(dir/(prefix+"_frames.csv"));
    runlog.exceptions(std::ios::failbit|std::ios::badbit);
    frameslog.exceptions(std::ios::failbit|std::ios::badbit);
    runlog<<"path,trial,order,rule,ticks,bytes_per_frame,preprocess_ms,resources_ms,camera_ms,queue_ms,reset_ms,"
        "step_cuda_ms,draw_cuda_ms,frames_wall_ms,total_ms,device_bytes,pinned_bytes,rss_bytes,detail,drivers,epochs,views\n"
        <<std::setprecision(12);
    frameslog<<"path,trial,rule,tick,step_cuda_ms,draw_cuda_ms,wall_ms\n"<<std::setprecision(9);
    auto init=Clock::now();
    Pass j=first();
    Box b=shot(c,0);
    size_t frame_bytes=size_t(b.w)*b.h*sizeof(unsigned);
    unsigned* pinned;
    check(cudaMallocHost(&pinned,frame_bytes));
    std::vector<Marks> marks(c.end/4);
    for(auto& s:marks)for(cudaEvent_t* e:{&s.start,&s.step,&s.draw})check(cudaEventCreate(e));
    std::vector<double> latency(c.end/4);
    double resources=ms(init);
    auto first_alloc=workspace.size();
    size_t base=footprint::live;
    for(int trial=from-1;trial<from+count;trial++){
        bool warmup=trial<from;
        for(int i=0;i<Variants;i++){
            int order=warmup?i:((trial%5)+(trial>=5?4-i:i))%Variants;
            Rule m=Rule(order);
            footprint::peak=footprint::live;
            auto begin=Clock::now();
            double prep,queue,reset_time,elapsed;
            int epochs,views;
            long long detail,drivers;
            int nf=warmup?std::min(128,c.end/4):c.end/4;
            {
                Recording a;
                compile(a,m,c);
                prep=a.camera_ms;queue=a.queue_ms;
                epochs=a.epochs;views=a.views;detail=a.detail;drivers=a.drivers;
                auto start=Clock::now();
                restart(j,c.seed);
                reset_time=ms(start);
                start=Clock::now();
                for(int f=0;f<nf;f++){
                    auto t0=Clock::now();auto s=marks[f];
                    check(cudaEventRecord(s.start));
                    issue(a,m,j,f,false,s.step);
                    check(cudaEventRecord(s.draw));
                    check(cudaMemcpy(pinned,j.rgb,frame_bytes,cudaMemcpyDeviceToHost));
                    latency[f]=ms(t0);
                }
                elapsed=ms(start);
                while(workspace.size()>first_alloc){
                    check(footprint::release(workspace.back()));
                    workspace.pop_back();
                }
            }
            double total=ms(begin);
            if(footprint::live!=base)throw std::runtime_error("leak in schedule");
            if(warmup)continue;
            double step=0,draw=0;
            for(int f=0;f<nf;f++){
                auto s=marks[f];
                double st=delta(s.start,s.step),dr=delta(s.step,s.draw);
                step+=st;draw+=dr;
                frameslog<<c.tag<<","<<trial<<","<<ids[m]<<","<<4*(f+1)<<","<<st<<","<<dr<<","<<latency[f]<<"\n";
            }
            runlog<<c.tag<<","<<trial<<","<<i<<","<<ids[m]<<","<<c.end<<","<<frame_bytes<<","
                  <<preprocessing<<","<<resources<<","<<prep<<","<<queue<<","<<reset_time<<","
                  <<step<<","<<draw<<","<<elapsed<<","<<total<<","<<footprint::peak<<","<<frame_bytes<<","
                  <<footprint::rss()<<","<<detail<<","<<drivers<<","<<epochs<<","<<views<<"\n";
            runlog.flush();frameslog.flush();
            std::cout<<c.tag<<" trial "<<trial<<" "<<ids[m]<<" "<<total<<" ms\n";
        }
    }
    for(auto& s:marks)for(auto e:{s.start,s.step,s.draw})check(cudaEventDestroy(e));
    check(cudaFreeHost(pinned));
}
} // namespace

int main(int argc,char** argv)try{
    using namespace skyview;
    using namespace skyview::query::matched;
    std::cout<<std::unitbuf;
    if(argc!=7)throw std::runtime_error("usage: match PROJECTION RESULTS check|time CASE FROM COUNT");
    out=argv[1];
    fs::path result=argv[2];
    fs::create_directories(result);
    std::string action=argv[3];
    int index=std::stoi(argv[4]),from=std::stoi(argv[5]),n=std::stoi(argv[6]);
    if(index<0||index>=int(std::size(tests))||from<0||n<1||n+from>10)
        throw std::runtime_error("invalid case/trial");
    auto start=Clock::now();
    check(cudaSetDevice(0));
    common();
    double overhead=ms(start);
    std::cout<<"Common preparation "<<overhead<<" ms, device storage "<<footprint::peak<<" B\n";
    if(action=="check")validate_all(tests[index],result);
    else if(action=="time")measure(tests[index],result,from,n,overhead);
    else throw std::runtime_error("unknown action");
    discard(workspace);
    return 0;
}catch(const std::exception& e){std::cerr<<"Failure "<<e.what()<<"\n";return 1;}
