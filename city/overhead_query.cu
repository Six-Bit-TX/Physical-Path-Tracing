// Observation-driven reconstruction from paired road histories.
// A grain cannot transmit information back into the road pressure or striker.
// The full reference and every query use the same view-specific rasterizer.
#define PPT_QUERY
#define main overhead_driver
#include "overhead.cu"
#undef main
#include <array>

namespace skyview::query {
constexpr int pairs=maxD/2;
struct Box {int x,y,w,h;};
struct Frame {Box box; int begin,end;};
struct Plan {
    std::string name;
    std::vector<Frame> frames_;
    std::vector<int> ids;
    std::vector<int2> deadlines;
    int* roads;
    int2* cutoff;
};
struct Pass {
    Trial trial;
    U64* canvas;
    unsigned* rgb;
    int* clock;
};
enum Method {Full, Region, Deadline, Online, Count};
const char* labels[]={"full","region","deadline","online"};
constexpr int vw=363,vh=425;
Box camera(int route,int f){
    constexpr int cuts[][2]={{1216,392},{1216,2400},{700,1360},{1700,1440}};
    if(route==0)return {1216,392,vw,vh};
    if(route==1)return {1216,392+2008*f/(frames-1),vw,vh};
    if(route==2)return {1216,f>=2304 && f<2432?2400:392,vw,vh};
    if(route==3){auto p=cuts[(f/64)%4];return {p[0],p[1],vw,vh};}
    if(route==4)return {726,850,1452,1700};
    if(route==5)return {0,0,width,height};
    if(route==6){
        // A held-out continuous route with accelerations and direction changes.
        double u=double(f)/(frames-1);
        return {1216+int(245*std::sin(4*M_PI*u)),392+int(2008*(3*u*u-2*u*u*u)),vw,vh};
    }
    throw std::runtime_error("Bad camera index");
}
bool overlaps(Box b,Road r){
    int x=(r.x+3152)/2,y=(4864-r.y)/2;
    int ex=x+(r.flip?64:32),sy=y-(r.flip?32:64);
    return b.x<ex && b.x+b.w>x && b.y<y && b.y+b.h>sy;
}
Plan prepare(int route){
    auto start=Clock::now();
    Plan p;
    const char* paths[]={"waterfront","scan","reveal","cuts","quarter","city","turns"};
    p.name=paths[route];
    p.deadlines.resize(pairs);
    for(int f=0;f<frames;f++){
        Box b=camera(route,f);
        Frame index{b,int(p.ids.size()),0};
        for(int i=0;i<pairs;i++){
            if(!overlaps(b,lanes[i]))continue;
            p.ids.push_back(i);
            p.deadlines[i]=make_int2(4*(f+1),4*(f+1));
        }
        index.end=p.ids.size();
        if(index.begin==index.end)throw std::runtime_error("Empty camera path");
        p.frames_.push_back(index);
    }
    // x = last image obligation, y = last driver obligation. Each road
    // crossing costs one delay. Two sweeps solve the max-plus recurrence.
    for(int i=1;i<pairs;i++)p.deadlines[i].y=std::max(p.deadlines[i].y,p.deadlines[i-1].y-delay);
    for(int i=pairs-2;i>=0;i--)p.deadlines[i].y=std::max(p.deadlines[i].y,p.deadlines[i+1].y-delay);
    p.cutoff=gpu<int2>(pairs,p.deadlines.data());
    p.roads=gpu<int>(p.ids.size(),p.ids.data());
    check(cudaDeviceSynchronize());
    int visible=0,drivers=0;long long optical=0,pressure=0;
    for(auto d:p.deadlines){
        visible+=d.x>0;drivers+=d.y>0;optical+=d.x;pressure+=d.y;
    }
    std::cout<<p.name<<" camera plan "<<ms(start)<<" ms, "<<visible<<" visible, "<<drivers<<" drivers\n";
    std::ofstream path(out/("path_"+p.name+".csv"));
    path<<"tick,x,y,w,h,roads,unique_roads,driver_roads,grain_ticks,driver_ticks\n";
    int f=0;
    for(auto a:p.frames_){
        path<<4*(++f)<<","<<a.box.x<<","<<a.box.y<<","<<a.box.w<<","<<a.box.h<<","
            <<a.end-a.begin<<","<<visible<<","<<drivers<<","<<optical<<","<<pressure<<"\n";
    }
    return p;
}

// Mirror the paired road step, including strike ordering and all barriers.
// The no-grain suffix retains fracture energy and outgoing pressure.
template<bool omit>
__device__ void march(World a,const rail::Launch* source,int d,int begin,int end){
    for(int j=begin;j<end;j++){
        if(!threadIdx.x)drive_pair(a,j,source,d);
        __syncthreads();
        for(int i=d;i<d+2;i++)strike<omit>(a,j,i,i,a.s[i].y,a.s[i].v);
        __syncthreads();
        for(int i=d;i<d+2;i++)strike<omit>(a,j,i,i^1,128-a.s[i^1].y,-a.s[i^1].v);
        __syncthreads();
        if constexpr(!omit){
            for(int i=d;i<d+2;i++){
                if(__syncthreads_or(a.s[i].count[j&1])){
                    debris_district<0>(a,j,i);
                    __syncthreads();
                    debris_district<1>(a,j,i);
                    __syncthreads();
                    debris_district<2>(a,j,i);
                    __syncthreads();
                }
            }
        }
    }
}
template<bool region>
__global__ void planned(World a,const rail::Launch* src,int begin,int end,const int2* stop){
    int k=blockIdx.y;
    int2 cut=stop[k];
    int until=region?end:min(end,cut.y);
    if(begin>=until)return;
    int center=region?(cut.x?end:begin):max(begin,min(cut.x,end));
    march<false>(a,src,k*2,begin,center);
    march<true>(a,src,k*2,center,until);
}
__global__ void replay(World a,const rail::Launch* src,const int* ids,int* last,int now){
    int k=ids[blockIdx.y];
    int start=last[k];
    __syncthreads();
    march<false>(a,src,k*2,start,now);
    if(!threadIdx.x)last[k]=now;
}
// Projection stays in world coordinates. A cropped consumer reads only
// its own requested rectangle. Sleeping hits accumulate once, on demand.
__global__ void sprites(World a,Image b,U64* canvas,const int* ids){
    int d=ids[blockIdx.x/2]*2+int(blockIdx.x&1);
    int base=a.bin[d*bins],n=a.s[d].count[0];
    for(int j=threadIdx.x;j<n;j+=blockDim.x){
        int id=a.ready[0][base+j];
        auto pos=global_pos(b.road[d/2],d,a.pos[id]);
        Ray h=project(pos,id,b.color[id]|0x2000000u);
        if(h.px>=0)atomicMax(canvas+h.px,h.key);
    }
    if(threadIdx.x>=64)return;
    float3 p=global_pos(b.road[d/2],d,{32.f,a.s[d].y,cz});
    int u=int((p.x+3152.f)*.5f)+(threadIdx.x&7)-4;
    int v=int((4864.f-p.y)*.5f)+(threadIdx.x>>3)-4;
    float x=(-3152+2*u+1)-p.x,y=(4864-2*v-1)-p.y;
    float q=R*R-x*x-y*y;
    if(q<=0 || unsigned(u)>=width || unsigned(v)>=height)return;
    float z=sqrtf(q);
    atomicMax(canvas+v*width+u,hit(p.z+z,shade_ball(d&1,x,y,z)));
}
__global__ void copyrect(const U64* src,U64* dst,Box b){
    int x=threadIdx.x+blockIdx.x*blockDim.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x<b.w && y<b.h){
        int i=(y+b.y)*width+x+b.x;dst[i]=src[i];
    }
}
__global__ void packrect(U64* canvas,unsigned* dst,Box b){
    int x=threadIdx.x+blockIdx.x*blockDim.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x<b.w && y<b.h)dst[y*b.w+x]=unsigned(canvas[(y+b.y)*width+x+b.x])&rgbMask;
}
__global__ void validate(const U64* gold,const U64* test,Box b,U64* mismatch){
    int x=threadIdx.x+blockIdx.x*blockDim.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x<b.w && y<b.h){
        int i=(y+b.y)*width+x+b.x;
        if(gold[i]!=test[i])atomicAdd(mismatch,1ull);
    }
}
__global__ void structural(World a,Image b,U64* canvas,const int* starts,const int* ids){
    int d=ids[blockIdx.x];
    for(int i=starts[d]+threadIdx.x;i<starts[d+1];i+=blockDim.x){
        Ray h=b.original[i];
        if(!a.free[h.site])atomicMax(canvas+h.px,h.key);
    }
}
int* starts;
Trial driver;
Pass jobs[Count];
void setup(){
    setup_camera();
    auto hits=copyback(view.original,nrays);
    auto key=[](Ray a){return districts[a.site]/2;};
    std::sort(hits.begin(),hits.end(),[&](Ray a,Ray b){return key(a)<key(b);});
    std::vector<int> from(pairs+1);
    for(Ray r:hits)from[key(r)+1]++;
    std::partial_sum(from.begin(),from.end(),from.begin());
    check(cudaMemcpy(view.original,hits.data(),nrays*sizeof(Ray),cudaMemcpyHostToDevice));
    starts=gpu<int>(from.size(),from.data());
    jobs[0]={{w,view.settled},view.live,view.rgb,nullptr};
    for(int m=1;m<Count;m++)
        jobs[m]={fresh(false),gpu<U64>(pixels),gpu<unsigned>(pixels),gpu<int>(pairs)};
    driver=fresh(true);
}
void reset_jobs(){
    w=driver.world;clear(2,maxD);
    driver.world=w;
    for(int m=0;m<Count;m++){
        auto& j=jobs[m];w=j.trial.world;view.settled=j.trial.settled;
        camera_reset(1);
        if(m==Online)w.history=driver.world.wave;
        if(j.clock)check(cudaMemset(j.clock,0,pairs*sizeof(int)));
        j.trial.world=w;
    }
    check(cudaDeviceSynchronize());
}
void render_requested(const Plan& plan,int m,int f){
    const auto& job=jobs[m];
    Frame a=plan.frames_[f];Box b=a.box;
    const int* ids=plan.roads+a.begin;int n=a.end-a.begin;
    dim3 shape(32,8),grid((b.w+31)/32,(b.h+7)/8);
    grains<true><<<maxD,128>>>(w,view,view.settled);
    copyrect<<<grid,shape>>>(view.settled,job.canvas,b);
    structural<<<n,128>>>(w,view,job.canvas,starts,ids);
    sprites<<<2*n,128>>>(w,view,job.canvas,ids);
    packrect<<<grid,shape>>>(job.canvas,job.rgb,b);
}
void execute(const Plan& plan,int m,int f,bool checkAll=false){
    auto& job=jobs[m];
    Frame a=plan.frames_[f];
    const int* ids=plan.roads+a.begin;int n=a.end-a.begin;
    int t=4*f;
    w=job.trial.world;view.settled=job.trial.settled;
    dim3 grid(1,pairs);
    if(m==Full)advance_batch(1,t,t+4);
    if(m==Region)planned<true><<<grid,256>>>(w,shots,t,t+4,plan.cutoff);
    if(m==Deadline)planned<false><<<grid,256>>>(w,shots,t,t+4,plan.cutoff);
    if(m==Online){
        // The online solver gets today's footprint only. Cheap drivers
        // publish their waves before any consumer can catch up on replay.
        roads<true,false><<<grid,256>>>(driver.world,shots,1,t,t+4,ticks,nullptr);
        replay<<<dim3(1,n),256>>>(w,shots,ids,job.clock,t+4);
    }
    if(checkAll && m==Full){
        draw_image(false,job.canvas);
        return;
    }
    render_requested(plan,m,f);
}
void verify_view(const Plan& plan,U64* diff){
    reset_jobs();
    check(cudaMemset(diff,0,Count*sizeof(U64)));
    long long rays=0;
    for(int f=0;f<frames;f++){
        Box b=plan.frames_[f].box;
        execute(plan,Full,f,true);
        rays+=b.w*b.h;
        for(int m=1;m<Count;m++){
            execute(plan,m,f);
            validate<<<dim3((b.w+31)/32,(b.h+7)/8),dim3(32,8)>>>(jobs[0].canvas,jobs[m].canvas,b,diff+m);
        }
    }
    auto errors=copyback(diff,Count);
    std::ofstream file(out/("check_"+plan.name+".txt"));
    for(int m=1;m<Count;m++){
        std::cout<<plan.name<<" "<<labels[m]<<" "<<errors[m]<<" / "<<rays<<" different keys\n";
        file<<labels[m]<<" mismatches "<<errors[m]<<" rays "<<rays<<"\n";
        if(errors[m])throw std::runtime_error("Viewport disagrees with uncropped full simulation");
    }
}

void measure(const Plan& p,int runs,bool latency){
    constexpr int chunk=16;
    std::ofstream record(out/((latency?"latency_":"timings_")+p.name+".csv"));
    record<<std::setprecision(10)<<"trial,method,first_tick,last_tick,ms\n";
    int batch=latency?1:chunk;
    int segments=frames/batch;
    std::vector<cudaEvent_t> marks(Count*segments+1);
    for(auto& e:marks)check(cudaEventCreate(&e));
    for(int trial=-1;trial<runs;trial++){
        reset_jobs();
        int total=trial<0?64/batch:segments;
        check(cudaEventRecord(marks[0]));
        for(int i=0;i<total;i++){
            for(int j=0;j<Count;j++){
                int m=(i+trial+j+Count)%Count;
                for(int k=0;k<batch;k++)execute(p,m,i*batch+k);
                check(cudaEventRecord(marks[i*Count+j+1]));
            }
        }
        check(cudaDeviceSynchronize());
        double elapsed[Count]={};
        for(int i=0;i<total;i++)for(int j=0;j<Count;j++){
            int m=(i+trial+j+Count)%Count;
            float value;
            check(cudaEventElapsedTime(&value,marks[i*Count+j],marks[i*Count+j+1]));
            record<<trial<<","<<labels[m]<<","<<i*batch*4<<","<<(i+1)*batch*4<<","<<value<<"\n";
            elapsed[m]+=value;
        }
        record.flush();
        std::cout<<p.name<<" "<<trial<<" full "<<elapsed[Full]<<" region "<<elapsed[Region]<<" deadline "<<elapsed[Deadline]<<" online "<<elapsed[Online]<<" ms\n";
    }
    for(auto e:marks)check(cudaEventDestroy(e));
}
} // skyview::query

#ifndef OVERHEAD_EXTRA
int main(int argc,char** argv)try{
    using namespace skyview;
    using namespace skyview::query;
    std::cout<<std::unitbuf;
    if(argc<3)throw std::runtime_error("usage: overhead_query RESULTS check|time|latency [repeats] [first] [exclusive end]");
    std::string cmd=argv[2];out=argv[1];
    int repeats=argc>3?std::stoi(argv[3]):4;
    int first=argc>4?std::stoi(argv[4]):0,last=argc>5?std::stoi(argv[5]):6;
    check(cudaSetDevice(0));
    load_scene();setup();
    auto diff=gpu<U64>(Count);
    for(int i=first;i<last;i++){
        auto plan=prepare(i);
        if(cmd=="check")verify_view(plan,diff);
        else if(cmd=="time" || cmd=="latency")measure(plan,repeats,cmd=="latency");
        else throw std::runtime_error("Invalid action");
    }
    discard(workspace);
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
#endif
