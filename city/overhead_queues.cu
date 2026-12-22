// Two ordered queues instead of a branch in the granular solver. At a
// full-frame demand, dispatch exactly the unmodified full schedule.
#define OVERHEAD_EXTRA
#define PPT_QUEUES
#include "overhead_query.cu"

namespace skyview::query::queues {
struct Batch {int start,split,end;};
struct Schedule {
    std::vector<Batch> work;
    int *ids{};
};
Schedule split(const Plan &p,bool regional){
    std::vector<int> ids;
    Schedule s;
    for(int t=0;t<ticks;t+=4){
        Batch b{int(ids.size()),0,0};
        for(int i=0;i<pairs;i++)
            if(p.deadlines[i].x>(regional?0:t))ids.push_back(i);
        b.split=ids.size();
        for(int i=0;i<pairs;i++){
            auto v=p.deadlines[i];
            if(regional?!v.x:(v.x<=t && v.y>t))ids.push_back(i);
        }
        b.end=ids.size();
        s.work.push_back(b);
    }
    s.ids=gpu<int>(ids.size(),ids.data());
    return s;
}
void update(const Plan& p,int m,const Schedule& s,int f,bool reference){
    auto& job=jobs[m];
    w=job.trial.world;view.settled=job.trial.settled;
    int t=f*4;
    Batch b=m==Full?Batch{0,pairs,pairs}:s.work[f];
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
    if(!m && reference)draw_image(false,job.canvas);
    else render_requested(p,m,f);
}
void run(const Plan& p,int repeats,U64* errors){
    auto start=Clock::now();
    Schedule schedules[3]={{},split(p,true),split(p,false)};
    check(cudaDeviceSynchronize());
    std::cout<<p.name<<" queue build "<<ms(start)<<" ms\n";
    std::ofstream csv(out/("queues_"+p.name+".csv"));
    csv<<"trial,method,ms\n"<<std::setprecision(10);
    constexpr int block=16;
    std::vector<cudaEvent_t> marks(1+frames/block*3);
    for(auto& mark:marks)check(cudaEventCreate(&mark));
    for(int trial=-1;trial<repeats;trial++){
        reset_jobs();
        check(cudaMemset(errors,0,3*sizeof(U64)));
        check(cudaEventRecord(marks[0]));
        bool verify=trial<0;
        for(int i=0;i<frames/block;i++){
            if(verify){
                for(int j=0;j<block;j++){
                    int f=i*block+j;
                    Box b=p.frames_[f].box;
                    update(p,0,schedules[0],f,true);
                    for(int m=1;m<3;m++){
                        update(p,m,schedules[m],f,true);
                        validate<<<dim3((b.w+31)/32,(b.h+7)/8),dim3(32,8)>>>(jobs[0].canvas,jobs[m].canvas,b,errors+m);
                    }
                }
            }else for(int j=0;j<3;j++){
                int m=(i+j+trial)%3;
                for(int f=i*block;f<(i+1)*block;f++)update(p,m,schedules[m],f,false);
                check(cudaEventRecord(marks[1+3*i+j]));
            }
        }
        check(cudaDeviceSynchronize());
        if(verify){
            auto count=copyback(errors,3);
            std::ofstream file(out/("queues_"+p.name+".txt"));
            for(int m=1;m<3;m++){
                file<<labels[m]<<" mismatches "<<count[m]<<"\n";
                if(count[m])throw std::runtime_error("Incorrect observation");
            }
            continue;
        }
        double totals[3]={};
        for(int i=0;i<frames/block;i++)for(int j=0;j<3;j++){
            float dt;
            check(cudaEventElapsedTime(&dt,marks[3*i+j],marks[3*i+j+1]));
            totals[(i+j+trial)%3]+=dt;
        }
        for(int m=0;m<3;m++)csv<<trial<<","<<labels[m]<<","<<totals[m]<<"\n";
        csv.flush();
        std::cout<<p.name<<" "<<trial<<" full "<<totals[0]<<" region "<<totals[1]<<" PPT "<<totals[2]<<" ms\n";
    }
    for(auto e:marks)check(cudaEventDestroy(e));
}
}
#ifndef CAUSAL_MOVIE
int main(int argc,char**argv)try{
    using namespace skyview;
    using namespace skyview::query;
    if(argc<2)throw std::runtime_error("usage: overhead_queues RESULTS [repetitions] [route]");
    std::cout<<std::unitbuf;
    out=argv[1];check(cudaSetDevice(0));load_scene();setup();
    auto diff=gpu<U64>(Count);
    for(int i=0;i<6;i++){
        if(argc>3 && std::stoi(argv[3])!=i)continue;
        auto p=prepare(i);
        queues::run(p,argc>2?std::stoi(argv[2]):4,diff);
    }
    discard(workspace);
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
#endif
