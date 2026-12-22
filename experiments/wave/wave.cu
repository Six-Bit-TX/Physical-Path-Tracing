// Lag-one online wave for the delayed contact solver.
// The original simulation, projection and forward control are compiled unchanged.
#define main original_contact_entry
#include "../contact/contact.cu"
#undef main

enum Schedule { FWD=0, DEADLINE=1, WAVE=2 };
constexpr const char* schedName[]={"F","L","W"};
struct Prefixes {
    int n;
    bool coupled;
    vector<int> end;
    int last=-1;
    explicit Prefixes(Spec s):n(s.n),coupled(s.coupling),end(s.n,0){}
    int width(int v)const{return coupled ? min(v,n) : 1;}
    void close_segment(int v){
        if(last<0)return;
        for(int d=0;d<width(v);d++){
            int j=(last+d)%n;
            end[j]=max(end[j],v-d);
        }
    }
    // All epochs up to the previous target are available. A cut can cause a gap.
    int begin(int target,int r){
        if(target==last)return r;
        close_segment(r-1);
        last=target;
        return end[target]+1;
    }
    long long commits(int r,int rows){
        close_segment(r);
        return accumulate(end.begin(),end.end(),0LL)*rows;
    }
};
#ifndef CPU_ONLY
__global__ void raiseWave(Buffers b, Spec s, int root,int v,int width,int r){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=width*s.rows)return;
    int d=idx/s.rows, stride=s.n*s.rows, t=v-d;
    int i=idx+root*s.rows;
    if(i>=stride)i-=stride;
    if(b.cursor[i]>=t)return;
    int source=i+s.rows;
    if(source>=stride)source-=stride;
    int bit=(!s.coupling||t<=2)?0:b.signal[(t-3)*stride+source];
    Box q=b.states[i];
    evolve(q,t,s,bit);
    b.states[i]=q;
    b.signal[(t-1)*stride+i]=portBit(q);
    b.cursor[i]=t;
    if(v==r&&d==0)b.out[idx]=observed(q,i,r,s);
}

Trial run(Spec s,Schedule mode){
    Trial z;
    require(s.view==0 || s.view==1,"single district observation required");
    int size=s.rows*s.n;
    z.states.resize(s.rows*s.R);
    z.frames.resize(W*H*s.R);
    z.time.reserve(s.R);
    cudaEvent_t a,b,c;
    CU(cudaEventCreate(&a));CU(cudaEventCreate(&b));CU(cudaEventCreate(&c));
    auto start=Clock::now();
    Prefixes ranges(s);
    Buffers p{};
    auto alloc=[&](auto** ptr,size_t n){
        size_t bytes=n*sizeof(**ptr);
        CU(cudaMalloc(ptr,bytes));z.device+=bytes;
    };
    alloc(&p.states,size);alloc(&p.out,s.rows);alloc(&p.signal,size*s.R);
    alloc(&p.image,W*H);
    if(mode==WAVE){alloc(&p.cursor,size);CU(cudaMemset(p.cursor,0,size*sizeof(int)));}
    init<<<(size+127)/128,128>>>(p,s);
    CU(cudaDeviceSynchronize());
    z.setup=since(start);
    for(int r=1;r<=s.R;++r){
        auto tick=Clock::now();
        CU(cudaEventRecord(a));
        if(mode==WAVE){
            int root=camera(r,s);
            int first=ranges.begin(root,r);
            for(int v=first;v<=r;v++){
                int width=ranges.width(v);
                raiseWave<<<(width*s.rows+127)/128,128>>>(p,s,root,v,width,r);
            }
        }else{
            int cols=s.n;
            if(mode==DEADLINE&&!s.view)cols=s.coupling?min(s.n,1+(s.R-r)/2):1;
            forward<<<(cols*s.rows+127)/128,128>>>(p,s,r,cols,mode==DEADLINE?LAST:FULL);
            z.c.updates+=cols*s.rows;
        }
        CU(cudaEventRecord(b));
        draw<<<(W*H+127)/128,128>>>(p,s,r);
        CU(cudaEventRecord(c));
        auto xfer=Clock::now();
        CU(cudaMemcpy(z.states.data()+(r-1)*s.rows,p.out,s.rows*sizeof(Box),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(z.frames.data()+(r-1)*W*H,p.image,W*H*sizeof(unsigned),cudaMemcpyDeviceToHost));
        z.transfers+=since(xfer);
        float phy,render;
        CU(cudaEventElapsedTime(&phy,a,b));CU(cudaEventElapsedTime(&render,b,c));
        z.physics+=phy;z.render+=render;
        z.time.push_back(since(tick));
    }
    if(mode==WAVE)z.c.updates=ranges.commits(s.R,s.rows);
    z.total=since(start);
    if(mode==WAVE){
        // Download the operational cursors independently, after timing.
        vector<int> cursors(size);
        CU(cudaMemcpy(cursors.data(),p.cursor,size*sizeof(int),cudaMemcpyDeviceToHost));
        for(int i=0;i<size;i++)require(cursors[i]==ranges.end[i/s.rows],"device prefix lost");
        CU(cudaFree(p.cursor));
    }
    for(void* ptr:array<void*,4>{p.states,p.out,p.signal,p.image}) CU(cudaFree(ptr));
    CU(cudaEventDestroy(a));CU(cudaEventDestroy(b));CU(cudaEventDestroy(c));
    struct rusage u; getrusage(RUSAGE_SELF,&u);z.rss=u.ru_maxrss;
    return z;
}

int testGpu(int idx,const string& folder){
    require(idx>=0&&idx<6,"case index must be 0 to 5");
    int cut=idx/3;
    Spec s{1024,64,640,idx%3,cut,cut?7919:17,0};
    mt19937 rng(707+idx);
    for(auto m:{FWD,DEADLINE,WAVE})run({16,64,16,s.coupling,s.view,421,0},m);
    string stem=folder+"/case"+to_string(idx);
    ofstream summary(stem+".csv"),latency(stem+"_frames.csv");
    require(summary&&latency,"cannot open output files");
    summary.precision(10);latency.precision(10);
    summary<<"case,view,seed,coupling,rep,order,schedule,commits,total_ms,setup_ms,physics_ms,render_ms,wait_copy_ms,p50_ms,p95_ms,p99_ms,worst_ms,cut_ms,return_ms,late,device_bytes,rss_kib,state_errors,pixel_errors\n";
    latency<<"case,rep,schedule,epoch,wall_ms\n";
    for(int rep=0;rep<10;rep++){
        vector<Schedule> seq={FWD,DEADLINE,WAVE};shuffle(seq.begin(),seq.end(),rng);
        array<Trial,3> results;
        for(auto m:seq)results[m]=run(s,m);
        // Solve reference only AFTER the three runs. No device memory is shared.
        auto ref=measure(s,FULL);
        for(int rank=0;rank<3;rank++){
            auto m=seq[rank];Trial& z=results[m];
            size_t wrong=different(z.states,ref.states),bad=different(z.frames,ref.frames);
            for(int j=0;j<s.R;++j)latency<<idx<<","<<rep<<","<<schedName[m]<<","<<j+1<<","<<z.time[j]<<"\n";
            double cutMs=z.time[480],backMs=z.time[560];
            sort(z.time.begin(),z.time.end());
            auto pct=[&](int p){return z.time[(s.R*p+99)/100-1];};
            int missed=count_if(z.time.begin(),z.time.end(),[](double x){return x>1000./30;});
            summary<<idx<<","<<cut<<","<<s.seed<<","<<s.coupling<<","<<rep<<","<<rank<<","<<schedName[m]<<","<<z.c.updates<<","<<z.total<<","<<z.setup<<","<<z.physics<<","<<z.render<<","<<z.transfers<<","<<pct(50)<<","<<pct(95)<<","<<pct(99)<<","<<pct(100)<<","<<cutMs<<","<<backMs<<","<<missed<<","<<z.device<<","<<z.rss<<","<<wrong<<","<<bad<<endl;
            require(!wrong&&!bad,"observation mismatch");
        }
    }
    return 0;
}
#endif
int cpuTest();
int main(int argc,char** argv){
    try{
        if(argc==1)return cpuTest();
#ifndef CPU_ONLY
        if(argc==3)return testGpu(atoi(argv[1]),argv[2]);
#endif
        throw runtime_error("usage: wave CASE OUTDIR");
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
#include "offline.hpp"
