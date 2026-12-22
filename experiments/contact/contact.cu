// Independent chamber loads with delayed, contact-triggered boundary reads.
// The CPU reference and CUDA schedules use exactly the same tick map.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>
#ifndef CPU_ONLY
#include <cuda_runtime.h>
#define HD __host__ __device__
#define CU(x) do {auto err=(x); if(err!=cudaSuccess) throw std::runtime_error(std::string(#x)+" "+cudaGetErrorString(err));}while(0)
#else
#define HD
#endif
using namespace std;
constexpr int K=16, W=320, H=180, A=0, B=1, C=2, F=3;
enum Mode{FULL,ACTIVE,REGION,LAST,PREFIX,DEMAND,MUTE,LOCKED};
const char* names[]={"full","active","region","last","prefix","demand","mute","locked"};
struct Ball{float x,y,u,v;};
struct Box{
    Ball p[4];
    unsigned order, hits, ports;
    int broken,fb,ba,scar,scarX;
};
struct Spec{int n,rows,R,coupling,view,seed,delay;};
struct Counts{unsigned long long updates,retry,reads,depth;};
HD unsigned mix(unsigned a){
    a^=a>>16; a*=0x7feb352du; a^=a>>15; a*=0x846ca68bu; return a^(a>>16);
}
HD Box initial(int id,Spec s){
    Box q{};
    // Seeded motion without a lookup table or dependence on world size.
    unsigned h=mix(id+unsigned(s.seed)*100003u);
    q.p[A]={412,64,-2,0}; q.p[B]={124,160,1,0};
    q.p[C]={180,304,0,-2}; q.p[F]={180,240,0,0};
    if(id) {
        q.p[A].x+=float(int(h%71)-35);
        q.p[A].v=(int((h>>9)%17)-8)*.125f;
        q.p[B].u+=float(int((h>>16)%13)-6)*.125f;
        q.p[B].v=(int((h>>23)%13)-6)*.125f;
        q.p[C].v-=float((h>>28)&7)*.125f;
        q.p[C].x+=int((h>>4)%15)-7;
    }
    return q;
}
HD bool portBit(const Box& q){return q.p[A].u<0;}
HD void logEvent(Box& q,int t,unsigned tag){
    q.order=(q.order^unsigned(t*32+tag))*16777619u; ++q.hits;
}
// The same epoch function is used by every mode. r starts at 1.
// An unavailable input suspends the transaction *before* any commit.
HD bool evolve(Box& q,int r,Spec s,int signal,bool locked=false){
    for(int j=1;j<=K;++j){
        int t=(r-1)*K+j;
        for(int i=0;i<4;++i){
            if((i==C&&t<=s.delay)||(i==F&&!q.broken))continue;
            auto& a=q.p[i]; a.x+=a.u; a.y+=a.v;
        }
        for(int i=0;i<3;++i)for(int k=i+1;k<4;++k){
            if((i==C||k==C)&&t<=s.delay)continue;
            if(locked && k==F)continue;
            Ball& a=q.p[i]; Ball& b=q.p[k];
            float x=b.x-a.x,y=b.y-a.y,rr=x*x+y*y;
            if(rr>256.f||rr==0)continue;
            float d=x*(b.u-a.u)+y*(b.v-a.v);
            if(d>=0.f)continue;
            if(k==F&&!q.broken)q.broken=t;
            if(k==F&&i==B&&!q.fb)q.fb=t;
            if(k==B&&i==A&&!q.ba)q.ba=t;
            logEvent(q,t,4*i+k);
            float g=d/rr;
            a.u+=g*x; a.v+=g*y; b.u-=g*x; b.v-=g*y;
        }
        for(int i=0;i<4;++i){
            Ball& a=q.p[i];
            for(int axis=0;axis<2;++axis){
                float &x=axis?a.y:a.x,&v=axis?a.v:a.u,&w=axis?a.u:a.v;
                float hi=axis?376.f:504.f;
                if(x>8.f&&x<hi)continue;
                bool lower=x<=8.f;
                if((lower&&v>=0)||(!lower&&v<=0))continue;
                bool motor=s.coupling==2||(s.coupling==1&&!axis&&lower);
                if(motor&&signal<0)return false;
                x=lower?8.f:hi; v=-v;
                if(motor){ ++q.ports; if(signal)w=-w; }
                if(i==A&&axis&&lower&&!q.scar){q.scar=t;q.scarX=int(a.x);}
                logEvent(q,t,16+4*i+2*axis+lower);
            }
        }
    }
    return true;
}
HD int camera(int r,Spec s){return s.view==1&&r>3*s.R/4&&r<=7*s.R/8?s.n/2:0;}
HD Box observed(Box q,int id,int r,Spec s){
    // The chase asks only for A in row zero through tick 64. No offscreen
    // state is passed to the renderer or to the validation stream here.
    if(s.view!=2&&!id&&r<=4){Box z{}; z.p[A]=q.p[A];return z;}
    return q;
}
HD unsigned pixel(const Box& b,int r,int x,int y){
    bool chase=r<=4,junction=r>=5&&r<=7;
    float scale=chase?.3f:(junction?.52f:(r<=12?.58f:2.2f));
    float cx=chase?b.p[A].x:(junction?220.f:(r<=12?180.f:256.f));
    float cy=chase?b.p[A].y:(junction?87.f:(r<=12?240.f:192.f));
    float u=cx+scale*(x-W/2),v=cy-scale*(y-H/2);
    unsigned c=u<0||v<0||u>=512||v>=384?0x132038:0x24384a;
    if(int(u+1024)%32==0||int(v+1024)%32==0)c=0x2d485c;
    if(b.broken&&fabsf(u-180)<9&&fabsf(v-240)<9)c=0x0a1018;
    if(b.scar&&fabsf(u-b.scarX)<12&&v<7&&v>=0)c=0xe64e25;
    for(int i=0;i<(chase?1:4);++i){
        float dx=u-b.p[i].x,dy=v-b.p[i].y;
        if(dx*dx+dy*dy<=64)c=i==A?0xff852e:i==B?0x48b9fa:i==C?0xdd6ba0:0xf3e4be;
    }
    return c;
}
#ifndef CPU_ONLY
struct Buffers{
    Box *states,*out;
    unsigned char *signal;
    int *cursor,*target;
    Counts *counts;
    unsigned *image;
};
__global__ void init(Buffers b,Spec s){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<s.n*s.rows)b.states[i]=initial(i,s);
}
__global__ void forward(Buffers b,Spec s,int r,int cols,Mode m){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=cols*s.rows)return;
    Box q=b.states[i];
    if(m==ACTIVE){
        bool live=false;
        for(int j=0;j<4;j++)live|=q.p[j].u!=0||q.p[j].v!=0;
        if(!live)return;
    }
    int src=(i+s.rows)%(s.n*s.rows);
    int bit=r<=2||!s.coupling||m==MUTE||(m==REGION&&src>=cols*s.rows)?0:b.signal[(r-3)*s.n*s.rows+src];
    evolve(q,r,s,bit,m==LOCKED);
    b.states[i]=q; b.signal[(r-1)*s.n*s.rows+i]=portBit(q);
    if(s.view==2||i/s.rows==camera(r,s)) b.out[s.view==2?i:i%s.rows]=observed(q,i,r,s);
}
__global__ void ask(Buffers b,Spec s,int r,Mode m){
    const int y=blockIdx.x; if(threadIdx.x!=0)return;
    if(y>=s.rows)return;
    Counts ctr=b.counts[y];
    const int start=camera(r,s),stride=s.rows*s.n;
    int stop=s.view==2?s.n:1;
    // One writer owns a whole cyclic row. Time decreases strictly on descent.
    for(int k=0;k<stop;++k){
        const int root=(start+k)%s.n;
        int i=root*s.rows+y;
        if(m==DEMAND&&s.view!=2&&!i&&r<=4){
            Box a{}; a.p[A]={412.f-2.f*(r*K),64,-2,0}; b.out[y]=a;
            continue;
        }
        b.target[i]=r;
        unsigned long long depth=0;
        for(;;){
            int done=b.cursor[i];
            if(done>=b.target[i]){
                if(!depth)break;
                i=i>=s.rows?i-s.rows:i+stride-s.rows; --depth; continue;
            }
            int e=done+1;
            int src=i+s.rows<stride?i+s.rows:i+s.rows-stride;
            bool missing=s.coupling&&e>2&&b.cursor[src]<e-2;
            int bit=!s.coupling||e<=2?0:missing?-1:b.signal[(e-3)*stride+src];
            Box temp=b.states[i];
            bool ok=!(m==PREFIX&&missing)&&evolve(temp,e,s,bit);
            if(!ok){
                if(m==DEMAND)++ctr.retry;
                b.target[src]=e-2; i=src; ++depth; ++ctr.reads;
                if(depth>ctr.depth)ctr.depth=depth;
                continue;
            }
            b.states[i]=temp; b.signal[(e-1)*stride+i]=portBit(temp);
            b.cursor[i]=e; ++ctr.updates;
        }
        b.out[s.view==2?i:y]=observed(b.states[i],i,r,s);
    }
    b.counts[y]=ctr;
}
__global__ void draw(Buffers b,Spec s,int r){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=W*H)return;
    int x=j%W,y=j/W;
    if(s.view!=2)b.image[j]=pixel(b.out[0],r,x,y);
    else{
        int side=1; while(side*side<s.n)side*=2;
        int idx=(y*side/H)*side+x*side/W;
        b.image[j]=idx>=s.n?0:pixel(b.out[idx*s.rows],99,(x*side)%W,(y*side)%H);
    }
}
#endif
void require(bool test,const char* msg){if(!test)throw runtime_error(msg);}
void fixture(){
    for(int d:{0,24,100}){
        Spec s={1,1,12,0,0,17,d};
        Box q=initial(0,s);
        unsigned long long rgb=0;
        for(int r=1;r<=12;++r){
            evolve(q,r,s,0);
            if(r==7){
                require(q.fb==(d?0:56)&&q.ba==(d?0:96),"intervention order");
                require(q.broken==(d==100?0:24+d),"release order");
            }
            for(int y=0;y<H;y++)for(int x=0;x<W;x++)rgb=(rgb^pixel(q,r,x,y))*1099511628211ull;
        }
        require(q.broken==24+d,"missing witnessed fracture");
        printf("delay=%d release=%d FB=%d BA=%d scar=%d frames=%016llx\n",d,q.broken,q.fb,q.ba,q.scar,rgb);
    }
}
#ifndef CPU_ONLY
using Clock=chrono::steady_clock;
double since(Clock::time_point begin){return chrono::duration<double,milli>(Clock::now()-begin).count();}
struct Trial{
    vector<Box> states;
    vector<unsigned> frames;
    vector<double> time;
    double total=0,setup=0,physics=0,render=0,transfers=0;
    size_t device=0;
    long rss=0;
    Counts c{};
};
Trial measure(Spec s,Mode m){
    Trial z;
    int size=s.rows*s.n;
    int nr=s.view==2?size:s.rows;
    bool lazy=m==PREFIX||m==DEMAND;
    z.states.resize(nr*s.R); z.frames.resize(W*H*s.R);
    z.time.reserve(s.R); // Retained for scoring outside the real-time loop.
    vector<Counts> ct(s.rows);
    cudaEvent_t a,b,c;
    CU(cudaEventCreate(&a));CU(cudaEventCreate(&b));CU(cudaEventCreate(&c));
    auto start=Clock::now();
    Buffers p{};
    auto alloc=[&](auto** ptr,size_t n){
        size_t bytes=n*sizeof(**ptr);
        CU(cudaMalloc(ptr,bytes));z.device+=bytes;
    };
    alloc(&p.states,size);alloc(&p.out,nr);alloc(&p.signal,size*s.R);
    alloc(&p.image,W*H);
    if(lazy){
        alloc(&p.cursor,size);alloc(&p.target,size);alloc(&p.counts,s.rows);
        CU(cudaMemset(p.cursor,0,size*sizeof(int))); CU(cudaMemset(p.counts,0,s.rows*sizeof(Counts)));
    }
    init<<<(size+127)/128,128>>>(p,s);
    CU(cudaDeviceSynchronize());
    z.setup=since(start);
    for(int r=1;r<=s.R;++r){
        auto tick=Clock::now();
        int cols=s.n;
        if((m==REGION||m==LAST)&&!s.view){
            int at=m==LAST?r:1;
            cols=s.coupling?min(s.n,1+(s.R-at)/2):1;
        }
        CU(cudaEventRecord(a));
        if(lazy)ask<<<s.rows,32>>>(p,s,r,m);
        else{
            forward<<<(cols*s.rows+127)/128,128>>>(p,s,r,cols,m);
            z.c.updates+=cols*s.rows;
        }
        CU(cudaEventRecord(b));
        draw<<<(W*H+127)/128,128>>>(p,s,r);
        CU(cudaEventRecord(c));
        auto xfer=Clock::now();
        CU(cudaMemcpy(z.states.data()+(r-1)*nr,p.out,nr*sizeof(Box),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(z.frames.data()+(r-1)*W*H,p.image,W*H*sizeof(unsigned),cudaMemcpyDeviceToHost));
        z.transfers+=since(xfer);
        float phy,render;
        CU(cudaEventElapsedTime(&phy,a,b));CU(cudaEventElapsedTime(&render,b,c));
        z.physics+=phy;z.render+=render;
        z.time.push_back(since(tick));
    }
    if(lazy)CU(cudaMemcpy(ct.data(),p.counts,s.rows*sizeof(Counts),cudaMemcpyDeviceToHost));
    z.total=since(start);
    for(auto d:ct){
        z.c.updates+=d.updates;z.c.retry+=d.retry;z.c.reads+=d.reads;z.c.depth=max(z.c.depth,d.depth);
    }
    for(void* ptr:array<void*,7>{p.states,p.out,p.signal,p.image,p.cursor,p.target,p.counts})if(ptr)CU(cudaFree(ptr));
    CU(cudaEventDestroy(a));CU(cudaEventDestroy(b));CU(cudaEventDestroy(c));
    struct rusage u;getrusage(RUSAGE_SELF,&u);z.rss=u.ru_maxrss;
    return z;
}
template<class T> size_t different(const vector<T>& a,const vector<T>& b){
    size_t n=0;require(a.size()==b.size(),"size mismatch");
    for(size_t i=0;i<a.size();++i)n+=memcmp(&a[i],&b[i],sizeof(T))!=0;
    return n;
}
void save(const string& base,Spec s,Mode m,Trial& z,bool details){
    ofstream tab(base+"_"+names[m]+".csv");
    tab<<"epoch,ms,release,fb,ba,scar,hits,ports,order,ax,ay,bx,by,cx,cy,fx,fy\n";
    ofstream raw;
    if(details)raw.open(base+"_"+names[m]+".rgb",ios::binary);
    int nr=s.view==2?s.n*s.rows:s.rows;
    for(int i=0;i<s.R;i++){
        auto q=z.states[i*nr];
        tab<<i+1<<","<<z.time[i]<<","<<q.broken<<","<<q.fb<<","<<q.ba<<","<<q.scar<<","<<q.hits<<","<<q.ports<<","<<q.order;
        for(auto b:q.p)tab<<","<<b.x<<","<<b.y;
        tab<<"\n";
        if(details)for(int j=i*W*H;j<(i+1)*W*H;j++){
            unsigned p=z.frames[j];char col[3]={char(p>>16),char(p>>8),char(p)};
            raw.write(col,3);
        }
    }
}
int bench(int argc,char** argv){
    require(argc==11,"usage: contact N rows epochs coupling view seed delay trials stem saveRGB");
    Spec s={atoi(argv[1]),atoi(argv[2]),atoi(argv[3]),atoi(argv[4]),atoi(argv[5]),atoi(argv[6]),atoi(argv[7])};
    int reps=atoi(argv[8]); string stem=argv[9];int rgb=atoi(argv[10]);
    require(s.n>0&&s.n<=1024&&s.rows>0&&s.rows<=256&&s.R>=1&&s.R<=640&&s.coupling>=0&&s.coupling<=2&&s.view>=0&&s.view<=2&&s.delay>=0&&reps>0,"input range");
    // Warm kernels on a separate tiny configuration.
    auto small=Spec{4,32,12,2,0,421,0};
    for(Mode m:{FULL,DEMAND,PREFIX})measure(small,m);
    printf("n,rows,epochs,coupling,view,seed,delay,rep,mode,total_ms,setup_ms,physics_ms,render_ms,wait_copy_ms,p50,p95,p99,max,miss,bytes,rss_kib,updates,retries,requests,depth,wrong_states,wrong_pixels\n");
    mt19937 rng(89173);
    for(int rep=0;rep<reps;rep++){
        vector<Mode> order={FULL,ACTIVE,REGION,LAST,PREFIX,DEMAND};
        shuffle(order.begin(),order.end(),rng);
        if(!rep){order.push_back(MUTE); if(rgb)order.push_back(LOCKED);}
        // An untimed oracle lives in host memory only, never visible to candidate kernels.
        Trial ref=measure(s,FULL);
        for(Mode m:order){
            auto t=measure(s,m);
            size_t ns=different(t.states,ref.states),np=different(t.frames,ref.frames);
            if(rep==0)save(stem,s,m,t,rgb!=0);
            sort(t.time.begin(),t.time.end());
            auto pct=[&](int p){return t.time[(s.R*p+99)/100-1];};
            int missed=count_if(t.time.begin(),t.time.end(),[](double x){return x>1000./30;});
            printf("%d,%d,%d,%d,%d,%d,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%zu,%ld,%llu,%llu,%llu,%llu,%zu,%zu\n",s.n,s.rows,s.R,s.coupling,s.view,s.seed,s.delay,rep,names[m],t.total,t.setup,t.physics,t.render,t.transfers,pct(50),pct(95),pct(99),pct(100),missed,t.device,t.rss,t.c.updates,t.c.retry,t.c.reads,t.c.depth,ns,np);
            fflush(stdout);
            if((ns||np)&&m!=MUTE&&m!=LOCKED){
                for(size_t k=0;k<t.states.size();k++)if(memcmp(&t.states[k],&ref.states[k],sizeof(Box))){
                    fprintf(stderr,"%s mismatch at %zu, %.4f vs %.4f\n",names[m],k,t.states[k].p[0].x,ref.states[k].p[0].x);break;
                }
                throw runtime_error("observation mismatch");
            }
        }
    }
    return 0;
}
#endif
int main(int argc,char** argv){
    try{
        if(argc==1){fixture();return 0;}
#ifndef CPU_ONLY
        return bench(argc,argv);
#else
        return 2;
#endif
    }catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
