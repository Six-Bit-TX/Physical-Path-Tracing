// Top-down recording. All lanes are requested and each has two real balls.
// Reuse the fused lane, granular contact, pressure and fracture solver.
// No approach trains or hidden feeder trajectories are credited here.
#define OVERHEAD_CITY
#define FUSED_ROADS
#include "event.cu"
#include <iostream>
#include <filesystem>
#include <numeric>
#include <iomanip>

namespace skyview {
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using namespace std::chrono;
double ms(Clock::time_point t0){return duration<double,std::milli>(Clock::now()-t0).count();}
struct Site {float3 xyz; unsigned rgb, district;};
struct Road {int x,y,flip;};
static_assert(sizeof(Site)==20 && sizeof(Road)==12);
fs::path out;
std::vector<Road> lanes;
std::vector<unsigned> colors;
std::vector<int> districts;
rail::Launch* shots;
int *edges,*changes;
Item *entries;
constexpr int frames=ticks/4;
const char* names[]={"indexed","sweep","coarse","coarse_indexed"};
bool coarse(int mode){return mode>=2;}
bool sweep(int mode){return mode==1 || mode==2;}
std::ofstream timings;
struct Sample {float y,v,angle;int broken,contact,arrivals,loss;};
Sample* observations;

void load_scene(){
    auto start=Clock::now();
    auto bytes=fs::file_size(out/"candidates.bin");
    if(!bytes || bytes%sizeof(Site) || bytes>1600000000)throw std::runtime_error("Bad site cache");
    lanes=read<Road>((out/"roads.bin").string(),maxD/2);
    int total=int(bytes/sizeof(Site));
    auto candidate=read<Site>((out/"candidates.bin").string(),total);
    off.assign(maxD+1,0);
    for(auto s:candidate)off.at(s.district+1)++;
    std::partial_sum(off.begin(),off.end(),off.begin());
    auto next=off;
    points.resize(total);colors.resize(total);districts.resize(total);
    for(auto s:candidate){
        int d=s.district, i=next[d]++;
        Road a=lanes[d/2];
        float x=s.xyz.x-a.x,y=s.xyz.y-a.y;
        if(a.flip)std::swap(x,y);
        if(d&1)y=128.f-y;
        if(!(x>=26 && x<38 && y>=0 && y<=64))throw std::runtime_error("Invalid road coordinate");
        points[i]={x,std::min(y,std::nextafter(64.f,0.f)),s.xyz.z};
        colors[i]=s.rgb;districts[i]=d;
    }
    candidate.clear();candidate.shrink_to_fit();
    index();
    if(reset(maxD,2))throw std::runtime_error(error);
    shots=gpu<rail::Launch>(maxD);
    check(cudaMemset(shots,0,sizeof(rail::Launch)*maxD));
    observations=gpu<Sample>(size_t(maxD)*frames);
    changes=gpu<int>(total);
    std::cout<<"Loaded "<<total<<" candidates, "<<list.size()<<" eligible, "<<ms(start)<<" ms\n";
    // Each parent defines an open interval of longitudinal positions in
    // which the sphere intersects it. Index both faces, including dependents.
    start=Clock::now();
    std::vector<int> starts(2*maxD*intervals+1);
    std::vector<Item> items(list.size()*2);
    for(int pass=0;pass<2;pass++){
        auto cursor=starts;
        for(Item e:list){
            float3 p=points[e.parent];int d=districts[e.id];
            double dx=p.x-lane(d),dz=p.z-cz;
            float half=std::sqrt(std::max(0.,double(R+r)*(R+r)-dx*dx-dz*dz));
            for(int j=0;j<2;j++){
                int k=(d*2+j)*intervals+edgeBin(p.y+(j?half:-half));
                if(pass==0)starts[k+1]++;
                else items[cursor[k]++]=e;
            }
        }
        if(!pass)std::partial_sum(starts.begin(),starts.end(),starts.begin());
    }
    edges=gpu<int>(starts.size(),starts.data());
    entries=gpu<Item>(items.size(),items.data());
    std::cout<<"Sweep index "<<ms(start)<<" ms, "<<starts.size()*sizeof(int)+items.size()*sizeof(Item)<<" bytes\n";
}

void clear(int mode,int n,bool audit=false){
    w.n=n;
    for(int d=0;d<n;d++){
        host[d]={};host[d].first=ticks;
        host[d].y=6;host[d].v=5.f+.001f*(mix(d+13)%6001);
    }
    check(cudaMemcpy(w.s,host,n*sizeof(State),cudaMemcpyHostToDevice));
    check(cudaMemset(w.free,0,off[n]));
    if(!coarse(mode)){
        check(cudaMemset(w.low,0,slots*n*sizeof(U64)));
        check(cudaMemset(w.high,0,slots*n*sizeof(U64)));
    }
    w.edges=sweep(mode)?edges:nullptr;w.entries=entries;
    w.releasedAt=audit?changes:nullptr;
    if(audit)check(cudaMemset(changes,0,off[n]*sizeof(int)));
    check(cudaDeviceSynchronize());
}

__global__ void record(World a,Sample* dst){
    int d=threadIdx.x+blockDim.x*blockIdx.x;
    if(d>=a.n)return;
    State b=a.s[d];
    dst[d]={b.y,b.v,b.angle,b.broken,b.contact,b.arrivals,b.loss};
}
void advance_batch(int mode,int from,int until){
    dim3 grid(1,w.n/2);
    if(coarse(mode))
        roads<true,false><<<grid,256>>>(w,shots,1,from,until,ticks,nullptr);
    else
        roads<false,false><<<grid,256>>>(w,shots,1,from,until,ticks,nullptr);
}
template<class T> std::vector<T> copyback(const T* src,size_t n){
    std::vector<T> values(n);
    check(cudaMemcpy(values.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost));
    return values;
}

void results(const char* kind,int mode,int repeat,int until,double elapsed){
    check(cudaMemcpy(host,w.s,w.n*sizeof(State),cudaMemcpyDeviceToHost));
    long long broken=0,contact=0,grain=0,direct=0;
    for(int i=0;i<w.n;i++){
        broken+=host[i].broken;contact+=(i%2==0)?host[i].contact:0;
        grain+=host[i].grain;direct+=host[i].direct;
    }
    timings<<kind<<","<<names[mode]<<","<<w.n<<","<<until<<","<<repeat<<","<<elapsed
           <<","<<broken<<","<<contact<<","<<grain<<","<<direct<<"\n"<<std::flush;
    std::cout<<kind<<" "<<names[mode]<<" n="<<w.n<<" t="<<until<<" trial="<<repeat<<" "<<elapsed
             <<" ms, released "<<broken<<", contacts "<<contact<<", grain "<<grain<<"\n";
}
void benchmark(int n,int until,int repeats){
    // Rotate the order across trials. Clear reusable storage before timing.
    for(int run=-1;run<repeats;run++){
        for(int j=0;j<4;j++){
            int method=(j+run+4)%4;
            clear(method,n);
            auto start=Clock::now();
            for(int first=0;first<until;first+=delay)
                advance_batch(method,first,std::min(first+delay,until));
            check(cudaDeviceSynchronize());
            results("physics",method,run,until,ms(start));
        }
    }
}

void verify(){
    std::vector<int> times;
    std::vector<Sample> balls;
    std::vector<U64> grains;
    auto hashes=gpu<U64>(maxD);
    w.visits=gpu<U64>(maxD);
    std::ofstream file(out/"verification.txt");
    for(int mode:{0,1,2,3}){
        clear(mode,maxD,true);
        check(cudaMemset(w.visits,0,maxD*sizeof(U64)));
        for(int f=0;f<frames;f++){
            advance_batch(mode,4*f,4*f+4);
            record<<<maxD/128,128>>>(w,observations+maxD*f);
        }
        auto current=copyback(changes,off.back());
        auto tracks=copyback(observations,maxD*frames);
        if(mode==0){
            times=current;balls=tracks;
        }else{
            auto mismatch=std::mismatch(times.begin(),times.end(),current.begin());
            if(mismatch.first!=times.end())throw std::runtime_error("Release mismatch at "+std::to_string(mismatch.first-times.begin())+" expected "+std::to_string(*mismatch.first)+" actual "+std::to_string(*mismatch.second));
            if(memcmp(balls.data(),tracks.data(),tracks.size()*sizeof(Sample)))throw std::runtime_error("Ball history mismatch");
        }
        if(!coarse(mode)){
            check(cudaMemset(hashes,0,maxD*sizeof(U64)));
            fingerprint<<<maxD,256>>>(w,hashes);
            auto state=copyback(hashes,maxD);
            if(mode==0)grains=state;
            else if(state!=grains)throw std::runtime_error("Grain fingerprint mismatch");
        }
        auto calls=copyback(w.visits,maxD);
        file<<names[mode]<<" candidate visits "<<std::accumulate(calls.begin(),calls.end(),0ull)<<"\n";
        std::cout<<names[mode]<<" verified "<<tracks.size()<<" ball samples and "<<times.size()<<" release times\n";
    }
    file<<"All four schedules agree on "<<balls.size()<<" ball samples, "<<times.size()
        <<" release times including "<<std::count(times.begin(),times.end(),0)<<" intact sites.\n"
        <<"Both full schedules agree on "<<grains.size()<<" final grain fingerprints.\n";
}
#include "overhead_image.cuh"
#include "overhead_paired.cuh"
} // skyview

int main(int argc,char** argv)try{
    using namespace skyview;
    std::cout<<std::unitbuf;
    if(argc<3)throw std::runtime_error("usage: overhead RESULTS test|physics|frames|audit|movie|inspect|paired|check_rgb [repeats]");
    out=argv[1];std::string action=argv[2];
    int repeats=argc<4?4:std::stoi(argv[3]);
    check(cudaSetDevice(0));
    load_scene();
    if(action=="test")verify();
    else if(action=="paired" || action=="check_rgb")paired(action,repeats);
    else if(action=="physics" || action=="frames"){
        timings.open(out/(action+".csv"));
        timings<<"kind,method,balls,ticks,repeat,ms,broken,contacts,grain,direct\n"<<std::setprecision(10);
        if(action=="physics"){
            for(int n:{256,1024,2048})benchmark(n,ticks,repeats);
        }else image_run(action,repeats);
    }else if(action=="audit" || action=="movie" || action=="inspect")image_run(action,1);
    else throw std::runtime_error("unknown action");
    discard(workspace);
    return 0;
}catch(const std::exception& e){
    std::cerr<<e.what()<<"\n";return 1;
}
