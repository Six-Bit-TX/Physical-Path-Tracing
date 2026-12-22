#include <iostream>
// The live methods receive a single district ID for the requested epoch.
using Route=vector<int>;
struct Trace{
    int first=0,count=0;
    long long accumulated=0;
};
struct Outcome{
    Trial z;
    vector<Trace> trace;
    int launches=0;
};
Route getRoute(){
    ifstream in("route.csv");
    string line; getline(in,line);
    Route roots(640,-1);
    int last=0;
    while(getline(in,line)){
        int r=-1,j=-1;
        require(sscanf(line.c_str(),"%d,%d",&r,&j)==2&&r>last&&r<=640&&j>=0&&j<1024,"route entry");
        fill(roots.begin()+r-1,roots.end(),j); last=r;
    }
    require(roots.front()>=0,"need first root");return roots;
}
Outcome simulate(Spec s,char mode, const Route& route,bool diagnose=false){
    int size=s.rows*s.n;
    Outcome result;
    Trial& z=result.z;
    result.trace.resize(s.R);
    z.states.resize(s.rows*s.R);
    z.frames.resize(W*H*s.R);
    z.time.reserve(s.R);
    vector<int> audit(diagnose?size:0);
    vector<Counts> ct(s.rows);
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
    if(mode=='W'||mode=='Q'){
        alloc(&p.cursor,size);CU(cudaMemset(p.cursor,0,size*sizeof(int)));
    }
    if(mode=='Q'){
        alloc(&p.target,size);alloc(&p.counts,s.rows);
        CU(cudaMemset(p.counts,0,s.rows*sizeof(Counts)));
    }
    if(mode=='D'){
        // O(R+N) schedule. Propagate the directed maximum across the ring twice.
        vector<int> deadline(s.n);
        for(int r=1;r<=s.R;r++) deadline[route[r-1]]=r;
        for(int i=0;i<2*s.n;i++){
            int src=i%s.n,dst=(i+1)%s.n;
            deadline[dst]=max(deadline[dst],deadline[src]-2);
        }
        alloc(&p.target,s.n);
        CU(cudaMemcpy(p.target,deadline.data(),s.n*sizeof(int),cudaMemcpyHostToDevice));
        z.c.updates=s.rows*accumulate(deadline.begin(),deadline.end(),0LL);
    }
    init<<<(size+127)/128,128>>>(p,s);
    CU(cudaDeviceSynchronize()); z.setup=since(start);
    for(int r=1;r<=s.R;++r){
        auto tick=Clock::now();
        s.root=route[r-1];
        auto& item=result.trace[r-1];
        CU(cudaEventRecord(a));
        if(mode=='W'){
            item.first=ranges.begin(s.root,r);
            for(int v=item.first;v<=r;v++){
                int width=ranges.width(v);
                raiseWave<<<(width*s.rows+127)/128,128>>>(p,s,s.root,v,width,r);
                ++item.count;
            }
        }else{
            if(mode=='Q')ask<<<s.rows,32>>>(p,s,r,PREFIX);
            if(mode=='F')forward<<<(size+127)/128,128>>>(p,s,r,s.n,FULL);
            if(mode=='D')known<<<(size+127)/128,128>>>(p,s,r,s.n,LAST,p.target);
            ++item.count;
        }
        result.launches+=item.count;
        CU(cudaEventRecord(b));
        draw<<<(W*H+127)/128,128>>>(p,s,r);
        CU(cudaEventRecord(c));
        auto xfer=Clock::now();
        CU(cudaMemcpy(z.states.data()+(r-1)*s.rows,p.out,s.rows*sizeof(Box),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(z.frames.data()+(r-1)*W*H,p.image,W*H*sizeof(unsigned),cudaMemcpyDeviceToHost));
        z.transfers+=since(xfer);
        float phy,render;CU(cudaEventElapsedTime(&phy,a,b));CU(cudaEventElapsedTime(&render,b,c));
        z.physics+=phy;z.render+=render;
        z.time.push_back(since(tick));
        if(diagnose){
            CU(cudaMemcpy(audit.data(),p.cursor,size*sizeof(int),cudaMemcpyDeviceToHost));
            item.accumulated=accumulate(audit.begin(),audit.end(),0LL);
            for(int y=0;y<s.rows;y++)require(audit[s.root*s.rows+y]==r,"missed requested epoch");
        }
    }
    if(mode=='Q'){
        CU(cudaMemcpy(ct.data(),p.counts,s.rows*sizeof(Counts),cudaMemcpyDeviceToHost));
        for(auto d:ct)z.c.updates+=d.updates;
    }
    if(mode=='W')z.c.updates=ranges.commits(s.R,s.rows);
    if(mode=='F')z.c.updates=1LL*s.R*size;
    z.total=since(start);
    if(diagnose)require(z.c.updates==result.trace.back().accumulated,"work count");
    for(void* ptr:array<void*,7>{p.states,p.out,p.signal,p.image,p.cursor,p.target,p.counts})if(ptr)CU(cudaFree(ptr));
    CU(cudaEventDestroy(a));CU(cudaEventDestroy(b));CU(cudaEventDestroy(c));
    struct rusage u;getrusage(RUSAGE_SELF,&u);z.rss=u.ru_maxrss;
    return result;
}
int main(int argc,char** argv){
    require(argc==2,"expected output directory");
    string path=string(argv[1])+"/";
    Route route=getRoute();
    Spec s{1024,64,640,2,1,31847,0,0};
    Spec warm=s; warm.R=64; warm.seed=3491;
    string order="FQWD";
    for(char m:order)simulate(warm,m,route);
    ofstream trials(path+"trials.csv"),frames(path+"frames.csv"),audit(path+"observed.csv");
    require(trials&&frames&&audit,"output");
    trials.precision(11);frames.precision(11);
    trials<<"rep,rank,mode,updates,launches,total_ms,setup_ms,physics_ms,draw_ms,wait_copy_ms,bytes,rss_kib,state_errors,pixel_errors\n";
    frames<<"rep,mode,epoch,root,first_virtual,dispatches,wall_ms\n";
    audit<<"epoch,root,first_virtual,dispatches,W_total,Q_total\n";
    mt19937 rng(19083);
    for(int i=0;i<10;i++){
        shuffle(order.begin(),order.end(),rng);
        vector<Outcome> res;
        for(char m:order)res.push_back(simulate(s,m,route));
        auto ref=simulate(s,'F',route);
        for(int j=0;j<4;j++){
            char m=order[j];auto& t=res[j];auto& z=t.z;
            auto bad=different(z.states,ref.z.states),px=different(z.frames,ref.z.frames);
            require(bad==0&&px==0,"observation mismatch");
            trials<<i<<","<<j<<","<<m<<","<<z.c.updates<<","<<t.launches<<","<<z.total<<","<<z.setup<<","<<z.physics<<","<<z.render<<","<<z.transfers<<","<<z.device<<","<<z.rss<<","<<bad<<","<<px<<endl;
            for(int h=0;h<s.R;h++){
                auto v=t.trace[h];
                frames<<i<<","<<m<<","<<h+1<<","<<route[h]<<","<<v.first<<","<<v.count<<","<<z.time[h]<<"\n";
            }
        }
        cout<<"Block "<<i<<" complete"<<endl;
        if(i==9){
            auto w=simulate(s,'W',route,true);
            auto q=simulate(s,'Q',route,true);
            for(auto p:{&w,&q})require(!different(p->z.states,ref.z.states)&&!different(p->z.frames,ref.z.frames),"audit mismatch");
            for(int h=0;h<s.R;h++){
                auto v=w.trace[h];audit<<h+1<<","<<route[h]<<","<<v.first<<","<<v.count<<","<<v.accumulated<<","<<q.trace[h].accumulated<<"\n";
            }
        }
    }
}
