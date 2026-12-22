// Appended to the original kernels by build.py. Keep host output pages resident.
int main(int argc,char** argv){
    if(argc!=3)return 2;
    int idx=atoi(argv[1]);
    require(idx>=0&&idx<6,"bad case index");
    int view=idx/3;
    Spec s{1024,64,640,idx%3,view,view?7919:17,0};
    constexpr int count=40;
    vector<Trial> slots(count+2);
    for(auto& v:slots){
        v.states.resize(s.rows*s.R);v.frames.resize(W*H*s.R);v.time.reserve(s.R);
    }
    double warm=0;
    int nw=0;
    while(warm<1500){
        for(int i=0;i<2;++i){
            auto& v=slots[count+i];
            v=run(s,i?WAVE:FWD,std::move(v));
            warm+=v.total; ++nw;
        }
    }
    auto mode=[](int i){return ((i/2+i)%2==0)?FWD:WAVE;};
    auto start=Clock::now();
    for(int i=0;i<count;++i)slots[i]=run(s,mode(i),std::move(slots[i]));
    double elapsed=since(start);
    Trial ref=measure(s,FULL);
    string stem=string(argv[2])+"/case"+to_string(idx);
    ofstream summary(stem+".csv"),latency(stem+"_frames.csv");
    require(summary&&latency,"cannot open output files");
    summary.precision(10);latency.precision(10);
    summary<<"case,view,seed,coupling,pair,order,schedule,commits,total_ms,setup_ms,physics_ms,render_ms,wait_copy_ms,p50_ms,p95_ms,p99_ms,worst_ms,cut_ms,return_ms,late,device_bytes,rss_kib,state_errors,pixel_errors,warm_ms,warm_runs,batch_wall_ms\n";
    latency<<"case,pair,schedule,epoch,wall_ms\n";
    for(int i=0;i<count;++i){
        auto m=mode(i);
        Trial& z=slots[i];
        size_t wrong=different(z.states,ref.states),bad=different(z.frames,ref.frames);
        for(int j=0;j<s.R;++j)latency<<idx<<","<<i/2<<","<<schedName[m]<<","<<j+1<<","<<z.time[j]<<"\n";
        double cutMs=z.time[480],backMs=z.time[560];
        sort(z.time.begin(),z.time.end());
        auto pct=[&](int p){return z.time[(s.R*p+99)/100-1];};
        int missed=count_if(z.time.begin(),z.time.end(),[](double x){return x>1000./30;});
        summary<<idx<<","<<view<<","<<s.seed<<","<<s.coupling<<","<<i/2<<","<<i%2<<","<<schedName[m]<<","<<z.c.updates<<","<<z.total<<","<<z.setup<<","<<z.physics<<","<<z.render<<","<<z.transfers<<","<<pct(50)<<","<<pct(95)<<","<<pct(99)<<","<<pct(100)<<","<<cutMs<<","<<backMs<<","<<missed<<","<<z.device<<","<<z.rss<<","<<wrong<<","<<bad<<","<<warm<<","<<nw<<","<<elapsed<<"\n";
        require(!wrong&&!bad,"observation mismatch");
    }
    printf("case %d, warmup %.1f ms (%d runs), batch %.1f ms, all bytes matched\n",idx,warm,nw,elapsed);
}
