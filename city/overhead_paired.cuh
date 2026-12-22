// Alternate on one CUDA stream so each method samples similar background
// GPU load. The four worlds share static geometry, never mutable state.
struct Trial {World world; U64 *settled;};
Trial fresh(bool simple){
    int m=points.size(),cap=list.size();
    World b=w;
    b.s=gpu<State>(maxD);b.free=gpu<byte>(m);b.wave=gpu<int>(maxD*ticks);
    b.sleepCount=gpu<int>(maxD);
    if(!simple){
        b.pos=gpu<float3>(m);b.vel=gpu<float3>(m);
        b.ready[0]=gpu<int>(cap);b.ready[1]=gpu<int>(cap);b.released=gpu<int>(cap);
        b.low=gpu<U64>(slots*maxD);b.high=gpu<U64>(slots*maxD);
        b.sleeping=gpu<int>(cap);
    }else{
        b.pos=nullptr;b.vel=nullptr;b.sleeping=nullptr;
        b.ready[0]=b.ready[1]=b.released=nullptr;b.low=b.high=nullptr;
    }
    return {b,gpu<U64>(pixels)};
}
__global__ void different(U64* a,U64* b,U64 *count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<pixels && a[i]!=b[i])atomicAdd(count,1ull);
}
void paired(std::string action,int repeats){
    setup_camera();
    Trial worlds[4]={{w,view.settled},fresh(false),fresh(true),fresh(true)};
    auto select=[&](int i){w=worlds[i].world;view.settled=worlds[i].settled;};
    auto start=[&](int n,bool render){
        for(int m=0;m<4;m++){
            select(m);
            w.sleeping=render?worlds[m].world.sleeping:nullptr;
            if(render)camera_reset(m);
            else clear(m,n);
            // Persist changed method, active count and sweep pointer.
            worlds[m].world=w;
        }
    };
    if(action=="check_rgb"){
        start(maxD,true);
        auto differences=gpu<U64>(2);
        check(cudaMemset(differences,0,sizeof(U64)*2));
        for(int first=0;first<ticks;first+=4){
            for(int m=0;m<4;m++){
                select(m);advance_batch(m,first,first+4);
                draw_image(coarse(m),m%2?view.simple:view.live);
                if(m%2)different<<<blocks(pixels),threads>>>(view.live,view.simple,differences+m/2);
            }
        }
        auto counts=copyback(differences,2);
        if(counts[0]||counts[1])throw std::runtime_error("Different RGB or depth across indexes");
        std::ofstream file(out/"render_check.txt");
        file<<frames<<" frames x "<<pixels<<" rays per frame. Compared each depth, layer and RGB word.\n"
            <<"Indexed vs sweep mismatches "<<counts[0]<<"\n"
            <<"Coarse indexed vs coarse sweep mismatches "<<counts[1]<<"\n";
        std::cout<<"All RGB, depth and layer comparisons passed.\n";
        return;
    }
    // Keep the recording buffers out of physics-only measurements.
    auto sleep0=worlds[0].world.sleeping, sleep1=worlds[1].world.sleeping;
    timings.open(out/"paired.csv");
    timings<<"kind,method,balls,ticks,repeat,ms,broken,contacts,grain,direct\n"<<std::setprecision(10);
    constexpr int step=256,chunks=ticks/step;
    static_assert(chunks*step==ticks && step<=delay && step%4==0);
    cudaEvent_t markers[chunks*4+1];
    for(auto& marker:markers)check(cudaEventCreate(&marker));
    for(int n:{256,1024,2048,-2048}){
        bool render=n<0;
        if(render){
            worlds[0].world.sleeping=sleep0;
            worlds[1].world.sleeping=sleep1;
        }
        for(int rep=-1;rep<repeats;rep++){
            start(std::abs(n),render);
            int total=rep<0?2:chunks;
            int order[chunks*4];
            int k=0;
            check(cudaEventRecord(markers[0]));
            for(int c=0;c<total;c++){
                int t0=c*step,t1=t0+step;
                for(int j=0;j<4;j++){
                    int m=(c+rep+4+j)%4;
                    order[k]=m;
                    select(m);
                    if(render){
                        for(int tt=t0;tt<t1;tt+=4){
                            advance_batch(m,tt,tt+4);
                            draw_image(coarse(m),view.live);
                            resolve<<<blocks(pixels),threads>>>(view.live,view.rgb);
                        }
                    }else advance_batch(m,t0,t1);
                    check(cudaEventRecord(markers[++k]));
                }
            }
            check(cudaDeviceSynchronize());
            double elapsed[4]={};
            for(int i=0;i<k;i++){
                float duration;
                check(cudaEventElapsedTime(&duration,markers[i],markers[i+1]));
                elapsed[order[i]]+=duration;
            }
            for(int m=0;m<4;m++){
                select(m);
                results(render?"frames":"physics",m,rep,total*step,elapsed[m]);
            }
        }
    }
    for(auto marker:markers)check(cudaEventDestroy(marker));
}
