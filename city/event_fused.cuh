// Each block owns an entire paired road. Within that road, block barriers
// replace separate grid launches. Across roads there is an exact lookahead of
// 960 ticks. Nothing can read an outgoing pulse written in this time window.
namespace {
template<bool local, bool sparse>
__global__ void roads(World a,const rail::Launch* shots,int first,int beginTick,
                      int endTick,int horizon,State* outputs){
#ifdef PPT_QUEUES
    const int d=(a.laneOrder?a.laneOrder[blockIdx.y]:int(blockIdx.y))*2;
#else
    const int d=blockIdx.y*2;
#endif
    const int width=a.paired()?2:1;
    const int until=sparse?min(endTick,horizon-(d/2)*delay):endTick;
    // All these updates belong to this block, even in the full solver.
    for(int j=beginTick;j<until;j++){
        if(j+1>=first){
            if(threadIdx.x==0)drive_pair(a,j,shots,d);
            __syncthreads();
            for(int i=d;i<d+width;i++)
                strike<local>(a,j,i,i,a.s[i].y,a.s[i].v);
            __syncthreads();
            if(a.paired()){
                for(int i=d;i<d+2;i++)
                    strike<local>(a,j,i,i^1,128-a.s[i^1].y,-a.s[i^1].v);
                __syncthreads();
            }
            // Only the observed part of the road needs a grain state.
            // Every other method advances both sets of moving grains.
            for(int i=d;i<(local?min(observedDistricts,d+width):d+width);i++){
                // Even an empty list must be checked by the entire block
                // before drive_pair can reset that slot for reuse.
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
        if(outputs && !d && (j&3)==3){
            if(threadIdx.x<width)outputs[(j/4)*width+threadIdx.x]=a.s[threadIdx.x];
            __syncthreads();
        }
    }
}

void window(int length,State* outputs){
    if(t+length>run.horizon || length>delay || length%4)
        throw std::runtime_error("Invalid time window");
    if(!t)begin();
    int stop=t+length;
    // The street has no physics path back to a feeding train. A future
    // handoff is read only when its original tick arrives, inside enter().
    if(!run.query())
        for(int j=t;j<stop && j<run.last;j+=4)
            rail::step<<<w.n,run.k>>>(run.rods,run.shots,j);
    int live=run.sparse()?std::min(w.n,reach(run.horizon-t)):w.n;
    dim3 grid(1,(live+1)/2);
    constexpr int nt=256;
    if(run.sparse())
        roads<true,true><<<grid,nt>>>(w,run.shots,run.earliest,t,stop,run.horizon,outputs);
    else if(run.local())
        roads<true,false><<<grid,nt>>>(w,run.shots,run.earliest,t,stop,run.horizon,outputs);
    else
        roads<false,false><<<grid,nt>>>(w,run.shots,run.earliest,t,stop,run.horizon,outputs);
    check(cudaGetLastError());
    t=stop;
}
}

extern "C" int event_batch(double* out){
    try{
        if(t)throw std::runtime_error("Batch requires fresh world");
        int width=std::min(2,w.n),frames=run.horizon/4;
        std::vector<State> states(frames*width);
        while(t<run.horizon)window(std::min(delay,run.horizon-t),run.outputs);
        check(cudaMemcpy(states.data(),run.outputs,frames*width*sizeof(State),cudaMemcpyDeviceToHost));
        for(int i=0;i<frames;i++)pack(states.data()+i*width,out+i*11);
    }GUARD
}

extern "C" int event_step(double* out){
    try{
        window(4,nullptr);
        check(cudaMemcpy(host,w.s,std::min(2,w.n)*sizeof(State),cudaMemcpyDeviceToHost));
        pack(host,out);
    }GUARD
}
