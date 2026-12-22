// Included in namespace skyview. Orthographic nearest-hit camera, opaque
// spherical support and one vertical ray per 2 m pixel. Tags are discarded
// before comparing raw colors. Unbroken and sleeping layers are cached.
constexpr int width=2904, height=3400, pixels=width*height;
constexpr unsigned rgbMask=0xffffff;
struct Ray {int site,px;U64 key;};
struct Image {
    Road* road;
    unsigned *color,*rgb;
    U64 *fixed,*settled,*live,*simple,*initial;
    int *owner,*visible;
    Ray *original;
    int *count;
};
Image view;
int nrays;
constexpr int threads=256;
int blocks(int n){return (n+threads-1)/threads;}

__device__ float3 global_pos(Road road,int d,float3 p){
    if(d&1)p.y=128.f-p.y;
    return make_float3(road.x+(road.flip?p.y:p.x),road.y+(road.flip?p.x:p.y),p.z);
}
__device__ U64 hit(float z,unsigned c){
    return (U64(__float_as_uint(16.f+z))<<32)|c;
}
__device__ Ray project(float3 p,int id,unsigned c){
    int u=__float2int_rd((p.x+3152.f)*.5f),v=__float2int_rd((4864.f-p.y)*.5f);
    float dx=p.x-(-3152+2*u+1),dy=p.y-(4864-2*v-1);
    float q=r*r-dx*dx-dy*dy;
    if(q<=0 || unsigned(u)>=width || unsigned(v)>=height)return {id,-1,0};
    return {id,v*width+u,hit(p.z+sqrtf(q),c)};
}
__global__ void mark(World a,int n){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<n)a.free[a.items[k].id]=1;
}
template<bool movable>
__global__ void cache(World a,Image b,int n,int* districts_){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n || bool(a.free[i])!=movable)return;
    int d=districts_[i];
    Ray h=project(global_pos(b.road[d/2],d,a.xyz[i]),i,b.color[i]);
    if(h.px<0)return;
    if constexpr(!movable)atomicMax(b.fixed+h.px,h.key);
    else if(h.key>b.fixed[h.px]){
        b.original[atomicAdd(b.count,1)]=h;
        atomicMax(b.initial+h.px,h.key);
    }
}
void setup_camera(){
    auto start=Clock::now();
    auto fixed=read<U64>((out/"fixed.bin").string(),pixels);
    view.road=gpu<Road>(lanes.size(),lanes.data());
    view.color=gpu<unsigned>(points.size(),colors.data());
    view.rgb=gpu<unsigned>(pixels);view.fixed=gpu<U64>(pixels,fixed.data());
    view.settled=gpu<U64>(pixels);view.live=gpu<U64>(pixels);
    view.simple=gpu<U64>(pixels);view.initial=gpu<U64>(pixels);
    view.owner=gpu<int>(pixels);view.visible=gpu<int>(maxD);
    view.original=gpu<Ray>(list.size());view.count=gpu<int>(1);
    w.sleeping=gpu<int>(list.size());w.sleepCount=gpu<int>(maxD);
    auto ids=gpu<int>(districts.size(),districts.data());
    check(cudaMemset(view.count,0,sizeof(int)));
    mark<<<blocks(list.size()),threads>>>(w,list.size());
    cache<false><<<blocks(points.size()),threads>>>(w,view,points.size(),ids);
    check(cudaMemcpy(view.initial,view.fixed,sizeof(U64)*pixels,cudaMemcpyDeviceToDevice));
    cache<true><<<blocks(points.size()),threads>>>(w,view,points.size(),ids);
    nrays=copyback(view.count,1)[0];
    if(!nrays)throw std::runtime_error("Empty ray list");
    std::cout<<"Camera "<<ms(start)<<" ms, "<<nrays<<" breakable ray intersections\n";
}

__global__ void intact(World a,Image b,int n,U64* canvas){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    Ray h=b.original[i];
    if(!a.free[h.site])atomicMax(canvas+h.px,h.key);
}
template<bool sleeping>
__global__ void grains(World a,Image b,U64* canvas){
    int d=blockIdx.x;
    int n=sleeping?a.sleepCount[d]:a.s[d].count[0];
    int base=a.bin[d*bins];
    const int* ids=sleeping?a.sleeping:a.ready[0];
    for(int j=threadIdx.x;j<n;j+=blockDim.x){
        int i=ids[base+j];
        float3 p=global_pos(b.road[d/2],d,a.pos[i]);
        Ray h=project(p,i,b.color[i]|(sleeping?0x1000000u:0x2000000u));
        if(h.px>=0)atomicMax(canvas+h.px,h.key);
    }
    if constexpr(sleeping){
        __syncthreads();
        if(!threadIdx.x)a.sleepCount[d]=0;
    }
}
__device__ unsigned shade_ball(bool blue,float x,float y,float z){
    float light=.58f+.42f*fmaxf(0.f,(-.52f*x+.48f*y+.71f*z)/R);
    float spec=powf(fmaxf(0.f,(-.28f*x+.26f*y+.923f*z)/R),25.f)*135;
    unsigned red=min(255u,unsigned((blue?38.f:255.f)*light+spec));
    unsigned green=min(255u,unsigned((blue?225.f:128.f)*light+spec));
    unsigned b=min(255u,unsigned((blue?255.f:18.f)*light+spec));
    return 0x3000000u|(red<<16)|(green<<8)|b;
}
template<bool audit>
__global__ void spheres(World a,Image b,U64* canvas){
    int d=blockIdx.x;
    float3 p=global_pos(b.road[d/2],d,{32.f,a.s[d].y,cz});
    int u=int((p.x+3152.f)*.5f)+(threadIdx.x&7)-4;
    int v=int((4864.f-p.y)*.5f)+(threadIdx.x>>3)-4;
    float x=(-3152+2*u+1)-p.x,y=(4864-2*v-1)-p.y;
    float q=R*R-x*x-y*y;
    if(q<=0 || unsigned(u)>=width || unsigned(v)>=height)return;
    int px=v*width+u;float z=sqrtf(q);
    atomicMax(canvas+px,hit(p.z+z,shade_ball(d&1,x,y,z)));
    if constexpr(audit)b.owner[px]=d;
}
__global__ void resolve(const U64* src,unsigned* rgb){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<pixels)rgb[i]=unsigned(src[i])&rgbMask;
}
void camera_reset(int mode){
    clear(mode,maxD);
    check(cudaMemcpy(view.settled,view.fixed,sizeof(U64)*pixels,cudaMemcpyDeviceToDevice));
    check(cudaMemset(w.sleepCount,0,maxD*sizeof(int)));
    check(cudaDeviceSynchronize());
}
void draw_image(bool approx,U64* canvas,bool audit=false){
    if(!approx)grains<true><<<maxD,128>>>(w,view,view.settled);
    check(cudaMemcpyAsync(canvas,approx?view.fixed:view.settled,sizeof(U64)*pixels,cudaMemcpyDeviceToDevice));
    intact<<<blocks(nrays),threads>>>(w,view,nrays,canvas);
    if(!approx)grains<false><<<maxD,128>>>(w,view,canvas);
    if(audit)spheres<true><<<maxD,64>>>(w,view,canvas);
    else spheres<false><<<maxD,64>>>(w,view,canvas);
}

constexpr int fields=9;
__global__ void score(Image b,U64* stats){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pixels)return;
    unsigned full=unsigned(b.live[i]),simple=unsigned(b.simple[i])&rgbMask;
    unsigned initial=unsigned(b.initial[i])&rgbMask;
    unsigned layer=full>>24;
    full&=rgbMask;
    int err=0,blank=0;
    for(int j=0;j<24;j+=8){
        int a=(full>>j)&255;
        int e=a-int((simple>>j)&255),f=a-int((initial>>j)&255);
        err+=e*e;blank+=f*f;
    }
    if(layer==3)atomicAdd(b.visible+b.owner[i],1);
    unsigned sums[fields]={unsigned(err),unsigned(blank),unsigned(err>0),
        unsigned(blank>0 || err>0),unsigned(layer==3),unsigned(layer==2),
        unsigned(layer==1),unsigned(simple!=initial && layer!=3),
        unsigned(layer!=3 && (unsigned(b.simple[i])>>24)==3)};
    // A warp emits up to one add per statistic. The final block is full
    // or has whole warps for this image size.
    for(int k=0;k<fields;k++){
        unsigned val=sums[k];
        for(int offset=16;offset;offset>>=1)val+=__shfl_down_sync(0xffffffff,val,offset);
        if(!(threadIdx.x&31) && val)atomicAdd(stats+k,U64(val));
    }
}
__global__ void sparse_frame(Image b,U64* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=pixels)return;
    unsigned x=unsigned(b.live[i])&rgbMask;
    if(x!=(unsigned(b.initial[i])&rgbMask))dst[atomicAdd(b.count,1)]=(U64(i)<<32)|x;
}

void image_run(std::string action,int repeats){
    setup_camera();
    if(action=="inspect"){
        std::ofstream file(out/"inspect.bin",std::ios::binary);
        file.exceptions(std::ios::failbit|std::ios::badbit);
        camera_reset(1);
        int previous=0;
        for(int tick:{16,256,512,768,1024,1280,2048,3072,6144,10240}){
            while(previous<tick){
                int end=std::min(previous+delay,tick);
                advance_batch(1,previous,end);
                previous=end;
            }
            for(bool approx:{false,true}){
                draw_image(approx,view.live);
                resolve<<<blocks(pixels),threads>>>(view.live,view.rgb);
                std::vector<unsigned> host(1024*640);
                check(cudaMemcpy2D(host.data(),4096,view.rgb+428*width+860,width*4,4096,640,cudaMemcpyDeviceToHost));
                file.write(reinterpret_cast<char*>(host.data()),host.size()*sizeof(unsigned));
            }
        }
        return;
    }
    if(action=="frames"){
        for(int rep=-1;rep<repeats;rep++){
            for(int j=0;j<4;j++){
                int mode=(j+rep+4)%4;
                camera_reset(mode);
                int until=(rep<0?256:ticks);
                auto start=Clock::now();
                for(int t=0;t<until;t+=4){
                    advance_batch(mode,t,t+4);
                    draw_image(coarse(mode),view.live);
                    resolve<<<blocks(pixels),threads>>>(view.live,view.rgb);
                }
                check(cudaDeviceSynchronize());
                results("frames",mode,rep,until,ms(start));
            }
        }
        return;
    }
    bool movie=action=="movie";
    camera_reset(1);
    auto delta=gpu<U64>(pixels);
    std::ofstream file;
    file.exceptions(std::ios::failbit|std::ios::badbit);
    if(movie){
        file.open(out/"film.bin",std::ios::binary);
        resolve<<<blocks(pixels),threads>>>(view.initial,view.rgb);
        auto city=copyback(view.rgb,pixels);
        file.write(reinterpret_cast<char*>(city.data()),pixels*4);
    }else{
        file.open(out/"audit.csv");
        file<<"tick,sse,blank_sse,changed,foreground,ball_px,moving_px,settled_px,damage_px,covered_ball_px,visible_balls,ten_pixels\n";
    }
    int step=movie?16:4;
    for(int t=0;t<ticks;t+=step){
        advance_batch(1,t,t+step);
        draw_image(false,view.live,!movie);
        if(movie){
            check(cudaMemset(view.count,0,sizeof(int)));
            sparse_frame<<<blocks(pixels),threads>>>(view,delta);
            int n=copyback(view.count,1)[0];
            auto data=copyback(delta,n);
            file.write(reinterpret_cast<char*>(&n),4);
            file.write(reinterpret_cast<char*>(data.data()),n*8ull);
        }else{
            draw_image(true,view.simple);
            check(cudaMemset(view.visible,0,maxD*sizeof(int)));
            check(cudaMemset(delta,0,fields*sizeof(U64)));
            score<<<blocks(pixels),threads>>>(view,delta);
            auto stats=copyback(delta,fields);
            auto visible=copyback(view.visible,maxD);
            file<<t+step;
            for(auto x:stats)file<<","<<x;
            for(int threshold:{1,10})
                file<<","<<std::count_if(visible.begin(),visible.end(),[=](int x){return x>=threshold;});
            file<<"\n";
        }
        if((t+step)%1024==0)std::cout<<action<<" tick "<<t+step<<"\n";
    }
}
