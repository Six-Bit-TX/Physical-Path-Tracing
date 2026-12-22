struct Capture {vector<Box> states; vector<unsigned> frames;};
Capture reference(Spec s) {
    Capture z;
    const int count=s.rows*s.n;
    vector<Box> boxes;
    vector<unsigned char> bits(count*s.R);
    int commands=0;
    for(int i=0;i<count;++i) {
        boxes.push_back(initial(i,s));
        commands+=command(s,i).delay!=0;
    }
    require(commands==(s.delay!=0),"intervention count");
    for(int r=1;r<=s.R;r++) {
        for(int i=0;i<count;i++) {
            int signal=r<=2?0:bits[(r-3)*count+(i+s.rows)%count];
            require(evolve(boxes[i],r,command(s,i),isolated_bit(s,i,r,signal)),"CPU reference");
            bits[(r-1)*count+i]=portBit(boxes[i]);
            if(s.which<0 && r==6 && i==64)require(portBit(boxes[i]),"source bit must be one");
            if(i<s.rows)z.states.push_back(observed(boxes[i],i,r,s));
        }
        for(int j=0;j<W*H;j++)z.frames.push_back(pixel(z.states[(r-1)*s.rows],r,j%W,j/W));
    }
    return z;
}
#include "read.inc"
int main(){
    chase_check();
    edge_test();
    printf("district,delay,exposures,first_state,first_A,first_rgb,changed_root_states,changed_other_rows,changed_pixels,release12,fb12,ba12,scar12\n");
    for(int R:{12,128}){
        Spec s{16,64,R,2,0,17,0,0};
        auto base=reference(s);
        for(int where:{0,1,2,4,8})for(int delay:{0,24,100}){
            if((R==12)!=(where==0)||(where&&delay==0))continue;
            s.which=where*s.rows;
            s.delay=delay;
            auto cpu=reference(s);
#ifndef CPU_ONLY
            for(auto mode:{FULL,DEMAND}){
                auto g=measure(s,mode);
                if(R==12&&mode==DEMAND)fprintf(stderr,"local %d commits %llu retries %llu\n",delay,g.c.updates,g.c.retry);
                require(!different(g.states,cpu.states),"CPU/GPU states");
                require(!different(g.frames,cpu.frames),"CPU/GPU pixels");
            }
#endif
            int other=0,root=0,changed=0,first=0,afirst=0,imfirst=0;
            for(int r=0;r<R;r++){
                for(int y=0;y<s.rows;y++){
                    int k=r*s.rows+y;
                    auto &p=cpu.states[k],&q=base.states[k];
                    if(memcmp(&p,&q,sizeof p)){
                        if(y)other++;
                        else{
                            root++;
                            if(!first)first=r+1;
                            if(!afirst&&memcmp(p.p,q.p,sizeof(Ball)))afirst=r+1;
                        }
                    }
                }
                for(int j=r*W*H;j<(r+1)*W*H;j++)if(base.frames[j]!=cpu.frames[j]){
                    changed++;
                    if(!imfirst)imfirst=r+1;
                }
            }
            require(other==0,"unrelated rows");
            if(R==12){
                ifstream in("../contact/results/n16_r12_c2_v0_s17_d"+to_string(delay)+"_full.rgb",ios::binary);
                require(in.good(),"original RGB");
                for(unsigned p:cpu.frames)for(int k:{16,8,0})require(in.get()==int((p>>k)&255),"uniform RGB differs");
                require(in.get()==EOF,"length");
            }
            auto q=cpu.states[11*s.rows];
            printf("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",where,delay,R,first,afirst,imfirst,root,other,changed,q.broken,q.fb,q.ba,q.scar);
        }
    }
}
