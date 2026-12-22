// One counterfactual read. Do not alter the sender or the discovery test.
void edge_test(){
    vector<Capture> worlds;
    ofstream tab("read.csv");
    tab<<"forced_zero,requested_epoch,input,first_changed,changed_pixels,A_x8,A_x13,A_y13\n";
    ofstream rgb("pair.rgb",ios::binary);
    for(int silence:{0,1}){
        Spec s{1024,64,13,2,0,17,0,-1-silence};
        auto cpu=reference(s);
#ifndef CPU_ONLY
        for(auto m:{FULL,DEMAND}){
            auto t=measure(s,m);
            require(!different(t.states,cpu.states),"read states");
            require(!different(t.frames,cpu.frames),"read pixels");
            if(m==DEMAND) require(t.c.remote==1,"missing input not requested exactly once");
        }
#endif
        int changed=0,first=0;
        if(silence)for(int k=0;k<13*W*H;k++)if(cpu.frames[k]!=worlds[0].frames[k]){
            changed++;
            if(!first)first=1+k/(W*H);
        }
        require(cpu.states[7*s.rows].ports==1,"first wall");
        for(int k=12*W*H;k<13*W*H;k++)for(int shift:{16,8,0})rgb.put(char(cpu.frames[k]>>shift));
        auto a=cpu.states[12*s.rows].p[A];
        tab<<silence<<",6,"<<1-silence<<","<<first<<","<<changed<<","<<cpu.states[7*s.rows].p[A].x<<","<<a.x<<","<<a.y<<"\n";
        worlds.push_back(cpu);
    }
}
// Verify that an unrestricted projection of the chase agrees with the A-only view.
void chase_check(){
    for(int d:{0,24,100}){
        Spec s{16,64,12,2,0,17,d,0};
        Box q=initial(0,s);
        for(int r=1;r<=4;r++){
            require(evolve(q,r,s,0)&&!q.ports,"no wall");
            for(int j=0;j<W*H;j++)
                require(all_disks(q,r,j%W,j/W)==pixel(observed(q,0,r,s),r,j%W,j/W),"chase visibility");
        }
    }
}
