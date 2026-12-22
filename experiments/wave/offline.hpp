// Adversarial CPU checks of launch independence and every committed state.
int cpuTest(){
    int comparisons=0,cases=0;
    for(int n:{1,2,3,5,8,64})
    for(int c:{0,1,2})
    for(int d:{0,24,100})
    for(int route=0;route<4;route++){
        Spec s{n,3,40,c,route==1,7919,d};
        int stride=s.n*s.rows;
        vector<Box> full((s.R+1)*stride),wave(stride);
        vector<int> cursor(stride);
        vector<int> bits((s.R+1)*stride,-1);
        for(int i=0;i<stride;i++)full[i]=wave[i]=initial(i,s);
        for(int e=1;e<=s.R;++e){
            for(int i=0;i<stride;i++){
                int source=(i+s.rows)%stride;
                Box q=full[(e-1)*stride+i];
                int bit=(!c||e<=2)?0:portBit(full[(e-2)*stride+source]);
                evolve(q,e,s,bit);full[e*stride+i]=q;
            }
        }
        Prefixes ranges(s);
        for(int r=1;r<=s.R;++r){
            int root=route==2?r%n:route==3?int(mix(r*37)%n):camera(r,s);
            for(int v=ranges.begin(root,r);v<=r;++v){
                auto old=cursor;
                for(int x=0;x<ranges.width(v)*s.rows;x++){
                    int t=v-x/s.rows;
                    int i=(root*s.rows+x)%stride,src=(i+s.rows)%stride;
                    if(old[i]>=t)continue;
                    require(old[i]==t-1,"local gap");
                    require(!c||old[src]>=t-2,"concurrent input dependency");
                    int bit=(!c||t<=2)?0:bits[(t-2)*stride+src];
                    require(bit>=0,"missing history");
                    evolve(wave[i],t,s,bit);
                    bits[t*stride+i]=portBit(wave[i]);
                    cursor[i]=t;
                    require(!memcmp(&wave[i],&full[t*stride+i],sizeof(Box)),"CPU divergence");
                    ++comparisons;
                }
            }
            for(int y=0;y<s.rows;y++)require(cursor[root*s.rows+y]==r,"incomplete query");
        }
        require(accumulate(cursor.begin(),cursor.end(),0LL)==ranges.commits(s.R,s.rows),"cost mismatch");
        ++cases;
    }
    printf("CPU matched %d committed records across %d cases.\n",comparisons,cases);
    return 0;
}
