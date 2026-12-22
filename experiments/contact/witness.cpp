// CPU audit of the dependency counts. Reuse the declared discrete update,
// never the GPU scheduler. No output of this program enters the simulation.
#define CPU_ONLY
#define main contact_example_main
#include "contact.cu"
#undef main
#include <limits>
#include <sstream>
#include <map>
#include <cfenv>

namespace audit {
using count_t = long long;
struct Report {
    count_t full=0, region=0, last=0, prefix=0, demand=0;
    count_t motor_epochs=0, read_epochs=0, p_requests=0, d_requests=0;
    count_t reveal=0, cut=0, back=0, p_depth=0, d_depth=0;
    vector<count_t> p_work, d_work;
};

void test_conditions(){
    require(numeric_limits<float>::is_iec559 && sizeof(float)==4 &&
            fegetround()==FE_TONEAREST, "Requires binary32, round-to-nearest");
    Spec s{1,1,5,2,0,17,0};
    // An axis tangent at zero is still a read. The sign survives the impulse.
    Box q=initial(0,s); q.p[A]={9,96,-1,0};
    Box p=q, z=q;
    require(!evolve(p,3,s,-1),"Missing motor input must suspend");
    require(evolve(q,3,s,0) && evolve(z,3,s,1),"Wall resume");
    require(q.ports==1 && z.ports==1 && q.p[A].v==0 && z.p[A].v==0 &&
            !signbit(q.p[A].v) && signbit(z.p[A].v),"Signed tangent");
    // Same-tick corner tie. An x reflection with motor bit 1 reverses y
    // before the y-side test, so this event has only one wall read.
    q=initial(0,s); q.p[A]={9,9,-1,-1}; z=q;
    require(evolve(q,3,s,0) && evolve(z,3,s,1) &&
            q.ports==2 && z.ports==1,"Corner order");
    // Equal radii, equality at distance 16. Lexicographic pairs A-B then B-C.
    q=initial(0,s);
    q.p[A]={79,75,1,0}; q.p[B]={96,75,0,0}; q.p[C]={112,75,0,0};
    require(evolve(q,1,s,0) && q.hits==2 && q.ba==1 &&
            q.p[A].x==80 && q.p[B].x==96 && q.p[C].x==127,"Pair order");
    // No normal is defined for coincident centers. The model ignores them.
    q=initial(0,s); q.p[A]={79,75,1,0};q.p[B]={80,75,0,0};
    require(evolve(q,1,s,0)&&q.hits==0,"Coincidence guard");
    for(int d:{0,24,100}){
        s.delay=d;
        q=initial(0,s);
        for(int e=1;e<=12;++e){
            require(evolve(q,e,s,0),"Intervention evolution");
            if(e==7)require(q.fb==(d?0:56)&&q.ba==(d?0:96),"Intervention ordering");
        }
        require(q.broken==24+d,"Tether release");
    }
}

string displayed(const Box& q){
    ostringstream o;
    o<<q.broken<<","<<q.fb<<","<<q.ba<<","<<q.scar<<","<<q.hits<<","<<q.ports<<","<<q.order;
    for(auto b:q.p)o<<","<<b.x<<","<<b.y;
    return o.str();
}

// Post-hoc dynamic closure of one row, based on the FULL trace.
// latest[i,e] is the latest motor epoch in chamber i through e.
// motors[i,e] counts epochs with a motor event through e, once per epoch.
struct Trace {
    int n, stride;
    vector<uint16_t> latest,motors;
    explicit Trace(Spec s): n(s.n),stride(s.R+1),latest(n*stride),motors(n*stride){}
    int at(int i,int e)const{return i*stride+e;}

    count_t extend(vector<int>& D,int root,int t,bool conditional,count_t& requests,
                    count_t& deepest)const{
        count_t work=0,hops=0;
        for(int i=root;t>D[i];){
            // Each newly reached chamber extends the only dependency path
            // from this root. The root itself has no suspended parent.
            deepest=max(deepest,hops++);
            int next=(i+1)%n;
            int old=D[i];
            D[i]=t;
            work+=t-old;
            // A repeated root cannot ask its own future. A later incoming
            // query from another root uses the already committed labels.
            if(next!=root){
                int base=max(old,D[next]+2);
                if(t>base) requests+=conditional ? motors[at(i,t)]-motors[at(i,base)] : t-base;
            }
            const int last=conditional?latest[at(i,t)]:t;
            t=last-2;
            i=next;
        }
        return work;
    }
};

bool finite_box(const Box& q){
    for(auto b:q.p){
        if(!isfinite(b.x)||!isfinite(b.y)||!isfinite(b.u)||!isfinite(b.v))return false;
    }
    return true;
}

Report row_trace(Spec s,int y,vector<string>& log){
    const int n=s.n, R=s.R;
    Trace tr(s);
    vector<Box> b(n);
    for(int i=0;i<n;++i)b[i]=initial(i*s.rows+y,s);
    // Read the previous-but-one epoch before overwriting its storage.
    vector<unsigned char> history(3*n);
    Report a;
    for(int e=1;e<=R;++e){
        for(int i=0;i<n;++i){
            const int src=(i+1)%n;
            const int bit=s.coupling&&e>2?history[((e-2)%3)*n+src]:0;
            unsigned prev=b[i].ports;
            require(evolve(b[i],e,s,bit)&&finite_box(b[i]),"Nonfinite or paused full update");
            history[(e%3)*n+i]=b[i].p[A].u<0;
            bool motor=b[i].ports!=prev;
            a.motor_epochs+=motor;
            const int idx=tr.at(i,e);
            tr.latest[idx]=motor?e:tr.latest[idx-1];
            tr.motors[idx]=tr.motors[idx-1]+motor;
        }
        if(y==0){
            int v=s.view==1&&e>3*R/4&&e<=7*R/8?n/2:0;
            Box visible=b[v];
            if(!v&&s.view!=2&&e<=4){
                const Ball flight={412.f-2.f*float(e*K),64,-2,0};
                require(memcmp(&visible.p[A],&flight,sizeof(Ball))==0,"Chase certificate");
                visible=Box{};
                visible.p[A]=flight;
            }
            log[e-1]=displayed(visible);
        }
    }
    // Retrospective support. No stack, retries, or CUDA implementation.
    vector<int> dp(n),dd(n);
    a.full=count_t(R)*n;
    a.region=s.view?a.full:count_t(R)*(s.coupling?min(n,(R+1)/2):1);
    for(int e=1;e<=R;++e){
        const auto p0=a.prefix,d0=a.demand;
        a.last+=s.view?n:(s.coupling?min(n,(R-e+2)/2):1);
        int v=s.view==1&&e>3*R/4&&e<=7*R/8?n/2:0;
        for(int i=v;i<(s.view==2?n:v+1);++i){
            if(s.coupling)a.prefix+=tr.extend(dp,i,e,false,a.p_requests,a.p_depth);
            else{a.prefix+=e-dp[i];dp[i]=e;}
            if(!i&&!y&&s.view!=2&&e<=4)continue;
            auto amount=tr.extend(dd,i,e,true,a.d_requests,a.d_depth);
            a.demand+=amount;
            if(e==5)a.reveal+=amount;
            if(s.view==1&&e==3*R/4+1)a.cut+=amount;
            if(s.view==1&&e==7*R/8+1)a.back+=amount;
        }
        a.p_work.push_back(a.prefix-p0);
        a.d_work.push_back(a.demand-d0);
    }
    for(int i=0;i<n;++i){
        // Verify the closed prefixes at every row and every chamber.
        require(dd[i]<=dp[i],"Conditional work exceeds delay envelope");
        int nt=tr.latest[tr.at(i,dd[i])];
        require(nt<=dd[(i+1)%n]+2,"Unresolved predecessor");
        if(s.coupling)require(dp[i]<=dp[(i+1)%n]+2,"Unresolved potential predecessor");
        a.read_epochs+=tr.motors[tr.at(i,dd[i])]-tr.motors[tr.at(i,min(2,dd[i]))];
    }
    require(a.demand==accumulate(dd.begin(),dd.end(),0LL),"Double commit");
    if(s.view==0)require(a.prefix==a.last,"Delay envelope mismatch");
    if(s.view==2)require(a.demand==a.full,"Survey support mismatch");
    require(a.demand<=a.prefix&&a.prefix<=a.last&&a.last<=a.region&&a.region<=a.full,
            "Expected inclusion chain violated");
    return a;
}

Report trial(Spec s,vector<string>& log){
    vector<Report> per(s.rows);
    vector<string> errors(s.rows);
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for(int y=0;y<s.rows;++y){
        try{per[y]=row_trace(s,y,log);}catch(const exception& e){errors[y]=e.what();}
    }
    for(auto& err:errors)if(!err.empty())throw runtime_error(err);
    Report a;
    a.p_work.resize(s.R); a.d_work.resize(s.R);
    for(auto& b:per){
        a.full+=b.full;a.region+=b.region;a.last+=b.last;a.prefix+=b.prefix;a.demand+=b.demand;
        a.motor_epochs+=b.motor_epochs; a.read_epochs+=b.read_epochs;
        a.p_requests+=b.p_requests;a.d_requests+=b.d_requests;
        a.reveal+=b.reveal;a.cut+=b.cut;a.back+=b.back;
        a.p_depth=max(a.p_depth,b.p_depth);
        a.d_depth=max(a.d_depth,b.d_depth);
        // Per-exposure barrier. The longest serial row need not be the same
        // from one exposure to the next. Count committed epochs only.
        for(int e=0;e<s.R;++e){
            a.p_work[e]=max(a.p_work[e],b.p_work[e]);
            a.d_work[e]=max(a.d_work[e],b.d_work[e]);
        }
    }
    require(accumulate(a.p_work.begin(),a.p_work.end(),0LL)*s.rows==a.prefix,
            "The delay-only schedule must be balanced");
    require(accumulate(a.d_work.begin(),a.d_work.end(),0LL)*s.rows>=a.demand,
            "Longest row shorter than mean");
    return a;
}

void closure_tests(){
    // No wraparound or future bit at the beginning of a cycle.
    for(int n:{1,2,3,5})for(int c=0;c<=2;++c)for(int view=0;view<=2;++view)
    for(int T:{1,2,3,4,5,9,61}){
        Spec s{n,2,T,c,view,17,0};
        vector<string> log(T);
        for(int y=0;y<2;++y){
            auto rep=row_trace(s,y,log);
            if(!view&&T<=4&&y==0)require(!rep.demand,"Premature replay");
            if(!view&&T==5&&y==0)require(rep.reveal==5,"Failed delayed replay");
        }
    }
}

vector<string> fields(string line){
    istringstream in(line); string field;
    vector<string> f;
    while(getline(in,field,','))f.push_back(field);
    return f;
}
void verify(const string& dir,Spec s,Report a,const vector<string>& log){
    string stem=dir+"/n"+to_string(s.n)+"_r"+to_string(s.R)+"_c"+to_string(s.coupling)
        +"_v"+to_string(s.view)+"_s"+to_string(s.seed)+"_d"+to_string(s.delay);
    ifstream in(stem+".trials");
    if(!in)throw runtime_error("Missing "+stem+".trials");
    string line;
    getline(in,line);
    map<string,int> idx;
    int col=0;for(auto& f:fields(line))idx[f]=col++;
    map<string,count_t> expected={{"full",a.full},{"active",a.full},{"region",a.region},
        {"last",a.last},{"prefix",a.prefix},{"demand",a.demand}};
    map<string,int> seen;
    while(getline(in,line)){
        auto f=fields(line);
        auto m=f.at(idx.at("mode"));
        if(m=="mute"||m=="locked")continue;
        if(!expected.count(m))throw runtime_error("Unexpected mode "+m);
        require(stoi(f.at(idx.at("rep")))==seen[m]++,"Missing or duplicate replicate");
        auto check=[&](string field,count_t goal){
            auto got=stoll(f.at(idx.at(field)));
            if(got!=goal)throw runtime_error(stem+" "+m+" "+field+" GPU="+to_string(got)+" CPU="+to_string(goal));
        };
        check("n",s.n);check("rows",s.rows);check("epochs",s.R);check("coupling",s.coupling);
        check("view",s.view);check("seed",s.seed);check("delay",s.delay);
        check("updates",expected.at(m));
        check("requests",m=="demand"?a.d_requests:m=="prefix"?a.p_requests:0);
        check("depth",m=="demand"?a.d_depth:m=="prefix"?a.p_depth:0);
        check("retries",m=="demand"?a.d_requests:0);
        check("wrong_states",0);check("wrong_pixels",0);
    }
    for(auto& kv:expected)require(seen[kv.first]==(s.R==12?1:5),"Incomplete trial count");
    for(auto& kv:expected){
        ifstream stream(stem+"_"+kv.first+".csv");
        require(bool(stream),"Missing GPU row log");
        getline(stream,line);
        for(int r=1;r<=s.R;++r){
            require(bool(getline(stream,line)),"Short GPU row log");
            size_t off=line.find(',',line.find(',')+1);
            if(off==string::npos||stoi(line)!=r||line.substr(off+1)!=log[r-1])
                throw runtime_error(stem+" "+kv.first+" row at epoch "+to_string(r)+" GPU "+line+" CPU "+log[r-1]);
        }
        require(!getline(stream,line),"Extra GPU epochs");
    }
}
int run(int argc,char** argv){
    string dir;
    bool quick=false;
    for(int i=1;i<argc;++i){
        if(string(argv[i])=="--quick")quick=true;
        else if(string(argv[i])=="--check"&&i+1<argc)dir=argv[++i];
        else throw runtime_error("Usage: witness [--quick] [--check results-dir]");
    }
    test_conditions();closure_tests();
    vector<Spec> cases;
    for(int d:{0,24,100})cases.push_back({16,64,12,2,0,17,d});
    if(!quick){
        for(int n:{1,4,16,64,256,1024})for(int c:{0,1,2})cases.push_back({n,64,640,c,0,17,0});
        for(int r:{40,160})for(int c:{0,1,2})cases.push_back({1024,64,r,c,0,17,0});
        for(int c:{0,1,2})cases.push_back({1024,64,640,c,1,7919,0});
        cases.push_back({64,64,160,2,2,7919,0});
        cases.push_back({1024,64,640,2,0,7919,0});
    }
    printf("n,rows,epochs,coupling,view,seed,delay,full,region,last,prefix,demand,motor_epochs,read_epochs,p_requests,d_requests,reveal,cut,back,p_span,d_span,p_peak,d_peak\n");
    for(auto s:cases){
        vector<string> log(s.R);
        Report a=trial(s,log);
        if(!dir.empty())verify(dir,s,a,log);
        printf("%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld\n",
               s.n,s.rows,s.R,s.coupling,s.view,s.seed,s.delay,a.full,a.region,a.last,
               a.prefix,a.demand,a.motor_epochs,a.read_epochs,a.p_requests,a.d_requests,a.reveal,a.cut,a.back,
               accumulate(a.p_work.begin(),a.p_work.end(),0LL),accumulate(a.d_work.begin(),a.d_work.end(),0LL),
               *max_element(a.p_work.begin(),a.p_work.end()),*max_element(a.d_work.begin(),a.d_work.end()));
        fflush(stdout);
    }
    fprintf(stderr,"Passed edge cases and %zu CPU traces%s.\n",cases.size(),dir.empty()?"":" with GPU log comparison");
    return 0;
}
}
int main(int argc,char** argv){
    try{return audit::run(argc,argv);}
    catch(const exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
