#pragma once
// CPU narrow phase shared by dense and spatially queried solvers. SI units.
// Scene input is a sorted list of 1 m material bins. The broad phase can only
// change how many of these bins are proven too far away for contact.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace ppt {
struct Vec {
    double x=0,y=0,z=0;
    Vec operator+(Vec b) const{return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b) const{return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double k) const{return {x*k,y*k,z*k};}
    Vec& operator+=(Vec b){return *this=*this+b;}
    Vec& operator-=(Vec b){return *this=*this-b;}
};
inline double dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline double length2(Vec a){return dot(a,a);}
inline Vec cross(Vec a,Vec b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline Vec unit(Vec a){double l=length2(a);return l>1e-24?a*(1/std::sqrt(l)):Vec{1,0,0};}
struct Quat {double x=0,y=0,z=0,w=1;};
struct Cell {int x,y,z,count;};
inline Vec center(Cell c){return {c.x+.5,c.y+.5,c.z+.5};}
inline bool lessCell(const Cell& a,const Cell& b){
    return a.x!=b.x?a.x<b.x:a.y!=b.y?a.y<b.y:a.z<b.z;
}
struct Body {
    Cell cell{};
    Vec p,v,w;
    Quat q;
    double r=0,m=0;
    bool sleeping=false;
};
struct SpinSink {
    virtual void contact(int,int,const Body&,const Body*,Vec,Vec,double,double,double)=0;
    virtual void scale(int,Vec,double)=0;
    virtual ~SpinSink()=default;
};
struct Dynamics {
    SpinSink* log=nullptr;
    static constexpr double dt=1./120, g=9.81, chunkRadius=.45;
    Body ball;
    std::vector<Body> debris;
    bool deferSpin=false;
    double floor_z;
    double heat=0, fractureLoss=0, integrationWork=0;
    Vec foundation,gravityImpulse;
    std::uint64_t primaryBreaks=0, pavementBreaks=0, secondaryBreaks=0, impacts=0;

    Dynamics(double diameter,double ground,Vec initial_center,Vec initial_velocity)
        :floor_z(ground){
        if(!(diameter>0)) throw std::invalid_argument("diameter must be positive");
        ball.r=diameter*.5;
        ball.m=7800*(4./3.)*3.141592653589793*ball.r*ball.r*ball.r;
        ball.p=initial_center;
        ball.v=initial_velocity;
        ball.w=Vec{-ball.v.y,ball.v.x,0}*(1/ball.r);
        origin=ball;
    }
    // Body inertia I=2mr^2/5. Potential is measured from its original height.
    static double kinetic(const Body& a){
        return .5*a.m*(length2(a.v)+.4*a.r*a.r*length2(a.w));
    }
    double energyResidual() const{
        double e=kinetic(ball)-kinetic(origin)+ball.m*g*(ball.p.z-origin.p.z);
        for(auto& a:debris)e+=kinetic(a)+a.m*g*(a.p.z-center(a.cell).z);
        return e+heat-integrationWork;
    }
    Vec momentumResidual() const{
        Vec p=ball.v*ball.m-origin.v*origin.m;
        for(auto& a:debris)p+=a.v*a.m;
        return p+foundation-gravityImpulse;
    }
    // Supply the unique lexicographic (x,y,z) union of intact candidate cells
    // within r+1.25 m of each awake center. Extra bins are harmless.
    void step(const Cell* cells,std::size_t n){
        hits.clear();
        constraints.clear();
        const int old=int(debris.size());
        for(int i=-1;i<old;++i){
            Body& a=body(i);
            if(a.sleeping)continue;
            // Velocity kick. Record its work independently from potential
            // changes due to drift and the split overlap correction.
            gravityImpulse.z-=a.m*g*dt;
            if(a.p.z<=floor_z+a.r+.001 && a.v.z>=0 && a.v.z<.5*g*dt){
                heat+=.5*a.m*a.v.z*a.v.z;
                foundation.z+=a.m*a.v.z;
                a.v.z=0;
                move(a,{0,0,floor_z+a.r-a.p.z});
                // A sustained contact carries weight without doing work.
                // Sliding friction can still convert kinetic energy to heat.
                foundation.z-=a.m*g*dt;
                impulse(a,nullptr,{0,0,-1},0.,i<0?.56:.62,a.m*g*dt);
            }else{
                integrationWork-=a.m*g*dt*(a.v.z-.5*g*dt);
                a.v.z-=g*dt;
            }
            if(n) findHits(a,i,cells,n);
        }
        // Resolve simultaneous bond requests in canonical order. All queries
        // refer to positions at tick start, never positions updated mid-step.
        std::sort(hits.begin(),hits.end(),[](const Strike& a,const Strike& b){
            return a.c==b.c?a.actor<b.actor:a.c<b.c;
        });
        for(std::size_t h=0;h<hits.size();){
            std::size_t end=h+1;
            while(end<hits.size() && hits[end].c==hits[h].c) ++end;
            bool released=false;
            for(std::size_t k=h;k<end && !released;++k) released=fracture(hits[k]);
            if(!released) for(std::size_t k=h;k<end;++k) {
                auto& s=hits[k];
                if(!s.road) constraints.push_back({s.actor,anchor,s.normal,s.penetration});
            }
            h=end;
        }

        // The free particles, including previously sleeping ones, can
        // interact with each other even if all their old bins are unloaded.
        order.clear();
        for(int i=0;i<int(debris.size());++i){
            order.push_back(i);
            pair(-1,i);
        }
        std::sort(order.begin(),order.end(),[this](int i,int j){
            double a=debris[i].p.x,b=debris[j].p.x;
            return a==b?i<j:a<b;
        });
        for(std::size_t k=0;k<order.size();++k) {
            int i=order[k];
            for(std::size_t t=k+1;t<order.size();++t){
                int j=order[t];
                if(debris[j].p.x-debris[i].p.x>2*chunkRadius)break;
                if(!debris[i].sleeping || !debris[j].sleeping) pair(i,j);
            }
        }
        for(int pass=0;pass<3;++pass){
            for(auto& c:constraints){
                Body &a=body(c.i);
                Body *b=c.j==anchor?nullptr:&body(c.j);
                impulse(a,b,c.normal,.23,.34);
                if(pass==0 && c.depth>.0001) {
                    double wa=b?b->m/(a.m+b->m):1.;
                    Vec push=c.normal*std::min(.18,.8*(c.depth-.0001));
                    if((b && b->p.z<=floor_z+b->r+.001 && push.z<0) ||
                       (a.p.z<=floor_z+a.r+.001 && push.z>0))push.z=0;
                    move(a,push*(-wa));
                    if(b)move(*b,push*(1-wa));
                }
            }
            for(int i=-1;i<int(debris.size());++i){
                Body& a=body(i);
                if(!a.sleeping && a.p.z<=floor_z+a.r+.00001)
                    impulse(a,nullptr,{0,0,-1},i<0?.06:.27,i<0?.56:.62);
            }
        }
        for(int i=-1;i<int(debris.size());++i){
            Body& a=body(i);
            if(a.sleeping)continue;
            move(a,a.v*dt);
            if(a.p.z<floor_z+a.r){
                move(a,{0,0,floor_z+a.r-a.p.z});
                impulse(a,nullptr,{0,0,-1},i<0?.06:.27,i<0?.56:.62);
            }
            if(a.p.z<=floor_z+a.r+.00001 && a.v.z<=.15){
                // Rolling resistance transfers momentum to the substrate.
                double k=i<0?.99993:.977;
                if(i>=0 && length2(a.v)+a.r*a.r*length2(a.w)<.13){
                    k=0;a.sleeping=true;
                }
                foundation+=a.v*(a.m*(1-k));
                heat+=kinetic(a)*(1-k*k);
                if(log)log->scale(i+1,a.w,k);
                a.v=a.v*k;a.w=a.w*k;
            }
            if(i<0 || !deferSpin)rotate(a);
        }
    }
private:
    struct CellHash {
        std::size_t operator()(Cell c) const{
            return std::uint32_t(c.x)*73856093u ^ std::uint32_t(c.y)*19349663u ^ std::uint32_t(c.z)*83492791u;
        }
    };
    struct CellEq {
        bool operator()(Cell a,Cell b)const{return a.x==b.x && a.y==b.y && a.z==b.z;}
    };
    struct Strike {const Cell* c; int actor; Vec normal; double penetration; bool road;};
    struct Contact {int i,j; Vec normal; double depth;};
    static constexpr int anchor=-2;
    Body origin;
    std::unordered_set<Cell,CellHash,CellEq> broken;
    std::vector<Strike> hits;
    std::vector<int> order;
    std::vector<Contact> constraints;
    Body& body(int i){return i<0?ball:debris[i];}
    // Deterministic local strength variation, independent of evaluation order.
    static double hardness(Cell c){
        std::uint32_t v=CellHash{}(c);
        v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;
        return v*(1./4294967296.);
    }
    void findHits(const Body& a,int i,const Cell* cells,std::size_t n){
        const double limit=a.r+1.25;
        int lo=int(std::floor(a.p.x-limit)), hi=int(std::floor(a.p.x+limit));
        int bot=int(std::floor(a.p.y-limit)),top=int(std::floor(a.p.y+limit));
        auto first=cells, end=cells+n;
        // Bracket in x,y then test the 3D distance of each remaining bin.
        for(int x=lo;x<=hi;++x){
            first=std::lower_bound(first,end,Cell{x,bot,-2147483647,0},lessCell);
            while(first!=end && first->x==x && first->y<=top){
                const Cell *c=first++;
                Vec d=center(*c)-a.p;
                double d2=length2(d);
                if(d2>limit*limit)continue;
                bool road=std::abs(center(*c).z-floor_z)<=.54;
                if(road){
                    // Apply surface pressure to the pavement layer only.
                    // All other centers use structural bonds, at any height.
                    if(a.p.z>a.r+floor_z+.06 ||
                       d.x*d.x+d.y*d.y>.55*a.r)continue;
                } else if(d2>=(a.r+chunkRadius)*(a.r+chunkRadius))continue;
                if(broken.count(*c))continue;
                hits.push_back({c,i,unit(d),a.r+chunkRadius-std::sqrt(d2),road});
            }
        }
    }
    bool fracture(const Strike& s){
        Body& a=body(s.actor);
        double h=hardness(*s.c);
        double m=38.+4.*std::min(30,s.c->count);
        Vec axis=s.normal;
        double speed=dot(a.v,axis);
        double cost=m*(1.5+5*h);
        if(s.road) {
            // Average nominal load (Pa) and impact stress over the cross
            // section. Axial energy loss crushes weak pavement bonds.
            double pressure=a.m*(g+std::max(0.,-a.v.z)/.05)/(3.141592653589793*a.r*a.r);
            if(pressure<50000.+690000.*h)return false;
            axis=unit(a.v);
            speed=dot(a.v,axis);
            cost*=3.;
        }
        if(speed<=0 || .5*a.m*speed*speed<cost)return false;
        // Remove exactly the bond work. Transfer the impulse to the fixed
        // support. Released fragments start at rest and receive momentum
        // through the same contact solver as the other free particles.
        double j=2*cost/(speed+std::sqrt(std::max(0.,speed*speed-2*cost/a.m)));
        a.v-=axis*(j/a.m); foundation+=axis*j;
        heat+=cost;fractureLoss+=cost;
        if(s.actor<0)++primaryBreaks;else ++secondaryBreaks;
        if(s.road)++pavementBreaks;
        Body b;
        b.cell=*s.c;b.p=center(*s.c);b.m=m;b.r=chunkRadius;
        broken.insert(*s.c);
        debris.push_back(b);
        return true;
    }
    void pair(int i,int j){
        Body &a=body(i),&b=body(j);
        Vec d=b.p-a.p;
        double d2=length2(d),r=a.r+b.r;
        if(d2<r*r)constraints.push_back({i,j,unit(d),r-std::sqrt(d2)});
    }
    // Coulomb friction at a solid-sphere contact. n points from A to B.
    void impulse(Body& a,Body* b,Vec n,double bounce,double mu,double load=0.){
        Vec rel=a.v+cross(a.w,n)*a.r;
        if(b)rel-=b->v-cross(b->w,n)*b->r;
        double vn=dot(rel,n);
        if(vn<=0 && load==0.)return;
        if(vn<.65)bounce=0;
        Vec slip=rel-n*vn;
        double inv=1/a.m+(b?1/b->m:0.);
        double jn=(1+bounce)*vn/inv;
        double k=1/(3.5*inv);
        double limit=mu*(jn+load);
        if(length2(slip)*k*k>limit*limit)k=limit/std::sqrt(length2(slip));
        Vec jt=slip*k;
        Vec j=n*jn+jt;
        heat+=dot(j,rel)-.5*inv*(jn*jn+3.5*length2(jt));
        if(log){
            int left=(&a==&ball)?0:1+int(&a-debris.data());
            int right=b?1+int(b-debris.data()):-1;
            log->contact(left,right,a,b,n,j,vn,jn,k);
        }
        a.v-=j*(1/a.m);
        a.w-=cross(n,j)*(2.5/(a.m*a.r));
        a.sleeping=false;
        if(b){
            b->v+=j*(1/b->m);
            b->w-=cross(n,j)*(2.5/(b->m*b->r));
            b->sleeping=false;
        }else foundation+=j;
        if(vn>.65)++impacts;
    }
    void move(Body& a,Vec d){
        integrationWork+=a.m*g*d.z;
        a.p+=d;
        if(length2(d)>1e-16)a.sleeping=false;
    }
public:
    // Spherical contact proxies depend on w but never on q. Deferred
    // visual rotations can therefore be replayed from angular velocities.
    static void rotate(Body& a){
        double spin2=length2(a.w);
        if(spin2<1e-20)return;
        double spin=std::sqrt(spin2),angle=.5*dt*spin;
        double c=std::cos(angle);
        Vec u=a.w*(std::sin(angle)/spin),v={a.q.x,a.q.y,a.q.z};
        Vec xyz=v*c+u*a.q.w+cross(u,v);
        double w=c*a.q.w-dot(u,v);
        double den=1/std::sqrt(length2(xyz)+w*w);
        a.q={xyz.x*den,xyz.y*den,xyz.z*den,w*den};
    }
};
} // namespace ppt
