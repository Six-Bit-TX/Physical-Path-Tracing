#include "giant_sim.cuh"
int main(){
    size_t avail,tot,after;
    sim::ok(cudaMemGetInfo(&avail,&tot));
    fprintf(stderr,"Free %.2f GiB\n",avail/1073741824.);
    if(avail<2300000000ul)return 2;
    giant::start();
    sim::ok(cudaMemGetInfo(&after,&tot));
    fprintf(stderr,"Allocated %.2f GiB\n",(avail-after)/1073741824.);
    std::ofstream out("build/cinema/giant_check.csv");
    out.precision(17);
    out<<"frame,ball_y,speed,broken,direct,moving,contacts,fragment_sites,grain_pairs,obstacle_hits,transmitted_J,spin_rad\n";
    for(int i=0;i<1800;i++){
        giant::advance((i+1)*4);auto c=sim::counters;auto b=sim::host;
        out<<i<<','<<b.y<<','<<b.velocity<<','<<c.n<<','<<c.direct<<','<<c.moving<<','<<c.contacts<<','<<c.sites<<','<<c.pairs<<','<<c.obstacles<<','<<c.transferred<<','<<b.angle<<'\n';
        if(i%300==299)fprintf(stderr,"%d  %d\n",i,c.n);
    }
    giant::release();
}
