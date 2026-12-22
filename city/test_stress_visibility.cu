// Offline counterfactual. Render a pristine city with the recorded ball.
// Keep this entry point outside the library used in timed measurements.
#include "stress.cu"

extern "C" int pristine(const float* cam, double y, double angle,
                        unsigned char* rgb, unsigned char* bare, double* stats) {
    using namespace sim;
    if(counters.tick || counters.n || w.mode!=1) {
        problem="pristine draw requires a fresh full-solver reset";
        return -1;
    }
    const Ball initial=host;
    host.y=y;
    host.angle=angle;
    const int code=draw(cam,0,rgb,bare,stats);
    host=initial;
    return code;
}
