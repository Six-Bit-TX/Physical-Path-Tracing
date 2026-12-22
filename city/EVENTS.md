# What has to happen off camera?

This archived benchmark limited both cameras to the same 64 m square of scenery. The full-city viewer and new replay remove that limit and use the actual adjoining street. The timings below apply to the original benchmark.



**A blue ball receives an impulse through 127 hidden collisions.** At 34.8 simulated seconds it hits the orange ball in front of the camera. The orange ball reverses from +1.41 to −2.88 m/s. Suppressing only the rear impulse removes the encounter. The maximum position difference reaches 43.29 m. Image quality in this intervention falls to 22.58 dB pooled across the two cameras and 16.54 dB in the worst sample.

Both PPT schedules reproduce the indexed full simulation exactly in the recorded RGB8 comparisons. At 10,240 ticks event PPT is **8.51× faster for batched physics**, **2.70× faster than regional PPT** for the same work request and **1.04× faster than full for live frames**. Most of the additional benefit over regional PPT comes from recognizing which debris cannot affect the observation. An optimized regional implementation can use this insight too.

## The simulated world

The [inventory](reports/events/data.json) contains **215,014,471 distinct MatrixCity sites** in 1,024 disjoint 64 m crops from the 1,440,672,488-site VastVoro Big City full30 checkpoint. Increasing the world adds real crops, approaching balls and activity at the same density. The roads connect selected crops in pairs with a synthetic pressure network. Their arrangement differs from the original city geography. The camera observes one crop throughout.

The main case has 131,072 rolling bodies, 128 per district. Each district has an idealized single-file feeder outside the cropped street, roughly 650 m long for K=128. All balls have radius 2.5 m. In each feeder one fast ball strikes a slowly moving queue. Only the leading ball of each queue enters the destructible street, so at most **1,024 street balls** participate in the main world. The 130,048 feeder contacts matter through those handoffs. The test isolates event scheduling with a tractable interaction law. It does not resolve arbitrary 3D collision chains among 131,072 mutually interacting street balls.

Street motion, losses, 0.9-restitution ball contacts, fracture, 3D debris, optics and pressure follow the [district model](DISTRICTS.md). One release moves an existing optical site into the dynamic set permanently. Balls strike walls and drive debris, but loose grains cannot push a ball back or trigger new fractures. Particle interactions sample one closing pair per shifted bucket. Pressure takes 960 ticks per link at 120 Hz and increases rolling resistance. These rules are prescribed. Exact matches establish fidelity to this model only.

The orange and blue feeder handoffs occur at ticks 971 and 418. Their first street encounter is recorded at tick 4,176. They make contact again outside the observed crop near tick 9,480. The full 85.33 s run includes 897 street encounters, 3,961,469 releases and 53,543,186 sampled grain contacts. The observed crop ends with 2,930 releases and 42,600 grain contacts. After the orange ball exits, the camera holds at the boundary.

## How the GPU solves the request

1. **Indexed full** explicitly advances adjacent ball pairs for every feeder until the leading handoff. It advances every street, indexes eligible wall supports by road bin and updates active debris lists. A completed queue coasts without further contact. All solvers skip that tail.
2. **Regional PPT** uses the same forward integrator on a conservative prefix of connected roads. A pair shares one lane and can exchange an impulse without link delay. Reaching the next pair costs at least eight seconds. For T ticks and D districts, the prefix contains min(D, 2 ceil(T/960)) districts and is held fixed for the run.
3. **Event PPT** gives district d a deadline of T − 960 floor(d/2). A nonpositive deadline eliminates the district. A GPU query checks whether a chain can deliver an impulse before its deadline. It resolves that handoff and evaluates the supporting contact times in parallel. The street solver only advances each pair through its deadline. Remote fracture still removes support and charges the striking ball, preserving pressure and future trajectories. Grain trajectories are integrated only in district 0, the sole requested optical domain.

For the [feeder query](event_rail.cuh), subtract the fixed diameters from spatially ordered centers to obtain point coordinates q. In a one-dimensional elastic collision, equal masses exchange velocities. The equivalent free points pass through each other. The slow speeds are ordered, so only the fast rear ray crosses another ray. A crossing of ray 0 with i arrives at tick ceil((qᵢ − q₀)/(v₀ − vᵢ)) in the integer units of the code. The last crossing alone gives the handoff. All intermediate times contribute to a contact fingerprint included in timing. This is a special case of the [hard-rod mapping described by Singh and colleagues](https://doi.org/10.1007/s10955-024-03282-z). A separate [exact rational pair solver](test_event_rail.py) checks both GPU implementations.

The request is the observation history of district 0 through a known deadline. This makes a single backward planning pass sufficient. The solver does not inspect future reference frames. Street contacts and damage after launch still run forward at 120 Hz. For a new observation domain or an unexpected command, omitted histories would have to be queried again. The recorded local state cannot serve as a complete world snapshot.

All methods use the same [fused CUDA implementation](event_fused.cuh). Each block owns a paired street. No block can read a pressure signal from another block until the next 960-tick window. Batches use windows up to that limit and store the same local telemetry at 30 Hz. Live views use windows of four ticks. A [separate-kernel control](reports/events/unfused/measurements.csv) checks the result of the fusion on all 234 matched trials. The controls agree on every recorded field except timing and derived throughput.

## Scaling with world size

Median cumulative batched physics in milliseconds for 60 simulated seconds and 128 balls per district. Each point uses three trials with shuffled case and solver order. Ratios divide the median baseline time by the median event time.

| City sites | Moving balls | Full | Regional | Event | Full / event | Regional / event |
|---:|---:|---:|---:|---:|---:|---:|
| 209,601 | 128 | 27.54 | 33.99 | 29.15 | 0.94× | 1.17× |
| 837,289 | 512 | 83.49 | 86.25 | 50.73 | 1.65× | 1.70× |
| 3,363,895 | 2,048 | 147.77 | 149.17 | 48.64 | 3.04× | 3.07× |
| 13,422,291 | 8,192 | 152.22 | 149.62 | 54.18 | 2.81× | 2.76× |
| 53,741,908 | 32,768 | 196.65 | 153.17 | 53.93 | 3.65× | 2.84× |
| 215,014,471 | 131,072 | 446.07 | 149.26 | 53.88 | 8.28× | 2.77× |

At 60 seconds the regional prefix saturates at 16 districts. Increasing the world another 64-fold raises event time from 48.64 to 53.88 ms. The full solver wins the smallest case. The result supports a **fixed-observation, fixed-duration** advantage as active world size increases. This experiment varies activity and site count together. It cannot establish the effect of increasing static particle density alone.

## Scaling with time

Fixed world of 1,024 districts and 131,072 balls. Units are milliseconds again.

| Simulated seconds | Ticks | Full | Regional | Event | Full / event | Regional / event |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1,200 | 38.55 | 10.94 | 3.15 | 12.23× | 3.47× |
| 20 | 2,400 | 154.63 | 39.53 | 7.08 | 21.85× | 5.59× |
| 40 | 4,800 | 378.25 | 129.19 | 37.00 | 10.22× | 3.49× |
| 60 | 7,200 | 446.07 | 149.26 | 53.88 | 8.28× | 2.77× |
| 85.33 | 10,240 | 525.43 | 166.86 | 61.72 | 8.51× | 2.70× |

Longer simulations expose more history. The observer sees little damage early, a surge of fragments around the encounter and later settling. **The advantage does not increase monotonically with time.** The event budget for street motion is the sum of the positive district deadlines. With this chain of paired roads it grows quadratically before saturation and eventually as O(DT). That budget counts possible district updates, not GPU milliseconds. At 10,240 ticks it is 119,680 district-ticks versus 225,280 regional and 10,485,760 full, before guaranteed empty intervals are skipped. Only 21 feeder launches and 2,667 supporting impacts need evaluation for event PPT.

### Which change pays?

At 10,240 ticks the full solver using analytic feeder launches still takes 520.39 ms. Restricting regional grain integration to the observed district cuts 166.86 ms to 68.32 ms. Adding analytic launches with a fixed region takes 65.86 ms. Shrinking the time horizon by road brings it to 61.72 ms. This last difference is small compared with trial variability. A claim attributing the entire gain to analytic backtracing would be misleading.

The separate queue sweep uses 16, 64, 128 and 256 balls per district, up to 262,144 in total. The event solver takes 49.0, 56.0, 53.9 and 46.2 ms at 60 s. More balls also delay the release into the street, changing the duration of damage. This sweep measures the combined workload.

## Images and live performance

Every [follow frame](reports/events/visual/live.csv) has the same SHA-256 for all three solvers at all 2,560 timestamps. Direct comparisons of 516 uncompressed 1280 × 720 RGB8 images across the follow and fixed cameras have zero changed pixels, giving infinite PSNR. Both cameras also agree at the end of each of the [13 sweep cases](reports/events/visual/grid.csv). The full trajectory at 30 Hz and the final fingerprint of detached IDs, positions and velocities agree across methods. SHA-256 and the independent debris fingerprint serve as diagnostics. The video is encoded after scoring.

| One live run | Physics | Camera, OptiX and readback | Total | FPS | P95 frame | Frames over 33.33 ms |
|---|---:|---:|---:|---:|---:|---:|
| Indexed full | 2.71 s | 15.91 s | 18.62 s | 137.5 | 14.12 ms | 0 |
| Regional | 2.38 s | 15.90 s | 18.28 s | 140.1 | 13.83 ms | 0 |
| Event | 2.21 s | 15.62 s | 17.84 s | 143.5 | 13.75 ms | 0 |

Physics-only timings include rail initialization, history queries, GPU execution and output retrieval. The live benchmark synchronizes after each group of four ticks and renders a fresh frame. It excludes hashing, encoding, extra audit views, setup and file writes. The separate setup column in each log covers allocation and upload. Host checkpoint loading and indexing are common preprocessing that still grows with world size. All tests ran on an RTX PRO 6000 Blackwell Workstation Edition shared with another active GPU job. The live result is a throughput check. Small live differences need repeated, isolated runs for a precise ranking.

Two more [causal checks](reports/events/visual/live.json) test the region boundary. Removing the feeder impulse in district 2 changes the recorded pair at tick 1,804 through pressure alone and moves the observed ball by up to 1.13 m. Removing it in district 22 leaves both the observed trajectory and debris unchanged. The minimum delay from that district is 10,560 ticks, beyond the observation horizon. Full and event agree under both interventions.

## Can a simulated observer hide a stall?

[Chenney and Forsyth](https://pages.cs.wisc.edu/~schenney/research/culling/park/index.html) described severe catch-up lag when returning to hidden dynamics in 1997. [CARLA's synchronous fixed-step mode](https://carla.readthedocs.io/en/latest/adv_synchrony_timestep/) separates simulation time from waiting for the client. A simulated observer can experience the same sequence if its sensors, decisions, timers and action delivery all use the virtual clock. A real person, external controller or independent timeout can detect a stall. Synchronizing clocks does not save computation by itself.

In the [head-turn experiment](reports/events/turn/runs.csv), a camera looks down at a static ground patch for 1,440 frames and looks up at 48.033 s. Fresh full renders verify the cached patch at every preceding frame. All methods have access to the same cache, copy it on each request and pay for the reveal. Streamed solvers advance and synchronize for every request. Deferred solvers batch all 5,764 ticks on the turn. All methods perform a terminal state audit in the reveal timing. Medians across three rotated runs follow.

| Schedule | First street request | Total through reveal |
|---|---:|---:|
| Full streamed | 12.70 ms | 1,824.85 ms |
| Full deferred | 402.39 ms | 460.61 ms |
| Regional streamed | 6.75 ms | 1,528.57 ms |
| Regional deferred | 145.33 ms | 202.38 ms |
| Event streamed | 7.49 ms | 1,375.54 ms |
| Event deferred | 53.20 ms | 110.11 ms |

Deferral also saves synchronizations and enables longer GPU windows. The clean comparison is therefore **460.61 vs 110.11 ms with both methods deferred**. Event PPT reduces total time by 76% while the turn still exceeds a real-time frame budget. The test uses a scripted eye, a known static patch and a deterministic command stream. It does not prove equivalence for an interactive controller or an arbitrary head turn.

The next discriminating test would let offscreen debris transfer momentum back to street balls, then let the observer choose a second district based on the first image. Charge reconstruction to the new request, keep identical time-stamped commands, and compare with the same optimized regional controls. This directly tests the two assumptions that make the current result inexpensive.

## Reproduction

The archived checks need no GPU. The full build uses CUDA 12.8, OptiX, FFmpeg and the [district data preparation](DISTRICTS.md) with the same VastVoro checkpoint. The default input is `/dev/shm/pptstreets`. Run from the city directory. Use a new output directory for a fresh sweep.

```sh
python3 -B event_verify.py reports/events
python3 -B event_fused.py reports/events/unfused reports/events
PY="python3"
make -j2 event
EVENT_GPU=1 "$PY" -B -m unittest test_event_rail test_event_verify
out=results/event_replay
"$PY" -Bu event_run.py --output "$out"
"$PY" -Bu event_visual.py --output "$out"
"$PY" -Bu event_grid.py --output "$out"
"$PY" -Bu event_turn.py --output "$out"
"$PY" -B event_plots.py "$out"
python3 -B event_verify.py "$out"
python3 -B event_view.py "$out"
PPT_UNFUSED=1 "$PY" -Bu event_run.py --output "$out/unfused"
python3 -B event_fused.py "$out/unfused" "$out"
```
