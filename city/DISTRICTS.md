# How much of an active city must one observer simulate?

One moving ball and one camera are a poor test of scaling if the rest of the city is stationary. A forward solver with a spatial index already skips almost all of that work. Here **each new district adds a moving ball and destructible surfaces**. The viewer still follows a single orange ball.



## Measured results

On an RTX PRO 6000 Blackwell Workstation Edition, all 18 live runs passed the 30 FPS throughput and 25 dB per-shot targets. All 32,400 pairs of raw RGB8 frames matched exactly, with and without the balls. Every return frame had at least 62,564 exposed changed pixels in each method. PPT averaged 98.5–405.3 FPS. **59 frames exceeded the 33⅓ ms deadline**, including 31 in the largest strong run.

The main scaling evidence is the simulation time in five randomized pairs per configuration. The entries below are the median of the five indexed-to-PPT ratios. Each test advances 7,200 ticks with a device synchronization and telemetry readback every fourth tick. A ratio below 1 favours the indexed solver. The table retains the small cases where schedules do identical work.

| Active districts | Independent | Weak | Strong |
| ---: | ---: | ---: | ---: |
| 1 | 0.98× | 0.99× | 0.96× |
| 4 | 1.12× | 1.04× | 0.90× |
| 16 | 1.58× | 1.16× | 1.02× |
| 64 | 2.08× | 1.51× | 1.45× |
| 256 | 2.73× | 2.29× | 1.55× |
| 1,024 | **4.55×** | **3.85×** | **3.25×** |

In the strong case, increasing the world from 16 to 1,024 districts held the observed work at 16 districts. Median PPT physics time went from 0.266 to 0.257 s. Indexed physics rose from 0.252 to 0.886 s. GPU utilization and fixed per-frame costs matter. Skipping 63 of every 64 districts did not give a 64× time reduction.

| Coupling at 1,024 | Simulated sites | Peak GPU GiB, PPT / indexed | Live FPS, PPT / indexed | Interleaved speedup |
| --- | ---: | ---: | ---: | ---: |
| Independent | 209,601 | 2.81 / 10.82 | 134.5 / 145.9 | 1.12× |
| Weak | 1,681,828 | 2.87 / 10.82 | 130.0 / 162.3 | 1.13× |
| Strong | 3,363,895 | 2.93 / 10.82 | 98.5 / 89.8 | 1.14× |

Rendering and readback dominated both live runs. Changing GPU load affected their order. The live totals alone favoured PPT in just one of the three 1,024-district cases. The interleaved timing check balances order across matched blocks, using the recorded cameras for both solvers. It measures a different workload from interactive playback. The 1,024-district interleaved times were 4.59 vs 5.16 s for independent activity, 4.52 vs 5.11 s for weak coupling and 4.85 vs 5.52 s for strong coupling. Smaller worlds sometimes favour the indexed baseline. At 64 districts, weak coupling took 4.79 vs 4.37 s. At one district identical work gave ratios from 0.99× to 1.05×, an indication of residual timing noise. See [all timings](reports/districts/summary.csv), [randomized pairs](reports/districts/trials.csv) and [physics summaries](reports/districts/physics.csv).

### What the observer would miss

In the largest strong reference, every district sustained damage. The simulation recorded 512 ball collisions, 3,930,309 detached sites and 53,374,630 sampled grain contacts. The simultaneous moving-debris count reached 453,054 at an output frame. With the same cameras but only district 0, the chase scores **20.32 dB** and the window around the incoming collision scores **17.64 dB**. The orange ball's largest position error is 57.74 m. The weak control also misses the chase target at **24.20 dB** and reaches 1.87 m error. Static backgrounds can hide a substantial error in the region of interest.

The four-district and 1,024-district references first disagree in the tracked position at 32.43 s for weak coupling and 32.53 s for strong coupling. The maximum differences are 4.3 mm and 7.3 mm. No such difference occurs in the independent case. The open road is a one-pair event. The multi-hop effect is through the weaker stress network.

**Interpretation.** The fixed observer and finite delay give a measurable reduction in simulated work and GPU residency. The experiment leaves open how much benefit survives free movement between districts, wider optical visibility, longer horizons or a reference solver allowed to defer the very same events.

## Experiment

Take nested prefixes of 1, 4, 16, 64, 256 and 1,024 non-overlapping 64 m × 64 m crops of VastVoro MatrixCity big_city/full30. Each district has 202,589–217,269 original sites in the range −8 ≤ z < 48 m. The largest world has 215,014,471 sites on 4.19 km² of sampled terrain. Only the first district supplies the scenery for primary camera rays. The sky fills gaps beyond the crop. These are geographically distinct pieces of MatrixCity linked by synthetic roads and stress transmission. They do not form a contiguous city. There is one launch per district, and the amount of breakage can vary.

[Extraction](district_data.py) requires initial road coverage, nearby obstacles and some urban structure, then ranks crops by site count and corridor occupancy. The first crop at (1560, 1120) is selected for visibility and turned 180°. A different pilot route ran through an empty building interior. The other districts are shuffled with seed 271828 and keep their order across all tests.

All clips run continuously for 60 simulated seconds at 120 physics ticks/s and 30 output frames/s. The live camera in district 0 starts at a fixed corner for 12 s, follows the ball for 24 s, switches to an elevated camera for 12 s and returns to the first corner for 12 s. The indexed run starts over from the untouched checkpoint, using only the recorded camera poses. Both render the same 1,800 views at 1280 × 720. Both retrace every frame and read back both lit and ball-free RGB8 views. The observer does not change district.

| Network | Physical links | Most districts advanced by PPT in 60 s |
| --- | --- | ---: |
| Independent | Each road reflects its ball at both ends. No interactions between districts. | 1 |
| Weak | Neighbours exchange a delayed, damped pressure signal in both directions. | 8 |
| Strong | The signal network remains. Each pair of neighbours also shares a road. | 16 |

At one district all three cases reduce to a sealed road. In a pair, the second road is reversed. A ball starting 116 m from the tracked ball in road coordinates rolls through the join. Both may strike walls and lose speed. Their collision time follows from their motion. In the strong 1,024 run the first output after impact is at **23.80 s**. The orange ball changes longitudinal velocity from +1.43 to −2.92 m/s. The second ball is clipped at the optical boundary until it enters. Other pairs can affect this one through the signal network. Debris stays within its home district.

## What PPT schedules

[The scheduler](district_run.py) starts at district 0 and works backwards from the last requested tick. It finds the minimum travel time from other districts using an 8 s delay per stress edge and a conservative zero delay for an open lane. It does this before seeing the reference trajectories. A signal written at tick 0 is read by its first neighbour on zero-based tick 960. The eighth stress hop would arrive at tick 7,680, outside the 7,200 ticks requested. Strong coupling can include both members of each reachable pair.

PPT advances the entire reachable set for the whole minute. This is deliberately conservative. It can do unnecessary work even within the set. It does not need a damage threshold or a fitted camera radius. Both schedules call [the same CUDA kernels](district.cu), with the same particle index, active queues, contact sampling and sleep rules. The full reference updates every district, without scanning its static population per tick. Both use the same [OptiX renderer](district_ray.cu).

The claim is local. No omitted event can reach the requested observation in time under these link rules. At the far boundary, a late disturbance can change the state there without reaching the observer. A limited solve therefore cannot be saved as an exact whole-city snapshot. The persistent representation of unsolved areas is the immutable checkpoint, ordered district inventory, deterministic initial conditions, network rules and elapsed tick. A different observer would require re-evaluating its dependencies and replaying from that checkpoint. The repeat test checks reconstruction of all districts by full replay. Live camera teleportation and incremental background catch-up remain untested.

The per-step work depends on the reachable districts, contacts in their swept road bins and moving debris. Let D be the number of districts and H the duration in seconds. With comparable activity per district and this network, the reachable count is bounded by min(D, 1 + floor(H/8)) for weak coupling, with twice the second argument for strong coupling. The independent case stays at one. At fixed H the scheduling advantage can grow with D. Increasing H, adding shortcuts or requiring many views can erase it. Loading and indexing the checkpoint still scales with world size. An indexed simulator given the same visibility and dependency rules could use this schedule too.

## The physical and optical particle

Each sampled MatrixCity site has a stable index that also maps to the original source ID. At the finest level, the renderer and solver share the site's center and 0.36 m support radius. A released site leaves the fixed ray structure logically, enters the moving structure at its new position, and carries its original normal, density and directional RGB. Positions drive both collisions and the power-cell ray integral. Rays stop below 1% transmission. The initial site index, original ID mapping and launch conditions suffice to reconstruct the dynamic site IDs. The first eight crops have packed optical attributes for inspection. Only the observer's crop uploads them for rendering.

A 1 m column is used only to decide which higher sites lose support. A wall breaks into existing sites. A site never splits. The two rolling bodies are analytic spheres with a common pose for contact and shading. The street is a level support at z = 0.61 m.

* Balls have a 2.5 m radius. Local road x is 26.6 m for the observed crop and 32 m for others. The initial y is 6 m. First-pair speeds are 1.48 and 3.24 m/s, with a deterministic addition of up to 0.239 m/s for subsequent districts. The model uses longitudinal, equal-mass ball contact with restitution 0.9 and end-wall restitution 0.82.
* The broad phase indexes eligible static sites by road-distance bin. A site at z ≥ 0.8 m releases when its support touches a ball. Where a direct hit removes the designated lower support in a metre column, higher sites above 5.97 m through 12 m also fall. This is localized facade collapse. Upper structures can remain suspended. It is a prescribed fracture rule with no structural stress solve.
* Released sites have gravity, deterministic launch velocities, ball repulsion, wall and ground contacts. A shifted grid samples one closing pair per occupied particle bucket using the minimum and maximum stable IDs. The solver rejects hash aliases. It does not resolve every possible grain contact. Slow grains settle permanently and remain visible, without reactivation. The launch and loss parameters are phenomenological and do not enforce a closed energy or momentum balance.
* Each tick the rolling energy scale is 350,000 v² joules. The debit is the smaller of the available amount and 8 × 10⁻⁶ of it plus 2 joules per newly detached site charged at the next tick. Each outgoing pressure sample is the integer part of 16 times this debit plus one quarter of the incoming sample sum rounded down. The incoming sum P multiplies speed by exp(−2 × 10⁻⁸ P). This discrete rule gives a disturbance finite speed and dissipation. It has no calibration to sound or heat diffusion.

These approximations apply equally to both schedules. Exact agreement tests the scheduling and representation against this discrete model. It cannot establish that the material response itself is accurate.

## Measuring accuracy and performance

1. [The grader](district_score.py) compares uncompressed RGB8 over identical views. It pools channel squared error for each shot separately. Every shot must exceed 25 dB. A second measurement uses the union of changed pixels in the two ball-free views relative to a pristine, ball-free render. Zero error gives infinite PSNR. Encoded video is for inspection only.
2. Destruction must persist on all 360 return frames. The stricter exposed-pixel count requires a change of at least 8 RGB8 codes in one channel from pristine and no pixel change when the balls and their shadows are added. The [offline audit](district_verify.py) also checks ball motion, activation counts, rolling distance, first pulse and contact timing, crop overlap, frame errors, both camera paths and a final order-independent fingerprint of the released site IDs, positions and velocities. The fingerprint is a diagnostic, with possible collisions.
3. [The isolation test](district_control.py) replays the 1,024-district weak and strong cameras with only district 0 active. This also restores its end wall. The reference and pristine RGB streams must match their original SHA-256 values. Here the foreground includes moving balls, shadows and destruction, using a union of pixels that differ from pristine by at least 8 code levels in either run. A separate 61-frame window covers the first contact ±1 s.
4. End-to-end times include planning, physics, cameras, rendering, synchronization, readback and copying into preallocated host streams. They exclude data preparation, solver reset and upload, output allocation, the separate pristine render, grading, encoding and final audits. Setup time is recorded separately. FPS measures throughput. A frame above 33⅓ ms is late, even if overall throughput passes 30 FPS. Peak GPU memory is sampled per process and includes ray scratch space. Both schedules keep the entire immutable crop set and index in host memory.
5. The primary runs use the live PPT camera first. Another CUDA application was active during the sweep, so small wall-time differences require caution. [Randomized pairs](district_repeat.py) measure the same 7,200 ticks with frame synchronization and no rendering. Each replay must reproduce its complete frame telemetry and every simulated district's final state summary and fingerprint. Ratios are computed within each pair before taking their median. The [order check](district_crossover.py) times alternate blocks of 15 frames, with both simulation states resident, a shared renderer and identical replay poses. It balances who goes first, checks the original RGB and ball-free hashes, and includes a one-district equal-work control. This diagnostic does not measure separate memory footprints.

## Reproduce

Use the CUDA, OptiX, VastVoro, Python and FFmpeg environment and the preparation steps in [STRESS.md](STRESS.md) through the creation of `data/stress` and `/dev/shm/pptpack`. The district extraction needs an empty output directory. It adds about 3.3 GiB. Allow at least another 47 GiB of temporary shared memory for two overlapping raw RGB batches. The commands below run in the city repository. Use separate output directories for new measurements.

```sh
PY="python3"
make -j2 district build/district_crossover.so
"$PY" -B -m unittest discover
"$PY" -Bu district_data.py
out=results/district_replay
"$PY" -Bu district_run.py --output "$out" --size 1024 1 4 16 64 256 --scenario strong independent weak
"$PY" -Bu district_repeat.py "$out"
"$PY" -Bu district_crossover.py "$out"
"$PY" -Bu district_control.py "$out"
python3 -B district_verify.py "$out" --extras
python3 -B district_tables.py "$out"
python3 -B district_gallery.py "$out"
```

For a quick pilot, run `district_run.py --preview --scenario strong --size 1024`. For one complete pair, omit `--preview` and choose a new output directory. The verifier accepts `--single strong 1024`. Use `python3 -B district_verify.py reports/districts --no-video --extras` for the archived numeric results. Only the three 1,024-district cases retain comparison videos. Raw streams are temporary. The tables retain hashes, error sums, recorded cameras, per-frame telemetry and all final district summaries.
