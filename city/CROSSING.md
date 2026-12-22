# A query at a street crossing



The earlier district experiment chose a reachable set for the whole minute, then marched every selected ball. Here the unit of work is an individual flight or impact. A third-person camera follows orange A for 12 seconds. The junction camera watches the crossing through 23 seconds. The chase resumes for the last seven seconds.

## What is known

The inputs are launch times, positions and velocities, plus the static MatrixCity crop. There are no precomputed contact times, sampled B trajectories or reference states. The two incoming launch commands could come from an external controller. This demo supplies them procedurally. The lane geometry, constant speed between impulses and at most one earlier collision on the incoming lane are assumptions of the test.

A moves east at 1 m/s. B starts south of the junction and rolls north at 1 m/s. C launches five seconds later, 15 m behind B at that instant, travelling at 3 m/s. The balls have equal mass, a radius of 2.5 m and elastic translational contact. Rolling orientation follows displacement. The test disables pressure transfer, so the only link from the hidden approach is the incoming ball. The previous eight-second pressure signal would need a separate dependency query.

## What is evaluated

The scheduler tests conservative bounds for two things each frame. Could a ball reach the camera opening, including its shadow, or could it contact A during this interval? The initial speed bound is 3 m/s. The first candidate triggers a lookup of prior launch events. The solver reconstructs the previous B–C collision analytically, then retains a segment with position, time and velocity. It queries that segment at camera timestamps and solves the relative-motion quadratic over a shared interval for A–B contact. A contact invalidates both outgoing predictions. B can also leave damage or influence other objects in a more general scene. The lane clearance check rules out direct earlier facade strikes here.

| Time in the hit clip | What happens |
| ---: | --- |
| 10.00 s | C hits B out of view. The forward solver processes the impulse immediately. |
| 12.03 s | The opening first admits a conservative candidate. PPT recovers the 10 s impact from the launches. |
| 17.20 s | With all camera queries disabled in a separate run, A alone first requests B. |
| 18.70 s | First sampled B pose submitted to the renderer by PPT. This is a visibility candidate, not a count of unoccluded pixels. |
| 20.60 s | A and B collide. A turns north and B rolls east. |
| 23.27 s | First frame with detached sites. The local solver ultimately releases 2,572 sites. |

The delayed test moves both incoming launches six seconds later. The same geometric paths cross at different times, and there is no A–B impulse. A second state-only control withdraws C's launch, which also prevents the impact. Each body-only test records the requested past events and the corresponding forward events in `body_only.json`.

## Measurements and limits

| Test | Forward B / C ticks | PPT B / C ticks | B poses submitted by PPT | A–B hit | Released sites |
| --- | ---: | ---: | ---: | --- | ---: |
| Encounter | 3,600 / 3,000 | 0 / 0 | 340 | Yes | 2,572 |
| Six-second delay | 2,880 / 2,280 | 0 / 0 | 160 | No | 0 |

The two 900-frame clips match their 120 Hz forward controls exactly in raw 1280 × 720 RGB8. The forward control detects approaching overlaps on tick endpoints. Both actual impacts in this fixture occur on tick boundaries. The sparse path performs one predecessor lookup per clip, plus bounds checks, contact tests and direct evaluations of the visible portion. Zero integration ticks does not mean zero work. The three-ball test measures causality. It establishes no timing advantage.

Rigid-body queries and the forward control run on the CPU. CUDA and OptiX handle local fracture, debris and image formation, sharing the same optical and physical sites. The GPU uses the existing northbound lane after impact. The code rejects unsupported deflections and non-frame-aligned handoffs. B and C have no granular feedback. The southern approach is hidden until it reaches y = 0. This is a one-junction test of a short, analytically solvable history. General contact graphs, prior edits to hidden geometry and interacting fluids would require more query types, checkpoints or approximate reconstruction.

## Reproduction

Prepare the crop pack using [DISTRICTS.md](DISTRICTS.md). Only the first 209,601 sites are loaded. Run in the city directory with CUDA and OptiX, FFmpeg and the benchmark Python environment.

```sh
make -j2 crossing
"python3" -B -m unittest test_crossing
"python3" -Bu crossing.py --out results/crossing-replay
python3 -B crossing_view.py results/crossing-replay
```

The driver records the live poses before running the forward control. It compares trajectory and breakage at every output frame, then grades raw RGB before compressing the two views into a single video. The raw arrays are temporary. The [numeric archive](reports/crossing) includes the inputs, query times, body-only probes, camera poses, per-frame telemetry, image errors and stream digests.
