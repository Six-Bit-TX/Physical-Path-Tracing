# Recompute the archived evidence

Run the following from this directory using Python 3.9 or newer. Only the standard library is required. The script reads about 4.4 MiB of compressed numeric logs. No internet connection, scene download, GPU or installation is needed.

```sh
python3 -I -S -B check.py
python3 -I -S -B check.py --shots
```

The first command checks the input manifest and recomputes the comparisons. The second adds one CSV row for each camera shot. Errors raise an exception and a nonzero exit code. The code can also be run from another directory by passing the path to `check.py`. To inspect individual observations, decompress the tables in `data/` with gzip. Each contains plain CSV, JSON or text. The tables contain no city geometry, photographs, video or third-party programs.

## What these checks establish

These are archived runs. The script recomputes schedules from launch and camera inputs, compares recorded solver fields, and reaggregates per-frame error sums and timings. It cannot reconstruct the original pixels from their sums or time a new GPU run. A matching digest is a useful cross-check of the logged comparison. Distinct unmeasured states can still produce the same observation.

| Evidence | Inputs and test |
|---|---|
| Hidden crossing | The `hit` and `late` tables give launch commands, event logs, sampled positions, fracture counts, per-frame squared RGB error and body-only controls. Solve the contact quadratic for equal 2.5 m radii, exchange the collinear incoming velocities and retest the observed ball. Both 900-frame sequences have zero recorded RGB error. The CPU reconstruction covers a single predecessor. |
| Physical anchors and persistence | `inventory` counts sites, bins, tiles and directed links. `shots` contains paired times, counts and squared errors for the refined 2, 4 and 8 m launches, the 21 stress launches and the three higher-rate challenges. `runs` contains timers, memory samples and stream fingerprints. `controls` adds indexed eager integration with complete retracing or retained optical intervals. `state` retains the paired 64 m and 1,024 m records for 15 fields including the sample index. |
| Headline film | `film` and `probe` compare seven recorded film quantities and eleven physics quantities, respectively, at 1,800 shared times. All 2,048 districts in the film use one trajectory. The production camera and stylized debris differ from the stress benchmark. |
| District selection | `districts` holds five physics repeats per solver and case. `blocks` has a separate interleaved 15-frame timing study. `district_state` compares local position and fracture count, as well as the two RGB error sums, for every recorded observation. |
| Feeder chains | `events` contains the repeated batched trials. The 128-ball cases reproduce the world and duration sweeps. `live` contains separate frame timers and RGB fingerprints for the three follow-camera runs. In each feeder, only the leading ball enters the destructible street. |
| Planned overhead view | `roads` stores west and south coordinates in metres and a transposition bit for each 64 × 128 m footprint. `paths` stores integer camera corners and dimensions on a 2 m grid. Intersect rectangles and maximize last overlap minus 960 ticks per chain hop over every target. `queues_*` lists the GPU trials and comparison logs. `factorial` is the separate redraw and reuse control. |
| Intervention and image controls | `causal` compares dropping hidden pressure with retaining pressure. `audit` stores squared error against the full image and counts changed pixels under the controls. The frozen city exceeds 25 dB globally but scores only 12.27 dB on changed pixels. |
| Online camera latency | `predict_*` contains 3 × 2,560 frame costs per route and method. Compare the median at the cut with the median of the trial totals. The worst frame and p99 use all 7,680 samples. |

## Conventions

Each 120 Hz simulation observation follows four ticks. The separate 960 Hz challenge uses 32 ticks per observation. Indices start at zero. Run IDs with two numbers encode diameter in metres and initial speed in metres per second. For each shot, pool integer RGB8 squared errors over all frames and divide by three times the number of pixel samples. PSNR is ten times the base-ten logarithm of 255 squared divided by this mean squared error. An exact comparison is printed as `inf`.

The damage test for the rolling launches hides balls and shadows in both images. It uses the union of differences against the corresponding intact view. Every return frame must have damage in both runs. The overhead image controls use a different mask, the union of changes against the intact map in the reference and debris-free images. No compressed video enters the PSNR calculation.

The timers have different boundaries. For rolling launches, wall time starts after setup and includes simulation, rendering and readback. The p95 uses the archived nearest-rank convention. The other reported quantiles use linear interpolation. A late frame exceeds 1000/30 ms. District physics reports the median of five paired speedups. Feeder physics and planned overhead compare ratios of medians over three and four trials respectively. Brackets show observed ranges. Feeder live totals sum wall times including rendering and readback. Planned and online overhead timings are GPU costs, excluding host setup, readback and encoding. They do not establish end-to-end throughput. All archived timings were collected on a shared RTX PRO 6000 Blackwell workstation.
