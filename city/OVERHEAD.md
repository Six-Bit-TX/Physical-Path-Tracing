# What can a citywide camera skip?



**The camera sees nearly every ball, yet most of its image stays unchanged.** An average of 1,959 of 2,048 balls contributed at least one pixel. About 1,865 contributed ten pixels or more. A fixed camera needed to refresh just 0.424% of its pixels per frame on average. This permits exact reuse of most of the previous image. It leaves almost all street physics active.

A local observation removes a different kind of work. At the waterfront, 49 of 1,024 streets intersect the camera. Another 518 streets have time to influence these streets through the modeled pressure network. The simulation can reconstruct their effects without following each loose fragment. In four paired trials the planned solver delivered identical images in 329 ms, compared with 1,087 ms for full simulation and 351 ms for an optimized regional solver.

## Why the camera boundary cannot define the simulation

The intervention compares the full waterfront view against a simulation that advances the same 49 streets and silences the remaining streets. Each pressure connection has a delay of 960 ticks. Both images agree through tick 960. At the next camera sample, tick 964, four pixels differ. By the end of the run the mean longitudinal error across the 98 balls on those streets is 28.86 m. The largest error at any sample is 60.12 m. The planned solver preserved all 394,944,000 requested depth, surface-class and RGB values in this shot. [Frame records](reports/overhead/causal.csv) include all 2,560 observations.

A single image cannot tell us which past collisions or disturbances we can discard. Here the solver can exploit a known direction of influence. A strike changes rolling losses, which affect the next tick and subsequent pressure. After detachment, loose grains receive impulses from the balls and collide with other grains. They cannot change a ball, trigger more fracture or emit pressure. This last assumption is crucial. Changing it would require expanding the dependencies.

### Planning an exact observation

Let `L[i]` be the final tick at which any camera ray can hit road i. We use the intersection of its bounding rectangle with the viewport as a conservative test. Each paired road holds its own grains. Neighboring roads exchange pressure through a chain in a fixed, shuffled order. The simulation advances debris through `L[i]`. The ball and pressure deadline is

```text
D[i] = max(0, max over j of (L[j] - 960 × |i − j|)).
```

Every causal route from i to j crosses at least that many delayed links. Two linear sweeps compute the maximum. A separate brute-force [CPU check](overhead_cameras.py) confirms the deadlines. At every time step the GPU receives one list of streets requiring full contact dynamics and another requiring only ball motion, fracture and pressure. If all streets require full detail the [queue implementation](overhead_queues.cu) dispatches the full kernel.

| Requested recording | Streets ever in view | Full | Fixed region | Planned PPT | Full / PPT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Waterfront | 49 | 1,087 ms | 351 ms | 329 ms | 3.31× |
| North to south | 222 | 1,173 ms | 509 ms | 474 ms | 2.47× |
| Late cut and return | 86 | 1,073 ms | 398 ms | 381 ms | 2.82× |
| Four districts | 168 | 1,010 ms | 469 ms | 435 ms | 2.32× |
| Quarter of the map area | 554 | 1,215 ms | 917 ms | 894 ms | 1.36× |
| Whole city | 1,024 | 1,731 ms | 1,786 ms | 1,820 ms | 0.95× |

The [four-trial medians](reports/overhead/queues.json) include GPU physics and direct rendering of the same requested pixels. All three schedules use the swept collision index. All requested images matched. The first four paths use 363 × 425 rays. The remaining two use 1,452 × 1,700 and 2,904 × 3,400. Compare methods within a row. This varies the observation, keeping the world fixed.

The fixed-region control advances every ball and every pressure signal. It advances grains only on streets seen at some time, for the full duration. Most savings come from this selection. Backward deadlines add about 2.5–7.9% speedup over that control in the five partial views. With all streets in demand the physical work is identical. The small timing spread here does not establish an advantage for either schedule. In the [earlier implementation](reports/overhead/cameras.json), a general kernel switched stages internally. It took 3,489 ms versus 1,724 ms for full simulation on the whole city. Separate queues removed most of that overhead.

## The cost of turning around

The [live tests](reports/overhead/predict.json) use only the camera poses already received. A cheap forward pass advances every ball, release decision and pressure signal. Requested streets catch up from their own saved clocks using the stored pressure history. The forecast variant extrapolates the observed direction up to 2.5 viewport lengths and allows up to 128 ticks of speculative replay per predicted street per frame. The bounded variant also advances unrequested streets in 16-tick batches, keeping them at most 252 ticks behind. Every requested street reaches the exact observation time even when the forecast is wrong.

| Camera | Full | On demand | Forecast | Bounded |
| --- | ---: | ---: | ---: | ---: |
| Straight scan | 1.04 s | 10.54 s | 1.33 s | 2.74 s |
| Curved route | 1.08 s | 19.07 s | 3.22 s | 2.85 s |
| Surprise cut | 1.22 s | 0.64 s | 0.65 s | 2.82 s |

All three online variants reproduced the full view at every sample. A scan can force the GPU to reconstruct thousands of ticks for a single newly visible street at a time. Forecasts batch that work and reduce the cost. Full simulation still won both moving-camera tests.

At tick 9,220 the camera jumps to a distant part of the map. Across three trials the median cost of that one observation fell from 183.68 ms on demand to 1.91 ms with bounded lag. Bounded lag cost more in total and its worst individual frame elsewhere on the same route reached 44.05 ms. There is no hard 30 fps guarantee. Synchronized simulation clocks hide a stall from a simulated observer. A person looking at a physical display still experiences it.

## Whole-city work and accuracy

The [collision index](overhead.cu) intersects the path of each rolling sphere with a stationary support. It stores both ends of the resulting interval along the lane. Each tick visits the entry faces crossed since the preceding tick with a 1 cm numerical margin. The original contact test decides each release. The first tick uses ordinary spatial bins.

- Out of 1,440,672,488 city sites, 18,025,124 were potential candidates in the modeled strips. Geometry and support constraints narrowed this to 10,348,204 eligible sites. A total of 9,957,861 sites broke free, including 9,149,037 direct hits. There were 3,257 ball collisions and 111,564,723 grain contacts.
- Swept intervals reduced [candidate visits](reports/overhead/verification.txt) from 19.29 billion to 291.33 million, a factor of 66.2. The full baseline already excludes stationary sites outside its indexed strips and stops integrating grains when they sleep. The count of candidate visits is only one component of the cost.
- The [full-detail image cache](overhead_reuse.cuh) retains the nearest still surface, the settled layer and the previous transient winners. It updates newly exposed sites and rays hit by moving balls and debris. It scans a bit mask and 48,728 potentially changing static columns every frame. The [audit](reports/overhead/reuse_check.txt) counted 107,088,449 refreshed pixels over 25,276,416,000 samples with zero RGB, layer or depth mismatches.
- The [compact contact index](overhead_grain.cuh) uses district-relative IDs and a tick stamp in a 32-bit key. It cuts the two contact tables from 1 GiB to 512 MiB. The maximum candidate count in a half-lane was 38,404. Larger districts or longer clocks may need wider keys. Every recorded ball state, release time and final district fingerprint matched in the [compact solver checks](reports/overhead/grain_check.txt).

### Matching the renderer on both sides

The [eight-trial comparison](reports/overhead/factorial.csv) varies the contact tables and camera reuse independently. Every configuration simulates every street with the same swept collision index and all debris.

| Contact tables | Redraw every pixel | Reuse unchanged pixels |
| --- | ---: | ---: |
| Standard | 1,715 ms | 1,269 ms |
| Compact | 1,595 ms | 1,203 ms |

The compact solver with reuse was 1.426× as fast as standard full redraw. It was 1.055× as fast when the full solver also reused pixels, winning seven of eight trials. An independent [six-trial comparison](reports/overhead/reuse.csv) with the same contact solver on both sides measured a 1.40× gain from pixel reuse alone. The full-detail whole-city result demonstrates a rendering advantage. It provides no evidence for sublinear scaling in the number of visible interacting objects.

### A misleading quality target

Dropping all moving and settled debris preserves the balls and the timing of permanent releases in this model. It scores **35.04 dB** against full simulation. Even a frozen intact city with no balls scores **29.97 dB**. Both would pass a 25 dB whole-frame test. On the union of pixels changed from the intact city by either solver, the no-debris score drops to **17.34 dB**. These are pooled RGB8 values before muting the static scenery or compressing the movie. The inspection window intentionally selects a busy area. The [quality audit](reports/overhead/audit.csv) uses the full image.

## Model and measurement limits

The [road selector](overhead_roads.py) picked 1,024 non-overlapping 64 × 128 m footprints with road coverage, breakable sites and relatively open views. Each contains two 10 m diameter balls constrained to a straight lane with wall rebounds and a flat ground model. They start at 5–11 m/s. The pressure graph is synthetic. Grain contacts use one extreme-ID pair per shifted bucket per tick within each source half-lane. Grains may cross the midpoint, but the two source groups do not exchange grain contacts. The reference is the full execution of these equations. Agreement does not validate them against real demolition or arbitrary two-way rigid-body dynamics.

The orthographic camera samples one vertical ray every 2 m. A ball spans about five pixels. The [opaque first-hit camera](overhead_cache.cu) uses original directional colors and 0.36 m site supports. It simplifies the volumetric optics of the free-flight viewer. The films use every fourth recorded observation, play at 4× speed and mute static scenery for visibility. The intervention film adds reference outlines. Neither annotation affects the measurements.

All runs used one shared NVIDIA RTX PRO 6000 Blackwell, 120 Hz physics and 30 Hz observation over 10,240 ticks (85.33 simulated seconds). GPU timings use interleaved CUDA events and exclude scene preparation, copying results to the CPU, encoding and display. Shared GPU load varies. Ratios refer to medians within the same experiment. The one-time shared projection took 6.73 s, the swept index about 0.18 s and the extra temporal index about 0.019 s. In the queue test building the two sets of work lists took 6–87 ms depending on the path and system load. These costs matter for a single cold recording.

## Reproduction

The offline studio runs from a local folder with its media files. No GPU is needed to inspect the measurements.

For a new GPU run, follow [STRESS.md](STRESS.md) through creation of the metre index and packed full30 checkpoint. The script uses this project's CUDA, OptiX headers, FFmpeg and Python environment. Set `PPT_PYTHON` and `CITY_PACK` as needed. Run `./run_overhead.sh` to create a fresh results directory. Allow at least 3 GiB of additional scratch storage beyond the city data. The paper archive omits the large external checkpoint and intermediate frame buffers. The [tests](test_overhead.py) cover camera boundaries, deadlines, quality metrics, timing outliers and film decoding.
