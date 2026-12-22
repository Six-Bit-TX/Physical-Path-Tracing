# How much time does the physics save?

Each trial simulates one minute at 120 Hz without calling the renderer. [The driver](../../../stress_repeat.py) shuffled all 18 combinations for each of three rounds. The 54 trials agree within each launch on a hash of frame-by-frame physical summaries and four final state checksums. See the [individual trials](trials.csv) and [ranges and metadata](timings.json).

| Diameter | Launch | Broken anchors | PPT seconds | Indexed eager seconds | Full seconds | Full / PPT | Indexed / PPT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 m | 14 m/s | 15,450 | 0.292 | 0.289 | 6.157 | 21.07× | 0.99× |
| 16 m | 40 m/s | 116,670 | 0.328 | 0.333 | 6.196 | 18.91× | 1.02× |
| 128 m | 14 m/s | 418,115 | 0.379 | 0.380 | 6.281 | 16.59× | 1.00× |
| 128 m | 40 m/s | 2,239,962 | 0.846 | 1.122 | 6.907 | 8.17× | 1.33× |
| 1,024 m | 14 m/s | 1,655,659 | 0.806 | 0.922 | 6.690 | 8.30× | 1.14× |
| 1,024 m | 40 m/s | 8,490,201 | 4.050 | 4.656 | 9.673 | 2.39× | 1.15× |

These are medians. The full solver checks every anchor, including intact buildings far away. The indexed control shares PPT's tile search. It scans all released bodies at integration time and computes orientation for every moving body. Without rendering, PPT only needs to reconstruct orientations during final verification outside the timer. With a camera, the rendering stage includes the cost of on-demand orientation.

At 16 m the index alone accounts for nearly the entire saving. More debris leaves less work to skip relative to the full scan. At 128 m and 40 m/s the additional saving from grouping moving fragments and deferring orientation becomes measurable. These rates describe the [discrete model](../../../STRESS.md). The main [rendered comparison](../README.md) includes the cost of delivering images.

## Choice of a full reference

The dense gather control checks every neighbor for an incoming pulse on every tick. Dense scatter checks each anchor's inbox and distributes energy only when needed. Both do 809,488,231,200 anchor visits and have the same output in these separate single-run controls.

| Launch | Dense gather | Dense scatter | PPT |
|---|---:|---:|---:|
| [16 m at 14 m/s](16_14) | 20.036 s | 6.160 s | 0.297 s |
| [1,024 m at 40 m/s](1024_40) | 23.428 s | 9.682 s | 4.072 s |

We used the faster scatter variant for all rendered comparisons. The repeats and gather tests used earlier builds before the host color split. Their binary digests are recorded separately. Neither experiment loaded the optical checkpoint.
