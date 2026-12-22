# Sixty seconds of destruction in MatrixCity

Each pair simulated 57,600 ticks at 960 Hz and produced 1,800 synchronized 1280 × 720 images. Wall times include simulation, observation, acceleration structure updates, tracing and readback. They exclude loading, encoding and scoring. The speedup is full time divided by PPT time. See [methods](../../STRESS.md), [measurements](summary.csv) and [shot detail](shots.csv).

| Diameter | Launch | Broken | PPT | Full | Speedup | FPS, PPT / full | PPT P95 | Late | Min dB, RGB / damage | Return area |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [16 m](16_40) | 40 m/s | 85,928 | 8.75 s | 58.13 s | 6.64× | 205.7 / 31.0 | 8.29 ms | 0 | 124.13 / ∞ | 7.14% |
| [128 m](128_40) | 40 m/s | 2,106,981 | 19.87 s | 72.00 s | 3.62× | 90.6 / 25.0 | 13.93 ms | 0 | 117.14 / ∞ | 23.39% |
| [1024 m](1024_40) | 40 m/s | 8,213,257 | 49.30 s | 114.77 s | 2.33× | 36.5 / 15.7 | 53.16 ms | 579 | 112.51 / ∞ | 6.53% |

Late counts frames over 33⅓ ms. The minimum is across the four separately scored shots. ∞ means zero RGB8 error before encoding. Return area measures the percentage of pixels that differ from the intact scene when both the ball and its shadow are hidden.

## Where the time went

| Diameter | Launch | Physics, PPT / full | Rendering, PPT / full | Tested anchors | Reused rays | PPT VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| 16 m | 40 m/s | 2.29 / 49.12 s | 6.46 / 9.01 s | 0.0028% | 38.7% | 67.18 GiB |
| 128 m | 40 m/s | 5.32 / 54.32 s | 14.56 / 17.68 s | 0.0947% | 49.3% | 67.38 GiB |
| 1024 m | 40 m/s | 25.12 / 73.63 s | 24.18 / 41.14 s | 1.2294% | 57.7% | 68.15 GiB |

Tested anchors is the fraction of the full solver’s bond checks that PPT evaluated. Reused rays include only previously recorded power intervals that remained valid. Lighting is updated on each use.

## Where the view matters

Times below sum the same shot across all launches in this report. Only the chase camera moves every frame. Damage and the number of moving fragments also vary between shots.

| Camera | PPT / full physics | PPT / full rendering | Reused rays | Overall speedup |
|---|---:|---:|---:|---:|
| Fixed A | 2.05 / 30.29 s | 5.76 / 9.08 s | 91.9% | 5.03× |
| Third person | 17.71 / 74.36 s | 23.20 / 21.81 s | 0.0% | 2.35× |
| Fixed B | 8.47 / 37.82 s | 9.53 / 18.63 s | 53.4% | 3.14× |
| Return to A | 4.49 / 34.59 s | 6.70 / 18.32 s | 97.7% | 4.73× |

## What a spatial index and optical reuse save

These controls use the same active tiles as PPT, scan every detached fragment each tick and advance all active orientations. The second also retains unchanged ray intervals.

| Diameter | Launch | Full | Indexed eager | Eager + reuse | PPT |
|---:|---:|---:|---:|---:|---:|
| 16 m | 40 m/s | 58.13 s | 12.65 s | 10.48 s | 8.75 s |
| 128 m | 40 m/s | 72.00 s | 25.38 s | 20.04 s | 19.87 s |
| 1024 m | 40 m/s | 114.77 s | 70.57 s | 52.51 s | 49.30 s |
