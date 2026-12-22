# Sixty seconds of destruction in MatrixCity

Each pair simulated 7,200 ticks at 120 Hz and produced 1,800 synchronized 1280 × 720 images. Wall times include simulation, observation, acceleration structure updates, tracing and readback. They exclude loading, encoding and scoring. The speedup is full time divided by PPT time. See [methods](../../STRESS.md), [measurements](summary.csv) and [shot detail](shots.csv).

| Diameter | Launch | Broken | PPT | Full | Speedup | FPS, PPT / full | PPT P95 | Late | Min dB, RGB / damage | Return area |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [16 m](16_14) | 14 m/s | 15,450 | 6.88 s | 15.52 s | 2.26× | 261.8 / 116.0 | 8.00 ms | 0 | 119.36 / ∞ | 5.65% |
| [16 m](16_30) | 30 m/s | 61,856 | 7.59 s | 15.74 s | 2.07× | 237.1 / 114.3 | 8.73 ms | 0 | 122.43 / ∞ | 6.43% |
| [16 m](16_40) | 40 m/s | 116,670 | 7.13 s | 16.01 s | 2.25× | 252.6 / 112.4 | 8.77 ms | 0 | 124.69 / ∞ | 7.31% |
| [32 m](32_14) | 14 m/s | 67,820 | 8.85 s | 21.36 s | 2.41× | 203.4 / 84.3 | 9.99 ms | 0 | 116.50 / ∞ | 8.76% |
| [32 m](32_30) | 30 m/s | 210,704 | 8.11 s | 21.11 s | 2.60× | 221.9 / 85.3 | 8.76 ms | 0 | 120.40 / ∞ | 10.64% |
| [32 m](32_40) | 40 m/s | 370,912 | 8.31 s | 21.25 s | 2.56× | 216.7 / 84.7 | 9.33 ms | 0 | 121.39 / ∞ | 11.29% |
| [64 m](64_14) | 14 m/s | 190,181 | 11.04 s | 19.00 s | 1.72× | 163.1 / 94.7 | 11.14 ms | 0 | 114.25 / ∞ | 11.65% |
| [64 m](64_30) | 30 m/s | 596,813 | 10.19 s | 18.30 s | 1.80× | 176.6 / 98.3 | 9.07 ms | 0 | 118.87 / ∞ | 13.60% |
| [64 m](64_40) | 40 m/s | 1,030,152 | 12.55 s | 18.31 s | 1.46× | 143.4 / 98.3 | 12.79 ms | 0 | 120.95 / ∞ | 15.04% |
| [128 m](128_14) | 14 m/s | 418,115 | 11.10 s | 22.21 s | 2.00× | 162.1 / 81.1 | 10.05 ms | 0 | 112.63 / ∞ | 14.26% |
| [128 m](128_30) | 30 m/s | 1,474,803 | 13.92 s | 22.28 s | 1.60× | 129.3 / 80.8 | 10.92 ms | 0 | 115.44 / ∞ | 20.86% |
| [128 m](128_40) | 40 m/s | 2,239,962 | 15.54 s | 23.24 s | 1.50× | 115.8 / 77.5 | 11.57 ms | 0 | 117.25 / ∞ | 24.99% |
| [256 m](256_14) | 14 m/s | 688,764 | 12.14 s | 22.68 s | 1.87× | 148.2 / 79.4 | 10.32 ms | 0 | 112.44 / ∞ | 10.64% |
| [256 m](256_30) | 30 m/s | 2,388,726 | 15.89 s | 25.88 s | 1.63× | 113.3 / 69.5 | 12.48 ms | 0 | 113.40 / ∞ | 15.44% |
| [256 m](256_40) | 40 m/s | 3,447,828 | 17.05 s | 26.79 s | 1.57× | 105.6 / 67.2 | 14.00 ms | 0 | 114.59 / ∞ | 17.03% |
| [512 m](512_14) | 14 m/s | 1,181,519 | 13.62 s | 25.76 s | 1.89× | 132.1 / 69.9 | 11.61 ms | 0 | 112.54 / ∞ | 6.04% |
| [512 m](512_30) | 30 m/s | 3,887,311 | 18.62 s | 31.59 s | 1.70× | 96.7 / 57.0 | 16.07 ms | 0 | 112.98 / ∞ | 10.66% |
| [512 m](512_40) | 40 m/s | 5,132,619 | 20.50 s | 35.45 s | 1.73× | 87.8 / 50.8 | 19.24 ms | 0 | 112.96 / ∞ | 11.44% |
| [1024 m](1024_14) | 14 m/s | 1,655,659 | 14.97 s | 27.83 s | 1.86× | 120.3 / 64.7 | 13.41 ms | 1 | 112.55 / ∞ | 2.92% |
| [1024 m](1024_30) | 30 m/s | 6,814,923 | 23.25 s | 36.58 s | 1.57× | 77.4 / 49.2 | 19.41 ms | 0 | 112.72 / ∞ | 6.11% |
| [1024 m](1024_40) | 40 m/s | 8,490,201 | 25.77 s | 44.69 s | 1.73× | 69.9 / 40.3 | 24.93 ms | 3 | 112.54 / ∞ | 6.61% |

Late counts frames over 33⅓ ms. The minimum is across the four separately scored shots. ∞ means zero RGB8 error before encoding. Return area measures the percentage of pixels that differ from the intact scene when both the ball and its shadow are hidden.

## Where the time went

| Diameter | Launch | Physics, PPT / full | Rendering, PPT / full | Tested anchors | Reused rays | PPT VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| 16 m | 14 m/s | 0.43 / 6.25 s | 6.44 / 9.27 s | 0.0015% | 59.0% | 67.19 GiB |
| 16 m | 30 m/s | 0.44 / 6.27 s | 7.15 / 9.48 s | 0.0063% | 52.8% | 67.19 GiB |
| 16 m | 40 m/s | 0.40 / 6.29 s | 6.73 / 9.72 s | 0.0159% | 38.8% | 67.19 GiB |
| 32 m | 14 m/s | 0.46 / 6.26 s | 8.39 / 15.10 s | 0.0055% | 57.7% | 67.21 GiB |
| 32 m | 30 m/s | 0.48 / 6.31 s | 7.63 / 14.80 s | 0.0164% | 51.4% | 67.21 GiB |
| 32 m | 40 m/s | 0.45 / 6.36 s | 7.86 / 14.89 s | 0.0365% | 37.7% | 67.21 GiB |
| 64 m | 14 m/s | 0.49 / 6.30 s | 10.54 / 12.70 s | 0.0195% | 53.9% | 67.78 GiB |
| 64 m | 30 m/s | 0.55 / 6.36 s | 9.65 / 11.95 s | 0.0401% | 46.7% | 67.78 GiB |
| 64 m | 40 m/s | 0.69 / 6.60 s | 11.87 / 11.71 s | 0.0771% | 35.9% | 67.78 GiB |
| 128 m | 14 m/s | 0.52 / 6.44 s | 10.59 / 15.77 s | 0.0589% | 55.7% | 67.78 GiB |
| 128 m | 30 m/s | 0.81 / 6.72 s | 13.11 / 15.56 s | 0.1270% | 52.9% | 67.78 GiB |
| 128 m | 40 m/s | 1.05 / 6.96 s | 14.49 / 16.28 s | 0.1705% | 49.8% | 67.78 GiB |
| 256 m | 14 m/s | 0.58 / 6.44 s | 11.56 / 16.24 s | 0.1337% | 57.6% | 67.78 GiB |
| 256 m | 30 m/s | 1.05 / 6.94 s | 14.83 / 18.94 s | 0.2850% | 55.1% | 67.78 GiB |
| 256 m | 40 m/s | 1.42 / 7.28 s | 15.63 / 19.52 s | 0.3223% | 54.0% | 67.78 GiB |
| 512 m | 14 m/s | 0.74 / 6.57 s | 12.88 / 19.19 s | 0.2706% | 58.6% | 67.78 GiB |
| 512 m | 30 m/s | 1.76 / 7.49 s | 16.86 / 24.10 s | 0.6489% | 56.9% | 67.78 GiB |
| 512 m | 40 m/s | 2.15 / 7.90 s | 18.35 / 27.55 s | 0.6571% | 56.8% | 67.78 GiB |
| 1024 m | 14 m/s | 1.01 / 7.46 s | 13.96 / 20.37 s | 0.4550% | 59.2% | 67.34 GiB |
| 1024 m | 30 m/s | 3.50 / 8.88 s | 19.75 / 27.70 s | 1.4758% | 58.3% | 67.93 GiB |
| 1024 m | 40 m/s | 4.16 / 9.68 s | 21.61 / 35.01 s | 1.4999% | 58.3% | 68.15 GiB |

Tested anchors is the fraction of the full solver’s bond checks that PPT evaluated. Reused rays include only previously recorded power intervals that remained valid. Lighting is updated on each use.

## Where the view matters

Times below sum the same shot across all launches in this report. Only the chase camera moves every frame. Damage and the number of moving fragments also vary between shots.

| Camera | PPT / full physics | PPT / full rendering | Reused rays | Overall speedup |
|---|---:|---:|---:|---:|
| Fixed A | 2.62 / 26.92 s | 38.85 / 69.49 s | 93.7% | 2.33× |
| Third person | 10.63 / 58.96 s | 138.43 / 124.48 s | 0.0% | 1.23× |
| Fixed B | 5.85 / 30.57 s | 48.19 / 74.77 s | 71.3% | 1.95× |
| Return to A | 4.04 / 29.32 s | 34.41 / 97.09 s | 98.6% | 3.29× |

## What a spatial index and optical reuse save

These controls use the same active tiles as PPT, scan every detached fragment each tick and advance all active orientations. The second also retains unchanged ray intervals.

| Diameter | Launch | Full | Indexed eager | Eager + reuse | PPT |
|---:|---:|---:|---:|---:|---:|
| 16 m | 40 m/s | 16.01 s | 9.98 s | 7.20 s | 7.13 s |
| 128 m | 40 m/s | 23.24 s | 17.65 s | 14.04 s | 15.54 s |
| 1024 m | 40 m/s | 44.69 s | 39.96 s | 24.50 s | 25.77 s |
