# What must a camera cut catch up?

This follow-up tests a prediction of the [wave scheduler](../wave/README.md) on a newly constructed camera route. The physical law, original GPU benchmark and earlier results remain unchanged. The camera has a fixed district target within each of ten segments. The first four exposures retain the previous benchmark's chase observation. All methods return the same 64 state records and one 320 × 180 image per exposure.

## Reproduce

From this directory, check the predictions and measurements offline with Python 3.10 or newer, using only the standard library.

```sh
python3 -I -S -B predict.py
python3 -I -S -B analyze.py results
```

The first command enumerates the required prefixes and independently simulates a virtual wavefront. The second checks the frozen hashes, trace lengths, order, dispatch counts, update counts, byte comparison results, per-frame timing, and all summary tables. Existing predictions and summaries must match exactly. Both checks can run from a read-only export. Raw frames and states were compared in memory. The exported CSVs preserve errors and timing traces without retaining the images. To repeat the comparisons on a CUDA-capable GNU/Linux machine with Bash, flock, sha256sum, NVCC 12.8 and a C++17 compiler, use

```sh
python3 -I -S -B build.py sm_120
bash run.sh rerun
python3 -I -S -B analyze.py rerun
```

Use an architecture supported by the device. The reported runs used an RTX PRO 6000 Blackwell Workstation Edition. Build the executable against the supplied sibling directories. The builder uses the existing [physical solver](../contact/contact.cu) and [wave kernel](../wave/wave.cu), replacing the preset camera lookup with a single current root argument. It derives the offline kernel from the full kernel by adding a last-use predicate. The timing driver in [itinerary.cu](itinerary.cu) obtains the current district from [route.csv](route.csv). Only the separately identified offline control plans with future requests. No physical solver reads [the work predictions](predicted.csv), a recorded trajectory or the full solution.

## Predicted foreground work

The ring contains N = 1,024 districts. Each has 64 rows, four planar disks per row and all-wall coupling. The initial seed is 31847. Each district may read the next district at lag two epochs. Every exposure follows 16 ticks. At exposure r the target is j. For each district i and a slope a, the predicted retained prefix through r is

```text
h_a(i,r) = max(0, max over earlier or current requests (k,s) of s − a × ((i−k) mod N))
```

Multiply the sum of the prefixes by 64 to get the number of committed chamber epochs. The schedules have different information and dispatch constraints.

- F advances every chamber on each exposure.
- Q is the conservative online prefix kernel. One lane per row traverses all possible predecessors with a = 2. Q raises only the prefix needed through the current exposure.
- W uses a = 1 to cover uninterrupted observation with one parallel dispatch per subsequent exposure. Its next virtual exposure is h_1(j,r−1)+1. It issues r−h_1(j,r−1) dispatches before displaying exposure r. This count refers to the wave implementation. It does not bound arbitrary approaches that allow serial work within a kernel.
- D knows the entire route. Two directed sweeps compute the final a = 2 deadline on the cyclic graph. D advances every potentially needed chamber up to its deadline in chronological order. At the end, D and Q perform the same total work. Their per-exposure schedules and information differ substantially.

The [protocol](protocol.md), route, solver source checksums and [predictions](predicted.csv) were frozen before timing. This route was designed to distinguish work from dependency depth after inspecting earlier scenarios. It does not sample real user behavior.

## Measurements

In each of ten randomized blocks we timed all four methods, then ran a fresh full reference. Every returned record and packed pixel matched in every trial. A separate instrumentation pass downloaded W and Q device cursors after every exposure. The measured cumulative counts, W first virtual exposure and W dispatch count matched all 640 predictions. The additional cursor transfers were excluded from timing. The timed runs record every W dispatch and validate setup and final work counts.

| Method | Committed chamber epochs | Update dispatches | Median wall ms | Worst frame ms | Misses above 33⅓ ms |
|---|---:|---:|---:|---:|---:|
| F | 41,943,040 | 640 | 56.571 | 0.900 | 0 |
| Q | 11,670,272 | 640 | 1120.564 | 186.688 | 30 |
| W | 22,604,800 | 1,504 | 68.106 | 4.185 | 0 |
| D, known path | 11,670,272 | 640 | 51.660 | 0.912 | 0 |

The [per-trial measurements](results/trials.csv) include device allocation and initialization, schedule construction, solver updates, rendering and synchronous readback. The wait-and-copy interval overlaps outstanding GPU work. Avoid summing it with CUDA kernel timings. The reported bytes count allocated device buffers. Process peak host memory includes retained validation records. Program loading, host result allocation, cleanup and numerical grading are outside the timer. A shared lock serializes cooperating GPU benchmarks. External activity can still affect short wall times.

The [recording summary](results/summary.csv) reports medians over ten trials, including per-run frame quantiles. The maximum and miss count cover all 6,400 exposures per method. The final columns show median, minimum and maximum paired ratios of method elapsed time to W, and the number of times W is faster. For Q this ratio was 16.499 [15.288, 18.989]. For F it was 0.855 [0.744, 1.042] with W faster once. The difference between Q and W includes thread layout, speculative work and scheduling overhead.

| Cut | Target | First virtual | W launches | W new epochs | W wall ms, median [range] |
|---:|---:|---:|---:|---:|---:|
| 161 | 4 | 157 | 5 | 50,880 | 0.134 [0.092, 0.211] |
| 193 | 0 | 161 | 33 | 8,448 | 0.397 [0.374, 0.510] |
| 225 | 1020 | 1 | 225 | 57,216 | 2.438 [2.335, 2.745] |
| 241 | 0 | 237 | 5 | 76,480 | 0.096 [0.090, 0.203] |
| 321 | 512 | 1 | 321 | 3,307,584 | 3.754 [3.394, 4.185] |
| 401 | 520 | 393 | 9 | 228,672 | 0.171 [0.165, 0.282] |
| 433 | 512 | 401 | 33 | 16,896 | 0.403 [0.378, 0.488] |
| 481 | 0 | 321 | 161 | 4,131,904 | 2.442 [2.239, 2.571] |
| 561 | 512 | 481 | 81 | 2,609,280 | 1.272 [1.198, 1.360] |

Both directional timing comparisons specified before measurement held here. The four-district reverse cut at 225 had similar work to the forward cut at 161 but many more dispatches and a higher median latency. The far return at 481 did more work than the jump at 321, yet needed fewer dispatches and finished sooner. Dispatch counts follow from the profile of saved epochs. Wall times are measurements specific to these kernels and this device. See [all per-cut comparisons](results/cuts.csv), [latency traces](results/frames.csv) and [device cursor observations](results/observed.csv).
