# What does the deadline save after matching debris culling?

This comparison uses the paired-road dynamics and direct first-hit renderer from the MatrixCity study. It keeps the same physical model, camera access and kernel family across all methods. The central test is whether deadlines on the physical state still save time after a competitor has already culled debris by last use and selected driver roads by reachability.

[Protocol fixed before timing](PROTOCOL.md) · [CUDA implementation](match.cu) · [CPU audit](analyze.py) · [Tables](results/tables.md) · [Raw runs](results/)

With the scene resident, median time for the 10,240-tick waterfront recording fell from 1,189.60 ms under F to 501.97 ms under P. H already reached 515.20 ms. P avoided 39.5% of the driver updates left by H, and ran 1.026 times as fast by the paired median. The held-out path gave 1.034 times H's throughput. The map asked for every street through the final tick, eliminating any opportunity to cull history. The paired F/P ratio there was 0.996 with a 95% resampling interval from 0.990 to 1.001.

Cold setup can dominate these comparisons. Starting at the archived road cache, the waterfront run including model load and timing resources took a median 1.878 s for F and 1.191 s for P. Starting instead with the raw full30 checkpoint and existing CSR requires a one-off 258.0 s in this environment, of which 253.9 s was USB input and memory packing. Reusing the prepared data is integral to the fast path.

## Definitions

A driver is the coupled state of two lane-constrained balls, their support and release masks, and the outgoing pressure signals. A grain is a detached site. The driver influences grains, while grains cannot push a ball, fracture another site or transmit a pulse. Both grains and balls can be seen. Every ball and its sites remain inside their road footprint. Street pairs are disjoint in the image. The pressure links follow chain order, independent of map distance.

Let L be each street's last camera overlap in ticks. Let D be the entrywise maximum of zero and all target L values minus 960 times the chain distance. If street i at updated tick t can affect a target at tick u along k links, then t + 960 k ≤ u ≤ L of the target. Thus D covers every outgoing pressure sample read by a retained street update. Each update takes both balls together and retains all preceding ticks. Before tick 960 the pressure input is zero. The initial state, local site order and shifts are fixed by the checkpoint, launch seed and tick. These conditions make the retained driver states equal to the full states by induction. Grain states agree through L because they use those same drivers and their own local history. All work boundaries are multiples of four ticks, so four-tick launches need no interpolation.

| Rule | Grain simulation | Drivers |
|---|---|---|
| F | Every street | Every street |
| R | Every street ever requested, through the entire horizon | Every street |
| L | Through L | Every street |
| H | Through L | Every street with D positive, through the entire horizon |
| P | Through L | Through D |

H sets omitted exterior wave slots to zero. Its state **after** D can diverge from the full state and is never needed to compute a requested observation. This stronger fixed-region control gives last-use culling to the baseline. A future demand outside the plan would require new analysis and possibly replay.

All paths are known. The benchmark computes the plan from conservative road and camera rectangles. Consecutive identical rectangles reuse a list. The H and P methods use two linear sweeps for the driver deadlines. The CPU rebuilds GPU queues only when a grain or driver deadline expires. These are the same lane lists as rebuilding active queues each sample on a fixed plan, with fewer duplicate copies. F uses the full dispatch directly. When the whole city is visible, all methods dispatch the same kernels. The camera resolves only the requested area for all timed methods. Untimed validation compares the cropped output of **each** method, including F, to a separate uncropped full world at every sample. It checks every requested 64-bit first-hit key, packed RGB value and both balls' recorded state on every intersecting street. It does not assert identity of unobserved history.

The held-out route changes both the motion of the camera and the assignment of launch speeds. The deterministic hash receives the original half-road index plus 731 instead of 13. This shifts an overlapping sequence of speeds to different streets. It tests a new scenario on the original map. Repetitions are timing measurements on identical inputs, not independent samples of worlds or a causal comparison of speed distributions.

## Recheck recorded evidence without a GPU

From this directory, with Python 3.10+ and NumPy, run

```sh
sha256sum -c protocol.sha256 results/source.sha256
python3 -B analyze.py --check
```

The audit reconstructs every rectangle and evaluates all source-target deadline pairs directly. It checks the method order, number and timestamps of samples, work counts, agreement logs, sums of CUDA intervals, and timing consistency before computing ratios. The raw trial and frame CSV files together supply these checks. Use `--write` to regenerate the JSON and Markdown summaries and `python3 -B tables.py` to build the LaTeX tables from the summary. The local `roads.json` is identical to the upstream road-selection report. For a source check, run `sha256sum -c /absolute/path/to/matched/city.sha256` from the city source directory.

## Check the GPU solver without the checkpoint

With the compiler and headers specified below, run `bash build.sh` and `python3 -B smoke.py`. The latter generates 24,576 synthetic sites on the original road layout and compares all five methods to uncropped full simulation over 1,024 ticks. Expect 39,494,400 keys and 25,088 ball states to match per method. Allow 12 GiB free GPU memory for the inherited contact tables across six simultaneous validation worlds. This is a functional check. Use the actual checkpoint to reproduce timings.

## Repeat the GPU study in a fresh copy

The source tree must contain `city/` alongside `experiments/` or one level above its parent. Set `CITY_SRC` to an absolute path to override. Use CUDA 12.8, C++17 with OpenMP, OptiX 9 headers, GNU time, flock, Python and NumPy. Set `OPTIX` to the include directory and `ARCH` to the architecture if different from sm_120. The data source is the complete Big City full30 checkpoint and the stable CSR ordering from the city stress inventory. Follow the city stress instructions through the creation of `ids.bin`. Neither checkpoint nor site cache is in this distribution.

```sh
export FULL30=/absolute/path/to/full30
export INDEX=/absolute/path/to/data/stress
export OPTIX=/absolute/path/to/optix/include
export RESULTS=rerun
bash build.sh
bash project.sh
bash run.sh
python3 -B analyze.py --folder "$RESULTS" --write
```

Projection streams the original xyzr and affine records, permutes their XYZ and 12 color coefficients into CSR order in host RAM, and invokes the existing overhead cache kernels unchanged. It omits the unused normal and density channel. Allow 80 GiB free RAM during projection, 20 GiB free GPU memory for the six-world validation and 1 GiB temporary disk space. A timed process stores only one world. The host copies a four-byte packed RGB pixel for each sample. Encoding, display and disk persistence of the frames are excluded. Launch `bash run.sh 0` for the first case alone, followed by `python3 -B analyze.py --folder "$RESULTS" --cases shore1024`. Retain a fresh results folder for each independent replication.

## Interpreting measurements

Per-trial wall time includes plan discovery, queue uploads, clearing all pressure slots and contact counters, GPU launches, blocking readback and queue disposal. It excludes shared world setup and the timing harness allocations. CUDA road and draw events are recorded in the same run. Their intervals can include GPU scheduling delays and command submission gaps. Per-frame times exclude the one-time plan and reset. Each timing invocation performs 128 warmup observations per rule. Repetitions are time-adjacent, with order balanced across ten paired blocks. Bootstrap uncertainty is descriptive of these trials on a shared GPU. It does not estimate variation over scenes or hardware.

Device bytes are the peak requested cudaMalloc payload, including unused arrays in the inherited solver. They exclude the driver context, event storage and allocator overhead. The host number is the peak Linux process RSS through each trial, so it can include earlier trials and input preparation. Pinned readback bytes are reported separately. All methods retain world-sized buffers and a pressure array sized for 10,240 ticks even on shorter recordings. There is no bounded-memory claim.

The loaded and cold estimates add shared scene loading and allocation costs to each wall trial. The cold estimate also adds the one-time full30 projection, including USB access and the in-memory pack. They exclude checkpoint training, original inventory creation, road selection, compilation, warmup and validation. The camera sampling density is one vertical ray per 2 m. The citywide recording moves over 100 GB of packed pixels per method per trial. Compare paired methods within a case. A ratio above one favors the denominator.
