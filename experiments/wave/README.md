# A parallel wave for live contact queries

A 16-tick epoch on chamber i may read a one-bit signal from chamber i+1 two epochs earlier. If the requested chamber changes without warning, some previously skipped epochs must be reconstructed. This experiment tests whether doing extra conservative work can shorten serial catch-up. It reuses the [contact solver](../contact/contact.cu) and [its declared dynamics](../contact/protocol.md). All filenames here are relative to this directory.

## Scheduling the active chambers

Let h[i] be the largest committed epoch on ring column i. All 64 independent rows use the same wave schedule. Given the current root j at exposure r, increase h[j+d] to at least max(0,r−d), with 0 ≤ d < N and indices taken modulo N. For uncoupled chambers visit just d = 0. Keep completed state and previously emitted signals.

If the root stays fixed, enqueue one GPU wave per exposure. On a change, launch successive waves v = h[j]+1,…,r. Wave v assigns one thread to each row of each chamber at d < min(v,N). A thread skips epoch t = v−d if already computed. Otherwise, it advances one epoch, stores the resulting state and outgoing bit, and advances its cursor. A single stream orders the launches. Only the final wave returns the requested view. The method never inspects future poses, commands, contacts or reference trajectories. The launch driver sees the benchmark dimensions, including total length to allocate the output buffers.

**Why a wave can run concurrently.** The saved frontier obeys h[i+1] ≥ h[i]−1 initially. Every previous requested profile and their pointwise maximum satisfy the inequality, including wraparound. Before the first wave for a changed root, h[j+d] ≥ h[j]−d. Each later wave raises the previous profile by one or retains a larger saved cursor. Thus any pending update at t has its own state at t−1, and its neighbor already has t−2. At the wrap boundary, the root is at least as far along as the required neighbor. Nonpositive signal epochs are zero. No thread reads another thread's current write. The offline CPU test checks this dependency inequality against a snapshot taken before each wave and compares every committed record with forward simulation. It uses the same physical law. It tests the scheduler, not the realism of that law.

**Cost.** A fixed coupled root through R exposures advances 64 times the sum of max(0,R−d) over d = 0,…,N−1. A known last-use horizon requires only max(0,R−2d) at each d. A fixed root at R = 640 and N = 1,024 consequently advances 13,127,680 chamber epochs in W versus 6,574,080 in L and 41,943,040 in F. For the surprise route take the maximum of the final root-zero profile at 640 and the root-512 profile at 560. W has one chamber per thread. The serial contact implementation uses one executing lane per row and discovers which inputs are needed at runtime. These layouts have different numbers of active threads and different access patterns. Their elapsed-time contrast includes all of those differences.

## Reproduce

From this directory with a C++17 compiler and Python 3.10+ standard library, run

```sh
make offline
./offline
python3 -I -S -B analyze.py results
```

The offline test compares 186,876 successful updates in 216 small cases, including arbitrary cuts and frequent wraparound. The analysis checks six cases, repeated output equality flags, exact update counts, timing quantiles and each timing trace. Raw RGB and state buffers were compared in memory and discarded. The CSV alone cannot reconstruct these buffers. Use the CUDA path to repeat the full comparison.

```sh
make wave ARCH=sm_120
bash run.sh rerun
python3 -I -S -B analyze.py rerun
```

The script uses GNU/Linux, Bash, GNU sha256sum, flock, CUDA 12.8 and a C++17 host compiler. Use the architecture supported by your GPU. The reported device was an RTX PRO 6000 Blackwell Workstation Edition. The lock serializes cooperating studies. It cannot isolate external users or fix hardware clocks. The CUDA command reads no scenes or previously computed results and checks that its solver matches the frozen source digest. Trial data are always written to a new destination.

## Reading the tables

[The protocol](protocol.md) fixes the six cases before timing this follow-up. Cases 0, 1 and 2 use the fixed camera, cases 3, 4 and 5 the surprise. Coupling 0, 1 and 2 respectively indicate no motors, west-wall motors, and all-wall motors. Camera positions in the surprise sequence change at exposures 481 and 561. The labels cut and return in the data refer to those two frame numbers even in the fixed run. In surprise tests, the L control assumes no available future poses, so it advances the full world like F. Differences between L and F there measure execution variability.

- Each case CSV has ten triplets of F, L and W. The trial order is shuffled within each triplet. A fresh forward oracle runs after all three timed methods. It receives only the same initial parameters. Zero errors indicate byte equality of all 64 selected records and 57,600 packed pixels at every exposure, for a total of 40,960 records and 36,864,000 pixels per trial.
- The wall timer includes CUDA buffer allocation and initialization, scheduling, physical updates, rasterization and synchronized readback. Event objects, host output vector allocation, program startup, teardown and comparisons are outside the wall timer. The wait-and-copy interval overlaps pending kernel execution. Do not add it to GPU event intervals. Device bytes count requested buffer allocations only, including a world-sized signal history. Host high water RSS is process-wide and includes previously retained verification buffers.
- In [summary.csv](results/summary.csv) time fields are medians across ten runs, including medians of per-run quantiles. worst_ever_ms is the largest single latency. misses counts frames exceeding 1000/30 ms over the ten trials, excluding initialization. paired_time_over_wave is the median of the run-wise ratio of the given method's elapsed time to W. Values above one favor W. Min and max are observed extremes. For W the comparison to itself is always one.

## What one parallel wave guarantees

Assume a conservative lag-two read at every update, consecutive prefix storage per chamber, one parallel dispatch per exposure and no within-dispatch dataflow between chambers. Suppose the root stays fixed without a known end. At exposure r+d the root will need its d-hop ancestor at epoch r−d. Each intervening dependency needs a separate dispatch boundary. Hence that ancestor must already be ready after exposure r. The shortest directed ring distance d gives the strongest bound for that chamber. W reaches this lower bound from an empty history. The result describes required prefix length in this particular scheduling model. A known last exposure, dynamic tests that skip unused reads, or extra dispatches can reduce that length. A root change can require many dispatches to restore the invariant around the new root.

## Measured result

All 180 GPU trials matched the fresh oracle on every observed state record and raw pixel. All 115,200 timed frames stayed below 33.33 ms. The W buffer request was 48,733,184 bytes. Total times include the observation and readback at this small inspection resolution. Each row shows medians of ten recordings and the range of ten paired elapsed-time ratios.

| Route | Coupling | F ms | L ms | W ms | F/W paired [range] | W faster than F |
|---|---|---:|---:|---:|---:|---:|
| Fixed | Independent | 43.37 | 32.28 | 31.41 | 1.373 [1.245, 2.173] | 10/10 |
| Fixed | West | 39.70 | 32.52 | 51.18 | 0.799 [0.478, 2.869] | 3/10 |
| Fixed | All | 39.80 | 39.50 | 34.53 | 1.142 [0.561, 2.886] | 6/10 |
| Cut | Independent | 53.69 | 45.32 | 42.94 | 1.049 [0.661, 2.081] | 8/10 |
| Cut | West | 39.39 | 40.16 | 39.97 | 0.989 [0.399, 1.953] | 3/10 |
| Cut | All | 39.34 | 63.54 | 57.16 | 0.748 [0.453, 0.990] | 0/10 |

The fixed independent view consistently saves time. Under coupling, W reduces the number of committed updates versus F, but the timing order varies. In the strongest surprise case W performs 22,577,152 updates and takes a median 6.355 ms on the first cut compared with 0.060 ms for F. The saving in total work does not guarantee low reveal latency. In this case F and L issue equivalent full-world work and differ substantially in wall time, so small elapsed-time ratios on this shared GPU deserve caution.
