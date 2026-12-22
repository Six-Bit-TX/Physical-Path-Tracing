# Continuous dispatch sensitivity

The [primary wave study](../README.md) found large variability in very short synchronized GPU recordings. This separate experiment tests the same full and online wave kernels after at least 1.5 seconds of ordinary warmup per case. Keep both studies when reporting the result.

## Check the data

Run from this directory with Python 3.10 or newer. The CPU audit validates all six case configurations, source digests, run order, analytical work counts and reported byte comparisons. It also reconstructs the published timing summaries from each of the 153,600 frame latencies and the per-run records. The raw observed states and pixels are compared in RAM during a fresh GPU run and then discarded.

```sh
python3 -I -S -B analyze.py results
```

To repeat all 120 ordered pairs under the [frozen protocol](protocol.md), use a CUDA-capable GNU/Linux system with about 7 GiB free host memory. CUDA 12.8 and sm_120 were used for these measurements. The scripts depend on ../wave.cu and ../../contact/contact.cu. The staging directory remains separate from earlier timing runs.

```sh
python3 -I -S -B build.py sm_120
bash run.sh rerun
python3 -I -S -B analyze.py rerun
```

## Comparison with the primary benchmark

The kernel source, application model, input dimensions and timer boundaries are identical to the first wave study. The build script checks the original source and replaces the host output vector construction with ownership transfer of preallocated buffers. It replaces the trial driver to run full-workload warmups, then twenty ordered pairs of F and W per case with no intervening scoring, printing or reference runs. All outputs survive in host RAM until grading against a separate forward run after the batch. This retained host history is measurement overhead. The CUDA ledger counts allocations for the solver separately. Each case holds the shared advisory GPU lock during its own warmup and batch. No hardware clock changes are applied.

In [summary.csv](results/summary.csv), FW and WF denote medians of F time divided by W time when F is first and when W is first, respectively. Other ratios pool both orderings. Values above one favor W. Time fields are in milliseconds. The primary summary uses per-trial median timing statistics with minimum and maximum paired ratios. Cut and return columns refer to observations 481 and 561, including in the fixed cases where no cut occurs. The reported worst latency is a single frame across all measured runs for that schedule and case.

## Result

All 240 measured runs agreed byte for byte with their reference on 40,960 requested state records and 36,864,000 packed pixels per run. Warmup lasted 1.506 to 1.584 seconds per case. All six ranges of paired recording ratios crossed 1. Normal warmup and continuous dispatch did not yield a stable timing order.

| Route | Motor | F ms | W ms | Median F/W [range] | W faster |
|---|---|---:|---:|---:|---:|
| Fixed | None | 40.05 | 35.53 | 1.248 [0.454, 2.396] | 14/20 |
| Fixed | West | 46.85 | 33.65 | 1.196 [0.433, 2.808] | 16/20 |
| Fixed | All | 39.69 | 39.77 | 1.153 [0.410, 2.712] | 13/20 |
| Cut | None | 39.49 | 36.17 | 1.093 [0.394, 2.705] | 14/20 |
| Cut | West | 40.02 | 44.53 | 0.994 [0.382, 1.742] | 9/20 |
| Cut | All | 39.37 | 42.70 | 0.955 [0.408, 2.234] | 5/20 |

The west-wall fixed median F/W changed from 0.799 in the first study to 1.196 here. With all motors active on the held-out cut, W took 6.187 ms at the reveal and 1.316 ms on return, compared with F at 0.061 ms for both. This short inspection workload offers evidence for work reduction and the cost of replay. The observed variation limits conclusions about a consistent throughput gain.
