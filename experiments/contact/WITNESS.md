# Which epochs did the observation require?

This CPU audit replays the full reference from launch commands and reconstructs the required prefixes after the run. It uses the same discrete physics as the CUDA program. The scheduling calculation is independent. No reference trajectory or audit output feeds the online solver.

## Reproduce

From this directory, compile with a C++17 compiler. OpenMP is optional. Disable floating point contraction to match the measured CUDA build.

```bash
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp witness.cpp -o /tmp/ppt-witness
OMP_NUM_THREADS=4 /tmp/ppt-witness --quick
OMP_NUM_THREADS=4 /tmp/ppt-witness > /tmp/observed.csv
diff -u witness.csv /tmp/observed.csv
```

The three quick cases exercise the hidden launch. The full command also checks the fixed views, size and time sweeps, the surprise cut, the survey and held-out motion. To compare with the 32 archived GPU cases, run

```bash
OMP_NUM_THREADS=4 /tmp/ppt-witness --check results > /tmp/compared.csv
diff -u witness.csv /tmp/compared.csv
```

Use `--quick --check results` for the intervention cases alone. Verification checks the six exact schedules, every repetition's work, missing input requests, maximum stack depth and retries, the GPU solver's state and image mismatch counts, and each archived first-repetition row-zero log against the CPU simulation. Log comparisons use the positions at the printed precision, event digest and counters. The GPU benchmark separately compares all requested state bytes and uncompressed pixels. The witness does not time the GPU or independently implement the impulse law.

## Retrospective calculation

Each row is a directed ring of chambers. Epochs start at 1 and span 16 ticks. At a motorized wall, chamber i in epoch e reads the same row of chamber i+1 at the end of epoch e−2. The two initial input values are zero. Within one epoch, all motorized contacts use one common bit. The event that first needs this bit is discoverable before reading it.

Let Mᵢ(t) be the latest epoch through t containing at least one motorized contact in the full simulation, or zero. Each request through epoch t raises the chamber's cached deadline Dᵢ to t if necessary. The extra history required from its neighbor extends through

    Pᵢ(t) = max(0, Mᵢ(t) − 2).

Propagate this request in cyclic order until a deadline already covers it. This works because each chamber is advanced from a prefix and saves each epoch's outgoing bit. Covering the latest read covers every earlier read. A new demand strictly decreases the time index on each hop, even across a cycle. The sum of the resulting deadlines counts committed chamber epochs. This is the least prefix set closed under these realized reads for this update and caching rule. A different solver could exploit additional algebraic structure or prove that a bit has no observable effect.

Replacing Mᵢ(t) with t at every coupled chamber gives the delay-only `prefix` comparison. For a fixed view its total equals `last`. At epoch e of an R-epoch recording that schedule processes min(n, 1 + floor((R − e)/2)) chambers per row, or one in the uncoupled case. In the first four exposures only A is requested from chamber zero of row zero in a narrow view. The conditional kernel evaluates its certified free flight there, then catches up on the fifth request. All other rows are queried normally. At the surprise cut the earlier prefixes remain cached.

Each new motor epoch in a requested prefix causes a missing-input request only if the neighbor's earlier cache did not already cover its e−2 bit. On returning around a cycle, the root already supplies that earlier bit. The audit counts these requests from prefix differences in the recorded motor epochs. The longest path of newly extended deadlines in a single request gives the maximum number of suspended parents. Each chamber has only one possible source. The conditional solver discards one partial attempt per missing bit. The conservative solver requests the bit before attempting the epoch. Epoch commits exclude failed attempts. Timings include them.

## Work and imbalance

The first seven fields in [witness.csv](witness.csv) identify each case. Coupling 0, 1 and 2 means independent, west wall only and all walls. Views 0, 1 and 2 mean a fixed district, a late cut and all districts.

- `full`, `region`, `last`, `prefix` and `demand` count committed chamber epochs. Forward activation has the same count as full here.
- `motor_epochs` counts full-reference chamber epochs with a motorized contact. `read_epochs` counts those within the conditional prefixes after the two initial epochs. `p_requests` and `d_requests` count missing inputs for the two prefix schedules.
- `reveal`, `cut` and `back` give conditional commits across all rows at exposure 5, at the first switched exposure and at the first exposure back. The last two are zero in recordings without a cut.
- `p_span` and `d_span` sum the largest number of commits made by a single row at each exposure. `p_peak` and `d_peak` give the largest such row load in any one exposure. These diagnostics apply to the measured serial-per-row kernels with an exposure barrier. They omit retries, divergent paths and device costs.

At 1,024 districts and 10,240 ticks with seed 17, the delay-only schedule balances 6,574,080 commits across 64 rows. Its summed longest-row load is 102,720. Conditional reads reduce total commits to 990,038 with one motorized wall and 3,089,225 with four. Their summed longest-row loads rise to 653,807 and 1,382,650. This post-hoc diagnostic explains how reducing total work can coincide with a longer serial path. It is not a GPU time estimate.

## Edge checks

The audit tests signed zero in the tangential velocity, a simultaneous corner hit resolved in axis order, same-tick equal-radius contacts resolved in pair order, coincident centers, and three release times. Small cases cover 252 combinations of chamber counts, coupling, view and horizon, including single-chamber cycles, the first two epochs and the first replay. The full replay rejects nonfinite state. Exact agreement is scoped to the declared discrete update, initial conditions, order and floating point settings.
