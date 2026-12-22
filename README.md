# Physical Path Tracing

**Observation-Driven Simulation of Large-Scale Physical Worlds**

**Tianyu Xiong**  
School of Computer Science, Northwestern Polytechnical University, Xi’an, China. Also with Omchor

[Project website](https://six-bit-tx.github.io/Physical-Path-Tracing/) · [Paper](https://six-bit-tx.github.io/Physical-Path-Tracing/paper.pdf) · [Demos](https://six-bit-tx.github.io/Physical-Path-Tracing/#demos) · [Acknowledgements](#acknowledgements)

[![2,048 Giants. An orange sphere towers over the waterfront. Blue spheres recede into the haze.](assets/giants.jpg)](https://six-bit-tx.github.io/Physical-Path-Tracing/#film)

*2,048 Giants.* The opening shot spans 64 × 32 rotated waterfront districts. Each reuses one GPU trajectory and the same fracture history. The spheres measure 1,024 m in diameter and do not interact across districts. Three minutes of footage show 60 seconds of dynamics at one-third speed. [Shot breakdown](city/cinema/README.md) · [Film credits](assets/CREDITS.md) · [Camera and physics records](city/reports/cinema)

**If a ball strikes another out of sight, when must the simulator solve that collision?**

Follow the orange disk A into a junction. An unseen striker C breaks a tether. The released fragment deflects the blue disk B into A at tick 96. Delay C by 24 ticks and A crosses the junction untouched. How much earlier motion must the observer recover to see the right outcome?

| Striker at tick 0 | Striker delayed by 24 ticks |
|---|---|
| ![Orange A and blue B in contact](assets/contact-0.png) | ![Only orange A is in the junction](assets/contact-24.png) |

These lossless frames and the [trajectory plot](media/contact-figure/contact.png) come from the [uniform launch sweep](experiments/contact/). Each run gives every striker the same delay. The [single-launch check](experiments/isolated/) changes only C in the tracked chamber. It reproduces all 36 frames across the three delays, while the other 63 observed rows stay unchanged.

**Can a single hidden district change this view?** We delayed one striker in district 1, 2, 4 or 8, testing two delays per district. Five of the eight commands changed the image in district zero. Both four-hop cases first changed the image at exposure 127. Three commands left the image unchanged through all 128 exposures. [Inspect all eleven local and remote outcomes](experiments/isolated/results.csv). This check tests correctness. The separate scaling runs start every striker on time.

## Try a camera in under five minutes

Python 3.10+ is enough for the first three commands. No checkpoint, package installation or accelerator is needed.

```sh
python3 -I -S -B examples/readback.py
python3 -I -S -B examples/deadlines.py
python3 -I -S -B examples/deadlines.py --view waterfront --ticks 1200
```

The first command verifies the three uniform delays from the lossless GPU streams. The second rebuilds the camera overlap and the backward pressure sweep from recorded road rectangles. It independently checks the deadline for every road against all possible targets. Try a shorter recording or change the link delay. The program prints archived GPU timings only for measured configurations.

At 10,240 ticks the waterfront view touches 49 streets. Propagating the deadlines adds 518 hidden streets and skips 457. The citywide view touches all 1,024. Timing columns printed by this example reproduce the [original queue experiment](city/OVERHEAD.md), which excludes setup and readback.

## What survives a stronger comparison?

In the [matched experiment](experiments/matched/results/tables.md), 2,048 balls run on those 1,024 interconnected streets for 10,240 ticks. Every method renders the same requested view. The region baseline already culls debris after last use and only advances the drivers that can reach the view. Planning stops each such driver after its last possible influence.

| View | Full (ms) | Planned (ms) | Full / planned | Region / planned [95% interval] |
|---|---:|---:|---:|---:|
| Waterfront | 1,189.6 | 502.0 | 2.375× | 1.026× [1.012, 1.053] |
| Scan | 1,193.6 | 570.1 | 2.102× | 1.045× [1.033, 1.067] |
| Held out | 1,178.6 | 609.4 | 1.950× | 1.034× [1.023, 1.068] |
| Entire city | 4,345.0 | 4,349.7 | 0.996× | 0.995× [0.993, 0.999] |

Times are median wall milliseconds per recording on an RTX PRO 6000 Blackwell. They include planning, reset, rendering and readback after shared scene preparation. The two ratios are medians over ten paired trials. Values above one favor planning. The interval resamples those pairs. Most of the gain comes from selecting where to simulate. Driver deadlines add a smaller benefit for local views, and the citywide view leaves no work to skip. See the [complete results](experiments/matched/results/tables.md) for all five methods, shorter recordings, latency and misses.

**When fewer updates take longer.** In the [strongly coupled disk test](experiments/contact/results/n1024_r640_c2_v0_s17_d0.trials), the contact solver commits 3,089,225 chamber epochs, compared with 41,943,040 for full simulation. Yet its median time is 8,450.5 ms against 40.1 ms over five trials. It has to retry 803,913 epochs and advances long chains serially. This recording follows one district among 1,024 for 10,240 ticks. The separate [wave experiment](experiments/wave/) tests a more parallel schedule that performs extra updates.

## Run a collision on the CPU

The C++17 harness first tests three launch times in one uncoupled chamber. The last command builds and runs the separate 16-district check with one changed command per intervention. Both use the same disk update as the GPU.

```sh
make -C experiments/contact cpu
experiments/contact/cpu
(cd experiments/isolated && python3 -I -S -B run.py --check)
```

In the hit case, expect release at tick 24, fragment contact at 56 and the A/B impact at 96. The two delayed launches miss the crossing. In the 16-district table, `first_rgb` gives the first exposure where the view differs from the on-time run. Zero means no difference within the recorded horizon.

The same check also tests [one delayed input](experiments/isolated/read.csv) in a 1,024-district world. At exposure 8 a wall contact needs a bit from epoch 6. Changing only that reply from one to zero moves A immediately. The first visible difference appears five exposures later, when 84 pixels change.

A separate three-ball street example tests an analytic shortcut for a single predecessor. This earlier experiment delays both incoming launches by six seconds.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B examples/encounter.py
```

The [analytic crossing](city/crossing.py) runs twice against a forward control. The query at 12.03 s reconstructs the earlier B/C contact at 10 s. A/B collide at 20.60 s. A body query alone finds the hidden dependency at 17.20 s. This geometry admits one earlier collision and analytic free flight. Zero integrated hidden ticks still requires bounds checks, event reconstruction and pose evaluation.

## How the solver spends work

![A camera plan sets a deadline per road. A backward pressure sweep splits GPU work into full, reduced and skipped updates.](assets/pipeline.png)

1. **Bind appearance to motion.** Breaking a physical anchor moves the attached optical samples. Returning observers can see damage.
2. **Find earlier causes.** For a known camera path, intersect the swept street bounds with each view. A pressure signal traverses one edge of a shuffled chain every 960 ticks. Propagate each last use backward to find the final driver update needed on each street.
3. **Advance and retain.** Update ball motion, fracture and pressure on the required streets. In the overhead model loose debris cannot affect those drivers. End debris updates after the last possible observation. A live camera can request missing history later and incur a stall.

The [GPU schedule](city/overhead_queues.cu) uses known views. The [late-cut experiment](city/overhead_predict.cu) uses live camera requests. The [report for each view](city/reports/overhead/predict.json) records the latency of returning to deferred work.

The [moving camera test](experiments/itinerary/) revisits districts in the disk model. Two four-hop cuts need 5 and 225 GPU dispatches for the wave schedule, with median wait times of 0.134 and 2.438 ms. The [work prediction](experiments/itinerary/predicted.csv) accounts for the direction of the move and the history already available. Online solvers see only the current request. The last-use comparison receives the full route in advance.

## Reproduce the research

| Question | Start here | What it tests |
|---|---|---|
| Can a hidden fragment redirect the next collision? | [Conditional contacts](experiments/contact/) | Online discovery in a controlled disk model |
| Can one offscreen launch change what we see? | [Isolated commands](experiments/isolated/) | A single local or remote change with all other commands held fixed |
| Are the deadlines conservative? | [Graph checks](evidence/envelope.py) | Independent closure and scheduling checks on small graphs and rings |
| Can the GPU execute independent requests together? | [Lag-one wave](experiments/wave/) · [Warmup sensitivity](experiments/wave/steady/) | Follow-up mapping for the contact model |
| How much work follows a camera cut? | [Disk itinerary](experiments/itinerary/) · [City routes](evidence/routes.py) | Predicted updates in the disk model and recorded street latencies |
| How much does scheduling add to regional selection? | [Matched schedules](experiments/matched/) | Cost of selection, pruning and deadlines with the same view |
| Does activity or the camera dominate? | [Districts](city/DISTRICTS.md) · [Events](city/EVENTS.md) · [Overhead](city/OVERHEAD.md) | Distinct traffic, coupling and observation models |
| Can a high PSNR hide lost motion? | [Fidelity audit](city/reports/overhead/audit.csv) | A frozen city scored 29.97 dB globally but 12.27 dB on changed pixels |
| What happens to a broken anchor? | [Impact runs](city/STRESS.md) · [Measured shots](city/reports/stress/shots.csv) | Characteristic scales, re-observation and damage |
| Can we see damage on return? | [Perspective samples](evidence/perspective/) | Compare the same ball and shadow with and without destruction |
| How were the figures made? | [Graphics and inputs](city/paper/) · [Contact intervention](media/contact-figure/) | Vector graphics, caption sources and recorded samples |

See [reproduction steps](REPRODUCE.md) for the offline audit, CUDA workflows, model access, storage needs and expected checks. The 1.44 billion sites in the MatrixCity export describe appearance. They do not represent 1.44 billion independently moving rigid bodies.

## Acknowledgements

We thank the researchers and developers whose work made the city experiments possible.

- **[VastVoro](THIRD_PARTY.md#city-rendering-and-film)** supplied the Big City reconstruction used in *2,048 Giants*. Its approach to paging inspired how we bring parts of the city into GPU memory.
- **[FlashVoro](https://six-bit-tx.github.io/FlashVoro/)** by Tianyu Xiong, Rui Li and Jiaqi Yang provided the OptiX rendering backend for the [early street experiment](city/README.md).
- **[Radiant Foam](https://radfoam.github.io/)** by Shrisudhan Govindarajan, Daniel Rebain, Kwang Moo Yi and Andrea Tagliasacchi showed how to trace rays through neighboring Voronoi cells.
- **[Power Foam](https://powerfoam.github.io/)** by Shrisudhan Govindarajan, Daniel Rebain, Dor Verbin, Kwang Moo Yi, Anish Prabhu and Andrea Tagliasacchi introduced the bounded, textured cells behind FlashVoro. The [upstream notice](licenses/FlashVoro-NOTICE.txt) records the code lineage.
- **[MatrixCity](https://city-super.github.io/matrixcity/)** by Yixuan Li and colleagues provided the aerial and street views used to reconstruct Big City.

The simulation also draws on Chenney and colleagues’ work on view-dependent dynamics and offscreen proxies, and on Smith, Mercer and Brock’s demand-driven simulator BACKSIM. The two passes that propagate street deadlines use Felzenszwalb and Huttenlocher’s one-dimensional distance transform. See the [scientific precedents](THIRD_PARTY.md#scientific-precedents) for the papers and their roles in the experiments.

[Prior work and component credits](THIRD_PARTY.md) · [Use and redistribution](RIGHTS.md) · [Citation record](CITATION.cff)

[BibTeX](citation.bib)
