# Reproduce Physical Path Tracing

Choose the level of evidence you need. Run commands from the repository root in a clean Linux checkout. Each experiment has its own physical assumptions. Match inputs and the reference within that experiment.

## 1 · Verify the archive offline

The distribution manifest covers the source, examples and archived inputs. Verify it before making changes. Use real files with original LF or CRLF bytes, as supplied in the ZIP.

```sh
sha256sum --quiet --check SHA256SUMS
python3 -I -S -B examples/deadlines.py
python3 -I -S -B examples/readback.py
python3 -I -S -B evidence/archive/check.py
python3 -I -S -B evidence/envelope.py
python3 -I -S -B evidence/routes.py
python3 -I -S -B evidence/perspective/verify.py
python3 -I -S -B city/cinema/check_camera.py city/reports/cinema/giant.csv
python3 -I -S -B city/cinema/verify_giant.py --film city/reports/cinema/giant.csv
```

The deadline and archive checks recompute summaries from logs. The independent [graph check](evidence/envelope.py) tests 500 graph closures, 315 ring schedules and 20,515 six-exposure camera paths without reading those logs. These are finite checks of the scheduling rules.

The [city route audit](evidence/routes.py) recomputes live latencies on three routes and checks the order and timing of the separate planned waterfront trials. It reports the share of summed frame time in the first 256 frames. The live and planned results use different measurement boundaries.

The [perspective samples](evidence/perspective/) compare two return frames of a 1,024 m ball at 14 m/s. All three renderers keep the ball and shadow. The intact control suppresses destruction. On frames 1,440 and 1,799, both solvers change 3,288 and 6,762 pixels respectively against that control at an eight-level threshold in any channel. The total squared RGB differences between full and PPT are zero and one. These six 384 × 160 regions were selected retrospectively. They establish visible damage in this control only. The separate ball-free streams used for damage masks were discarded after scoring.

The film must reproduce seven fields of the one-district simulation at each of 1,800 sample times for both solvers. The eleven-field physics probe is also stored in [the telemetry folder](city/reports/cinema/). Logs cannot reconstruct raw images. They cannot establish measured real-time playback of the cinematic shot.

The [uniform launch sweep](experiments/contact/) sets the same delay of 0, 24 or 100 ticks in all chambers. Its short runs include full 320 × 180 RGB8 readbacks. The two README panels are the sixth sample, tick 96. The following example recovers one directly from the packed stream.

```sh
ffmpeg -nostdin -f rawvideo -video_size 320x180 -pix_fmt rgb24 \
  -i experiments/contact/results/n16_r12_c2_v0_s17_d0_full.rgb \
  -vf 'select=eq(n\,5)' -frames:v 1 hit.png
```

For the larger numerical audits use the standard library from the city directory.

```sh
cd city
python3 -B verify.py reports --no-video
python3 -B verify.py reports/refined --no-video
python3 -B event_verify.py reports/events
python3 -B district_verify.py reports/districts --no-video --extras
python3 -B stress_verify.py reports/stress --no-video --speeds 14 30 40
python3 -B stress_verify.py reports/challenge --no-video --diameters 16 128 1024 --speeds 40
cd ..
```

## 2 · Run new dynamics

The [encounter example](examples/encounter.py) needs the pinned Python environment in the [quick start](README.md). It checks poses and contacts on the CPU. For the hidden fragment intervention, use the separately implemented [conditional contact benchmark](experiments/contact/). The protocol distinguishes disk dynamics from the MatrixCity renderer. Its Makefile targets a C++17 host and a CUDA device build.

```sh
python -B examples/encounter.py
(cd city && python -B -m unittest test_crossing test_overhead test_score test_event_verify \
  test_event_rail.Oracle test_district_run test_district_score test_district_verify \
  test_stress_run test_stress_score)
make -C experiments/contact cpu
experiments/contact/cpu
(cd experiments/isolated && sha256sum -c source.sha256 && python3 -I -S -B run.py --check)
```

The first C++ program uses one uncoupled chamber. The [single-command check](experiments/isolated/) restarts a 16-district world with 64 rows per district and all-wall coupling. It changes only one striker in row zero and keeps every other launch on time. The CPU replay compiles a temporary C++17 driver with g++ and compares its output with [the eleven archived cases](experiments/isolated/results.csv).

- For district zero, delays of 0, 24 and 100 ticks reproduce the 12 original images per delay byte for byte. All 63 other observed rows agree with the on-time reference.
- For districts 1, 2, 4 and 8, each run delays a single remote launch by 24 or 100 ticks. Five of these eight runs change district zero's image within 128 exposures. Both four-hop interventions first differ at exposure 127. The 24-tick delay in district 2 and both delays in district 8 show no change within this horizon. The remaining 63 observed rows stay unchanged throughout.

The isolated replay also checks [one message from an earlier epoch](experiments/isolated/read.csv). In this 1,024-district check every launch is on time. At exposure 8, the wall motor in chamber zero reads one bit from chamber 64 at epoch 6. The intervention changes only the returned value. A's position differs at exposure 8, but the image first changes at exposure 13. The [raw pair](experiments/isolated/pair.rgb) contains these two 320 × 180 RGB8 frames from exposure 13, with the original first and the forced zero second. The CPU check regenerates both frames and counts 84 differing pixels.

For GPU validation run `(cd experiments/isolated && ARCH=sm_120 python3 -I -S -B run.py --gpu --check)`. The driver compares all observed state records and uncompressed pixels from GPU full and demand solves with the CPU reference. Only the CPU runs when `--gpu` is absent. This experiment supplies a correctness check, with no speed measurement.

Check the full ledger offline with the following commands. The contact analysis regenerates its summary tables. Run it in a fresh copy. The CPU witness reconstructs the scheduled work independently from the same physics. The matched audit recomputes all camera footprints and timing summaries with NumPy.

```sh
(cd experiments/contact && sha256sum -c protocol.sha256 results/source.sha256)
(cd experiments/contact && python -B analyze.py results)
(cd experiments/contact && g++ -std=c++17 -O3 -ffp-contract=off -fopenmp witness.cpp -o witness)
(cd experiments/contact && OMP_NUM_THREADS=4 ./witness --check results > compared.csv && diff -u witness.csv compared.csv)
(cd experiments/matched && python -B analyze.py --check)
(cd experiments/wave && make offline && ./offline && python -I -S -B analyze.py results)
(cd experiments/wave/steady && python -I -S -B analyze.py results)
(cd experiments/itinerary && python3 -I -S -B predict.py && python3 -I -S -B analyze.py results)
```

The [disk itinerary](experiments/itinerary/) has 640 exposures with nine changes of the requested district. The prediction script computes update counts and GPU dispatches from the [recorded route](experiments/itinerary/route.csv). No solver reads [the prediction table](experiments/itinerary/predicted.csv). Full forward (F), the wave (W) and the conservative prefix (Q) each receive the current request. Only the last-use comparison (D) has advance knowledge of future requests.

For a fresh GPU run of this itinerary, choose an unused output directory.

```sh
(cd experiments/itinerary && python3 -I -S -B build.py sm_120 && \
  bash run.sh rerun && python3 -I -S -B analyze.py rerun)
```

For a fresh GPU run of the original uniform sweep, use the commands below. Omit `--quick` for the full contact benchmark, which also includes scaling runs with zero launch delay. Use a fresh output directory to avoid reusing existing trials.

```sh
make -C experiments/contact contact ARCH=sm_120
python -B experiments/contact/run.py --quick --out rerun
```

CUDA deployment depends on a compatible GPU and driver. Do not run simultaneous timing jobs. Record GPU model, clocks, load, CUDA version and trial order along with raw frame times and hashes. The [matched schedule experiment](experiments/matched/) uses the city input described below. Its protocol defines the timing boundary and the five controls.

## 3 · Regenerate the graphics

Use a separate CPython 3.12 environment for the figure scripts. Install Poppler utilities including pdftoppm, pdftocairo and pdffonts on the host. The [graphics sources](city/paper/src) and [fixed inputs](city/paper/inputs) include the original timing tables and extracted image planes.

```sh
python3.12 -m venv .venv-figures
.venv-figures/bin/python -m pip install -r city/paper/requirements.txt
.venv-figures/bin/python -B city/paper/src/build.py
.venv-figures/bin/python -B city/paper/src/check.py
.venv-figures/bin/python -B media/contact-figure/build.py --verify experiments/contact/results
(cd media/contact-figure && sha256sum -c figure.sha256)
```

Inspect `city/paper/output/pdf/Physical-Path-Tracing-Figures.pdf`. The checker verifies dimensions, embedded fonts, allowed images and accessibility descriptions for the nine city figures. Figure numbering in the proof is local. The separate [contact plot](media/contact-figure/) rebuilds from 36 samples and verifies them against the RGB streams and state logs. Rebuilding these graphics uses recorded results and does not rerun the physics.

## 4 · Reproduce the city-specific GPU runs

Read the [checkpoint and build guide](city/README.md) first. The source export is intentionally separate because the checkpoint is large and access depends on the data owners. The original GPU was an NVIDIA RTX PRO 6000 Blackwell Workstation Edition. Different hardware, clocks and other users' jobs affect throughput.

| Source | Data required | Run guide |
|---|---|---|
| Uniform launch sweep and scaling | Generated state | [Contact experiment](experiments/contact/) |
| One changed launch | Generated state and the three original short RGB streams | [Single-command check](experiments/isolated/) |
| Lag-one wave | Same contact experiment and generated state | [Follow-up](experiments/wave/) |
| Moving disk camera | Generated state and recorded route | [Itinerary](experiments/itinerary/) |
| Two-ball lanes and shuffled pressure | City index and full30 | [Matched study](experiments/matched/) · [original benchmark](city/OVERHEAD.md) |
| Surface destruction | City index and full30 | [Stress test](city/STRESS.md) |
| District activity and feeders | Additional district crops | [Districts](city/DISTRICTS.md) · [events](city/EVENTS.md) |
| Three-body reconstruction | Crops only for rendering | [Crossing](city/CROSSING.md) |
| Giants film | City index, full30 and film runtime | [Film production](city/cinema/README.md) |

The [camera and seed configuration](city/reports/overhead/roads.json) fixes street selection. Retain the recorded trial order or use the seed specified by each protocol. CPU scheduling, GPU-only, end-to-end and offline rendering costs answer different questions. Compute image and mask errors before encoding. Keep runs with misses, cold starts and losses in the output.

For a quick GPU test without the city checkpoint, follow [the matched study](experiments/matched/) and run `bash build.sh && python3 -B smoke.py` from its directory. Allow 12 GiB free device memory. This exercises the GPU code on synthetic geometry with the recorded road placement. Only the complete city projection and timed runs can reproduce the road measurements in the README.
