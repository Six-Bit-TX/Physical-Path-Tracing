# Rebuild the city figures

The [graphics instructions](../../REPRODUCE.md#3--regenerate-the-graphics) use the supplied [inputs](inputs/) directly. No city checkout or second GPU run is needed. The scripts use an independent [Python environment](requirements.txt) and the [bundled fonts](fonts/). Run [build.py](src/build.py) followed by [check.py](src/check.py).

The four-sheet proof appears in `output/pdf/Physical-Path-Tracing-Figures.pdf`. That directory also contains standalone figures. The build writes accessibility descriptions and captions in `output/tex`, PNG previews in `output/png` and an editable pipeline in `output/svg`. The identifiers below refer to the original collection. Manuscript numbering can differ.

| Figure | What it shows | Where to check |
|---|---|---|
| 01 · Query | A three-ball crossing with one hidden predecessor | [Launch records](inputs/hit_inputs.json) and [delayed control](inputs/late_inputs.json) |
| 02 · Fracture | A 64 m ball and the damage seen on return | [Native frame](inputs/ppt_360.png) and [measurements](inputs/stress_frames.csv) |
| 03 · Pipeline | A planned view mapped to GPU queue operations | [Generator](src/pipeline.py), [planner](../overhead_query.cu) and [queues](../overhead_queues.cu) |
| 04 · Deadlines | Street histories required by the waterfront camera | [Street placement](inputs/roads.json) and [camera positions](inputs/cameras.json) |
| 05 · Intervention | Removing the incoming pressure changes visible trajectories | [Position errors](inputs/causal.csv) |
| 06 · Scaling | Activity, duration and the distinction between batched physics and a live loop | [Measurements](inputs/measurements.csv) and [live run](inputs/live.json) |
| 07 · Coverage | Six camera paths, including a view of the entire city | [Original queue measurements](inputs/queues.json) |
| S1 · Fidelity | A global image score can mask local failure | [Pixel error audit](inputs/audit.csv) |
| S2 · Latency | Work deferred until an unexpected camera cut | [Reveal trace](inputs/predict_reveal.csv) |

Figure 07 uses four GPU-only trials per path. The [matched schedule study](../../experiments/matched/) adds stronger controls, planning and synchronous readback with ten paired trials. Its wall times have a different scope. The [hidden-launch intervention](../../media/contact-figure/) has its own disk solver and graphics script.

The optional [collector](src/collect.py) expects full archived outputs including original image sources. Those large files are excluded from this repository. Rebuilding the proof needs only the supplied inputs.
