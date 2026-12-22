# MatrixCity activity measurements

[Results and methods](../../DISTRICTS.md) · [All 18 pairs](summary.csv) · [Physics medians](physics.csv) · [180 trials](trials.csv) · [Audit](district_verify.txt)

Each scenario and size has timing manifests, recorded cameras, per-frame traces, final district states, raw-stream scores, return visibility counts and order-balanced timing blocks. The largest weak and strong cases include isolated-district controls. The three MP4s and local viewer are in the offline bundle. For a CPU-only audit, run `python3 -B district_verify.py reports/districts --no-video --extras` from the city directory. The numeric archive does not contain raw RGB frames.
