# A one-minute rolling impact in MatrixCity

We want to know how much work an observer can avoid once a single impact displaces millions of particles. The main measurement is **elapsed time to simulate and render every frame**. A fast contact search helps only as far as the rest of the frame allows.

The original experiment used a street corner and a ball up to 8 m in diameter for ten seconds. Here we start south of the waterfront at x = −84 m. We move the launch farther south for each larger sphere so it starts clear of structures. The level support continues over the water. The course passes through the waterfront buildings toward downtown. Each launch starts from the intact city.

| Duration | Camera | Purpose |
| --- | --- | --- |
| 0–12 s | Fixed A | First impacts at the shore |
| 12–36 s | Third person | Follow the rolling ball and its wake |
| 36–48 s | Fixed B | Watch from above a later part of the route |
| 48–60 s | Fixed A | Check that the original damage persists |

The chase uses the current ball center. For smaller balls at high speed, fixed B looks down the wake from an opening beneath the roofs. Other fixed B views are aimed using a free-rolling distance estimate. Buildings can hide a small ball. The renderer keeps occluding surfaces beyond the near clip, which excludes site centers within 1.44 m of the eye or less than 0.10 m forward. A shot is an observation of one continuous trajectory, with no reset on a cut.

## What changed in the model

All comparisons in this experiment use the new GPU model. The original CPU solver used a free rigid ball, a local bond rule and iterative pair contacts. Its collision model and ten-second timings are a separate experiment.

* The conversion keeps all 1,440,672,488 original VastVoro Big City full30 sites. All 112,428,921 occupied one-metre bins participate in strain transfer. The 98,038,284 bins at or above z = 0 can break. The 14,390,637 bins below this level form a fixed substrate. Each site retains its center, support, normal, extinction and twelve directional color coefficients. A rigid fragment carries all of its sites.
* A solid steel sphere of density 7,800 kg/m³ rolls along a straight track at constant height above the 0.61 m support plane. No slip gives energy 0.7 M v². Each step debits the work of crushing anchors and striking debris, advances the ball, then applies rolling drag equivalent to multiplying its speed by 0.99993 every 1/120 second. Drag accounts for most of the speed change of the largest ball. The track and bed can exchange momentum. A broken anchor releases a 0.45 m contact proxy of mass 38 + 4 min(site count, 30) kg.
* Local strength varies deterministically with anchor ID. Direct hits deposit a pulse that depends on closing speed. The lowest pavement layer uses a pressure test. A pulse can break adjacent material through the six connected faces. At each tick one ninth of the leftover energy, rounded down in joules, goes to each occupied neighbor and the same amount stays local. Missing directions, fracture work and rounding losses contribute heat. A fraction of the surplus launches debris. Detached bins can still transmit a pulse through the foundation.
* Flying fragments encounter gravity, the bed, the ball, other fragments and intact material. A collision with intact material can return up to 1,800 J to its bond on the next tick. A shifted 1.15 m spatial grid selects at most one pair per hash bucket, then checks separation and closing speed. A hit applies equal and opposite impulses. This approximation can miss contacts in dense piles. Fragment spin is fixed in flight and stops on capture. Captured pieces stay on the bed. There is no structural support solve for overhangs.
* The city is a reconstructed surface. Its colors and site locations do not give measured material strength or building interiors. The tests measure agreement with this discrete simulation. They do not validate its predictions for a real demolition.

## What the observer can skip

The [CUDA implementation](stress.cu) uses one set of equations for all schedules. The [spatial index](stress_inventory.cpp) groups anchors into 1,268,251 tiles of side 8 m. There are 241,467,551 occupied face adjacencies. The index is independent of sizes, speeds, camera paths and fracture history.

1. **Forward propagation.** Each step checks tile bounds against the ball and follows arriving pulses. A nonzero pulse marks all destination tiles for the next step. The mark expires with its tick. A grain hitting a wall also marks that wall's tile. A tile that cannot receive a pulse or touch the sphere has an identity update for its bonds. Moving grains keep advancing even when invisible.
2. **Backward observations.** A view asks for fragments whose support can reach its frustum. For each, the query follows the spin interval back to its fracture tick and reconstructs its orientation from elapsed time and the capture tick. The [OptiX shader](stress_ray.cu) intersects the original supports in these rigid frames. It computes the lower envelope of the powers along each ray, clips the intervals against the site half-spaces, integrates extinction to 1% transmission, and applies directional color. The lit view and the ball-free diagnostic share a traversal.
3. **Persistence.** Broken IDs remove original geometry. Each released particle keeps its translation, velocity, spin axis, fracture tick and capture time, so the initial camera can return after 36 seconds away. For an unchanged camera the solver retains up to 32 contributing power intervals per ray. It invalidates screen tiles covered by the previous or current support of any moving, newly settled or newly detached particle. An opaque path ignores changes beyond its last contributing center plus a two-radius competition margin. A changed camera starts fresh. Unchanged paths still evaluate the current ball, shadow and occlusion. Longer paths retrace. The GPU packs paths requiring new intersections into adjacent lanes. It divides the scratch buffer among just these rays. A dense optical window exceeding the primary capacity goes into a compact retry list, with no dropped intersections. Whenever enough newly settled pieces accumulate, a separate persistent acceleration structure absorbs them. Both solvers use this structure.

The [packer](stress_pack.cpp) reorders the checkpoint by anchor and removes unused padding and the repeated constant radius. The three optical arrays total 63.39 GB in decimal units. Reconstructing the original files with the [round-trip test](test_stress_pack.cpp) reproduced all three [SHA-256 digests](reports/stress/stress_roundtrip.sha256).

A fully resident launch ran out of GPU memory on the shared 96 GB card. Both solvers now keep geometry, normals, extinction, settled state and the first 1,006,632,960 sites’ color coefficients in VRAM. The other 434,039,528 sites’ color coefficients occupy 9.70 GiB of pinned host RAM. The split follows the fixed order of the 8 m tiles along x. The shader can read these original coefficients directly across the bus, with all accesses during frames charged to rendering. The GPU ray buffer starts at 320 intersections per pixel with overflow replay. The experiment does not measure traffic volume or streaming from SSD during a camera move.

The current release buffer holds 12 million fragments and fails explicitly if exhausted. Tick stamps allow up to 65,532 ticks per launch.

## Comparisons

| Schedule | Bond update | Detached state | Camera |
| --- | --- | --- | --- |
| PPT | Contact and pulse tiles | Groups of 32, orientation on request | Reuse unaffected paths |
| Full | Every anchor on every tick | Scan all releases, store orientation each active tick | Retrace each pixel |
| Indexed eager | Same tile search as PPT | Same eager update as full | Retrace each pixel |
| Eager + reuse | Same tile search as PPT | Same eager update as full | Reuse unaffected paths |

The last two are controls on selected launches. Every schedule uses the same moving-fragment list to find candidate fragment pairs. The scan over all detached bodies applies to the subsequent integration stage in the eager and full solvers. They show how much time a spatially indexed solver saves and how much further optical path reuse takes it. Both solvers use the same static and dynamic acceleration structures and the same optical equations. The full reference performs 809,488,231,200 anchor updates per run. The full update scatters energy only where a pulse is present. A second implementation, available with `--only gather`, reads all neighboring energies at every tick. The visit count covers the bond update. Tile selection, impact lookups and audits are charged to time separately from this count.

Each main run uses 7,200 physics ticks at 120 Hz and renders 1,800 frames at 1280 × 720. The [driver](stress_run.py) loads immutable city data once per process. It resets the solver and allocates output buffers before timing. PPT observes live poses first. The reference receives only those poses and the common inputs. The wall clock includes four ticks per frame, camera handling, pose queries, acceleration structure builds, tracing, all retries, image filtering and synchronized readback of both the lit image and the extra ball-free image. One physics audit at the first frame and one every simulated second also count. Exporting logs, the final audit, intact rendering, grading and video encoding are outside the clock. Grading of an earlier pair can overlap the next pair on the CPU. GPU and RSS peaks are sampled process values. Output buffers are in shared memory. Every solver writes separate RGB and ball-free buffers for all 1,800 frames.

Each reported pair is one complete timing sample, with PPT first to record the cameras. Another user process occupied part of the GPU. Clock rates and concurrent load were uncontrolled, so small timing differences are inconclusive. Separate [randomized repeats](reports/stress/physics) isolate the physical work. Two session interruptions occurred during the rendered comparisons. The 1,024 m launch at 40 m/s and 120 Hz had finished both timed runs and the intact pass. Grading resumed from its five completed raw buffers and rechecked their hashes. We reran unfinished pairs from the beginning, including the interrupted 16 m comparison at 960 Hz. The controls replay the recorded cameras and check state, with image hashes saved for inspection. Only PPT versus full is graded for PSNR.

The target is a whole run in at most 60 s, with strict RGB PSNR above 25 dB **for each shot**. P95, maximum frame time and the count over 33⅓ ms distinguish throughput from individual deadlines. PSNR pools the raw RGB8 squared error over all channels, frames and pixels in a shot. A second test uses the union of pixels changed in either ball-free run against the intact view at exactly that pose. Empty masks have no score. Both solvers must show damage throughout the return. The side-by-side MP4s are for viewing only.

Every frame also compares ball position, speed, angle, work, strain, counts of breaks, moving particles and collisions. Four order-independent 64-bit checksums test the final set of detached anchors, body records, reconstructed orientations and strain plus pending pulses. Checksums can miss collisions and the solvers share model code. The additional visibility check counts return pixels that differ from the intact view by at least eight byte levels in some channel and are unchanged when the ball and shadow are restored. This is a conservative appearance diagnostic.

At 1,024 m and 14 m/s nearly the entire wake remains in shadow. The conservative test above counted as few as seven unshadowed pixels. An [additional replay](stress_visibility.py) kept the same ball and shadow in a pristine city, then compared it with each solver's damaged view. Between 3,288 and 6,762 pixels per frame still changed by at least eight levels. The replay reproduced both final state checksums, both saved PPT endpoint images and every frame's original RGB error in the return shot. See the [measurements and endpoint images](reports/stress/1024_14/shadow_check).

At audit frames the energy residual measures ball work plus correction minus fracture and contact dissipation, stored strain and fragment mechanical energy relative to initial heights. The correction includes work from projecting embedded grains up to the bed and numerical effects. The heat column includes rolling drag, also recorded separately. The momentum residual checks the forward component of fragment momentum against recorded non-pair impulses. Foundation exchange includes the constraint on the ball. This is a bookkeeping check on the model.

## Higher tick rates

An additional challenge uses 32 physics steps per image at 960 Hz, giving 57,600 steps and 6,475,905,849,600 full anchor visits in the same minute. The output stays at 30 FPS and all four shots have the same length as before. The test asks when physical work overtakes tracing time. Both solvers use the same higher rate. Rate comparisons are separate from the 120 Hz sweep.

Gravity, rolling distance, spin and sustained contact drag use physical seconds. Restitution is per hit. The impact grid shifts and pulses propagate one graph edge per solver tick. More steps change contact sampling and the speed of pulse propagation. These runs test the cost of a faster local response. Convergence to a continuum model remains untested.

## Reproduce locally

Use the existing software environment and source files described in the [checkpoint guide](README.md). The additional tools use CUDA 12.8, OptiX 9 headers, a C++17 compiler with OpenMP and OpenSSL, the benchmark Python environment and FFmpeg. Start with the verified one-metre inventory in `data` generated by [inventory.cpp](inventory.cpp). Use fresh directories for new runs. The packer requires a new destination or an empty folder. The packed checkpoint uses about 59.1 GiB in shared memory, and up to two batches of raw streams use another 46.4 GiB. The extra index uses 9.2 GiB on disk. The full city need only be converted once.

```sh
export FULL30="${FULL30:?set the absolute full30 directory}"
export VASTVORO="${VASTVORO:?set the external checkout}"
export CITY_PACK=/dev/shm/pptpack
PY="python3"
make -j2 stress build/visibility.so build/inventory build/test_stress_pack build/test_stress_trace build/two_pass.ptx build/stress_960.so
build/test_stress_trace
build/test_stress_trace build/two_pass.ptx
# If the one-metre inventory is missing, first run build/inventory "$FULL30/xyzr.f32" data
build/stress_inventory data "$FULL30" data/stress
build/stress_pack data/stress "$FULL30" "$CITY_PACK"
build/test_stress_pack data/stress "$CITY_PACK"
"$PY" -B -m unittest test_stress_score test_stress_run test_score
"$PY" -Bu stress_run.py --all --speeds 14 30 40 --output results/replay
"$PY" -Bu stress_run.py --diameters 16 128 1024 --speeds 40 --only controls --output results/replay
python3 -B stress_verify.py results/replay --speeds 14 30 40
"$PY" -B stress_visibility.py results/replay/1024_14
"$PY" -B stress_overview.py results/replay
python3 -B stress_gallery.py results/replay
python3 -B stress_tables.py results/replay
"$PY" -Bu stress_run.py --hz 960 --diameters 16 128 1024 --speeds 40 --output results/fast-replay
"$PY" -Bu stress_run.py --hz 960 --diameters 16 128 1024 --speeds 40 --only controls --output results/fast-replay
python3 -B stress_verify.py results/fast-replay --diameters 16 128 1024 --speeds 40
python3 -B stress_gallery.py results/fast-replay
"$PY" -Bu stress_repeat.py --output results/repeat-replay
```

For one launch use `stress_run.py 16 14`. Add `--only eager` or `--only shared` after the paired run to measure a control from the recorded cameras. The optional [probe](stress_probe.py) samples frames for development. It is excluded from the results. The [verifier](stress_verify.py) can audit the archived tables without a GPU or the videos by adding `--no-video`. Raw streams are temporary. The archive contains their digests and per-frame error sums.
