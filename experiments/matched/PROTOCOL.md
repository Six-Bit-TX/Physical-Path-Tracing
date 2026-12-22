# Matched street histories, protocol frozen before benchmark timing

The input is the existing MatrixCity overhead study (revision 25eda9f), with 1,024 road pairs, two lane-constrained balls per road, 120 Hz discrete updates, one observation after each four ticks, and the existing 960-tick pressure graph. Debris and the fracture mask have distinct state. Grain motion cannot feed the pressure or the balls. All views are known before planning. This experiment makes no statement about online cameras.

## Schedules in fixed order

- F advances every road and every loose grain. This is the swept-index full solver with sleeping and camera-specific rendering.
- R advances every driver. It advances grains only on roads intersecting some requested image and advances them through the entire recording.
- L advances every driver. It stops grains at the last camera overlap with each road.
- H advances roads with a positive causal deadline for the entire horizon. It stops grains at last overlap. The omitted exterior has zero inflow. Any later incorrect driver state cannot influence a requested observation.
- P stops grains at last overlap and drivers at their causal deadlines.

Use identical CUDA road, packing, rasterization, and output-copy kernels and the same allocation policy. Reuse identical consecutive camera footprints and queue states in every method. The full solver does not need work queues. All camera paths use the original opaque renderer. Include an independent exact check of every visible 64-bit depth / class / color key against a full uncropped simulation for every schedule. Check visible driver state and counts as well. Abort the scientific comparison on any discrepancy.

## Cases and predictions

At the waterfront, vary the horizon over 1,024, 4,096 and 10,240 ticks at fixed resolution (363 × 425). Also run the original north-to-south scan, a held-out diagonal camera sweep with reversed direction and a new deterministic launch seed (731), and the entire map (2,904 × 3,400) at 10,240 ticks. The held-out route runs from south to north with horizontal center x = 1,216 + round(160 cos(2πu)) expressed as a left edge, y = 2,400 − round(2,008u) as a top edge, with u spanning [0,1]. All standard routes keep the original launch seed 13. No retuning after the held-out test.

Predictions before timing. R will supply most of the benefit over F on the stationary waterfront. L and R use the same physics work there. L will reduce debris updates on a scan. H and P will often be closer than the original comparison of R and P suggests, particularly for fixed cameras at short horizons. P should run fewer driver updates than H while retaining visible results. Full-map F should be competitive with P as the latter has no work advantage. Readback should compress the relative gains. Warm and single-recording cold results should differ materially.

## Timing and outputs

For each path run ten trials per schedule, one each per paired block. Counterbalance order using five left rotations and their reverses. Warm the kernels separately. Serialize competing GPU work under the project lock, releasing it between manageable groups of blocks. Use an isolated mutable world for timing. Reset all counters, the map, free mask, contact hash, and pressure history per recording. Return the entire requested packed RGB buffer (four bytes per pixel) to pinned host memory synchronously each sample. No video encoding, network, or display.

Primary metric is cumulative host wall time to deliver the recording given the loaded scene and initialized runtime, including method-specific camera discovery, queue construction, allocation and transfer of schedule data, state reset, scheduling, physics, rasterization, packing, synchronization, copies and schedule disposal. Record camera and queue time separately. Record CUDA event intervals, frame latencies, deadline misses over 1/30 s, memory, detailed and driver street-ticks. Report per-method medians, paired median time ratios, ranges, paired wins and a percentile bootstrap interval resampling whole paired trials (20,000 draws, seed 2027). Treat the intervals as descriptive within-run repeatability, not population inference. Report the worst frame across repetitions, with pooled per-frame p50, p95 and p99. Time common preprocessing once separately, including the 1.44 billion-site projection, and shared scene load, index construction and device allocation on each invocation. Report a cold estimate adding these costs to a recording. Existing CSR, road placement and the trained checkpoint are inputs.

No measured trial is discarded for a timing outlier. Preserve raw timings, failures, scope limitations and source hashes.
