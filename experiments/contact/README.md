# A contact that requests an earlier boundary state

In the tracked chamber C can release F, which can deflect B into A. The schedule receives launch commands, the present query and ordinary simulation state. A trajectory from the reference solver is never used for scheduling. The camera asks for A alone for four exposures of the tracked chamber. In that interval a launch-specific geometric bound excludes all other disks from a chase view. The camera asks for the chamber at tick 80. Demand reconstructs it from the commands. Other rows in that district are also requested to create a parallel workload. Each row has an independent cyclic pressure chain. The result is a discrete planar collision test with synthetic delayed boundary interaction.

## Start here

Build with a C++17 compiler and Python 3.10 or later. These CPU checks need no GPU, scene assets or network.

```sh
make cpu
./cpu
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp witness.cpp -o witness
OMP_NUM_THREADS=4 ./witness --quick --check results
python3 -I -S -B analyze.py results
```

The expected release ticks are 24, 48, 124. Only the first commands produce the F to B contact at 56 and B to A contact at 96 within 112 ticks. At the return shot all three tethers have broken by 128. See WITNESS.md for the full posterior calculation. The witness validates the schedule on CPU using the same ordered physics update. It does not independently validate the physics.

## GPU

Compile with CUDA 12.8 or a compatible version. Set ARCH for the target device. The measured device used sm_120. Change the output name to run a fresh set. The launcher resumes completed cases with a matching source checksum.

```sh
make contact ARCH=sm_120
python3 -B run.py --quick --out pilot
python3 -B analyze.py pilot --partial
python3 -B run.py --out repetition
python3 -B analyze.py repetition
OMP_NUM_THREADS=4 ./witness --check repetition > new-witness.csv
diff -u witness.csv new-witness.csv
```

The first three configurations generate 320 × 180 RGB24 readbacks at every exposure. For example, inspect the hit with `ffplay -f rawvideo -video_size 320x180 -pixel_format rgb24 -framerate 3 repetition/n16_r12_c2_v0_s17_d0_demand.rgb`. Each raw file contains 12 frames. Replay at 3 frames/s for inspection, not a timing test. Repetitions retain the first row's state transcript, the cumulative contact digest, work counters and per-exposure times from the first trial. The native executable compares every requested state byte and every uncompressed pixel with an independently advanced full run during each trial. The CSV digest alone cannot establish that equality.

## What the controls do

- `full` updates every chamber. `active` tests motion before updating. This is intentionally a moving benchmark where activation seldom helps.
- `region` uses the full horizon to select the most distant potentially required chamber. `last` shortens the prefixes. Both use a full fallback in the surprise and survey tests.
- `prefix` evaluates the delay envelope with one serial worker per row. `demand` asks for a missing bit only at a physical motor contact. It can discard an uncommitted partial epoch before fetching the bit. One active lane per warp isolates different stacks. Underuse of the GPU and long serial paths are measured limitations.
- `mute` removes the external motor input. `locked` omits F from pair tests. Both are deliberately inaccurate negative controls.
- `../wave/` is a separate follow-up. It spends more work to expose parallel chamber updates without requesting future camera poses.

The survey emits all districts' states and a first-row mosaic. The fixed and cut views return one state record per row in the requested district and a single first-row image. The nominal rate is 30 observations per second, each after 16 ticks. Modes 0, 1, 2 represent disconnected, west wall only and all wall motors. The secondary seed 7919 changes the traffic. All counters and the test matrix appear in protocol.md. Width, velocity and timing settings define a simulation rule, not a calibrated material.

## Reading the numbers

Each .trials file includes initialization through synchronized host output. CPU output-vector preparation, event creation, CUDA warmup, freeing buffers, scoring and file output are outside those intervals. The wait-and-copy component overlaps queued kernels. It cannot be added to GPU event time. The device count covers requested arrays only, including one signal byte per chamber per epoch. Resident host memory is the process high-water mark, including host verification storage. See summary.csv for medians and ranges. shots.csv uses masks from the full and locked references and the two scar colors in the full renderer. An empty field means an empty mask, exact means zero squared error. The frozen control repeats the first frame of each shot. These masks differ from the ball-free perspective diagnostics.
