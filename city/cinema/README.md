# MatrixCity • 2,048 giants

The three-minute film is distributed separately. This folder documents the original stylized renderer. [Frames and soundtrack credits](../../assets/CREDITS.md) · [Telemetry](../reports/cinema)

The first shot fits 64 × 32 waterfront districts into one overhead view. The camera descends to the orange sphere, follows it into the towers, circles past the fracture front twice and rises over the debris trail. The most intense burst of fractures occurs around **1:17**.

## What the film shows

Each ball has a diameter of **1,024 m**. One ball occupies each 3,072 m square, with the squares rotated in quarter turns. The resulting field measures 196.608 × 98.304 km. It repeats a portion of MatrixCity to fit the balls at their physical scale. You can see the repeated coastlines and some square district boundaries from above.

The GPU solves one launch at 40 m/s using the [stress model](../STRESS.md). All districts instance that shared trajectory and its fracture state in synchrony. There are no ball-to-ball contacts or exchanges between districts. These images illustrate scale and destruction. A benchmark of 2,048 independent trajectories would need separate state and timing measurements.

The camera presents 60 seconds of dynamics at one-third speed. The solver runs 7,200 ticks at 120 Hz. Each film frame samples the nearest tick and uses a velocity correction of at most 1/360 second for the visible position. The renderer averages the VastVoro full30 colors on metre anchors. It projects those anchors in 3D up close, samples the adjacent districts more sparsely, and uses a changing overhead map at long range. Detached fragments follow the simulated positions. Size, tint and angular appearance are stylized for visibility. The synthesized stereo soundtrack uses the timing of the measured impacts.

## Reproduce

Run from `city/` with the existing `data/stress` index, the VastVoro MatrixCity Large City full30 checkpoint and the reference logs in `reports/stress/1024_40`. Set `MATRIX_FULL30` if the checkpoint is outside the default location in [anchors.py](anchors.py). The build uses CUDA, NumPy, Numba, SciPy, Pillow and FFmpeg. Adjust `sm_120` to the target GPU.

```bash
python3 cinema/anchors.py
python3 cinema/slice.py
nvcc -arch=sm_120 -std=c++17 -O3 -I. --shared -Xcompiler -fPIC cinema/giant.cu -o build/cinema/giant.so
python3 -Bu cinema/giant.py --out build/cinema/giant.mp4 --device-mb 870
python3 cinema/sound.py
ffmpeg -v error -i build/cinema/giant.mp4 -i build/cinema/giant.wav \
  -f ffmetadata -i cinema/chapters.ffmeta -map_metadata 2 -map_chapters 2 \
  -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k -movflags +faststart \
  -t 180 ../PPT-MatrixCity-2048-Giants.mp4
```

The device budget applies to large buffers and excludes the CUDA context and auxiliary allocations. With the 870 MB budget, the 2,621,440 newest fragment slots use a circular device buffer. Older records remain accessible through mapped host RAM. Omit the option to use available GPU memory. For previews, add `--height 720 --ss 1 --out build/cinema/preview --stills 0 15 35 70 77 89 120 150 179.96` in place of the film output arguments.

## Check the result

```bash
python3 cinema/check_camera.py build/cinema/giant.csv
python3 cinema/check_opening.py ../PPT-MatrixCity-2048-Giants.mp4
python3 cinema/verify_giant.py --film build/cinema/giant.csv
ffmpeg -v error -xerror -i ../PPT-MatrixCity-2048-Giants.mp4 -f null -
```

The camera check evaluates the opening bounds, continuity and sphere clearance. The opening check tests for the expected paint inside each projected ball in the decoded MP4. The physics check compares the log with both PPT and indexed full simulation at 1,800 shared times. It checks position, speed, rotation, broken anchors, direct fractures, moving fragments and attached optical site counts. The reference ends at 8,490,201 broken anchors carrying 103,476,071 sites in one district. These checks do not measure image PSNR or establish real-time throughput.

To also check contacts, pair counts, obstacle hits and transmitted energy, run the physics-only probe after generating the kernel include.

```bash
nvcc -arch=sm_120 -std=c++17 -O3 -I. cinema/giant_check.cu -o build/cinema/giant_check
build/cinema/giant_check
python3 cinema/verify_giant.py
```
