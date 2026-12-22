"""Matched district schedules on one GPU. Build with make district.

python -Bu district_run.py --preview --scenario strong --size 1024
python -Bu district_run.py --output results/districts
"""
import argparse
import csv
import ctypes as C
from heapq import heappush, heappop
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter as now

import numpy as np
from PIL import Image
from stress_run import BUILD, Peak, camera, checked, images, save, digest, H, W, SHAPE, FRAMES, FPS

BIN, PTX = BUILD/"district.so", BUILD/"district.ptx"
SCENARIOS = ("independent", "weak", "strong")
SIZES = (1, 4, 16, 64, 256, 1024)
HZ, DELAY = 120, 960
TICKS = FRAMES*HZ//FPS
FIELDS = ("y speed angle local_broken local_moving grain_contacts ball_contacts weak_arrivals "
          "incoming_y incoming_speed incoming_angle broken moving active_districts "
          "total_grain_contacts total_ball_contacts direct local_direct").split()
COLUMNS = "frame ms physics_ms render_ms".split() + FIELDS
DISTRICT = "y speed angle broken direct moving grain_contacts weak_arrivals ball_contacts first_break_tick".split()
SNAPS = (0, 123, 188, 256, 359, 360, 470, 600, 681, 698, 710, 728, 747, 818, 950,
         1079, 1080, 1260, 1439, 1440, 1799)


def dependencies(scenario, n, ticks=TICKS):
    """Backward minimum travel time from a district-0 observation at deadline.

    Zero delay for a shared road conservatively covers every possible encounter.
    The schedule is the union over all frames, including the first 0-based tick.
    """
    distances = {0: 0}
    queue = [(0, 0)]
    while queue:
        t, i = heappop(queue)
        if distances[i] != t or scenario == "independent":
            continue
        for j in (i-1, i+1):
            if not 0 <= j < n:
                continue
            cost = 0 if scenario == "strong" and (i ^ 1) == j else DELAY
            if t + cost < distances.get(j, ticks):
                distances[j] = t + cost
                heappush(queue, (t+cost, j))
    assert sorted(distances) == list(range(len(distances)))
    return distances


def library(path=BIN):
    lib = C.CDLL(str(path))
    s, i, p = C.c_char_p, C.c_int, C.c_void_p
    lib.stress_error.restype = s
    for name, args in (("load", [s, s]), ("reset", [i, i]), ("step", [p]),
                       ("draw", [p, i, p, p]), ("finish", [p, p, p]), ("close_world", [])):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype, fn.errcheck, fn._lib = args, i, checked, lib
    return lib


def pose(i, y):
    if i < 360 or i >= 1440:
        return [17., 1., 5., 26.6, 13., 3.2, 80.]
    if i < 1080:
        return [15.5, y-4., 5.6, 26.6, y+1.8, 3.2, 78.]
    return [12., 34., 19., 26.6, 34.1, 2., 106.]


def preview(lib, args, scenario, n):
    m = len(dependencies(scenario, n))
    out = args.output/f"{scenario}_{n}"
    out.mkdir(exist_ok=True, parents=True)
    raw = np.empty(SHAPE, np.uint8)
    bare = np.empty_like(raw)
    for size in dict.fromkeys([m, n]):
        lib.reset(size, SCENARIOS.index(scenario))
        stats = np.empty((FRAMES, len(FIELDS)))
        elapsed = []
        start = now()
        for i, row in enumerate(stats):
            lib.step(row.ctypes.data)
            if size == m and not args.physics_only and i in SNAPS:
                cam = camera(pose(i, row[0]))
                before = now()
                lib.draw(cam.ctypes.data, 0, raw.ctypes.data, bare.ctypes.data)
                elapsed.append(now()-before)
                print(i, round(row[0], 2), round(row[8], 2), int(row[3]), round(elapsed[-1]*1000, 2), "ms")
                Image.fromarray(raw).save(out/f"{i:04d}.jpg", quality=94)
        print(scenario, size, "seconds", round(now()-start, 3), dict(zip(FIELDS, stats[-1].tolist())))
        print("Contacts", np.where(np.diff(stats[:, 6]))[0]+1, "Peak moving", max(stats[:,12]))
        if size == m:
            reference = stats
        else:
            np.testing.assert_array_equal(reference[:, :11], stats[:, :11])


def write(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def solve(lib, scenario, n, run, raw, tag, offsets, physics_only):
    live = tag == "ppt"
    if not physics_only:
        rgb, bare = [images(raw/f"{tag}{suffix}.rgb", FRAMES) for suffix in ("", "_bare")]
    poses = [] if live else json.loads((run/"poses.json").read_text())
    start = now()
    m = len(dependencies(scenario, n)) if live else n
    plan = now()-start
    lib.reset(m, SCENARIOS.index(scenario))
    setup = now()-start-plan
    data = np.empty((FRAMES, len(COLUMNS)), np.float64)
    with Peak() as peak:
        tic = now()
        for i, row in enumerate(data):
            a = now()
            lib.step(row[4:].ctypes.data)
            b = now()
            if live:
                poses.append(pose(i, row[4]))
            if not physics_only:
                cam = camera(poses[i])
                lib.draw(cam.ctypes.data, 0, rgb[i].ctypes.data, bare[i].ctypes.data)
            c = now()
            row[:4] = i, (c-a)*1000, (b-a)*1000, (c-b)*1000
        elapsed = now()-tic+plan
    if live:
        save(run/"poses.json", poses)
    hashes = np.empty(m, np.uint64)
    states = np.empty((m, len(DISTRICT)), np.float64)
    edge = np.empty(TICKS, np.int32)
    lib.finish(hashes.ctypes.data, states.ctypes.data, edge.ctypes.data)
    write(run/f"{tag}.csv", COLUMNS, data)
    write(run/f"{tag}_districts.csv", ["district", "digest"]+DISTRICT,
          ((i, f"{int(h):016x}", *s) for i, (h, s) in enumerate(zip(hashes, states))))
    meta = dict(scenario=scenario, districts=n, simulated_districts=m, particles=int(offsets[n]),
                simulated_particles=int(offsets[m]), frames=FRAMES, width=W, height=H, hz=HZ,
                ticks=TICKS, solver=tag, digest=f"{int(hashes[0]):016x}", physics_only=physics_only,
                poses_source="live" if live else "replay", poses_sha256=digest(run/"poses.json"),
                binary_sha256=digest(BIN), ptx_sha256=digest(PTX), **peak.report(),
                seconds=elapsed, fps=FRAMES/elapsed, p95_ms=float(np.sort(data[:,1])[1709]),
                worst_ms=float(data[:,1].max()), late_frames=int(np.sum(data[:,1] > 1000/FPS)),
                physics_s=float(data[:,2].sum()/1e3), render_s=float(data[:,3].sum()/1e3),
                setup_s=setup, plan_s=plan,
                **{k:int(data[-1,COLUMNS.index(k)]) for k in FIELDS if k not in
                   ("y", "speed", "angle", "incoming_y", "incoming_speed", "incoming_angle")})
    save(run/f"{tag}.json", meta)
    print(f"{scenario} {n} {tag}, simulated {m}, {elapsed:.3f} s "
          f"({meta['physics_s']:.3f} physics), {meta['fps']:.1f} fps, "
          f"{meta['late_frames']} late, {meta['broken']} releases, {meta['digest']}", flush=True)
    return data, meta


def intact(lib, run, raw):
    poses = json.loads((run/"poses.json").read_text())
    stream = images(raw/"intact.rgb", FRAMES)
    seen = {}
    for i, p in enumerate(poses):
        key = tuple(p)
        if key in seen:
            stream[i] = stream[seen[key]]
        else:
            cam = camera(p)
            lib.draw(cam.ctypes.data, 1, stream[i].ctypes.data, None)
            seen[key] = i


def sweep(lib, args):
    from stress_run import Grader
    grader = Grader()
    offsets = np.fromfile(args.data/"offsets.bin", "<i4")
    shutil.copyfile(args.data/"data.json", args.output/"data.json")
    try:
        for n in args.size:
            for scenario in args.scenario:
                run = args.output/f"{scenario}_{n}"
                if args.resume and (run/"scores.json").exists():
                    continue
                run.mkdir(exist_ok=True, parents=True)
                tmp = tempfile.TemporaryDirectory(dir="/dev/shm", prefix="district_run_")
                raw = Path(tmp.name)
                try:
                    ppt, a = solve(lib, scenario, n, run, raw, "ppt", offsets, args.physics_only)
                    full, b = solve(lib, scenario, n, run, raw, "full", offsets, args.physics_only)
                    np.testing.assert_array_equal(ppt[:, 4:15], full[:, 4:15])
                    if a["digest"] != b["digest"]:
                        raise ValueError(f"{run} detached state mismatch")
                    if not args.physics_only:
                        intact(lib, run, raw)
                        grader.wait()
                        cmd = [sys.executable, "-Bu", str(Path(__file__).with_name("district_score.py")),
                               "--dir", str(run), "--raw-dir", tmp.name,
                               "--scenario", scenario, "--districts", str(n)]
                        grader.job = subprocess.Popen(cmd), tmp
                        tmp = None
                finally:
                    if tmp is not None:
                        tmp.cleanup()
    finally:
        grader.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("/dev/shm/pptstreets"))
    p.add_argument("--output", type=Path)
    p.add_argument("--size", type=int, choices=SIZES, nargs="+", default=SIZES)
    p.add_argument("--scenario", choices=SCENARIOS, nargs="+", default=SCENARIOS)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--physics-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.output is None:
        args.output = Path("build/district_preview" if args.preview else
                           "results/district_physics" if args.physics_only else "results/districts")
    args.output.mkdir(exist_ok=True, parents=True)
    lib = library()
    start = now()
    lib.load(bytes(args.data), None if args.physics_only else bytes(PTX))
    print("Index and load", round(now()-start, 2), "s")
    try:
        if args.preview:
            for s in args.scenario:
                for n in args.size:
                    preview(lib, args, s, n)
        else:
            sweep(lib, args)
    finally:
        lib.close_world()


if __name__ == "__main__":
    main()
