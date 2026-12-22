"""Check sensitivity to timing order and unrelated changes in GPU load.

Match each 15-frame block against its counterpart right away. Randomize
which runs first, balanced over the clip. Two simulation states stay on the
GPU, sharing a renderer. Both use the same saved cameras. No reset on cuts.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np

import district_run as run

BINARY = run.BUILD/"district_crossover.so"
LENGTH = 15
SOLVERS = ("ppt", "full")


def paired(lib, case, rng, workers):
    meta = json.loads((case/"ppt.json").read_text())
    refs = json.loads((case/"scores.json").read_text())["sha256"]
    cams = np.asarray([run.camera(p) for p in json.loads((case/"poses.json").read_text())])
    n, scenario = meta["districts"], meta["scenario"]
    mode = run.SCENARIOS.index(scenario)
    m = len(run.dependencies(scenario, n))
    # Setup, warm-up, transfer of the active state pointer, and validation
    # are outside the timer for both methods.
    buffers = np.empty((2, 2, 2, LENGTH, *run.SHAPE), np.uint8)
    buffers.fill(0)
    images = buffers[0]
    traces = np.empty((2, run.FRAMES, len(run.FIELDS)))
    for index, size in enumerate((n,m)):
        lib.reset(size, mode)
        for i in range(LENGTH):
            lib.step(traces[0,i].ctypes.data)
            lib.draw(cams[i].ctypes.data,0,images[0,0,i].ctypes.data,images[0,1,i].ctypes.data)
        lib.reset(size, mode)
        if index == 0:
            lib.exchange_worlds()
    current = 0
    orders = [0,1]*(run.FRAMES//LENGTH//2)
    rng.shuffle(orders)
    records = []
    sums = [hashlib.sha256(),hashlib.sha256()]
    # Hash both streams in order on the CPU, using the other buffer
    # while the GPU renders this block. Neither solver pays for grading.
    pending = []
    for block, first in enumerate(orders):
        images = buffers[block%2]
        for k in (first,1-first):
            if k != current:
                lib.exchange_worlds()
                current = k
            start = block*LENGTH
            tic = perf_counter()
            for i in range(LENGTH):
                lib.step(traces[k,start+i].ctypes.data)
                lib.draw(cams[start+i].ctypes.data,0,images[k,0,i].ctypes.data,images[k,1,i].ctypes.data)
            elapsed = perf_counter()-tic
            records.append(dict(start_frame=start,solver=SOLVERS[k],first=k==first,seconds=elapsed))
        if not np.array_equal(images[0],images[1]):
            raise ValueError(f"{case} block {block} RGB mismatch")
        for task in pending:
            task.result()
        pending = [workers.submit(h.update, channel) for h,channel in zip(sums,images[0])]
    for task in pending:
        task.result()
    for h,suffix in zip(sums,(".rgb","_bare.rgb")):
        if h.hexdigest()!=refs["full"+suffix]:
            raise ValueError(f"{case} {suffix} differs from original")
    for k,name in enumerate(SOLVERS):
        expected=np.loadtxt(case/f"{name}.csv",skiprows=1,delimiter=",")
        np.testing.assert_array_equal(expected[:,4:],traces[k])
    run.write(case/"crossover.csv", records[0].keys(), (r.values() for r in records))
    def totals(first=None):
        return {name:sum(r["seconds"] for r in records if r["solver"] == name and
                         (first is None or first == r["first"])) for name in SOLVERS}
    times = totals()
    speedup = times["full"]/times["ppt"]
    result = dict(scenario=scenario, districts=n, frames=run.FRAMES, block=LENGTH,
                  seconds=times, ran_first_s=totals(True), ran_second_s=totals(False),
                  speedup=speedup, binary_sha256=run.digest(BINARY), exact_rgb=True, exact_bare=True)
    run.save(case/"crossover.json",result)
    print(case, times, "speedup", round(speedup,3), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--data", type=Path, default=Path("/dev/shm/pptstreets"))
    args = ap.parse_args()
    rng = random.Random(20261219)
    lib = run.library(BINARY)
    lib.exchange_worlds.argtypes, lib.exchange_worlds.restype = [], None
    lib.close_both.argtypes, lib.close_both.restype = [], C.c_int
    lib.load(bytes(args.data), bytes(run.PTX))
    try:
        cases = [f"{s}_{n}" for s in run.SCENARIOS for n in run.SIZES]
        rng.shuffle(cases)
        with ThreadPoolExecutor(max_workers=2) as workers:
            for name in cases:
                paired(lib,args.root/name,rng,workers)
    finally:
        code = lib.close_both()
        lib.close_world()
        if code:
            raise RuntimeError("Could not release parked state")


if __name__ == "__main__":
    main()
