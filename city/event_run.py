"""Interleaved GPU physics sweep. No image rendering or disk IO inside trials."""
import argparse
import csv
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
from time import perf_counter as now

import numpy as np
from district_run import library
from stress_run import BUILD, checked, digest, save

BIN = BUILD/("event.so" if os.getenv("PPT_UNFUSED") else "event_fused.so")
PTX = BUILD/"event.ptx"
DATA = Path(os.environ.get("CITY_DISTRICTS", "/dev/shm/pptstreets"))
OUT = Path("results/events" if os.getenv("PPT_UNFUSED") else "results/fused")
SOLVERS = ("full", "regional", "event", "analytic", "pruned", "frozen")
CASES = ([(n, 128, 7200) for n in (1, 4, 16, 64, 256, 1024)]
         + [(1024, 128, t) for t in (1200, 2400, 4800, 10240)]
         + [(1024, k, 7200) for k in (16, 64, 256)])
TARGET = 1024, 128, 10240
HZ, DELAY, STEP = 120, 960, 4
FIELDS = "y speed angle local_broken moving grain encounters arrivals visitor_y visitor_speed visitor_angle".split()


def gpu():
    return subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True).strip()


def start(images=False):
    lib = library(BIN)
    i, p = C.c_int, C.c_void_p
    for name, args in (("event_reset", [i]*5), ("event_step", [p]), ("event_batch", [p]), ("event_end", [p]*3)):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype, fn.errcheck, fn._lib = args, i, checked, lib
    lib.load(bytes(DATA), bytes(PTX) if images else None)
    return lib


def plan(case, solver):
    n, k, ticks = case
    m = n if solver in ("full", "analytic") else min(n, 2*((ticks+DELAY-1)//DELAY))
    work = sum(ticks - d//2*DELAY for d in range(m)) if solver == "event" else m*ticks
    return m, work


def end(lib, m, state):
    h, stats, history = np.zeros(1, "u8"), np.zeros(5, "i4"), np.zeros((max(2,m),3), "i4")
    lib.event_end(h.ctypes.data, stats.ctypes.data, history.ctypes.data)
    # Hash the bit pattern of both pairs' angles, velocities, positions and all
    # d0 counters at *every* output, independent of the last debris digest.
    return dict(launch_tick=int(history[0,0]), visitor_tick=int(history[1,0]),
                chain_contacts=int(history[0,1]), chain_hash=f"{int(history[0,2])&0xffffffff:08x}",
                visitor_hash=f"{int(history[1,2])&0xffffffff:08x}",
                **{FIELDS[i]:int(state[-1,i]) for i in (3,5,6,7)},
                digest=f"{int(h[0]):016x}", timeline=hashlib.sha256(state.tobytes()).hexdigest(),
                **dict(zip("broken rail_contacts launched grain_total encounters_total".split(), map(int, stats))))


def physics(lib, offsets, case, solver, rep, suppress=-1):
    n, k, ticks = case
    m, work = plan(case, solver)
    state = np.empty((ticks//STEP, len(FIELDS)))
    t0 = now()
    lib.event_reset(*case, SOLVERS.index(solver), suppress)
    t1 = now()
    lib.event_batch(state.ctypes.data)
    t2 = now()
    meta = dict(districts=n, particles=int(offsets[n]), balls=n*k, k=k, ticks=ticks, solver=solver,
                repeat=rep, resident=m, planned_ticks=work, setup_s=t1-t0, physics_s=t2-t1,
                fps=len(state)/(t2-t1), **end(lib, m, state))
    return meta, state


def write_rows(path, rows):
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sweep(out, smoke=False, repeats=3):
    out.mkdir(exist_ok=True, parents=True)
    cases = [(4,128,7200), TARGET] if smoke else CASES
    offsets = np.fromfile(DATA/"offsets.bin", "<i4")
    shutil.copyfile(DATA/"data.json", out/"data.json")
    meta = dict(binary=BIN.name,cases=cases, solvers=SOLVERS, repeats=repeats, gpu=gpu(), binary_sha256=digest(BIN),
                ptx_sha256=digest(PTX), hz=HZ, visual_ticks=[], start_observations=[])
    save(out/"run.json", meta)
    rows, refs = [], {}
    rng = random.Random(12345)
    lib = start()
    try:
        for solver in SOLVERS:
            physics(lib, offsets, (32,16,1440), solver, -1)
        for rep in range(repeats):
            order = list(cases)
            rng.shuffle(order)
            for case in order:
                solvers = list(SOLVERS)
                rng.shuffle(solvers)
                meta["start_observations"].append([rep,case,gpu()])
                for solver in solvers:
                    row, states = physics(lib, offsets, case, solver, rep)
                    ref = (row["digest"], row["timeline"])
                    if refs.setdefault(case, ref) != ref:
                        raise AssertionError((case, solver, ref, refs[case]))
                    rows.append(row)
                    print(rep, *case, solver, round(row["physics_s"]*1000,2), "ms",
                          row["local_broken"], row["encounters"], row["grain"], ref[0], flush=True)
                    if case==TARGET and solver=="event" and rep==0:
                        np.savetxt(out/"observed.csv", np.column_stack([np.arange(STEP,case[-1]+1,STEP),states]),
                                   delimiter=",",header=",".join(["tick"]+FIELDS), comments="",fmt="%.12g")
                write_rows(out/"measurements.csv", rows)
                save(out/"run.json", meta)
    finally:
        lib.close_world()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int)
    args = parser.parse_args()
    sweep(args.output or (Path("results/events-smoke") if args.smoke else OUT),
          args.smoke, args.repeats or (1 if args.smoke else 3))
