"""Randomized physics-only repeats to distinguish the schedules.

No render calls or camera input. The live measurements are in stress_run.py.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
from time import perf_counter

import numpy as np

from stress_camera import start_y
from stress_run import DATA, ROOT, BUILD, SOLVERS, Peak, library, STEP, EXACT, digest


def trial(lib, d, v, tag):
    lib.reset(d, v, SOLVERS.index(tag), start_y(d))
    log = np.empty((1800, len(STEP)), np.float64)
    periods = np.empty(1800)
    before = perf_counter()
    for i in range(1800):
        lib.step(log[i].ctypes.data)
        periods[i] = perf_counter() - before
    final = np.zeros(4, np.uint64)
    lib.finish(final.ctypes.data)
    if not np.isfinite(log).all():
        raise ValueError('nonfinite state')
    trace = log[:, [STEP.index(k) for k in EXACT if k != 'frame']]
    return dict(diameter=d, speed_mps=v, solver=tag, seconds=periods[-1],
                **{f't{s}_s': periods[30*s-1] for s in [10, 20, 30, 40, 50, 60]},
                p95_ms=np.sort(np.diff(periods, prepend=0))[1709]*1000,
                broken=int(log[-1, STEP.index('broken')]),
                visited=int(log[-1, STEP.index('visited_anchors')]),
                trace=hashlib.sha256(trace.tobytes()).hexdigest(),
                final=''.join(f'{x:016x}' for x in final))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT/'results/repeats')
    ap.add_argument('--seed', type=int, default=20261219)
    ap.add_argument('--repeat', type=int, default=3)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    lib = library(BUILD/'stress_120.so')
    lib.load(os.fsencode(DATA), None, None)
    rng = random.Random(args.seed)
    samples = {}
    references = {}
    with Peak() as peak, (args.output/'trials.csv').open('w') as f:
        writer = None
        for rep in range(args.repeat):
            cases = [(d, v, tag) for d in (16, 128, 1024) for v in (14, 40)
                     for tag in ('ppt', 'full', 'eager')]
            rng.shuffle(cases)
            for d, v, tag in cases:
                record = trial(lib, d, v, tag)
                record['repeat'] = rep
                if not writer:
                    writer = csv.DictWriter(f, list(record))
                    writer.writeheader()
                writer.writerow(record)
                f.flush()
                state = (record['trace'], record['final'])
                if references.setdefault((d, v), state) != state:
                    raise RuntimeError(f'unmatched state at {d}, {v}, {tag}')
                samples.setdefault((d, v, tag), []).append(record['seconds'])
                print(rep+1, d, v, tag, round(record['seconds'], 4), flush=True)
    lib.close_world()
    times = [dict(diameter=d, speed_mps=v, solver=tag, median_s=statistics.median(vals),
                  min_s=min(vals), max_s=max(vals)) for (d, v, tag), vals in sorted(samples.items())]
    results = dict(seed=args.seed, repeats=args.repeat, frames=1800, ticks=7200, render=False,
                   lib_sha256=digest(BUILD/'stress_120.so'), csv_sha256=digest(args.output/'trials.csv'),
                   exact_fields=[k for k in EXACT if k != 'frame'], measurement=peak.report(),
                   times=times)
    (args.output/'timings.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
