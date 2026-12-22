"""Randomized, paired physics repeats and a replay audit for the entire city.

Each measurement starts at the immutable sites. Compare all final districts,
including those that PPT deferred in the other schedule, to the corresponding
archived schedule. Also compare all recorded per-frame counters and ball states.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics
from time import perf_counter

import numpy as np

import district_run as run

SEED = 20261219


def trial(lib, scenario, n, tag, folder):
    start = perf_counter()
    m = len(run.dependencies(scenario, n)) if tag == "ppt" else n
    plan = perf_counter()-start
    lib.reset(m, run.SCENARIOS.index(scenario))
    setup = perf_counter()-start-plan
    log = np.empty((run.FRAMES, len(run.FIELDS)), np.float64)
    before = perf_counter()
    for row in log:
        lib.step(row.ctypes.data)
    seconds = perf_counter()-before+plan
    fingerprints = np.empty(m, np.uint64)
    state = np.empty((m, len(run.DISTRICT)), np.float64)
    edge = np.empty(run.TICKS, np.int32)
    lib.finish(fingerprints.ctypes.data, state.ctypes.data, edge.ctypes.data)
    # Perform comparisons after the timer. The solver has no access to the
    # reference traces, poses or saved district states.
    source = folder/f"{tag}.csv"
    expected = np.loadtxt(source, delimiter=",", skiprows=1)
    np.testing.assert_array_equal(log, expected[:, 4:])
    table = folder/f"{tag}_districts.csv"
    with table.open() as f:
        rows = list(csv.DictReader(f))
    np.testing.assert_array_equal(fingerprints, np.array([int(r["digest"], 16) for r in rows], dtype=np.uint64))
    np.testing.assert_array_equal(state, [[float(r[k]) for k in run.DISTRICT] for r in rows])
    signature = hashlib.sha256(log.tobytes()+fingerprints.tobytes()+state.tobytes()).hexdigest()
    return dict(scenario=scenario, districts=n, solver=tag, simulated_districts=m,
                seconds=seconds, setup_s=setup, plan_s=plan, trace_sha256=signature)


def summarize(records):
    groups = {}
    for r in records:
        key = (r["scenario"], int(r["districts"]))
        groups.setdefault(key, {}).setdefault(int(r["repeat"]), {})[r["solver"]] = r
    items = []
    for (scenario, n), reps in sorted(groups.items()):
        pairs = list(reps.values())
        costs = {k:[float(pair[k]["seconds"]) for pair in pairs] for k in ("ppt", "full")}
        pp, ff = costs["ppt"], costs["full"]
        ratios = [f/p for f,p in zip(ff,pp)]
        items.append(dict(scenario=scenario, districts=n, repetitions=len(reps),
                          ppt_median_s=statistics.median(pp), full_median_s=statistics.median(ff),
                          ppt_setup_median_s=statistics.median(float(pair["ppt"]["setup_s"]) for pair in pairs),
                          full_setup_median_s=statistics.median(float(pair["full"]["setup_s"]) for pair in pairs),
                          speedup_median=statistics.median(ratios), speedup_min=min(ratios),
                          speedup_max=max(ratios)))
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--data", type=Path, default=Path("/dev/shm/pptstreets"))
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    root = args.root
    rng = random.Random(args.seed)
    lib = run.library()
    lib.load(bytes(args.data), None)
    records = []
    try:
        cases = [(s, n) for s in run.SCENARIOS for n in run.SIZES]
        for s, n in cases:
            meta = json.loads((root/f"{s}_{n}"/"full.json").read_text())
            if meta["binary_sha256"] != run.digest(run.BIN):
                raise ValueError("Run sweeps and repeats with the same binary")
        trial(lib, "strong", 1024, "full", root/"strong_1024")
        with (root/"trials.csv").open("w", newline="") as f:
            for rep in range(args.repeat):
                rng.shuffle(cases)
                for s, n in cases:
                    solvers = ["ppt", "full"]
                    rng.shuffle(solvers)
                    for tag in solvers:
                        result = trial(lib, s, n, tag, root/f"{s}_{n}")
                        record = dict(seed=args.seed, repeat=rep, order=len(records), **result)
                        if not records:
                            writer = csv.DictWriter(f, fieldnames=record)
                            writer.writeheader()
                        records.append(record)
                        writer.writerow(record)
                        f.flush()
                print(f"Verified {len(records)} trials", flush=True)
        stats = summarize(records)
        run.write(root/"physics.csv", stats[0].keys(), (s.values() for s in stats))
        for r in stats:
            if r["districts"] == 1024:
                print(r)
    finally:
        lib.close_world()


if __name__ == "__main__":
    main()
