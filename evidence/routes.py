"""Recompute live street latency and the separate planned waterfront checks.
Run python3 -I -S -B evidence/routes.py in an extracted source tree. No GPU needed.
"""
import csv
import gzip
import math
from pathlib import Path
from statistics import median, quantiles

HERE = Path(__file__).resolve().parent
LIVE = HERE / 'archive' / 'data'
MATCHED = HERE.parent / 'experiments' / 'matched' / 'results'
METHODS = ('full', 'demand', 'forecast', 'bounded')
RULES = 'FRLHP'
FRAMES = 2560


def record(series, row, field):
    ms = float(row[field])
    if int(row['tick']) != 4 * (len(series) + 1) or not (0 < ms < math.inf):
        raise ValueError('Missing or disordered frame, or invalid interval')
    series.append(ms)


def live(route):
    with gzip.open(LIVE / f'predict_{route}.txt.gz', 'rt') as f:
        expected = [f'{m} mismatches 0 rays {363*425*FRAMES}' for m in METHODS[1:]]
        if f.read().splitlines() != expected:
            raise ValueError('Missing exact key check for ' + route)
    data = {(m, t): [] for m in METHODS for t in range(3)}
    with gzip.open(LIVE / f'predict_{route}.csv.gz', 'rt') as f:
        for row in csv.DictReader(f):
            record(data[row['method'], int(row['trial'])], row, 'ms')
    if any(len(s) != FRAMES for s in data.values()):
        raise ValueError('Incomplete live route')
    for m in METHODS:
        trials = [data[m,t] for t in range(3)]
        pool = [x for run in trials for x in run]
        p99 = quantiles(pool, n=100, method='inclusive')[98]
        totals = [math.fsum(run)/1000 for run in trials]
        late = sum(ms > 1000/30 for ms in pool)
        print(f'{route:7} {m:9} {median(totals):6.3f} {p99:6.2f} {max(pool):6.2f} {late:4}',
              'trials_s', ' '.join(f'{t:.5f}' for t in totals),
              'median_cut_ms' if route == 'reveal' else '',
              f'{median(t[2304] for t in trials):.3f}' if route == 'reveal' else '')


def planned():
    phase = {r: [] for r in RULES}
    for block in (0, 5):
        keys = [(r,t) for r in RULES for t in range(block, block + 5)]
        frames = {k: [] for k in keys}
        totals = {}
        with (MATCHED / f'shore_{block}_frames.csv').open() as f:
            for row in csv.DictReader(f):
                if row['path'] != 'shore':
                    raise ValueError('Wrong path')
                record(frames[row['rule'], int(row['trial'])], row, 'wall_ms')
        with (MATCHED / f'shore_{block}_timings.csv').open() as f:
            for row in csv.DictReader(f):
                t, i = int(row['trial']), int(row['order'])
                k = row['rule'], t
                order = RULES[(t + (4-i if block else i)) % 5]
                if k in totals or k[0] != order or row['path'] != 'shore':
                    raise ValueError('Duplicate or wrong order')
                run = frames[k]
                if len(run) != FRAMES or not math.isclose(
                        math.fsum(run), float(row['frames_wall_ms']), abs_tol=0.1):
                    raise ValueError('Incomplete or inconsistent recording')
                totals[k] = float(row['total_ms'])
                phase[k[0]].append(math.fsum(run[:FRAMES//10])/math.fsum(run))
        ratios = [totals['H',t] / totals['P',t] for t in range(block, block+5)]
        print(f'Waterfront trials {block} to {block+4}, paired median H/P {median(ratios):.5f}')
    for r in RULES:
        print(f'{r} median share of summed frame time in first 256 frames {median(phase[r]):.3%}')


if __name__ == '__main__':
    print('Route   policy     med s p99 ms max ms late')
    for path in ('reveal', 'scan', 'turns'):
        live(path)
    planned()
