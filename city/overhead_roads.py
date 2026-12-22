"""Choose independent MatrixCity roads using only the initial occupied metre grid.

Binary records are little-endian int32 (west, south, flip). flip=0 is a
64 m by 128 m box and flip=1 transposes the local grid, without reversing it.
No rendered frames, trajectories or simulation outputs participate in selection.
Run "python3 -B overhead_roads.py" in the city checkout to regenerate.
"""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def project(index):
    """South-to-north rasters. Keep counts as well as obstacle silhouettes."""
    tiles = np.memmap(index / 'tiles.bin', '<i4', 'r').reshape(-1, 5)
    cells = np.memmap(index / 'cells.bin', '<i2', 'r').reshape(-1, 4)
    x0, y0 = tiles[:, :2].min(axis=0).tolist()
    x1, y1 = (tiles[:, :2].max(axis=0) + 8).tolist()
    shape = y1-y0, x1-x0
    zmax = np.full(shape, -9, np.int16)
    ground = np.zeros(shape, bool)
    walls = np.zeros(shape, np.int32)
    inner = np.zeros(shape, np.int32)
    for part in np.array_split(cells, 96):
        x, y, z, count = part.T
        x, y = x-x0, y-y0
        np.maximum.at(zmax, (y, x), z)
        at = z == 0
        ground[y[at], x[at]] = True
        at = (z >= 1) & (z <= 10)
        np.add.at(walls, (y[at], x[at]), count[at])
        at &= z <= 9
        np.add.at(inner, (y[at], x[at]), count[at])
    return (x0, y0), (zmax, ground, walls, inner)


def candidates(origin, maps, flip):
    height, ground, walls, inner = [a.T if flip else a for a in maps]

    def band(a, radius, start=0, end=128):
        """Sum across a centre strip on every 8 m aligned 64 by 128 m footprint."""
        offsets = np.arange(32, a.shape[1]-31, 8)[:, None] + np.arange(-radius, radius)
        s = np.ascontiguousarray(a.T[offsets].sum(axis=1, dtype=np.int32).T)
        c = np.pad(s.cumsum(axis=0, dtype=np.int32), ((1, 0), (0, 0)))
        return c[end:end+a.shape[0]-127:8]-c[start:start+a.shape[0]-127:8]

    # At z = 5.61 m, every site in a 4 m-wide core, 1 <= z < 10,
    # is inside the swept sphere when its longitudinal centre passes.
    core = band(inner, 2, 12, 116)
    count = band(walls, 5)
    pavement = band(ground, 5)
    sky = band(height >= 8, 5)
    central = band(height >= 8, 2, 5, 123)
    launch = band(walls, 5, 1, 11) + band(walls, 5, 117, 127)
    # Filter empty strips, water, dense walls and extensively covered roads.
    ok = (core > 0) & (pavement > 32) & (count <= 44000) & (sky <= 960)
    i, j = np.nonzero(ok)
    x, y = (i, j) if flip else (j, i)
    # Prefer free launches, sparse overhead obstacles, visible pavement
    # and a moderate nonzero number of sites along the centreline.
    score = (sky[ok]/1280*6 + central[ok]/472*6 + (1-pavement[ok]/1280)*.5
             + np.abs(np.log(count[ok]/1800))*.15 + np.log1p(launch[ok])*.1)
    return np.column_stack((x*8+origin[0], y*8+origin[1], np.full(len(x), flip),
                            score, core[ok], count[ok], pavement[ok], sky[ok], central[ok],
                            launch[ok]))


def choose(entries, origin, shape, n):
    """Prefer good roads across the entire city before filling nearby gaps."""
    x0, y0 = origin
    occupied = np.zeros((shape[0]//8, shape[1]//8), bool)
    best = entries[np.argsort(entries[:, 3], kind='stable')]
    picked = []
    # Each round takes at most one usable road per 256 m neighbourhood.
    remaining = np.arange(len(best))
    while remaining.size and len(picked) < n:
        taken = set()
        later = []
        for k in remaining:
            x, y, flip = map(int, best[k, :3])
            x, y = (x-x0)//8, (y-y0)//8
            w, h = (16, 8) if flip else (8, 16)
            bucket = ((x+w//2)//32, (y+h//2)//32)
            if bucket in taken:
                later.append(k)
                continue
            region = occupied[y:y+h, x:x+w]
            if region.any():
                continue
            region[:] = True
            taken.add(bucket)
            picked.append(k)
            if len(picked) == n:
                break
        remaining = np.asarray(later, np.int32)
    if len(picked) < n:
        raise RuntimeError(f'Only {len(picked)} disjoint lanes qualified out of {len(entries)}')
    assert occupied.sum() == n*128
    return best[picked]


def check_visibility(roads, origin, height):
    """Uniform scan of a 5 m radius sphere above the static metre columns.

    Sample the upper surface every metre across the projected disk and compare
    to the top of the highest occupied cell. This estimates visibility along
    the lane, without using future ball positions or the effects of damage.
    """
    x, y, flip = roads.T
    x = x[:, None, None] - origin[0]
    y = y[:, None, None] - origin[1]
    flip = flip[:, None, None]
    i, j = np.meshgrid(np.arange(-5, 5), np.arange(-5, 5))
    r2 = (i+.5)**2 + (j+.5)**2
    inside = r2 < 25
    sphere = 5.61 + np.sqrt(25-r2[inside])
    u = 32 + i[inside][None, None, :]
    v = np.arange(5, 124)[None, :, None] + j[inside][None, None, :]
    sky = height[y + np.where(flip, u, v), x + np.where(flip, v, u)] + 1
    visible = (sky < sphere).mean(axis=2)
    return dict(any_visible=float((visible > 0).mean()),
                majority_visible=float((visible > .5).mean()),
                initial_any_visible=float((visible[:, [1, -2]] > 0).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, default=ROOT/'data/stress')
    parser.add_argument('--out', type=Path, default=ROOT/'results/overhead')
    parser.add_argument('--count', type=int, default=1024)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    origin, maps = project(args.index)
    print('Projected', maps[0].shape, flush=True)
    entries = np.concatenate([candidates(origin, maps, flip) for flip in (0, 1)])
    print('Candidates', len(entries), flush=True)
    selected = choose(entries, origin, maps[0].shape, args.count)
    selected = selected[np.random.default_rng(128).permutation(len(selected))]
    roads = selected[:, :3].astype('<i4')
    stats = dict(n=len(roads), horizontal=int(roads[:, 2].sum()),
                 candidates=len(entries), min_xy=roads[:, :2].min(axis=0).tolist(),
                 max_xy=roads[:, :2].max(axis=0).tolist(),
                 clear_center_fraction=float(1-selected[:, 8].mean()/472),
                 clear_strip_fraction=float(1-selected[:, 7].mean()/1280),
                 ground_fraction=float(selected[:, 6].mean()/1280),
                 guaranteed_core_sites=int(selected[:, 4].sum()),
                 wall_sites=int(selected[:, 5].sum()),
                 clear_launch_lanes=int((selected[:, 9] == 0).sum()))
    print(stats, flush=True)
    print('Static overhead visibility estimate', check_visibility(roads, origin, maps[0]))
    args.out.mkdir(parents=True, exist_ok=True)
    roads.tofile(args.out/'roads.bin')
    description = ('Each row is [west_m, south_m, flip]. A 64 x 128 m footprint is '
                   'transposed if flip=1. Clear fractions count XY metre cells '
                   'without occupancy at z >= 8 m over the central 4 m or entire '
                   '10 m strip. Core counts use 4 x 104 m at 1 <= z < 10 m. Wall '
                   'counts use 10 x 128 m at 1 <= z < 11 m.')
    meta = dict(stats, description=description, roads=roads.tolist())
    (args.out/'roads.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
