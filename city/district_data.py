#!/usr/bin/env python3
"""Build distinct 64 m MatrixCity districts for the simultaneous activity test.

Run after stress_inventory and stress_pack, e.g. python3 district_data.py.
Use an empty --out directory. The last file, data.json, marks completion.
Each site is retained, in the source tile / metre / CSR order within a
district. All tracks point along local +y. No simulated outcome informs
selection. The observer's district is hand picked for visibility.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np


COUNT = 1024
OPTICAL = 8
OBSERVER = (1560, 1120, 2)  # southwest origin in metres, CCW quarter turns
SEED = 271828


def integral(grid):
    # The full checkpoint contains fewer than 2^31 sites.
    grid.cumsum(0, out=grid)
    grid.cumsum(1, out=grid)
    return np.pad(grid, ((1, 0), (1, 0)))


def select(tiles, first, cells):
    """Score tile-aligned windows, then greedily exclude overlapping crops."""
    x, y, z, begin, end = tiles.T
    mx, my = int(x.min()), int(y.min())
    tx, ty = (x - mx) // 8, (y - my) // 8
    shape = (int(tx.max()) + 1, int(ty.max()) + 1)
    counts = first[end] - first[begin]

    def tile_counts(low, high):
        grid = np.zeros(shape, np.int32)
        mask = (z >= low) & (z < high)
        np.add.at(grid, (tx[mask], ty[mask]), counts[mask])
        a = integral(grid)
        return a[8:, 8:] - a[:-8, 8:] - a[8:, :-8] + a[:-8, :-8]

    population = tile_counts(-8, 48)
    urban = tile_counts(8, 32) > 15000
    i, j = np.where(urban & (population >= 180000) & (population <= 240000))
    sizes = population[i, j]
    i, j = i * 8, j * 8

    def metre_counts(low, high):
        grid = np.zeros((8 * shape[0], 8 * shape[1]), np.int32)
        for block in np.array_split(cells, 128):
            keep = (block[:, 2] >= low) & (block[:, 2] < high)
            cx, cy, _, n = block[keep].astype(np.int32).T
            np.add.at(grid, (cx - mx, cy - my), n)
        return integral(grid)

    road, wall = metre_counts(0, 1), metre_counts(1, 7)
    candidates = []
    for turns in range(4):
        def region(a, x0, y0, x1, y1):
            # Transform this local half-open rectangle back to the source grid.
            for _ in range(turns):
                x0, y0, x1, y1 = y0, 64 - x1, y1, 64 - x0
            return (a[i+x1, j+y1] - a[i+x0, j+y1]
                    - a[i+x1, j+y0] + a[i+x0, j+y0])

        launch = region(road, 28, 2, 36, 10)
        blocked = region(wall, 28, 2, 36, 10)
        corridor = region(wall, 30, 10, 34, 55)
        early = region(wall, 30, 10, 34, 46)
        ground = region(road, 0, 0, 64, 64)
        eligible = ((launch >= 600) & (blocked == 0) & (corridor > 300)
                    & (early > 100) & (ground > 18000))
        for n in np.flatnonzero(eligible):
            score = abs(sizes[n] - 210000)/30000 + .25*abs(np.log(corridor[n]/1350))
            origin = (int(i[n] + mx), int(j[n] + my), turns)
            candidates.append((-1 if origin == OBSERVER else score, *origin,
                               int(sizes[n]), int(corridor[n]), int(launch[n])))

    used = np.zeros(shape, bool)
    selected = []
    for _, x0, y0, angle, size, obstacles, pavement in sorted(candidates):
        a, b = (x0 - mx)//8, (y0 - my)//8
        footprint = used[a:a+8, b:b+8]
        if footprint.any():
            continue
        footprint[:] = True
        selected.append(dict(x=x0, y=y0, turns_ccw=angle, sites=size,
                             corridor=obstacles, launch_pavement=pavement))
        if len(selected) == COUNT:
            break
    if len(selected) != COUNT:
        raise ValueError('not enough eligible disjoint districts')
    first_crop = selected[0]
    if (first_crop['x'], first_crop['y'], first_crop['turns_ccw']) != OBSERVER:
        raise ValueError('observer missing from eligible districts')
    # The same nested prefixes are used in every scenario, without a trend
    # towards lower selection scores at small scales. The observer stays first.
    order = np.random.default_rng(SEED).permutation(np.arange(1, COUNT))
    return [selected[0]] + [selected[k] for k in order]


def rotate(a, turns, pivot=0):
    """Rotate the first two axes of each vector about (pivot/2, pivot/2)."""
    for _ in range(turns):
        x = a[:, 0].copy()
        a[:, 0] = pivot - a[:, 1]
        a[:, 1] = x


def extract(index, pack, out):
    tiles = np.fromfile(index/'tiles.bin', '<i4').reshape(-1, 5)
    first = np.memmap(index/'first.bin', '<u4', 'r')
    cells = np.memmap(index/'cells.bin', '<i2', 'r').reshape(-1, 4)
    ids = np.memmap(index/'ids.bin', '<u4', 'r')
    xyz = np.memmap(pack/'xyz.bin', '<f4', 'r').reshape(-1, 3)
    nd = np.memmap(pack/'nd.bin', '<f2', 'r').reshape(-1, 4)
    rgb = np.memmap(pack/'rgb.bin', '<f2', 'r').reshape(-1, 4, 3)
    if any(len(v) != first[-1] for v in (ids, xyz, nd, rgb)):
        raise ValueError('index and packed site counts disagree')
    districts = select(tiles, first, cells)
    offsets = np.cumsum([0] + [d['sites'] for d in districts], dtype='<i4')
    stats = dict(count=COUNT, sites=int(offsets[-1]), optical_districts=OPTICAL,
                 crop_m=[[0, 64], [0, 64], [-8, 48]], ground_m=.61,
                 source='MatrixCity big_city/full30', source_sites=int(first[-1]),
                 transform='12.5 * xyz + (512,-205,4), subtract (x,y,0), '
                           'rotate turns_ccw quarter turns about (32,32)',
                 min_sites=min(d['sites'] for d in districts),
                 max_sites=max(d['sites'] for d in districts), seed=SEED)
    print(stats, flush=True)

    # Assign each tile to at most one district. Group by district while
    # preserving the tile order to read contiguous intervals of sites.
    x, y, z, begin, end = tiles.T
    mx, my = int(x.min()), int(y.min())
    tx, ty = (x - mx)//8, (y - my)//8
    owner = np.full((tx.max()+1, ty.max()+1), -1, np.int32)
    for k, row in enumerate(districts):
        i, j = (row['x']-mx)//8, (row['y']-my)//8
        owner[i:i+8, j:j+8] = k
    owners = owner[tx, ty]
    keep = np.flatnonzero((owners >= 0) & (z >= -8) & (z < 48))
    ordered = keep[np.argsort(owners[keep], kind='stable')]
    groups = np.split(ordered, np.searchsorted(owners[ordered], np.arange(1, COUNT)))
    upper = np.nextafter(np.array([64, 64, 48], '<f4'), np.float32(0))
    out.mkdir(parents=True, exist_ok=True)
    paths = {key: out/(key+'.bin') for key in ('offsets', 'xyz', 'id', 'nd', 'rgb')}
    if any(path.exists() for path in [*paths.values(), out/'data.json']):
        raise FileExistsError(f'district files already present in {out}, use an empty --out')
    with ExitStack() as stack:
        handles = {key: stack.enter_context(path.open('xb')) for key, path in paths.items()}
        offsets.tofile(handles['offsets'])
        for k, (d, group) in enumerate(zip(districts, groups)):
            d.update(id=k, offset=int(offsets[k]))
            turns = d['turns_ccw']
            starts, stops = first[begin[group]], first[end[group]]
            ix = np.concatenate([np.arange(a, b, dtype=np.int32)
                                 for a, b in zip(starts, stops)])
            if len(ix) != d['sites']:
                raise ValueError(f'wrong site count in district {k}')
            p = xyz[ix].astype(np.float64)*12.5
            p += [512-d['x'], -205-d['y'], 4]
            if (p < [0, 0, -8]).any() or (p >= [64, 64, 48]).any():
                raise ValueError(f'index and coordinates disagree in district {k}')
            rotate(p, turns, 64)
            # A reversed edge maps exactly 0 to 64. Nudge just those upper
            # endpoints and any float32 roundups by one ULP into the crop.
            local = p.astype('<f4')
            np.minimum(local, upper, out=local)
            local.tofile(handles['xyz'])
            ids[ix].tofile(handles['id'])
            if k < OPTICAL:
                normals, colors = nd[ix], rgb[ix]
                rotate(normals, turns)
                rotate(colors[:, 1:], turns)
                normals.tofile(handles['nd'])
                colors.tofile(handles['rgb'])
            if k % 128 == 0:
                print(k, d, flush=True)
    stats['districts'] = districts
    with (out/'data.json').open('x') as f:
        json.dump(stats, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, default=Path(__file__).parent/'data/stress')
    parser.add_argument('--pack', type=Path, default=Path('/dev/shm/pptpack'))
    parser.add_argument('--out', type=Path, default=Path('/dev/shm/pptstreets'))
    args = parser.parse_args()
    extract(args.index, args.pack, args.out)
