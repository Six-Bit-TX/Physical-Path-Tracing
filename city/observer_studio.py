"""Compile the portable, data-backed MatrixCity paper viewer."""
import argparse
import base64
import csv
import json
import math
import mimetypes
import re
from pathlib import Path
from statistics import median

from overhead_report import PIXELS, psnr


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def local_asset(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f'Expected local viewer asset {name}')
    return name


def measures(root):
    with (root/'audit.csv').open() as file:
        audit = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(file)]
    if [row['tick'] for row in audit] != list(range(4, 10241, 4)):
        raise ValueError("Incomplete 120 Hz experiment trace")
    with (root/'reuse_touched.csv').open() as file:
        refresh = {int(r['tick']): int(r['sweep_reuse']) for r in csv.DictReader(file)}
    if refresh.keys() != set(range(4, 10241, 4)):
        raise ValueError("Incomplete refresh trace")
    frames = []
    for row in audit:
        if row['tick'] % 16:
            continue
        frames.append([row['visible_balls'], row['moving_px'], row['settled_px'],
                       round(psnr(row['sse'], PIXELS), 2),
                       round(psnr(row['sse'], row['foreground']), 2),
                       refresh[row['tick']]])
    return frames


def inspector(root):
    path = root/'inspector.json'
    if not path.exists():
        return []
    crops = sorted(load(path), key=lambda c: c['tick'])
    for item in crops:
        if not 0 < item['tick'] <= 10240:
            raise ValueError("Inspector timestamp outside the film")
        for field in ('full', 'coarse', 'difference'):
            local_asset(root, item[field])
    return crops


def reuse(root):
    with (root/'reuse.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if int(r['repeat']) >= 0]
    def by_run(kind):
        return {int(r['repeat']): float(r['ms']) for r in rows
                if r['method'] == kind and int(r['ticks']) == 10240 and int(r['balls']) == 2048}
    direct, replay = by_run('sweep'), by_run('sweep_reuse')
    if not direct or direct.keys() != replay.keys():
        raise ValueError('Expected matched reuse trials')
    def parse(s):
        pairs = s.split()
        return dict(zip(pairs[::2], map(float, pairs[1::2])))
    line = next(s for s in (root/'reuse_check.txt').read_text().splitlines()
                if s.startswith('sweep_reuse '))
    check = parse(line.partition(' ')[2])
    if check['rgb_mismatch'] or check['key_mismatch'] or check['pixels'] != 2560*PIXELS:
        raise ValueError('Temporal replay did not reproduce the full recording')
    return dict(full=median(direct.values()), replay=median(replay.values()),
                wins=sum(replay[r] < v for r,v in direct.items()), n=len(replay),
                **check, **parse((root/'reuse_setup.txt').read_text()))


def footprints(root):
    path = root/'cameras.json'
    if not path.exists():
        return [], []
    local_asset(root, 'city.jpg')
    import numpy as np
    from overhead_cameras import check_plan
    lanes = np.array(load(root/'roads.json')['roads'])
    x, y, flip = lanes.T
    boxes = np.stack([(x+3152)//2, (4864-y)//2-32*(2-flip), 32*(1+flip), 32*(2-flip)], axis=1)
    rows = load(path)
    for row in rows:
        w, h = row['view_w'], row['view_h']
        if not (row['positions'] and 0 < w <= 2904 and 0 < h <= 3400):
            raise ValueError(f"Invalid viewport for {row['label']}")
        for x, y in row['positions']:
            if not (0 <= x <= 2904-w and 0 <= y <= 3400-h):
                raise ValueError(f"Viewport out of bounds for {row['label']}")
        if not (math.isfinite(row['full_ms']) and math.isfinite(row['ppt_ms'])
                and min(row['full_ms'], row['ppt_ms']) > 0):
            raise ValueError("Timings must be positive and finite")
        rects = np.array([[x, y, w, h] for x, y in row['positions']])
        _, end, deadline = check_plan(rects, lanes)
        if (len(rects) != 2560 or sum(end > 0) != row['unique_roads']
                or sum(end) != row['grain_ticks'] or sum(deadline) != row['driver_ticks']):
            raise ValueError("Camera record and reconstructed deadlines disagree")
        row['deadlines'] = np.stack((end, deadline), axis=1).tolist()
    return rows, boxes.tolist()


def packed(root):
    path = root/'factorial.csv'
    if not path.exists() or not (root/'grain_check.txt').is_file():
        return None
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['kind']=='frames' and int(r['repeat'])>=0]
    trials = {name:{int(r["repeat"]):float(r["ms"]) for r in rows if r["method"]==name}
              for name in ("sweep","sweep_reuse","packed","packed_reuse")}
    ids = set(range(len(trials["sweep"])))
    if not ids or len(rows)!=4*len(ids) or any(t.keys()!=ids for t in trials.values()):
        raise ValueError("Expected four matched citywide measurements per trial")
    ms = {name:median(t.values()) for name,t in trials.items()}
    wins = sum(trials["sweep_reuse"][i]>trials["packed_reuse"][i] for i in ids)
    return dict(n=len(ids), gain=ms["sweep"]/ms["packed_reuse"], ms=ms, wins=wins,
                same_cache=ms["sweep_reuse"]/ms["packed_reuse"])


def predictions(root):
    path = root/'predict.json'
    if not path.is_file():
        return []
    rows = load(path)
    for r in rows:
        keys = ['ms', 'p99_ms', 'worst_ms']
        if r['name']=='reveal':
            keys.append('cut_ms')
        for method in ('full', 'demand', 'forecast', 'bounded'):
            if any(not math.isfinite(r[method][k]) or r[method][k] < 0 for k in keys):
                raise ValueError("Invalid camera prediction timing")
        source = root/('predict_'+r['name']+'.csv')
        if source.is_file():
            costs = {m: [[] for _ in range(2560)] for m in ('full','demand','forecast','bounded')}
            with source.open() as stream:
                for sample in csv.DictReader(stream):
                    if int(sample['trial']) >= 0:
                        tick = int(sample['tick'])
                        if not 4 <= tick <= 10240 or tick%4:
                            raise ValueError("Frame timestamp outside the simulation")
                        costs[sample['method']][tick//4-1].append(float(sample['ms']))
            sizes = {len(frame) for work in costs.values() for frame in work}
            if len(sizes) != 1 or not min(sizes):
                raise ValueError(f"Incomplete measurements in {source}")
            r['trace'] = {m:[round(median(times), 5) for times in series] for m,series in costs.items()}
    return rows


def queued(root, cameras):
    path = root/'queues.json'
    if not path.exists():
        return {}
    rows = {r['name']: r for r in load(path)}
    if set(rows) != {c['name'] for c in cameras}:
        raise ValueError("Mismatched queue and camera scenarios")
    for r in rows.values():
        if not all(0 < r['ms'][m] < math.inf for m in ('region','full','deadline')):
            raise ValueError("Invalid queue timing")
    return rows


def intervention(root):
    if not (root/'causal.csv').is_file():
        return None
    with (root/'causal.csv').open() as source:
        rows = [dict(tick=int(r['tick']), error=float(r['ball_max_m']),
                     px=int(r['wrong_pixels']), mismatch=int(r['ppt_errors'])) for r in csv.DictReader(source)]
    if [r['tick'] for r in rows] != list(range(4,10241,4)) or any(r['mismatch'] for r in rows):
        raise ValueError("Incomplete or mismatched intervention")
    film = rows[3::4]
    return dict(first=next(r for r in rows if r['px']),
                peak=max(rows, key=lambda r:r['error']),
                onset=next(r for r in film if r['px']),
                late=max(film, key=lambda r:r['error']))


def build(root, standalone=None):
    for filename in ('overhead.mp4', 'overhead.jpg', 'paired.csv', 'render_check.txt'):
        local_asset(root, filename)
    cameras, roads = footprints(root)
    payload = dict(stats=load(root/'summary.json'), frames=measures(root), reuse=reuse(root),
                   crops=inspector(root), cameras=cameras, roads=roads, packed=packed(root),
                   predictions=predictions(root), queues=queued(root, cameras),
                   causal=intervention(root))
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    # No fetch() is needed on file://. Keep data inside one inert JSON element.
    encoded = json.dumps(payload, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    html = template.replace('@@DATA@@', encoded)
    (root/'studio.html').write_text(html.replace('@@BUNDLE@@','{}'), encoding='utf-8')
    if standalone:
        names=set(re.findall(r'href="([^"#]+)"',template))
        names.update(['overhead.jpg','city.jpg','causal.jpg'])
        for item in payload['crops']:
            names.update(item[k] for k in ('full','coarse','difference'))
        assets={}
        for name in sorted(names):
            local_asset(root,name)
            mime=mimetypes.guess_type(name)[0] or 'application/octet-stream'
            assets[name]=(mime,base64.b64encode((root/name).read_bytes()).decode('ascii'))
        standalone.write_text(html.replace('@@BUNDLE@@',json.dumps(assets).replace('<',r'\u003c')),encoding='utf-8')
    print(root/'studio.html', len(payload['frames']), 'movie frames,',
          len(payload['crops']), 'comparisons,', len(payload['cameras']), 'camera paths')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=Path('results/overhead'))
    parser.add_argument('--standalone',type=Path,help='Also write one self-contained HTML file with all media and downloads')
    args=parser.parse_args()
    build(args.folder,args.standalone)
