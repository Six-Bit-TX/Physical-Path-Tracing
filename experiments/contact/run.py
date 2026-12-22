"""Run registered contact comparisons. Working directory is this script's folder."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import subprocess as sp
import time
import os

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
ap = argparse.ArgumentParser()
ap.add_argument('--out',default='rerun')
ap.add_argument('--quick',action='store_true')
ap.add_argument('--lock',help='optional advisory GPU lock file')
opts = ap.parse_args()
out = Path(opts.out)
out.mkdir(parents=True,exist_ok=True)
cases = [(16,12,2,0,17,d,1) for d in (0,24,100)]
if not opts.quick:
    cases += [(n,640,c,0,17,0,0) for n in (1,4,16,64,256,1024) for c in (0,1,2)]
    cases += [(1024,r,c,0,17,0,0) for r in (40,160) for c in (0,1,2)]
    cases += [(1024,640,c,1,7919,0,0) for c in (0,1,2)]
    cases += [(64,160,2,2,7919,0,0),(1024,640,2,0,7919,0,0)]
src = hashlib.sha256(Path('contact.cu').read_bytes()).hexdigest()
meta = out/'source.sha256'
if meta.exists() and not meta.read_text().startswith(src):
    raise SystemExit('Source changed. Choose a new output directory.')
meta.write_text(src+'  contact.cu\n')
for ni,(n,r,c,v,seed,d,rgb) in enumerate(cases):
    name=f'n{n}_r{r}_c{c}_v{v}_s{seed}_d{d}'
    path=out/(name+'.trials')
    reps=1 if rgb else 5
    args=['./contact',n,64,r,c,v,seed,d,reps,out/name,rgb]
    if opts.lock:
        args=['flock',opts.lock]+args
    if path.is_file():continue
    print(time.strftime('%H:%M:%S'),f'{ni+1}/{len(cases)}',name,flush=True)
    p=sp.run([str(a) for a in args],text=True,stdout=sp.PIPE)
    if p.returncode:
        print(p.stdout[-1200:])
        p.check_returncode()
    rows=list(csv.DictReader(io.StringIO(p.stdout)))
    if len(rows)!=6*reps+1+rgb:raise ValueError('Incomplete trial set')
    if any(int(row['wrong_states']) or int(row['wrong_pixels']) for row in rows if row['mode'] not in ('mute','locked')):
        raise ValueError('Wrong observation')
    temp=path.with_suffix('.partial')
    temp.write_text(p.stdout)
    temp.replace(path)
