"""Recompute every timing, demand, ratio and frame count from archived records."""
import argparse
import csv
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

CASES = {'shore1024':1024,'shore4096':4096,'shore':10240,'scan':10240,'heldout':10240,'map':10240}
TRIALS=10
RULES='FRLHP'


def read(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def integer(d,k):
    return int(d[k])


def check_equal(fresh,stored):
    """Permit only insignificant floating point variation across NumPy builds."""
    if isinstance(fresh,list):
        assert isinstance(stored,list) and len(fresh)==len(stored)
        for a,b in zip(fresh,stored):
            check_equal(a,b)
    elif isinstance(fresh,dict):
        assert isinstance(stored,dict) and set(fresh)==set(stored)
        for k,v in fresh.items():
            check_equal(v,stored[k])
    elif isinstance(fresh,float):
        assert abs(fresh-stored)<=1.e-10*max(1.,abs(fresh))
    else:
        assert fresh==stored


def camera(name,ticks):
    nf=ticks//4
    f=np.arange(nf,dtype=np.int64)
    x=np.full(nf,1216); y=np.full(nf,392)
    if name=='map':
        return np.zeros((nf,1),dtype=int),np.zeros((nf,1),dtype=int),2904,3400
    if name=='scan':
        y+=2008*f//(nf-1)
    if name=='heldout':
        u=f/(nf-1)
        x+=np.rint(160*np.cos(2*np.pi*u)).astype(int)
        y=2400-np.rint(2008*u).astype(int)
    return x[:,None],y[:,None],363,425


def expected(name,roads):
    # This intentionally does not call the two-pass planner. Evaluate all
    # source-target pairs directly to catch incorrect propagation bounds.
    ticks=CASES[name]
    x,y,w,h=camera(name,ticks)
    x0=(roads[:,0]+3152)//2; y1=(4864-roads[:,1])//2
    x1=x0+32*(1+roads[:,2]); y0=y1-32*(2-roads[:,2])
    seen=(x<x1)&(x+w>x0)&(y<y1)&(y+h>y0)
    assert seen.any(axis=1).all()
    views=1+np.count_nonzero((np.diff(x[:,0])!=0)|(np.diff(y[:,0])!=0))
    last=(seen*np.arange(4,ticks+1,4)[:,None]).max(axis=0)
    i=np.arange(len(last))
    deadline=(last[None,:]-960*np.abs(i[:,None]-i[None,:])).max(axis=1)
    allsteps=np.full_like(last,ticks)
    work={'F':(allsteps,allsteps),'R':((last>0)*ticks,allsteps),
        'L':(last,allsteps),'H':(last,(deadline>0)*ticks),'P':(last,deadline)}
    fixed=dict(states=int(2*seen.sum()),keys=w*h*ticks//4,views=int(views),width=w,height=h,
        visible=int((last>0).sum()),active=int((deadline>0).sum()))
    def counts(r,detail,drivers):
        times=np.unique(np.r_[detail,drivers])
        return dict(detail=int(detail.sum()),drivers=int(drivers.sum()),
            epochs=int((times>0).sum()) if r!='F' else 0)
    return fixed,{r:counts(r,*v) for r,v in work.items()}


def series(arr):
    return dict(median=float(np.median(arr)),minimum=float(np.min(arr)),maximum=float(np.max(arr)))


def comparison(a,b,idx):
    vals=np.array(a)/np.array(b)
    resampled=np.median(vals[idx],axis=1)
    return dict(**series(vals),wins=int((vals>1).sum()),ci95=np.percentile(resampled,[2.5,97.5]).tolist())


def verify(folder,name,roads,projection):
    length=CASES[name]
    expected_frames=length//4
    fixed,work=expected(name,roads)
    checks=list(read(folder/f'{name}_check.csv'))
    assert [r['rule'] for r in checks]==list(RULES)
    for row in checks:
        assert row['path']==name and int(row['ticks'])==length and int(row['seed'])==(731 if name=='heldout' else 13)
        for k in ['key_errors','rgb_errors','state_errors']:
            assert integer(row,k)==0
        for k in ['states','keys','views']:
            assert integer(row,k)==fixed[k]
        for k,v in work[row['rule']].items():
            assert integer(row,k)==v
    runs={}
    for csvfile in sorted(folder.glob(f'{name}_*_timings.csv')):
        for row in read(csvfile):
            i=integer(row,'trial')
            shift=i%5
            order=row['rule']
            j=integer(row,'order')
            assert row['path']==name and int(row['ticks'])==length
            assert 0<=j<5 and 0<=i<TRIALS and RULES[(shift+(4-j if i>=5 else j))%5]==order
            assert (i,order) not in runs
            assert int(row['bytes_per_frame'])==fixed['width']*fixed['height']*4
            for k,v in work[order].items():
                assert integer(row,k)==v
            runs[i,order]=row
    assert len(runs)==TRIALS*len(RULES), (name,len(runs))
    frames={k:[] for k in runs}
    for csvfile in sorted(folder.glob(f'{name}_*_frames.csv')):
        for row in read(csvfile):
            a=frames[int(row['trial']),row['rule']]
            assert row['path']==name and 4*(len(a)+1)==int(row['tick'])
            a.append([float(row[s]) for s in ('step_cuda_ms','draw_cuda_ms','wall_ms')])
    for key,samples in frames.items():
        run=runs[key]
        assert len(samples)==expected_frames
        arr=np.array(samples)
        assert np.isfinite(arr).all() and arr.min()>=0
        step,draw,host=arr.sum(axis=0)
        assert abs(step-float(run['step_cuda_ms']))<1.e-4 and abs(draw-float(run['draw_cuda_ms']))<1.e-4
        assert host<=float(run['frames_wall_ms'])+1.e-4
        assert float(run['total_ms'])>=sum(float(run[k]) for k in ('camera_ms','queue_ms','reset_ms','frames_wall_ms'))-1.e-4
    elapsed={}
    method={}
    for r in RULES:
        rows=[runs[i,r] for i in range(TRIALS)]
        def values(k):
            return np.array([float(row[k]) for row in rows])
        elapsed[r]=values('total_ms')
        allframes=np.concatenate([frames[i,r] for i in range(TRIALS)])[:,2]
        latency=dict(zip(['p50','p95','p99','worst'],np.percentile(allframes,[50,95,99,100]).tolist()))
        latency.update(misses=int((allframes>1000/30).sum()),n=len(allframes))
        method[r]=dict(**work[r],total_ms=series(elapsed[r]),latency_ms=latency,
            device_bytes=int(max(values('device_bytes'))),rss_bytes=int(max(values('rss_bytes'))),
            pinned_bytes=int(max(values('pinned_bytes'))),
            median_ms={k:float(np.median(values(k))) for k in ('preprocess_ms','resources_ms','camera_ms',
                'queue_ms','reset_ms','step_cuda_ms','draw_cuda_ms','frames_wall_ms')})
        method[r]['median_ms']['loaded_total']=float(np.median(elapsed[r]+values('preprocess_ms')+values('resources_ms')))
        method[r]['median_ms']['cold_estimate']=projection+method[r]['median_ms']['loaded_total']
    idx=np.random.default_rng(2027).integers(0,TRIALS,size=(20000,TRIALS))
    pairs={a+b:comparison(elapsed[a],elapsed[b],idx) for a,b in ('FR','RL','LH','HP','FP','RP','LP')}
    return dict(path=name,ticks=length,n=TRIALS,seed=731 if name=='heldout' else 13,
        **fixed,methods=method,ratios=pairs)


def render(rows):
    title=['# Matched query timings','',
        'Cells under F through P are median wall milliseconds for each recording, including the entire requested output transferred to host memory. Ratios use the median of ten paired ratios and a 95% percentile bootstrap interval over paired blocks. W counts faster P runs.','',
        '| Camera | Ticks | F | R | L | H | P | F/P | L/P | H/P | W vs H |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for case in rows:
        r=case['ratios'];m=case['methods']
        costs=[f"{m[v]['total_ms']['median']:.2f}" for v in RULES]
        def ratio(k):
            d=r[k];lo,hi=d['ci95']
            return f"{d['median']:.3f} [{lo:.3f}, {hi:.3f}]"
        title.append('| '+' | '.join([case['path'],str(case['ticks']),*costs,ratio('FP'),ratio('LP'),
            ratio('HP'),str(r['HP']['wins'])+'/10'])+' |')
    title.extend(['','## Wall latency and work','','Pooled frame latencies include four solver ticks, rasterization, packing and synchronous readback. Planning and reset are charged once to the recording. Misses exceed 33.333… ms. CUDA intervals are recorded in the same timed passes.','',
        '| Camera | Rule | Driver ticks | Debris ticks | Planning ms | Road CUDA ms | Draw CUDA ms | p50 ms | p95 ms | p99 ms | Worst ms | Misses |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for case in rows:
        for r,m in case['methods'].items():
            lat=m['latency_ms'];t=m['median_ms']
            title.append('| '+' | '.join([case['path'],r,str(m['drivers']),str(m['detail']),
                f"{t['camera_ms']+t['queue_ms']:.3f}",f"{t['step_cuda_ms']:.3f}",f"{t['draw_cuda_ms']:.3f}",
                *(f"{lat[k]:.3f}" for k in ('p50','p95','p99','worst')),f"{lat['misses']}/{lat['n']}"])+' |')
    return '\n'.join(title)+'\n'


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',type=Path,default=Path('results'))
    ap.add_argument('--roads',type=Path,default=Path('roads.json'))
    ap.add_argument('--cases',nargs='+',default=list(CASES))
    action=ap.add_mutually_exclusive_group()
    action.add_argument('--write',action='store_true')
    action.add_argument('--check',action='store_true')
    args=ap.parse_args()
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    roads=np.array(json.loads(args.roads.read_text())['roads'])
    assert roads.shape==(1024,3)
    overhead=json.loads((args.folder/'projection.json').read_text())
    rows=[verify(args.folder,name,roads,overhead['full_ms']) for name in args.cases]
    table=render(rows)
    print(table)
    if args.write:
        (args.folder/'summary.json').write_text(json.dumps(rows,allow_nan=False,indent=2)+'\n')
        (args.folder/'tables.md').write_text(table)
    if args.check:
        for manifest in (Path('protocol.sha256'),args.folder/'source.sha256'):
            for line in manifest.read_text().splitlines():
                digest,name=line.split('  ',1)
                assert sha256(Path(name).read_bytes()).hexdigest()==digest,name
        if (args.folder/'packing.txt').exists():
            from projection_info import parse
            check_equal(overhead,parse(args.folder/'packing.txt'))
        check_equal(rows,json.loads((args.folder/'summary.json').read_text()))
        assert table==(args.folder/'tables.md').read_text()
        print('Protocol, source, work schedules, trial and frame records, reported summary and tables agree.')
