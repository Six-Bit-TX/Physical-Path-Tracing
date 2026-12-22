"""Summarize exact recorded camera controls without using GPU resources."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import numpy as np


SCENARIOS = dict(waterfront="Waterfront", scan="North to south", reveal="Late cut",
                 cuts="Four districts", quarter="Quarter city", city="Whole city")
METHODS = ("full","region","deadline","online")


def plan(rows):
    """Independent brute-force camera-to-cause check of the GPU plan."""
    p=np.array([[int(a[v]) for v in ("x","y","w","h")] for a in rows])
    assert len(p)==2560 and [int(r["tick"]) for r in rows]==list(range(4,10241,4))
    return p


def check_plan(rect, roads):
    x0=(roads[:,0]+3152)//2
    y1=(4864-roads[:,1])//2
    x1=x0+32*(1+roads[:,2])
    y0=y1-32*(2-roads[:,2])
    x,y,w,h=rect.T[:,:,None]
    tick=4*np.arange(1,len(rect)+1)
    overlap=(x<x1)&(x+w>x0)&(y<y1)&(y+h>y0)
    end=np.max(overlap*tick[:,None],axis=0)
    i=np.arange(len(roads))
    deadline=(end[None,:]-960*np.abs(i[:,None]-i[None,:])).max(axis=1)
    return overlap.sum(axis=1),end,deadline


def timings(path, batch):
    data={}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            trial=int(row["trial"])
            if trial<0:
                continue
            key=row["method"]
            a=data.setdefault(key,{}).setdefault(trial,[])
            assert int(row["first_tick"])==batch*len(a)
            assert int(row["last_tick"])==batch*(len(a)+1)
            a.append(float(row["ms"]))
    series={m:np.array([data[m][t] for t in range(len(data[m]))]) for m in METHODS}
    assert len({i.shape for i in series.values()})==1
    assert series["full"].shape[1]*batch==10240
    return series


def analyze(root, label, stem, roads):
    with (root/f"path_{stem}.csv").open() as f:
        rows=list(csv.DictReader(f))
    positions=plan(rows)
    counts,end,dead=check_plan(positions,roads)
    assert counts.tolist()==[int(r["roads"]) for r in rows]
    checks=(root/f"check_{stem}.txt").read_text().splitlines()
    rays=int(np.prod(positions[:,2:],axis=1).sum())
    assert checks==[f"{m} mismatches 0 rays {rays}" for m in METHODS[1:]]
    series=timings(root/f"timings_{stem}.csv",64)
    runs={m:v.sum(axis=1) for m,v in series.items()}
    row=dict(label=label, name=stem, equal=True, rays=rays, view_w=int(positions[0,2]),view_h=int(positions[0,3]),
             unique_roads=int((end>0).sum()), driver_roads=int((dead>0).sum()),
             grain_ticks=int(end.sum()), driver_ticks=int(dead.sum()), n=len(runs["full"]),
             full_ms=median(runs["full"]),ppt_ms=median(runs["deadline"]),
             region_ms=median(runs["region"]),online_ms=median(runs["online"]),
             paired={m:dict(wins=int((x<runs["full"]).sum()), median=median(runs["full"]/x),
                            minimum=float(min(runs["full"]/x)),maximum=float(max(runs["full"]/x)))
                     for m,x in runs.items() if m!="full"},
             positions=positions[:,:2].tolist())
    for k in ("unique_roads","driver_roads","grain_ticks","driver_ticks"):
        assert int(rows[0][k])==row[k]
    latency=root/f"latency_{stem}.csv"
    if latency.exists():
        costs=timings(latency,4)
        # Typical cost of each frame, keeping true first-look stalls.
        row["frame_ms"]={}
        for m,c in costs.items():
            x=np.median(c,axis=0)
            row["frame_ms"][m]=dict(median=float(np.median(x)), p99=float(np.percentile(x,99)),
                    worst=float(x.max()), tick=4*(int(x.argmax())+1), first_cut=float(x[2304]),return_cut=float(x[2432]))
    return row


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    root=parser.parse_args().folder
    roads=np.fromfile(root/"roads.bin","<i4").reshape(1024,3)
    result=[]
    for name,label in SCENARIOS.items():
        row=analyze(root,label,name,roads)
        print(label,row["unique_roads"],[(k,round(row[k+"_ms"],2)) for k in ("full","region","ppt","online")])
        result.append(row)
    (root/"cameras.json").write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n")
