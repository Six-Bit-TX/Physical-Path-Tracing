"""Matched live frames at 30 Hz plus a second, fixed camera for the RGB audit."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from PIL import Image

from event_run import (BIN, PTX, DATA, OUT, SOLVERS, TARGET, STEP, FIELDS, HZ,
                       start, plan, physics, end, now, gpu, save, digest, write_rows)
from event_rgb import RGB
from stress_run import SHAPE, camera

TICKS = sorted(set([4, 4176] + list(range(40, TARGET[-1]+1, 40))))
VIEWS = ("follow", "junction")


def pose(name, y):
    if name == "junction":
        return [14., 29., 6., 26.6, 33., 3., 86.]
    # Remain inside the optical crop. Wait at the entrance, then track
    # the primary and hold on the exit once it has left the street.
    y = min(61., max(2., y))
    return [15.5, max(1.,y-4), 5.6, 26.6, y+1.8, 3.2, 78.]


def render(lib, name, snapshots, ref=None):
    n,k,ticks = TARGET
    solver = "event" if name=="control" else name
    m,_ = plan(TARGET, solver)
    states = np.empty((ticks//STEP,len(FIELDS)))
    rgb = np.empty(SHAPE, np.uint8)
    t0 = now()
    lib.event_reset(*TARGET, SOLVERS.index(solver), 1 if name=="control" else -1)
    setup = now()-t0
    rows, frames = [], []
    for i,state in enumerate(states):
        tick=(i+1)*STEP
        take=tick in snapshots
        a=now()
        lib.event_step(state.ctypes.data)
        b=now()
        y=state[0] if name!="control" else ref[i,0]
        if name!="control" or take:
            cam=camera(pose("follow",y))
            lib.draw(cam.ctypes.data,0,rgb.ctypes.data,None)
            c=now()
            # Hashing, audit copies and the extra camera are outside the timed request.
            rows.append(dict(tick=tick,solver=name,physics_ms=(b-a)*1000,
                             render_ms=(c-b)*1000,frame_ms=(c-a)*1000,
                             rgb_sha256=sha256(rgb).hexdigest()))
            if take:
                frames.append(rgb.copy())
                cam=camera(pose("junction",y))
                lib.draw(cam.ctypes.data,0,rgb.ctypes.data,None)
                frames.append(rgb.copy())
    stats=end(lib,m,states)
    timing=np.asarray([r["frame_ms"] for r in rows])
    stats.update(setup_s=setup, frames=len(rows), wall_s=float(timing.sum()/1000),
                 physics_s=sum(r["physics_ms"] for r in rows)/1000,
                 render_s=sum(r["render_ms"] for r in rows)/1000,
                 p95_ms=float(np.percentile(timing,95)), worst_ms=float(timing.max()),
                 late=int((timing>1000/30).sum()), fps=float(1000/timing.mean()))
    print(name, stats, flush=True)
    return stats,states,rows,frames


def capture(out, movie=True):
    meta=json.loads((out/"run.json").read_text())
    if meta["binary_sha256"]!=digest(BIN) or meta["ptx_sha256"]!=digest(PTX):
        raise RuntimeError("The sweep and the render build must match")
    folder=out/"visual"
    folder.mkdir(exist_ok=True,parents=True)
    summary,frames,rows={},{},[]
    offsets=np.fromfile(DATA/"offsets.bin","<i4")
    lib=start(True)
    try:
        # Tiny untimed warmup including the first OptiX pipeline launch.
        lib.event_reset(4,16,4,2,-1)
        scratch=np.empty(SHAPE,np.uint8)
        state=np.empty(len(FIELDS))
        lib.event_step(state.ctypes.data)
        cam=camera(pose("junction",0))
        lib.draw(cam.ctypes.data,0,scratch.ctypes.data,None)
        for name in ("full", "event", "regional", "control"):
            status=gpu()
            stats,states,log,frames[name]=render(lib,name,set(TICKS), None if name=="full" else reference)
            stats["gpu_before"]=status
            summary[name]=stats
            if name=="full":
                reference=states
                expected=[r["rgb_sha256"] for r in log]
                refrow=next(r for r in csv.DictReader((out/"measurements.csv").open())
                            if (int(r["districts"]),int(r["k"]),int(r["ticks"]))==TARGET and r["solver"]=="full")
                for key in ("timeline","digest"):
                    if stats[key]!=refrow[key]:
                        raise ValueError("live reference vs sweep "+key)
            elif name!="control":
                np.testing.assert_array_equal(states,reference)
                if stats["digest"]!=summary["full"]["digest"] or [r["rgb_sha256"] for r in log]!=expected:
                    raise ValueError("live camera or debris mismatch at "+name)
            if name!="control":
                rows.extend(log)
            else:
                np.savetxt(folder/"no_visitor.csv",np.column_stack([np.arange(STEP,TARGET[-1]+1,STEP),states]),
                           delimiter=",",header=",".join(["tick"]+FIELDS),comments="",fmt="%.12g")
        # Suppress a feeder in the next pair. Its only causal path is delayed pressure.
        for d in (2,22):
            for s in ("event","full"):
                intervention,x=physics(lib, offsets,TARGET,s,0,suppress=d)
                if s=="event":
                    changed=x
                    local=intervention["digest"]
                else:
                    np.testing.assert_array_equal(x,changed)
                    if intervention["digest"]!=local:
                        raise ValueError("different local debris under intervention")
            when=np.flatnonzero(np.any(x!=reference,axis=1))
            first=int(STEP*(when[0]+1)) if len(when) else None
            if (d==2 and (not first or first<=960)) or (d==22 and (first or local!=summary["full"]["digest"])):
                raise ValueError("pressure causal control failed")
            summary["without_"+str(d)]=dict(first_difference_tick=first,
                peak_y_delta=float(abs(x[:,0]-reference[:,0]).max()),digest=local,
                timeline=intervention["timeline"],grain=intervention["grain"])
    finally:
        lib.close_world()
    write_rows(folder/"live.csv",rows)
    save(folder/"live.json",summary)
    grader=RGB(folder,title="MatrixCity   /   Offscreen impacts")
    if movie:
        from event_movie import Movie
        player=Movie(folder)
    for i,tick in enumerate(TICKS):
        for j,view in enumerate(VIEWS):
            f={s:batch[i*2+j] for s,batch in frames.items()}
            grader.add(tick,view,**f)
            if movie:
                player.add(tick,view,f["event"],f["control"])
            if tick==4176:
                Image.fromarray(f["event"]).save(folder/(view+".jpg"),quality=96)
    report=grader.finish()
    if movie:
        player.finish()
    if not report["passed"]:
        raise ValueError("sampled image below 25 dB")
    meta.update(visual_ticks=TICKS, visual_engine=BIN.name)
    save(out/"run.json",meta)
    print(report["total"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--no-movie",action="store_true")
    args=p.parse_args()
    capture(args.output,not args.no_movie)
