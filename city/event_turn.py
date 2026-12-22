"""Deferred prefix vs synchronized streaming for a fixed ground-to-street turn.

The solver has no visible output until the final street request. A common
static-ground cache is checked with fresh full-world optics at every tick
that a camera frame is due. Never infer invariance from the camera pitch.
"""
from hashlib import sha256
from pathlib import Path
from statistics import median
import argparse
import numpy as np
from PIL import Image

from event_run import (start, end, now, plan, BIN, PTX, OUT, FIELDS, SOLVERS,
                       digest, write_rows, save, gpu)
from stress_run import camera, SHAPE

CASE = 1024, 128, 5764
EYE = [15.5, 10., 2.4]
DOWN = EYE + [15.5,10.02,.61,33.]
STREET = EYE + [26.6,19.,3.5,84.]
METHODS = [(s,mode) for s in ("full","regional","event") for mode in ("stream","defer")]


def solve(lib, solver, mode, rep, output):
    check = mode=="validate"
    pending = mode=="defer"
    samples = CASE[-1]//4
    states = np.empty((samples,len(FIELDS)))
    resident,_ = plan(CASE,solver)
    frame = np.empty(SHAPE,np.uint8)
    cache = np.empty_like(frame)
    frame.fill(0)
    cache.fill(0)
    before = now()
    lib.event_reset(*CASE,SOLVERS.index(solver),-1)
    start_time = now()
    for i in range(samples):
        last = i==samples-1
        if last:
            turn = now()
        if not pending:
            lib.event_step(states[i].ctypes.data)
        elif last:
            lib.event_batch(states.ctypes.data)
        if last:
            # Synchronize the terminal pair for drawing. For fairness all
            # methods also do the same final state audit on the turn.
            stats = end(lib, resident, states)
        if check or not i or last:
            cam = camera(STREET if last else DOWN)
            lib.draw(cam.ctypes.data,0,frame.ctypes.data,None)
            if i==0:
                np.copyto(cache,frame)
            elif check and not last and not np.array_equal(frame,cache):
                raise ValueError(f"Ground changed at frame {i}")
        else:
            np.copyto(frame,cache)
    finished=now()
    if check:
        Image.fromarray(frame).save(output/"up.jpg", quality=96)
        Image.fromarray(cache).save(output/"down.jpg", quality=96)
    row=dict(solver=solver,mode=mode,repeat=rep,setup_ms=(start_time-before)*1e3,
             turn_ms=(finished-turn)*1e3,total_ms=(finished-start_time)*1e3,
             before_ms=(turn-start_time)*1e3,timeline=stats["timeline"],digest=stats["digest"],
             ground=sha256(cache).hexdigest(),street=sha256(frame).hexdigest())
    print(solver,mode,rep,round(row["total_ms"],2),round(row["turn_ms"],2),flush=True)
    return row


def experiment(output):
    output=output/"turn"
    output.mkdir(exist_ok=True,parents=True)
    rows=[]
    lib=start(True)
    try:
        load=gpu()
        ref=solve(lib,"full","validate",-1,output)
        for rep in range(3):
            for s,mode in METHODS[2*rep:]+METHODS[:2*rep]:
                row=solve(lib,s,mode,rep,output)
                for k in ["timeline","digest","ground","street"]:
                    if row[k]!=ref[k]:
                        raise ValueError(f"Wrong {k} at {s} {mode} {rep}")
                rows.append(row)
    finally:
        lib.close_world()
    write_rows(output/"runs.csv",rows)
    medians={s+"_"+m:{k:median(r[k] for r in rows if (r["solver"],r["mode"])==(s,m))
                       for k in ("total_ms","turn_ms","before_ms","setup_ms")} for s,m in METHODS}
    save(output/"summary.json", dict(case=CASE, medians=medians, uncached_reference=ref,
         gpu_before=load, down=DOWN, street=STREET, binary=digest(BIN), ptx=digest(PTX)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    experiment(p.parse_args().output)
