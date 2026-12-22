"""Render and compare both cameras at every point of the timing sweep."""
import csv
from hashlib import sha256
import argparse
from pathlib import Path

import numpy as np

from event_run import CASES, OUT, BIN, DATA, digest, physics, start, write_rows
from event_visual import pose, VIEWS
from stress_run import SHAPE, camera
from score import psnr


def grade(out):
    from json import loads
    if digest(BIN)!=loads((out/"run.json").read_text())["binary_sha256"]:
        raise RuntimeError("Use the same build as the sweep")
    with (out/"measurements.csv").open() as f:
        benchmarks={(int(r["districts"]),int(r["k"]),int(r["ticks"])): r for r in csv.DictReader(f)
                    if r["solver"]=="full" and r["repeat"]=="0"}
    offsets=np.fromfile(DATA/"offsets.bin","<i4")
    rows=[]
    lib=start(True)
    try:
        for case in CASES:
            frames={}
            for solver in ("full","regional","event"):
                record,states=physics(lib,offsets,case,solver,0)
                if any(record[k]!=benchmarks[case][k] for k in ("timeline","digest")):
                    raise ValueError(f"Render replay does not match sweep at {case} for {solver}")
                for view in VIEWS:
                    cam=camera(pose(view,states[-1,0]))
                    rgb=np.empty(SHAPE,np.uint8)
                    lib.draw(cam.ctypes.data,0,rgb.ctypes.data,None)
                    if solver=="full":
                        frames[view]=rgb
                        continue
                    diff=rgb.astype(np.int32)-frames[view]
                    sse=int((diff*diff).sum())
                    db=psnr(sse,SHAPE[0]*SHAPE[1])
                    if float(db)<=25:
                        raise ValueError(f"Failed terminal RGB at {case} for {solver}")
                    rows.append(dict(districts=case[0],k=case[1],ticks=case[2],solver=solver,view=view,
                                     rgb_sse=sse,psnr_db=db,sha256=sha256(rgb).hexdigest(),
                                     full_sha256=sha256(frames[view]).hexdigest()))
            print(case, rows[-1]["psnr_db"])
    finally:
        lib.close_world()
    write_rows(out/"visual"/"grid.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUT)
    grade(p.parse_args().output)
