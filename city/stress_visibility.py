"""Check the actual lit return view with a ball in both intact and damaged worlds.

Run with the RF Python environment after 'make build/visibility.so'.
python -Bu stress_visibility.py results/stress/1024_14

This untimed follow-up is for cameras where shadows cover the damaged area.
It uses the original 120 Hz model and the archival return camera poses.
"""
import argparse
import csv
import ctypes as C
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from stress_run import (BUILD, DATA, PACK, DRAW, STEP, SHAPE, FRAMES, SOLVERS,
                        camera, library, checked, save, digest)


def main(folder):
    def read(name):
        return json.loads((folder/(name+'.json')).read_text())

    ref = read("ppt")
    start = 1440
    ptx = BUILD/"stress.ptx"
    if (ref["ticks"] != 7200 or ref["frames"] != FRAMES or ref["physics_only"]
            or ref["ptx_sha256"] != digest(ptx)
            or ref["poses_sha256"] != digest(folder/"poses.json")):
        raise ValueError("Expected a 120 Hz measurement with its original cameras and shader")
    with (folder/"ppt.csv").open() as f:
        track = list(csv.DictReader(f))
    with (folder/"frames.csv").open() as f:
        grades = list(csv.DictReader(f))
    poses = read("poses")
    target = folder/"shadow_check"
    target.mkdir(exist_ok=True)
    lib = library(BUILD/"visibility.so")
    p = C.c_void_p
    lib.pristine.argtypes = [p, C.c_double, C.c_double, p, p, p]
    lib.pristine.restype = C.c_int
    lib.pristine._lib = lib
    lib.pristine.errcheck = checked
    lib.load(os.fsencode(DATA), os.fsencode(PACK), os.fsencode(ptx))
    stats = np.empty(len(STEP), np.float64)
    draw = np.empty(len(DRAW), np.float64)
    streams = {}
    bare = np.empty(SHAPE, np.uint8)
    rows = [{"frame":i} for i in range(start, FRAMES)]
    try:
        for mode in ["intact", "ppt", "full"]:
            lib.reset(ref["diameter"], ref["speed_mps"], SOLVERS.index(mode if mode!="intact" else "full"),
                      ref["start_y"])
            stream = streams[mode] = np.empty((FRAMES-start,*SHAPE), np.uint8)
            for i, pose in enumerate(poses):
                if mode != "intact":
                    lib.step(stats.ctypes.data)
                    for field in ("ball_y", "spin_rad", "broken"):
                        if stats[STEP.index(field)] != float(track[i][field]):
                            raise RuntimeError(f"{mode} {field} mismatch at {i}")
                if i < start:
                    continue
                j = i-start
                rgb = stream[j]
                cam = camera(pose)
                ptrs = (rgb.ctypes.data, bare.ctypes.data, draw.ctypes.data)
                if mode == "intact":
                    lib.pristine(cam.ctypes.data, float(track[i]["ball_y"]), float(track[i]["spin_rad"]), *ptrs)
                else:
                    lib.draw(cam.ctypes.data, 0, *ptrs)
                    delta = cv2.absdiff(rgb, streams["intact"][j])
                    a,b,c = cv2.split(delta)
                    rows[j][mode+"_px"] = cv2.countNonZero(cv2.compare(cv2.max(cv2.max(a,b),c),8,cv2.CMP_GE))
                    if mode == "full":
                        err = int(cv2.norm(rgb, streams["ppt"][j], cv2.NORM_L2SQR))
                        if err != int(grades[i]["rgb_sse"]):
                            raise RuntimeError(f"Original frame error differs at {i}")
                        rows[j]["rgb_sse"] = err
                if i in (start,FRAMES-1):
                    if mode=="ppt" and not np.array_equal(rgb,np.asarray(Image.open(folder/f"ppt_{i}.png"))):
                        raise RuntimeError("Return image mismatch")
                    Image.fromarray(rgb).save(target/f"{mode}_{i}.png")
            if mode != "intact":
                state = np.zeros(4,np.uint64)
                lib.finish(state.ctypes.data)
                if [f"{x:016x}" for x in state] != ref["digest"]:
                    raise RuntimeError("Replay state mismatch")
            print(mode, "return replayed", flush=True)
    finally:
        lib.close_world()
    with (target/"changes.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = [r[s+"_px"] for r in rows for s in ("ppt","full")]
    report = dict(diameter=ref["diameter"], speed_mps=ref["speed_mps"], frames=len(rows),
                  test="Any channel differs by at least 8 RGB8 levels from intact with the same ball and shadow",
                  min_px=min(counts), max_px=max(counts), average_px=float(np.mean(counts)),
                  original_sse_matched=True, original_final_state_matched=True,
                  first_last_ppt_images_matched=True, ptx_sha256=digest(ptx),
                  binary_sha256=digest(BUILD/"visibility.so"), csv_sha256=digest(target/"changes.csv"))
    save(target/"check.json", report)
    print(report)
    if not min(counts):
        raise ValueError("At least one return frame lacks visible damage")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    main(ap.parse_args().folder)
