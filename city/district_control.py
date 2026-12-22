"""Test the shortcut of simulating district zero alone with matched cameras.

python -Bu district_control.py results/districts [--data /dev/shm/pptstreets]

Replay the weak and strong indexed runs and verify raw RGB8 against the
original scores. Then reset the same solver to one district and replay the
same cameras, including the chase. Both comparisons use uncompressed frames.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

import district_run as run
from score import THRESHOLD, psnr, write_csv
from stress_score import SHOTS


DISTRICTS = 1024
CHANGE = 8
SUMS = ("pixels", "rgb_sse", "foreground_px", "foreground_sse")


def errors(indexed, isolated, pristine):
    # Count the union so that spurious objects and missing objects both cost
    # error. Unlike damage PSNR, this mask includes balls and their shadows.
    def unchanged(image):
        return cv2.inRange(cv2.absdiff(image, pristine), (0,)*3, (CHANGE-1,)*3)

    mask = cv2.bitwise_not(cv2.bitwise_and(unchanged(indexed), unchanged(isolated)))
    diff = cv2.absdiff(indexed, isolated)
    masked = cv2.bitwise_and(diff, diff, mask=mask)
    # OpenCV can return an integer squared norm a few ulps below its value.
    return dict(pixels=mask.size, rgb_sse=round(cv2.norm(diff, cv2.NORM_L2SQR)),
                foreground_px=cv2.countNonZero(mask),
                foreground_sse=round(cv2.norm(masked, cv2.NORM_L2SQR)))


def metrics(counts):
    def passed(value):
        return None if value is None else value == "inf" or value > THRESHOLD

    rgb = psnr(counts["rgb_sse"], counts["pixels"])
    fg = psnr(counts["foreground_sse"], counts["foreground_px"])
    return dict(**counts, psnr_db=rgb, foreground_psnr_db=fg,
                pass_rgb=passed(rgb), pass_foreground=passed(fg))


def frame_rows(indexed, isolated, counts):
    y, hits, arrivals = map(run.FIELDS.index, ("y", "ball_contacts", "weak_arrivals"))
    rows = []
    for name, _, a, b in SHOTS:
        for i in range(a, b):
            ref, ctrl = indexed[i], isolated[i]
            rows.append(dict(
                frame=i, time_s=(i+1)/run.FPS, shot=name,
                indexed_y_m=float(ref[y]), isolated_y_m=float(ctrl[y]),
                position_error_m=abs(float(ref[y]-ctrl[y])),
                indexed_ball_contacts=int(ref[hits]), isolated_ball_contacts=int(ctrl[hits]),
                indexed_weak_arrivals=int(ref[arrivals]), isolated_weak_arrivals=int(ctrl[arrivals]),
                **metrics(counts[i])))
    return rows


def pool(name, rows):
    peak = max(rows, key=lambda row: row["position_error_m"])
    counts = {key: sum(row[key] for row in rows) for key in SUMS}
    return dict(shot=name, start_frame=rows[0]["frame"], end_frame_exclusive=rows[-1]["frame"]+1,
                frames=len(rows), **metrics(counts),
                max_position_error_m=peak["position_error_m"], max_position_error_frame=peak["frame"],
                final_position_error_m=rows[-1]["position_error_m"])


def summarize(scenario, rows):
    def first(key):
        return next((r["frame"] for r in rows if r[key]), None)

    def seconds(frame):
        return None if frame is None else (frame+1)/run.FPS

    shots = [pool(name, rows[a:b]) for name, _, a, b in SHOTS]
    total = pool("all", rows)
    contact = first("indexed_ball_contacts")
    isolated_contact = first("isolated_ball_contacts")
    arrival = first("indexed_weak_arrivals")
    window = None
    if scenario == "strong":
        if contact is None:
            raise ValueError("No indexed ball contact in the strong replay")
        window = pool("contact", rows[max(0, contact-run.FPS):contact+run.FPS+1])
    return dict(
        scenario=scenario, districts=DISTRICTS, simulated_districts=1,
        frames=run.FRAMES, fps=run.FPS, width=run.W, height=run.H, rgb_threshold_db=THRESHOLD,
        control="Isolate district zero and replay the recorded cameras. This removes incoming "
                "signals and visitors. The strong case also restores the reflecting 64 m road end.",
        foreground=f"Union of pixels where either lit view differs from pristine by at least "
                   f"{CHANGE} RGB8 codes in any channel. Includes balls, shadows and damage.",
        interpretation="Pool RGB8 squared errors before conversion to dB. inf means exact and "
                       "null means no samples. Top-level passes require all four standard shots "
                       "to exceed the threshold. The inclusive contact window is separate.",
        trajectory="Absolute y error in metres. The observed ball has fixed x and z. Frames "
                   "start at zero. Event times are the first recorded samples after the event.",
        shots=shots, total=total, contact_window=window,
        pass_rgb=all(s["pass_rgb"] for s in shots),
        pass_foreground=all(s["pass_foreground"] is True for s in shots),
        max_position_error_m=total["max_position_error_m"],
        max_position_error_frame=total["max_position_error_frame"],
        final_position_error_m=total["final_position_error_m"],
        first_contact_frame=contact, first_contact_s=seconds(contact),
        isolated_first_contact_frame=isolated_contact, isolated_first_contact_s=seconds(isolated_contact),
        first_weak_arrival_frame=arrival, first_weak_arrival_s=seconds(arrival))


def replay(lib, scenario, size, cameras):
    lib.reset(size, run.SCENARIOS.index(scenario))
    states = np.empty((run.FRAMES, len(run.FIELDS)), np.float64)
    images = np.empty((run.FRAMES, *run.SHAPE), np.uint8)
    for row, image, cam in zip(states, images, cameras):
        lib.step(row.ctypes.data)
        lib.draw(cam.ctypes.data, 0, image.ctypes.data, None)
    return states, images


def pristine_frames(lib, cameras):
    frames = np.empty((run.FRAMES, *run.SHAPE), np.uint8)
    seen = {}
    for i, cam in enumerate(cameras):
        key = cam.tobytes()
        if key in seen:
            frames[i] = frames[seen[key]]
        else:
            lib.draw(cam.ctypes.data, 1, frames[i].ctypes.data, None)
            seen[key] = i
    return frames


def control(lib, folder, scenario):
    scores = json.loads((folder/"scores.json").read_text())
    reference = json.loads((folder/"full.json").read_text())
    poses_path = folder/"poses.json"
    poses = json.loads(poses_path.read_text())
    poses_hash = run.digest(poses_path)
    if (poses_hash != reference["poses_sha256"] or len(poses) != run.FRAMES or
            any((r["scenario"], r["districts"], r["frames"]) != (scenario, DISTRICTS, run.FRAMES)
                for r in (reference, scores))):
        raise ValueError(f"Wrong run or camera metadata in {folder}")
    cameras = [run.camera(p) for p in poses]
    with ThreadPoolExecutor(max_workers=8) as workers:
        print(scenario, "replaying indexed reference", flush=True)
        indexed, full = replay(lib, scenario, DISTRICTS, cameras)
        full_hash = workers.submit(hashlib.sha256, full)
        pristine = pristine_frames(lib, cameras)
        hashes = {"full.rgb": full_hash.result().hexdigest(),
                  "intact.rgb": hashlib.sha256(pristine).hexdigest()}
        for key, value in hashes.items():
            if value != scores["sha256"][key]:
                raise ValueError(f"{folder} replay mismatch for {key} ({value})")
        print(scenario, "verified reference and pristine, replaying isolated district", flush=True)
        isolated, local = replay(lib, scenario, 1, cameras)
        local_hash = workers.submit(hashlib.sha256, local)
        counts = list(workers.map(errors, full, local, pristine))
        hashes["isolated.rgb"] = local_hash.result().hexdigest()
    rows = frame_rows(indexed, isolated, counts)
    report = summarize(scenario, rows)
    report.update(poses_sha256=poses_hash, sha256=hashes)
    write_csv(folder/"control.csv", rows)
    run.save(folder/"control.json", report)
    for shot in report["shots"] + ([report["contact_window"]] if report["contact_window"] else []):
        print(scenario, shot["shot"], "RGB", shot["psnr_db"], "foreground",
              shot["foreground_psnr_db"], "max error (m)", shot["max_position_error_m"])
    return report


def examples(lib, folder, scenario):
    """Matched-camera stills. Confirm the same channel SSE as the graded replay."""
    import csv
    from PIL import Image
    frame = 704 if scenario == "strong" else 1010
    with (folder/"control.csv").open(newline="") as stream:
        row = list(csv.DictReader(stream))[frame]
    cam = run.camera(json.loads((folder/"poses.json").read_text())[frame])
    rgb = np.empty((2,*run.SHAPE),np.uint8)
    state = np.empty(len(run.FIELDS),np.float64)
    for view,size in zip(rgb,(DISTRICTS,1)):
        lib.reset(size,run.SCENARIOS.index(scenario))
        for _ in range(frame+1):
            lib.step(state.ctypes.data)
        lib.draw(cam.ctypes.data,0,view.ctypes.data,None)
    diff = cv2.absdiff(rgb[0],rgb[1])
    if round(cv2.norm(diff,cv2.NORM_L2SQR)) != int(row["rgb_sse"]):
        raise ValueError("Still does not reproduce the recorded error")
    for image,name in zip(rgb,("indexed","isolated")):
        Image.fromarray(image).save(folder/f"{name}.png")
    run.save(folder/"example.json", dict(frame=frame, time_s=float(row["time_s"]),
                                         psnr_db=float(row["psnr_db"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("/dev/shm/pptstreets"))
    parser.add_argument("--examples-only", action="store_true")
    args = parser.parse_args()
    lib = run.library()
    lib.load(bytes(args.data), bytes(run.PTX))
    try:
        for scenario in ("strong", "weak"):
            folder = args.root/f"{scenario}_{DISTRICTS}"
            if not args.examples_only:
                control(lib, folder, scenario)
            examples(lib, folder, scenario)
    finally:
        lib.close_world()


if __name__ == "__main__":
    main()
