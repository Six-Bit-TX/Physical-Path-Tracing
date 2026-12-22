"""Run fixed-step MatrixCity stress pairs. Use the RF Python environment.

python -Bu stress_run.py 16 14 --frames 30 --no-grade --output results/preview
python -Bu stress_run.py --all --output results/stress
python -Bu stress_run.py 1024 30 --only eager --output results/stress

Only the immutable checkpoint and index are shared. Each solve resets physics.
The dense solver and indexed eager control read only PPT's recorded cameras.
"""
import argparse
import csv
import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from time import perf_counter as now

import numpy as np
from PIL import Image
import psutil
import stress_camera

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
DATA = Path(os.getenv("CITY_DATA", ROOT / "data")) / "stress"
PACK = Path(os.getenv("CITY_PACK", "/dev/shm/pptpack"))
DIAMETERS = (16, 32, 64, 128, 256, 512, 1024)
SPEEDS = (14, 30, 40)
SOLVERS = ("ppt", "full", "eager", "shared", "gather")
W, H, FPS, FRAMES = 1280, 720, 30, 1800
SHAPE = (H, W, 3)
SNAPS = (0, 90, 240, 359, 360, 540, 900, 1080, 1260, 1440, 1799)
STEP = ("ball_y speed broken direct secondary moving heat_J ball_work_J "
        "visited_tiles visited_anchors contacts spin_rad strain_J energy_error_J "
        "momentum_error_Ns fragment_sites grain_pairs obstacle_hits transmitted_J correction_J drag_J foundation_y_Ns audit").split()
DRAW = "selected_poses bvh_ms trace_ms readback_ms capacity retries reused_rays".split()
COLUMNS = "frame ms physics_ms render_ms".split() + STEP + DRAW
EXACT = ("frame grain_pairs obstacle_hits transmitted_J ball_y speed broken direct secondary moving contacts spin_rad strain_J "
         "ball_work_J fragment_sites").split()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def camera(pose):
    """Eye in metres, normalized forward, scaled right and up. See view.basis."""
    p = np.asarray(pose, dtype=np.float64)
    d = p[3:6] - p[:3]
    d /= np.linalg.norm(d)
    a = np.array([d[1], -d[0], 0.])
    a /= np.linalg.norm(a)
    k = math.tan(math.radians(p[6]) / 2)
    values = np.concatenate((p[:3], d, a*k, np.cross(a, d)*(k*(H-1)/(W-1))))
    if not np.isfinite(values).all() or k <= 0:
        raise ValueError(f"invalid camera {pose}")
    return values.astype(np.float32)


def checked(code, func, args):
    if code:
        raise RuntimeError(f"{func.__name__} failed: {func._lib.stress_error().decode()}")
    return code


def library(path):
    lib = C.CDLL(str(path))
    s, i, p = C.c_char_p, C.c_int, C.c_void_p
    lib.stress_error.restype = s
    for name, args in (("load", [s, s, s]), ("reset", [i, i, i, C.c_double]),
                       ("step", [p]), ("draw", [p, i, p, p, p]),
                       ("finish", [p]), ("close_world", [])):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype, fn.errcheck, fn._lib = args, i, checked, lib
    return lib


class Peak:
    """NVML process memory and RSS, sampled at 25 ms intervals."""
    class Row(C.Structure):
        _fields_ = [("pid", C.c_uint), ("bytes", C.c_ulonglong),
                    ("gi", C.c_uint), ("ci", C.c_uint)]

    def __init__(self):
        api = self.api = C.CDLL("libnvidia-ml.so.1")
        self.dev = C.c_void_p()
        name = C.create_string_buffer(128)
        if (api.nvmlInit_v2() or api.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.dev))
                or api.nvmlDeviceGetName(self.dev, name, len(name))):
            raise RuntimeError("NVML initialization failed")
        self.gpu = name.value.decode()
        self.proc = psutil.Process()
        self.rss = self.vram = self.samples = 0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def sample(self):
        entries = (self.Row*128)()
        n = C.c_uint(len(entries))
        if not self.api.nvmlDeviceGetComputeRunningProcesses_v3(self.dev, C.byref(n), entries):
            for entry in entries[:n.value]:
                if entry.pid == os.getpid():
                    self.vram = max(self.vram, entry.bytes)
        self.rss = max(self.rss, self.proc.memory_info().rss)
        self.samples += 1

    def run(self):
        while not self.done.wait(.025):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()
        self.sample()
        self.api.nvmlShutdown()

    def report(self):
        if not self.vram:
            raise RuntimeError("NVML did not see the benchmark GPU process")
        return dict(gpu=self.gpu, peak_vram_bytes=self.vram,
                    peak_rss_bytes=self.rss, samples=self.samples)


def images(path, frames):
    # Reserve before first touch to report ENOSPC instead of SIGBUS on tmpfs.
    with path.open("w+b") as f:
        os.posix_fallocate(f.fileno(), 0, frames*H*W*3)
        data = np.memmap(f, np.uint8, "r+", shape=(frames, *SHAPE))
    data.fill(0)
    return data


def solve(lib, run, raw, diameter, speed, tag, args, metadata):
    frames = args.frames
    live = tag == "ppt"
    physics = args.physics_only
    y0 = stress_camera.start_y(diameter)
    print(diameter, speed, tag, "starting", flush=True)
    with Peak() as peak:
        setup = now()
        lib.reset(diameter, speed, SOLVERS.index(tag), y0)
        poses = []
        if not physics:
            if not live:
                poses = json.loads((run / "poses.json").read_text())
                if len(poses) != frames:
                    raise ValueError("wrong number of recorded cameras")
            count = frames
            rgb = images(raw / f"{tag}.rgb", count)
            bare = images(raw / f"{tag}_bare.rgb", count)
        stats = np.zeros(len(STEP), np.float64)
        drawing = np.zeros(len(DRAW), np.float64)
        logs = []
        io0 = peak.proc.io_counters().read_bytes
        start = prev = now()
        for i in range(frames):
            lib.step(stats.ctypes.data)
            split = now()
            if not physics:
                if live:
                    poses.append(stress_camera.pose(i, diameter, speed, stats[0]))
                cam = camera(poses[i])
                lib.draw(cam.ctypes.data, 0, rgb[i % count].ctypes.data,
                         bare[i % count].ctypes.data, drawing.ctypes.data)
            end = now()
            logs.append((i, 1000*(end-prev), 1000*(split-prev),
                         1000*(end-split), *stats, *drawing))
            prev = end
        elapsed = now()-start
        io = peak.proc.io_counters().read_bytes - io0
    final = np.zeros(4, dtype=np.uint64)
    lib.finish(final.ctypes.data)
    values = np.asarray(logs)
    if not np.isfinite(values).all():
        raise ValueError(f"nonfinite statistics for {tag}")
    times = values[:, 1]
    report = dict(metadata, **peak.report(), solver=tag, diameter=diameter, speed_mps=speed,
                  start_y=y0, frames=frames, ticks=(getattr(args,"hz",120)//30)*frames, dt=1/getattr(args,"hz",120), width=W, height=H,
                  physics_only=physics, poses_source=None if physics else ("live" if live else "PPT poses"),
                  setup_s=start-setup, seconds=elapsed, fps=frames/elapsed,
                  p95_ms=float(np.sort(times)[math.ceil(frames*.95)-1]), worst_ms=float(times.max()),
                  late_frames=int((times > 1000/FPS).sum()), disk_bytes=io,
                  digest=[f"{x:016x}" for x in final],
                  **dict(zip(STEP, stats)))
    for stage in ("physics_ms", "render_ms", "bvh_ms", "trace_ms", "readback_ms"):
        report[stage[:-2]+"s"] = values[:, COLUMNS.index(stage)].sum()/1000
    for stage in ("selected_poses", "retries", "reused_rays"):
        report[stage] = int(values[:, COLUMNS.index(stage)].sum())
    if not physics:
        if live:
            save(run / "poses.json", poses)
            for i in sorted(set(SNAPS + (frames-1,))):
                if i < frames:
                    Image.fromarray(rgb[i]).save(run / f"ppt_{i}.png")
        report["poses_sha256"] = digest(run / "poses.json")
        if tag in ("eager", "shared"):
            report["rgb_sha256"] = hashlib.sha256(rgb).hexdigest()
            report["bare_sha256"] = hashlib.sha256(bare).hexdigest()
    save(run / f"{tag}.json", report)
    with (run / f"{tag}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(logs)
    print(f"{diameter} m {speed} m/s {tag} {elapsed:.3f}s {report['fps']:.2f} FPS "
          f"P95 {report['p95_ms']:.2f}ms physics {report['physics_s']:.3f}s "
          f"render {report['render_s']:.3f}s broken {int(report['broken']):,}", flush=True)
    return report


def intact(lib, run, raw):
    # This untimed pass has no ball and no motion. Reuse an image only for
    # an exactly repeated fixed camera. Chase poses are independently traced.
    start = now()
    poses = json.loads((run / "poses.json").read_text())
    stream = images(raw / "intact.rgb", len(poses))
    seen = {}
    drawing = np.zeros(len(DRAW), np.float64)
    for i, p in enumerate(poses):
        key = tuple(p)
        if key in seen:
            stream[i] = stream[seen[key]]
        else:
            cam = camera(p)
            lib.draw(cam.ctypes.data, 1, stream[i].ctypes.data, None, drawing.ctypes.data)
            seen[key] = i
    save(run / "intact.json", dict(frames=len(poses), unique_views=len(seen),
                                   seconds=now()-start, poses_sha256=digest(run / "poses.json")))


def compare(run, reference, other):
    """Require equal physical telemetry at every frame and equal final state hashes.

    Scalar energy and momentum residuals use unordered floating point reductions.
    Those values remain available for numerical checks, outside the exact test.
    """
    tag = other["solver"]
    for key in ("diameter", "speed_mps", "start_y", "frames", "ticks", "physics_only",
                "poses_sha256", "digest"):
        if reference.get(key) != other.get(key):
            raise RuntimeError(f"{run}: mismatch in {tag}.{key}")
    count = 0
    with (run / "ppt.csv").open() as a, (run / f"{tag}.csv").open() as b:
        for i, (x, y) in enumerate(zip(csv.DictReader(a), csv.DictReader(b), strict=True)):
            for key in EXACT:
                if x[key] != y[key]:
                    raise RuntimeError(f"{run}: {tag}.{key} differs from PPT at frame {i}")
            count += 1
    if count != reference["frames"]:
        raise RuntimeError(f"{run}: missing frames in paired CSV")
    result = dict(diameter=reference["diameter"], speed_mps=reference["speed_mps"],
                  physics_only=reference["physics_only"], reference=tag, frames=count,
                  exact_fields=EXACT, poses_sha256=reference.get("poses_sha256"),
                  digest=reference["digest"], digest_order=["anchors", "bodies", "poses", "strain"],
                  ppt_csv_sha256=digest(run / "ppt.csv"),
                  reference_csv_sha256=digest(run / f"{tag}.csv"),
                  speedup=other["seconds"]/reference["seconds"],
                  physics_speedup=other["physics_s"]/reference["physics_s"])
    save(run / ("paired.json" if tag == "full" else f"{tag}_paired.json"), result)


class Grader:
    """One active grading worker plus one rendering pair at most."""
    def __init__(self):
        self.job = None

    def wait(self):
        if self.job is None:
            return
        job, tmp = self.job
        self.job = None
        try:
            if job.wait():
                raise subprocess.CalledProcessError(job.returncode, job.args)
        finally:
            if job.poll() is None:
                job.terminate()
                job.wait()
            tmp.cleanup()

    def submit(self, run, tmp, diameter, speed, video):
        self.wait()
        cmd = [sys.executable, "-Bu", str(ROOT / "stress_score.py"), "--dir", str(run),
               "--raw-dir", tmp.name, "--diameter", str(diameter), "--speed", str(speed)]
        if not video:
            cmd.append("--no-video")
        self.job = subprocess.Popen(cmd), tmp


def run_pair(lib, grader, diameter, speed, args, metadata):
    run = args.output / f"{diameter}_{speed}"
    run.mkdir(parents=True, exist_ok=True)
    if args.only == "controls":
        tags = ["eager", "shared"]
    else:
        tags = [args.only] if args.only else ["ppt", "full"] + (["eager"] if args.eager else [])
    if not args.overwrite and any((run / f"{t}.json").exists() for t in tags):
        raise FileExistsError(f"Existing measurement at {run}. Choose a new output or --overwrite")
    size = 0 if args.physics_only else args.frames*W*H*3*(2*len(tags)+int(args.grade))
    if shutil.disk_usage(args.scratch).free < size + 16*2**20:
        grader.wait()
    if shutil.disk_usage(args.scratch).free < size + 16*2**20:
        raise OSError(f"Need {size/2**30:.2f} GiB on {args.scratch}")
    tmp = tempfile.TemporaryDirectory(dir=args.scratch, prefix="pptstress-")
    try:
        raw = Path(tmp.name)
        reference = None
        for tag in tags:
            report = solve(lib, run, raw, diameter, speed, tag, args, metadata)
            if tag == "ppt":
                reference = report
            else:
                if reference is None and (run / "ppt.json").exists():
                    reference = json.loads((run / "ppt.json").read_text())
                if reference is not None:
                    compare(run, reference, report)
        if args.grade:
            intact(lib, run, raw)
            grader.submit(run, tmp, diameter, speed, not args.no_video)
            tmp = None  # ownership passes to the grading worker
    finally:
        if tmp is not None:
            tmp.cleanup()


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diameter", type=int, choices=DIAMETERS, nargs="?")
    ap.add_argument("speed", type=int, nargs="?")
    multiple = ap.add_mutually_exclusive_group()
    multiple.add_argument("--all", action="store_true", help="Run all seven diameters")
    multiple.add_argument("--diameters", type=int, choices=DIAMETERS, nargs="+")
    ap.add_argument("--speeds", type=int, nargs="+", default=SPEEDS, help="Launch speeds for batch runs")
    ap.add_argument("--hz", type=int, choices=(120,240,480,960), default=120)
    ap.add_argument("--frames", type=int, default=FRAMES)
    ap.add_argument("--only", choices=SOLVERS+("controls",),
                    help="Run a single solver, or both indexed controls on saved poses")
    ap.add_argument("--eager", action="store_true", help="Also measure the indexed eager control")
    ap.add_argument("--physics-only", action="store_true")
    ap.add_argument("--no-grade", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--scratch", type=Path, default=Path("/dev/shm"))
    ap.add_argument("--output", type=Path, default=ROOT / "results/stress")
    a = ap.parse_args()
    batch = a.all or a.diameters
    if not (batch and a.diameter is None or not batch and a.diameter and a.speed):
        ap.error("Specify DIAMETER SPEED, --all or --diameters")
    if a.output.resolve().is_relative_to(ROOT / "reports"):
        ap.error("Choose an output outside the published reports")
    if a.frames * (a.hz//FPS) >= 65536 or a.frames <= 0 or min(a.speeds) <= 0 or (a.speed and a.speed < 0):
        ap.error("Frames and speeds must be positive")
    a.grade = a.frames == FRAMES and not (a.only or a.no_grade or a.physics_only)
    return a


def main():
    args = parse_args()
    pairs = ([(d, s) for d in (args.diameters or DIAMETERS) for s in args.speeds] if args.all or args.diameters
             else [(args.diameter, args.speed)])
    lib_path, ptx_path = BUILD / f"stress_{args.hz}.so", BUILD / "stress.ptx"
    lib = library(lib_path)
    if lib.tick_rate() != args.hz:
        raise ValueError("Compiled solver rate differs from requested rate")
    grader = Grader()
    with Peak() as peak:
        start = now()
        lib.load(os.fsencode(args.data), None if args.physics_only else os.fsencode(args.pack),
                 None if args.physics_only else os.fsencode(ptx_path))
        duration = now()-start
    try:
        metadata = dict(binary_sha256=digest(lib_path),
                        ptx_sha256=None if args.physics_only else digest(ptx_path),
                        load_s=duration, load_memory=peak.report())
        print(f"{peak.gpu} loaded in {duration:.2f}s", flush=True)
        for diameter, speed in pairs:
            run_pair(lib, grader, diameter, speed, args, metadata)
    finally:
        try:
            lib.close_world()
        finally:
            grader.wait()


if __name__ == "__main__":
    main()
