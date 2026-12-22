"""Audit 60-second stress pairs without importing the GPU driver or grader.

python3 -B stress_verify.py results/stress
python3 -B stress_verify.py reports/stress --no-video
python3 -B stress_verify.py results/stress --single 16 14

The audit pools the recorded per-frame RGB8 squared errors, cross-checks
their consistency with the stream hashes and verifies the camera and state
comparisons. A retained raw directory allows rehashing all five inputs.
Lossy video is checked separately for layout, timestamps and full decode.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

from verify import (GRADING, SUMS, check_score, close, in_frame, require, table,
                    PARTICLES, W, H, FPS)
from stress_camera import X, GROUND

DIAMETERS = (16, 32, 64, 128, 256, 512, 1024)
SPEEDS = (14, 30, 40)
N = 60 * FPS
SHOTS = (("street", 0, 360), ("chase", 360, 1080),
         ("elevated", 1080, 1440), ("return", 1440, N))
TILES = 1_268_251
STEP = ("ball_y speed broken direct secondary moving heat_J ball_work_J visited_tiles "
        "visited_anchors contacts spin_rad strain_J energy_error_J momentum_error_Ns "
        "fragment_sites grain_pairs obstacle_hits transmitted_J correction_J drag_J foundation_y_Ns audit").split()
COUNTS = ("broken direct secondary moving visited_tiles visited_anchors contacts "
          "fragment_sites selected_poses capacity retries reused_rays grain_pairs obstacle_hits").split()
CUMULATIVE = ("direct secondary contacts fragment_sites visited_tiles visited_anchors "
              "grain_pairs obstacle_hits transmitted_J").split()
EXACT = ("frame ball_y speed broken direct secondary moving contacts spin_rad strain_J "
         "ball_work_J fragment_sites grain_pairs obstacle_hits transmitted_J").split()
STAGES = "physics_ms render_ms bvh_ms trace_ms readback_ms".split()


def number(s):
    x = float(s)
    require(math.isfinite(x), f"invalid numeric value {s}")
    return x


def load(path):
    return json.loads(path.read_text(), parse_float=number, parse_constant=number)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def timings(folder, tag, diameter, speed, pose_hash):
    m = load(folder / f"{tag}.json")
    hz = round(1/m["dt"])
    require(hz in (120,240,480,960), "invalid tick rate")
    substeps = hz//FPS
    require((m["solver"], m["diameter"], m["speed_mps"], m["width"], m["height"],
             m["frames"], m["ticks"], m["dt"], m["physics_only"]) ==
            (tag, diameter, speed, W, H, N, substeps*N, 1/hz, False), f"wrong run header in {tag}")
    require(m["poses_source"] == ("live" if tag == "ppt" else "PPT poses")
            and m["poses_sha256"] == pose_hash, f"camera source mismatch in {tag}")
    for key in ("binary_sha256", "ptx_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", m[key]), f"invalid {tag} {key}")
    hashes = m["digest"]
    require(len(hashes) == 4 and all(re.fullmatch("[0-9a-f]{16}", x) for x in hashes)
            and all(int(x, 16) for x in hashes[:3]), f"invalid {tag} final state hashes")
    for record in (m, m["load_memory"]):
        require(record["gpu"] == m["gpu"] and record["gpu"], f"unknown GPU in {tag}")
        for key in ("peak_vram_bytes", "peak_rss_bytes", "samples"):
            require(record[key] > 0, f"invalid {tag} memory sample {key}")
    for key in ("load_s", "setup_s", "seconds", "broken", "contacts", "selected_poses"):
        require(m[key] > 0, f"empty or invalid {tag} {key}")
    close(m["fps"], N/m["seconds"], f"{tag} throughput")
    if tag == "ppt":
        require(m["seconds"] <= N/FPS, f"PPT took {m['seconds']:.4f} s for 60 s of playback")

    columns = {"frame", "ms", *STEP, *COUNTS, *STAGES}
    rows = table(folder / f"{tag}.csv", columns, N)
    for i, r in enumerate(rows):
        label = f"{tag} frame {i}"
        for k, v in r.items():
            r[k] = number(v)
        require(r["frame"] == i and r["ms"] > 0 and min(r[k] for k in STAGES) >= 0,
                f"invalid timing at {label}")
        close(r["ms"], r["physics_ms"] + r["render_ms"], f"{label} time")
        require(r["trace_ms"] + r["readback_ms"] + r["bvh_ms"] <= r["render_ms"] + .001,
                f"render time omits a stage at {label}")
        require(all(r[k].is_integer() and r[k] >= 0 for k in COUNTS)
                and (not i or all(r[k] >= rows[i-1][k] for k in CUMULATIVE)),
                f"invalid counts at {label}")
        require(r["direct"] + r["secondary"] == r["broken"] <= PARTICLES
                and max(r["moving"], r["selected_poses"]) <= r["broken"]
                and r["broken"] <= r["fragment_sites"] <= r["broken"]*64,
                f"inconsistent fracture counts at {label}")
        require(r["reused_rays"] <= W*H and (tag != "full" or not r["reused_rays"]),
                f"invalid optical path reuse at {label}")
        require(r["speed"] > 0 and r["ball_y"] > (rows[i-1]["ball_y"] if i else m["start_y"]),
                f"rolling track stalled at {label}")
        close(r["ball_y"]-m["start_y"], r["spin_rad"]*diameter/2, f"{label} rolling distance")
        mass = 7800 * math.pi * diameter**3 / 6
        require(bool(r["audit"]) == (i == 0 or (i + 1) % 30 == 0), "audit cadence")
        track_energy = 0.7 * mass * (speed*speed - r["speed"]**2)
        require(abs(track_energy - r["ball_work_J"] - r["drag_J"]) < 2e-11*mass*speed**2,
                f"rolling energy accounting at {label}")
        for key, size in (("visited_anchors", PARTICLES), ("visited_tiles", TILES)):
            visits = r[key] - (rows[i-1][key] if i else 0)
            require(visits == substeps*size if tag == "full" else 0 <= visits <= substeps*size,
                    f"incorrect {key} at {label}")

    for key in STEP:
        require(m[key] == rows[-1][key], f"wrong final {tag} {key}")
    for key in ("retries", "selected_poses", "reused_rays"):
        require(m[key] == sum(r[key] for r in rows), f"wrong {tag} {key} total")
    for key in STAGES:
        close(m[key[:-2]+"s"], math.fsum(r[key] for r in rows)/1000, f"{tag} {key} sum")
    ms = sorted(r["ms"] for r in rows)
    require(math.fsum(ms)/1000 <= m["seconds"] + 1e-8, f"{tag} elapsed time omits work")
    close(m["p95_ms"], ms[math.ceil(.95*N)-1], f"{tag} P95")
    close(m["worst_ms"], ms[-1], f"{tag} maximum")
    require(m["late_frames"] == sum(t > 1000/FPS for t in ms), f"wrong {tag} deadline count")
    return m, rows


def paired(folder, live, other):
    ppt, a = live
    ref, b = other
    tag = ref["solver"]
    pair = load(folder / ("paired.json" if tag == "full" else f"{tag}_paired.json"))
    require(pair["reference"] == tag and pair["digest_order"] == ["anchors", "bodies", "poses", "strain"],
            f"wrong {tag} state comparison")
    for k in ("diameter", "speed_mps", "frames", "physics_only", "poses_sha256", "digest"):
        require(pair[k] == ppt[k] == ref[k], f"mismatched {tag} {k}")
    for k in ("dt", "ticks", "gpu", "start_y", "binary_sha256", "ptx_sha256"):
        require(ppt[k] == ref[k], f"unpaired {tag} {k}")
    require(pair["ppt_csv_sha256"] == digest(folder / "ppt.csv")
            and pair["reference_csv_sha256"] == digest(folder / f"{tag}.csv"),
            f"{tag} CSV digest mismatch")
    close(pair["speedup"], ref["seconds"]/ppt["seconds"], f"{tag} speedup")
    close(pair["physics_speedup"], ref["physics_s"]/ppt["physics_s"], f"{tag} physics ratio")
    require(set(EXACT) <= set(pair["exact_fields"]), f"{tag} frame checks incomplete")
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        for k in pair["exact_fields"]:
            require(x[k] == y[k], f"PPT and {tag} differ in {k} at frame {i}")


def cameras(folder, live):
    ppt, rows = live
    poses = load(folder / "poses.json")
    intact = load(folder / "intact.json")
    require(len(poses) == N == intact["frames"] and intact["seconds"] > 0
            and intact["poses_sha256"] == ppt["poses_sha256"]
            and intact["unique_views"] == len(set(map(tuple, poses))),
            "inconsistent intact baseline or camera file")
    require(poses[0] != poses[1080] and poses[360] != poses[1079], "missing camera change")
    coverage = []
    for i, (p, r) in enumerate(zip(poses, rows, strict=True)):
        require(len(p) == 7 and all(map(math.isfinite, p)) and 0 < p[6] < 180,
                f"invalid camera at frame {i}")
        ball = (X, r["ball_y"], GROUND + ppt["diameter"]/2)
        coverage.append(in_frame(p, ball))
        if i == 0 or p != poses[i-1]:
            require(r["reused_rays"] == 0, f"stale camera paths at frame {i}")
        if 360 <= i < 1080:
            require(math.dist(p[:3], ball) > ppt["diameter"]/2 and coverage[-1],
                    f"invalid chase camera at frame {i}")
            if i > 360:
                close(p[1]-poses[i-1][1], r["ball_y"]-rows[i-1]["ball_y"], f"chase frame {i}")
        else:
            require(p == poses[1080 if 1080 <= i < 1440 else 0], f"fixed view drift at frame {i}")
    require(any(coverage[:360]) and any(coverage[1080:1440]), "ball outside fixed camera frustum")


def scores(folder, diameter, speed, raw=None):
    report = load(folder / "scores.json")
    require((report["diameter_m"], report["speed_mps"], report["frames"], report["width"],
             report["height"], report["fps"], report["rgb_threshold_db"]) ==
            (diameter, speed, N, W, H, FPS, 25), "wrong score header")
    return audit_scores(folder, report, raw)


def audit_scores(folder, report, raw=None):
    """Cross-check the four-shot RGB8 and damage tables in a 60-second report."""
    frames = table(folder / "frames.csv", GRADING, N)
    shots = table(folder / "scores.csv", GRADING, len(SHOTS))
    sums = [{k: int(row[k]) for k in SUMS} for row in frames]
    def totals(a, b):
        return {k: sum(row[k] for row in sums[a:b]) for k in SUMS}

    for (name, a, b), csvrow, obj in zip(SHOTS, shots, report["shots"], strict=True):
        for i in range(a, b):
            row = sums[i]
            check_score(frames[i], name, i, i+1, row)
            x, y, union = row["ppt_changed_px"], row["full_changed_px"], row["damage_px"]
            require(row["pixels"] == W*H and max(x, y) <= union <= min(W*H, x+y),
                    f"invalid damage union at frame {i}")
            require(2*union-x-y <= row["damage_sse"], f"damage error too small at frame {i}")
            for solver in ("ppt", "full"):
                count = row[solver+"_changed_px"]
                energy = row[solver+"_damage_energy"]
                require(0 <= count <= energy <= count*3*255**2, f"invalid {solver} energy at frame {i}")
                if name == "return":
                    require(count > 0, f"missing {solver} damage at frame {i}")
            if not row["damage_sse"]:
                require(row["ppt_damage_energy"] == row["full_damage_energy"],
                        f"identical damaged views have different energies at frame {i}")
        totals_shot = totals(a, b)
        for rec in (csvrow, obj):
            require(check_score(rec, name, a, b, totals_shot), f"{name} RGB PSNR <= 25 dB")
            require(totals_shot["damage_px"] and float(rec["damage_psnr_db"]) > 25,
                    f"{name} lacks a nonempty damage result above 25 dB")

    start = SHOTS[-1][1]
    exposed = table(folder/"visibility.csv", {"frame","ppt_px","full_px"}, N-start)
    for k in ("ppt","full"):
        counts = [int(r[k+"_px"]) for r in exposed]
        require(all(int(r["frame"]) == i and 0 < counts[i-start] <= sums[i][k+"_changed_px"]
                    for i,r in enumerate(exposed,start)), f"missing or inconsistent visible return count for {k}")
        require(report["min_exposed_return_px"][k+"_px"] == min(counts), "return minimum mismatch")
    total = totals(0, N)
    check_score(report["total"], "all", 0, N, total)
    require(all(report[k] is True for k in ("pass_rgb", "pass_return", "passed")),
            "quality marked failed")
    hashes = report["sha256"]
    for filename in ("ppt.rgb", "full.rgb", "ppt_bare.rgb", "full_bare.rgb", "intact.rgb"):
        require(re.fullmatch("[0-9a-f]{64}", hashes[filename]), f"invalid SHA-256 for {filename}")
        if raw:
            path = raw / filename
            require(path.stat().st_size == N*W*H*3 and digest(path) == hashes[filename],
                    f"raw stream mismatch in {path}")
    for suffix, key in ((".rgb", "rgb_sse"), ("_bare.rgb", "damage_sse")):
        require((hashes["ppt"+suffix] == hashes["full"+suffix]) == (total[key] == 0),
                f"{key} contradicts stream hashes")
    for tag in ("ppt", "full"):
        require(len({hashes[tag+".rgb"], hashes[tag+"_bare.rgb"], hashes["intact.rgb"]}) == 3,
                f"no ball or no damage in {tag}")
    return report


def video(path):
    info = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "stream=width,height,duration,avg_frame_rate,time_base:packet=pts", "-of", "json", str(path)])
    meta = json.loads(info)
    stream, = meta["streams"]
    require((stream["width"], stream["height"]) == (2*W+8, H+80+72)
            and Fraction(stream["avg_frame_rate"]) == FPS, "wrong video layout or playback rate")
    close(float(stream["duration"]), N/FPS, "video duration")
    times = sorted(p["pts"] for p in meta["packets"])
    scale = Fraction(stream["time_base"])
    require(len(times) == N and all(t*scale == Fraction(i, FPS) for i, t in enumerate(times)),
            "video frames skipped or retimed")
    progress = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0",
        "-vsync", "0", "-progress", "pipe:1", "-nostats", "-f", "null", "-"], text=True)
    require(int(re.findall(r"^frame=(\d+)$", progress, re.M)[-1]) == N,
            "incomplete video decode")


def verify(folder, diameter, speed, no_video=False, raw=None):
    pose_hash = digest(folder / "poses.json")
    live = timings(folder, "ppt", diameter, speed, pose_hash)
    ref = timings(folder, "full", diameter, speed, pose_hash)
    paired(folder, live, ref)
    cameras(folder, live)
    report = scores(folder, diameter, speed, raw)
    controls = []
    for tag, match in (("eager", "full"), ("shared", "ppt")):
        if any((folder / (tag+suffix)).exists() for suffix in (".json", ".csv", "_paired.json")):
            control = timings(folder, tag, diameter, speed, pose_hash)
            paired(folder, live, control)
            for k,suffix in (("rgb_sha256",".rgb"), ("bare_sha256","_bare.rgb")):
                require(control[0][k] == report["sha256"][match+suffix],
                        f"{tag} pixels differ from {match} for {suffix}")
            controls.append(tag)
    extra = folder/"shadow_check"
    if extra.is_dir():
        check = load(extra/"check.json")
        require((check["diameter"],check["speed_mps"],check["ptx_sha256"],check["frames"]) ==
                (diameter,speed,live[0]["ptx_sha256"],360), "wrong shadow diagnostic")
        require(digest(extra/"changes.csv") == check["csv_sha256"], "shadow CSV hash mismatch")
        values = table(extra/"changes.csv", {"frame","ppt_px","full_px","rgb_sse"}, 360)
        counts = [int(r[k+"_px"]) for k in ("ppt","full") for r in values]
        require((min(counts),max(counts),sum(counts)/len(counts)) ==
                (check["min_px"],check["max_px"],check["average_px"]) and min(counts)>0,
                "inconsistent shadow diagnostic")
        grades = table(folder/"frames.csv", GRADING, N)
        require(all(int(r["frame"]) == i and int(r["rgb_sse"]) == int(grades[i]["rgb_sse"])
                    for i,r in enumerate(values,1440)), "return replay differs from original")
    if not no_video:
        video(folder / "comparison.mp4")
    ppt, full = live[0], ref[0]
    return (f"PASS {diameter} m at {speed} m/s, PPT {ppt['fps']:.2f} FPS, full {full['fps']:.2f} FPS, "
            f"{full['seconds']/ppt['seconds']:.2f}×, {ppt['late_frames']} late frames, "
            f"{report['shots'][-1]['damage_px']:,} changed pixel samples on return"
            + ("" if no_video else f", {N} decoded frames")
            + (", matched controls " + ", ".join(controls) if controls else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--single", type=int, nargs=2, metavar=("DIAMETER", "SPEED"))
    parser.add_argument("--diameters", type=int, nargs="+", default=DIAMETERS)
    parser.add_argument("--speeds", type=int, nargs="+", default=SPEEDS)
    parser.add_argument("--no-video", action="store_true", help="verify reports without video files")
    parser.add_argument("--raw-dir", type=Path, help="rehash retained raw RGB files for --single")
    args = parser.parse_args()
    if args.raw_dir and not args.single:
        parser.error("--raw-dir needs --single")
    pairs = [args.single] if args.single else [(d, s) for d in args.diameters for s in args.speeds]
    failures = 0
    for d, s in pairs:
        folder = args.root / f"{d}_{s}"
        try:
            print(verify(folder, d, s, args.no_video, args.raw_dir), flush=True)
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, OSError,
                subprocess.CalledProcessError) as err:
            print(f"FAIL {folder}   {err}", flush=True)
            failures += 1
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
