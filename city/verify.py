"""Cross-check the exported benchmark evidence offline, without importing either solver.

python3 -B verify.py results
python3 -B verify.py reports --no-video

The score audit recomputes PSNR from frame errors recorded before encoding.
It cannot recover raw RGB8 values from a lossy video or verify missing raw states.
The video audit decodes and counts every frame. See score.py to regrade raw RGB.
"""
import argparse
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

W, H, N, FPS = 1280, 720, 300, 30
PARTICLES = 112_428_921
SHOTS = (("street", 0, 90), ("chase", 90, 180), ("elevated", 180, 240), ("return", 240, 300))
TIMING = ("frame ms physics_ms upload_ms render_ms broken requested hits loads retries "
          "moved_sites resident ball_x ball_y ball_z").split()
SUMS = ("pixels ppt_changed_px full_changed_px damage_px rgb_sse damage_sse "
        "ppt_damage_energy full_damage_energy").split()
GRADING = ["shot", "start_frame", "end_frame_exclusive", "frames", *SUMS,
           "psnr_db", "damage_psnr_db", "pass_rgb"]
REPORTS = Path(__file__).resolve().parent / "reports"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def close(x, y, label):
    require(math.isclose(x, y, abs_tol=1e-8, rel_tol=1e-9), f"{label} expected {y}, got {x}")


def load(path):
    return json.loads(path.read_text())


def table(path, columns, count):
    with path.open(newline="") as src:
        entries = csv.DictReader(src)
        require(set(entries.fieldnames) >= set(columns), f"missing columns in {path}")
        rows = list(entries)
    require(len(rows) == count, f"expected {count} rows in {path}")
    return rows


def timing(folder, name, survey):
    m = load(folder / f"{name}.json")
    require((m["solver"], m["diameter"], m["width"], m["height"], m["frames"]) ==
            (name, int(folder.name), W, H, N), f"wrong {name} run dimensions or identity")
    require(m["dt"] == 1/120 and m["ticks"] == 1200 and m["particles"] == PARTICLES,
            f"wrong {name} time step, ticks or inventory")
    require("RTX PRO 6000" in m["gpu"] and m["survey_sha256"] == survey, "wrong GPU or survey")
    for field in ("ptx_sha256", "binary_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", m[field]), f"invalid {field}")
    for key in ("seconds", "setup_s", "peak_vram_bytes", "peak_rss_bytes", "samples", "impacts",
                "primary", "fracture_J", "heat_J", "nonzero_spin_steps", "returned"):
        require(math.isfinite(m[key]) and m[key] > 0, f"missing or invalid {name} {key}")
    close(m["fps"], N/m["seconds"], f"{name} FPS")
    if name == "full":
        require(m["poses_source"] == "PPT poses" and m["visited"] >= PARTICLES*1200 and
                m["visited"] % PARTICLES == 0 and m["gpu_bytes"] >= PARTICLES*8,
                "reference must scan the complete city at every tick and reuse the live poses")
        require(m["requested_poses"] == m["available_poses"] and
                m["rotations"] == m["nonzero_spin_steps"], "incomplete reference rotations")
    else:
        require(m["poses_source"] == "live" and m["returned"] <= m["visited"] < PARTICLES*1200,
                "missing sparse live search")
        require(m["revisits"] > 0 and m["spin_storage_peak"] > 0 and
                0 < m["rotations"] <= m["nonzero_spin_steps"] and
                0 < m["requested_poses"] < m["available_poses"], "no deferred pose/revisit evidence")
        require(0 < m["traced_contacts"] <= m["coupled_contacts"] <= m["graph_nodes"] and
                m["traced_contacts"] <= m["graph_solved"] <= m["graph_nodes"] and
                m["deepest_path"] > 1, "missing or inconsistent backward contact traversal")
        require(m["fps"] >= FPS, f"PPT only achieved {m['fps']:.3f} FPS")

    rows = table(folder / f"{name}.csv", TIMING, N)
    broken = 0
    for i, row in enumerate(rows):
        for key in TIMING:
            row[key] = float(row[key]) if key.endswith("_ms") or key == "ms" or key.startswith("ball_") else int(row[key])
            require(math.isfinite(row[key]), f"invalid {name} {key}, frame {i}")
        require(row["frame"] == i and min(row[k] for k in ("physics_ms", "upload_ms", "render_ms")) >= 0
                and row["ms"] > 0, f"invalid {name} timing, frame {i}")
        close(row["ms"], row["physics_ms"]+row["upload_ms"]+row["render_ms"], f"{name} frame {i}")
        require(broken <= row["broken"] and 0 <= row["requested"] <= row["broken"] and
                row["requested"] <= row["moved_sites"] <= 64*row["requested"],
                f"inconsistent {name} debris, frame {i}")
        require(0 <= row["hits"] <= row["resident"] < m["gpu_slots"] and
                min(row["retries"], row["loads"]) >= 0, f"inconsistent {name} page counters, frame {i}")
        broken = row["broken"]
    require(broken == m["primary"]+m["secondary"], f"wrong {name} final break count")
    for key, column in (("available_poses", "broken"), ("requested_poses", "requested"), ("extra_pages", "loads")):
        require(m[key] == sum(r[column] for r in rows), f"wrong {name} {key}")
    for key, column in (("physics_query_s", "physics_ms"), ("pose_upload_s", "upload_ms"),
                        ("raytrace_readback_s", "render_ms")):
        close(m[key], sum(r[column] for r in rows)/1000, f"{name} {key}")
    ms = sorted(row["ms"] for row in rows)
    # seconds includes the final frame's bookkeeping after its end timestamp.
    require(m["seconds"] >= sum(ms)/1000-1e-8, f"{name} elapsed time omits frame work")
    close(m["p95_ms"], ms[284], f"{name} P95")
    close(m["worst_ms"], ms[-1], f"{name} worst latency")
    return m, rows


def in_frame(pose, center):
    """Project the ball center. Coverage is a geometric check, before occlusion."""
    eye = pose[:3]
    d = [v-e for v, e in zip(pose[3:6], eye)]
    f = [v/math.hypot(*d) for v in d]
    right = (f[1]/math.hypot(*f[:2]), -f[0]/math.hypot(*f[:2]), 0.)
    up = (right[1]*f[2], -right[0]*f[2], right[0]*f[1]-right[1]*f[0])
    dot = lambda axis: sum((v-e)*t for v, e, t in zip(center, eye, axis))
    half = dot(f)*math.tan(math.radians(pose[-1])/2)
    return half > 0 and abs(dot(right)) <= half and abs(dot(up)) <= half*(H-1)/(W-1)


def paired(folder, ppt, ref, rows, dense):
    for key in ("gpu", "gpu_slots", "preload_pages", "preload_m", "ptx_sha256", "binary_sha256",
                "primary", "secondary", "pavement", "impacts", "returned", "nonzero_spin_steps",
                "heat_J", "integration_J", "fracture_J", "max_energy_residual_J",
                "max_momentum_residual_Ns", "foundation_x_Ns", "foundation_y_Ns", "foundation_z_Ns",
                "gravity_z_Ns"):
        require(ppt[key] == ref[key], f"unpaired {key}")
    check = load(folder / "paired.json")
    require(check["exact_proxy_frames"] == N and check["exact_orientations"] == ppt["requested_poses"]
            and check["all_fragment_frames"] == ppt["available_poses"]
            and check["final_recalled"] == rows[-1]["broken"], "incomplete post-run recall or paired audit")
    poses = load(folder / "poses.json")
    require(len(poses) == N, "expected 300 poses")
    require(poses[180][2] > poses[0][2], "expected an elevated second fixed camera")
    coverage = []
    for i, (p, r, f) in enumerate(zip(poses, rows, dense)):
        require(len(p) == 7 and all(map(math.isfinite, p)) and 0 < p[-1] < 180,
                f"invalid camera at frame {i}")
        require(all(r[k] == f[k] for k in ("ball_x", "ball_y", "ball_z", "broken")),
                f"ball or fracture mismatch at frame {i}")
        ball = [r[f"ball_{axis}"] for axis in "xyz"]
        coverage.append(in_frame(p, ball))
        if 90 <= i < 180:
            eye = p[:3]
            # A chase camera tracks the current ball in world space with a fixed offset.
            offset = [v-b for v, b in zip(p[:6], ball*2)]
            if i == 90:
                baseline = offset
            for x, y in zip(offset, baseline):
                close(x, y, f"chase offset at frame {i}")
            require(math.dist(eye, ball) > ppt["diameter"]/2 and eye[2] > ball[2]
                    and eye[0] > ball[0] and p[3] < ball[0], f"chase camera misplaced at frame {i}")
        else:
            require(p == poses[180 if 180 <= i < 240 else 0], f"fixed view drift at frame {i}")
    require(poses[90][:3] != poses[179][:3], "stationary chase camera")
    require(any(coverage[:90]) and all(coverage[90:180]) and any(coverage[180:240]),
            "ball center outside the active camera frustum")


def check_score(row, name, a, b, values):
    label = f"{name} [{a}, {b})"
    require(row["shot"] == name and int(row["start_frame"]) == a and
            int(row["end_frame_exclusive"]) == b and int(row["frames"]) == b-a,
            f"invalid shot range {label}")
    for k in SUMS:
        require(int(row[k]) == values[k], f"incorrect {label} {k}")
    for key, size, error in (("psnr_db", "pixels", "rgb_sse"), ("damage_psnr_db", "damage_px", "damage_sse")):
        sse, count = values[error], values[size]
        require(0 <= sse <= 3*255**2*count, f"invalid {label} {error}")
        if not count:
            require(row[key] in ("", None), f"score on empty mask at {label}")
        elif not sse:
            require(row[key] == "inf", f"zero error should have infinite PSNR at {label}")
        else:
            close(float(row[key]), 10*math.log10(3*255**2*count/sse), f"{label} {key}")
    passed = float(row["psnr_db"]) > 25
    require(str(row["pass_rgb"]) == str(passed), f"wrong pass flag at {label}")
    return passed


def grade(folder):
    g = load(folder / "scores.json")
    require((g["diameter_m"], g["width"], g["height"], g["frames"], g["fps"], g["rgb_threshold_db"])
            == (int(folder.name), W, H, N, FPS, 25), "wrong score header")
    frames = table(folder / "frames.csv", GRADING, N)
    shots = table(folder / "scores.csv", GRADING, 4)
    require(len(g["shots"]) == len(SHOTS), "missing scores")
    stats = [{k: int(r[k]) for k in SUMS} for r in frames]
    def sums(a, b):
        return {k: sum(row[k] for row in stats[a:b]) for k in SUMS}
    for (name, a, b), csvrow, obj in zip(SHOTS, shots, g["shots"]):
        for i in range(a, b):
            s = stats[i]
            check_score(frames[i], name, i, i+1, s)
            x, y, union = s["ppt_changed_px"], s["full_changed_px"], s["damage_px"]
            require(s["pixels"] == W*H and max(x, y) <= union <= min(W*H, x+y),
                    f"invalid damage mask at frame {i}")
            for solver in ("ppt", "full"):
                count, energy = s[f"{solver}_changed_px"], s[f"{solver}_damage_energy"]
                require(0 <= count <= energy <= 3*255**2*count, f"invalid change energy at frame {i}")
                if name == "return":
                    # Reject isolated noise. Review the videos separately for visible damage.
                    require(count >= 100 and energy >= 100*10**2,
                            f"no substantial {solver} damage at frame {i}")
        total = sums(a, b)
        for row in (csvrow, obj):
            require(check_score(row, name, a, b, total), f"{name} did not exceed 25 dB")
    agg = sums(0, N)
    check_score(g["total"], "all", 0, N, agg)
    require(all(g[k] is True for k in ("pass_rgb", "pass_return", "passed")), "score marked failed")
    h = g["sha256"]
    for tag in ("ppt", "full", "ppt_bare", "full_bare", "intact"):
        require(re.fullmatch("[0-9a-f]{64}", h[tag+".rgb"]), f"invalid digest for {tag}")
    for suffix, key in ((".rgb", "rgb_sse"), ("_bare.rgb", "damage_sse")):
        require((h["ppt"+suffix] == h["full"+suffix]) == (agg[key] == 0), f"{key} contradicts hashes")
    for solver in ("ppt", "full"):
        require(len({h[solver+".rgb"], h[solver+"_bare.rgb"], h["intact.rgb"]}) == 3,
                f"{solver} lacks a ball or damage")
    return g


def video(path):
    info = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames",
                                    "-show_entries", "stream=width,height,duration,avg_frame_rate,nb_read_frames",
                                    "-of", "json", str(path)])
    stream, = json.loads(info)["streams"]
    require((stream["width"], stream["height"]) == (2*W+8, H+80+72), "incorrect comparison layout")
    require(int(stream["nb_read_frames"]) == N and Fraction(stream["avg_frame_rate"]) == FPS,
            "wrong video duration or frame rate")
    close(float(stream["duration"]), N/FPS, "video duration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--no-video", action="store_true", help="audit measurements without local video files")
    parser.add_argument("--diameter", type=int, choices=(2, 4, 8), help="audit just one run")
    args = parser.parse_args()
    base = args.root if (args.root / "meta.json").exists() else REPORTS
    meta = load(base / "meta.json")
    require(meta["particles"] == PARTICLES and meta["cells"] == 1_440_672_488 and
            meta["bin_m"] == 1 and meta["max_particles_sites"] == 64 and
            meta["xyzr_sha256"] == "6d2c5379f9030ed491379dbdcbe97d72dc852f91ff4b7f5ff0731ecf5ef3bc35",
            "expected the Big City full30 inventory")
    survey = hashlib.sha256((base / "survey.json").read_bytes()).hexdigest()
    for diameter in ([args.diameter] if args.diameter else [4, 2, 8]):
        d = args.root / str(diameter)
        try:
            ppt, sparse = timing(d, "ppt", survey)
            ref, dense = timing(d, "full", survey)
            paired(d, ppt, ref, sparse, dense)
            scores = grade(d)
            if not args.no_video:
                video(d / "comparison.mp4")
            print(f"PASS {diameter} m, PPT {ppt['fps']:.2f} FPS, full {ref['fps']:.2f} FPS, "
                  f"{int(ppt['traced_contacts'])} traced contacts, {scores['shots'][-1]['damage_px']:,} "
                  "changed pixel samples on return" + ("" if args.no_video else ", 300 video frames"))
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, OSError, subprocess.CalledProcessError) as err:
            raise SystemExit(f"FAIL {d}: {err}") from err


if __name__ == "__main__":
    main()
