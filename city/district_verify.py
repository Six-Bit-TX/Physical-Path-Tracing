"""Audit the MatrixCity district sweep offline, independently of both solvers.

python3 -B district_verify.py results/districts
python3 -B district_verify.py reports/districts --no-video
python3 -B district_verify.py results/districts --single strong 1024

Recompute timings and pooled errors from the frame tables. Only the three
1,024-district cases require video. Use --raw-dir with --single to rehash
the five original RGB8 streams while they are still on disk.
"""
import argparse
import math
from pathlib import Path
import re
import subprocess

from stress_verify import N, audit_scores, digest, load, number, video
from verify import FPS, H, W, close, in_frame, require, table

SCENARIOS = ("independent", "weak", "strong")
SIZES = (1, 4, 16, 64, 256, 1024)
HZ = 120
DELAY_S = 8
RADIUS = 2.5
COUNTS = ("local_broken", "local_direct", "local_moving", "grain_contacts", "ball_contacts", "weak_arrivals")
TOTALS = ("broken", "direct", "moving", "active_districts", "total_grain_contacts", "total_ball_contacts")
INCOMING = ("incoming_y", "incoming_speed", "incoming_angle")
LOCAL = ("y", "speed", "angle", *INCOMING, *COUNTS)
CUMULATIVE = tuple(k for k in COUNTS + TOTALS if not k.endswith("moving"))
TIMES = ("ms", "physics_ms", "render_ms")
STATE = ("y", "speed", "angle", "broken", "direct", "moving", "grain_contacts",
         "weak_arrivals", "ball_contacts", "first_break_tick")


def inventory(path):
    """Check the non-overlapping city crops and return prefix sums of site counts."""
    data = load(path)
    require(data["source"] == "MatrixCity big_city/full30" and data["source_sites"] == 1_440_672_488
            and data["crop_m"] == [[0, 64], [0, 64], [-8, 48]], "wrong MatrixCity inventory")
    require(data["count"] == len(data["districts"]) == SIZES[-1], "wrong inventory size")
    occupied, offsets = set(), [0]
    for i, entry in enumerate(data["districts"]):
        x, y, sites = entry["x"], entry["y"], entry["sites"]
        require(entry["id"] == i and entry["offset"] == offsets[-1] and 180000 <= sites <= 240000,
                f"bad particle range in district {i}")
        require(x % 8 == y % 8 == 0, f"unaligned crop in district {i}")
        # Every 64 m square occupies exactly 64 cells of the 8 m selection grid.
        cells = {(x+dx, y+dy) for dx in range(0, 64, 8) for dy in range(0, 64, 8)}
        require(occupied.isdisjoint(cells), f"overlapping crop in district {i}")
        occupied.update(cells)
        offsets.append(offsets[-1] + sites)
    require(offsets[-1] == data["sites"], "inventory total mismatch")
    return offsets


def scores(folder, scenario, n, raw=None):
    report = load(folder / "scores.json")
    require((report["scenario"], report["districts"], report["reference"], report["frames"],
             report["width"], report["height"], report["fps"], report["rgb_threshold_db"]) ==
            (scenario, n, "indexed", N, W, H, FPS, 25), "wrong score header")
    return audit_scores(folder, report, raw)


def timings(folder, tag, scenario, n, offsets, pose_hash):
    m = load(folder / f"{tag}.json")
    require((m["solver"], m["scenario"], m["districts"], m["width"], m["height"],
             m["frames"], m["ticks"], m["hz"]) ==
            (tag, scenario, n, W, H, N, HZ*N//FPS, HZ), f"wrong {tag} run header")
    # A pulse needs 8 seconds per edge. Open lanes add both members of
    # each pair to the dependency set before traversing the next edge.
    span = 1 + (N//FPS)//DELAY_S
    limit = {"independent": 1, "weak": span, "strong": 2*span}[scenario]
    active = n if tag == "full" else min(n, limit)
    require((m["simulated_districts"], m["particles"], m["simulated_particles"]) ==
            (active, offsets[n], offsets[active]), f"wrong {tag} district or site count")
    require(m["poses_source"] == ("live" if tag == "ppt" else "replay")
            and m["poses_sha256"] == pose_hash, f"unmatched {tag} views")
    for key in ("binary_sha256", "ptx_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", m[key]), f"invalid {tag} {key}")
    require(re.fullmatch("[0-9a-f]{16}", m["digest"]) and int(m["digest"], 16),
            f"invalid {tag} local state digest")
    require(m["seconds"] > 0 and m["peak_vram_bytes"] > 0, f"missing {tag} timings or memory")
    close(m["fps"], N/m["seconds"], f"{tag} throughput")
    if tag == "ppt":
        require(m["seconds"] <= N/FPS, f"PPT took {m['seconds']:.4f} s for 60 s of playback")

    incoming = n > 1 and scenario == "strong"
    rows = table(folder / f"{tag}.csv", ("frame", *TIMES, *LOCAL, *TOTALS), N)
    for i, r in enumerate(rows):
        label = f"{tag} frame {i}"
        for k, v in r.items():
            r[k] = number(v)
        require(r["frame"] == i and min(r[k] for k in TIMES) > 0, f"invalid timing at {label}")
        close(r["ms"], r["physics_ms"] + r["render_ms"], f"{label} time")
        require(all(r[k].is_integer() and r[k] >= 0 for k in (*COUNTS, *TOTALS)),
                f"invalid count at {label}")
        require(r["local_moving"] <= r["local_broken"] <= offsets[1]
                and r["local_moving"] <= r["moving"] <= r["broken"] <= offsets[active]
                and r["local_broken"] <= r["broken"]
                and r["local_direct"] <= r["direct"] <= r["broken"]
                and r["local_direct"] <= r["local_broken"]
                and r["active_districts"] <= min(active, r["broken"]),
                f"impossible destruction at {label}")
        require(r["grain_contacts"] <= r["total_grain_contacts"]
                and r["ball_contacts"] <= r["total_ball_contacts"], f"missing contact at {label}")
        if incoming:
            require(RADIUS <= r["y"] and r["y"] + 2*RADIUS <= r["incoming_y"] + 1e-4
                    and r["incoming_y"] <= 128 - RADIUS, f"impossible lane positions at {label}")
        else:
            require(RADIUS <= r["y"] <= 64 - RADIUS, f"ball outside closed lane at {label}")
            require(not any(r[k] for k in INCOMING) and not r["total_ball_contacts"],
                    f"unexpected second ball at {label}")
        if i:
            for k in CUMULATIVE:
                require(r[k] >= rows[i-1][k], f"decreasing {k} at {label}")
            prev = rows[i-1]
            # The rolling angle accumulates signed displacement in float32,
            # including reversals and overlap corrections on impact.
            require(abs(r["y"]-prev["y"] - RADIUS*(r["angle"]-prev["angle"])) < 1e-4,
                    f"inconsistent rolling distance at {label}")
            if r["ball_contacts"] > prev["ball_contacts"]:
                # Even if impact happened just after the previous sample,
                # separation can only grow by one frame of relative travel.
                travel = (abs(prev["speed"]) + abs(prev["incoming_speed"]))/FPS
                gap = r["incoming_y"] - r["y"] - 2*RADIUS
                require(-1e-4 <= gap <= travel + 1e-4, f"impossible ball contact at {label}")
        if i < FPS*DELAY_S:
            require(r["weak_arrivals"] == 0, f"early pulse at {label}")
    for k in ("broken", "local_broken", "ball_contacts", "weak_arrivals"):
        require(m[k] == rows[-1][k], f"incorrect final {tag} {k}")
    require(m["local_broken"] and rows[-1]["active_districts"] >= min(2, active),
            f"missing {tag} destruction")
    require(bool(m["ball_contacts"]) == incoming,
            f"unexpected or missing {tag} ball collision")
    if incoming:
        require(rows[0]["incoming_y"] > 64 and any(r["incoming_y"] < 64 for r in rows),
                f"second {tag} ball did not cross into district zero")
    require(bool(m["weak_arrivals"]) == (n > 1 and scenario != "independent"),
            f"unexpected or missing {tag} pulse")
    for k in ("physics", "render"):
        close(m[k+"_s"], math.fsum(r[k+"_ms"] for r in rows)/1000, f"{tag} {k} time")
    ms = sorted(r["ms"] for r in rows)
    require(math.fsum(ms)/1000 <= m["seconds"] + 1e-8, f"{tag} elapsed time omits work")
    close(m["p95_ms"], ms[math.ceil(.95*N)-1], f"{tag} P95")
    close(m["worst_ms"], ms[-1], f"{tag} maximum")
    require(m["late_frames"] == sum(t > 1000/FPS for t in ms), f"wrong {tag} late frame count")
    return m, rows


def districts(folder, run, offsets):
    """Reconstruct final aggregate counters from each simulated district."""
    m, frames = run
    tag, active, end = m["solver"], m["simulated_districts"], frames[-1]
    rows = table(folder / f"{tag}_districts.csv", ("district", "digest", *STATE), active)
    for i, row in enumerate(rows):
        label = f"{tag} district {i}"
        for field in STATE:
            row[field] = number(row[field])
        require(int(row["district"]) == i and re.fullmatch("[0-9a-f]{16}", row["digest"])
                and bool(int(row["digest"], 16)) == bool(row["broken"]),
                f"wrong site fingerprint or index in {label}")
        require(all(row[k].is_integer() and row[k] >= 0 for k in STATE[3:])
                and max(row["direct"], row["moving"]) <= row["broken"] <= offsets[i+1]-offsets[i],
                f"invalid final counts in {label}")
        first = row["first_break_tick"]
        require(first < m["ticks"] if row["broken"] else first == m["ticks"],
                f"wrong first break time in {label}")
        if i % 2:
            require(rows[i-1]["ball_contacts"] == row["ball_contacts"],
                    f"asymmetric ball contacts in pair ending at {label}")

    require(rows[0]["digest"] == m["digest"], f"wrong {tag} district zero fingerprint")
    for field in STATE[:-1]:
        key = "local_"+field if field in ("broken", "direct", "moving") else field
        require(rows[0][field] == end[key], f"wrong final {tag} local {field}")
    first_frame = next(i for i, frame in enumerate(frames) if frame["local_broken"])
    require(rows[0]["first_break_tick"] // (HZ//FPS) == first_frame,
            f"wrong first {tag} local break frame")
    for field in ("broken", "direct", "moving", "grain_contacts"):
        key = "total_grain_contacts" if field == "grain_contacts" else field
        require(sum(row[field] for row in rows) == end[key], f"wrong final {tag} total {field}")
    require(sum(bool(row["broken"]) for row in rows) == end["active_districts"]
            and sum(row["ball_contacts"] for row in rows[::2]) == end["total_ball_contacts"],
            f"incorrect {tag} damaged district or collision total")
    if m["scenario"] == "strong" and active > 1:
        # The neighbouring district uses the opposite road coordinate.
        require(abs(128-rows[1]["y"] - end["incoming_y"]) < 1e-5
                and rows[1]["speed"] == -end["incoming_speed"]
                and rows[1]["angle"] == -end["incoming_angle"], f"wrong {tag} incoming ball")
    return rows


def paired(live, indexed):
    ppt, a = live
    full, b = indexed
    for k in ("binary_sha256", "ptx_sha256", "digest"):
        require(ppt[k] == full[k], f"unpaired {k}")
    fields = LOCAL + TOTALS if ppt["simulated_districts"] == full["simulated_districts"] else LOCAL
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        for field in fields:
            require(x[field] == y[field], f"{field} differs at frame {i}")


def cameras(poses, rows):
    require(len(poses) == N, "wrong camera count")
    require(poses[0] != poses[1080] and poses[360] != poses[1079], "missing camera change")
    coverage = []
    for i, (p, r) in enumerate(zip(poses, rows, strict=True)):
        require(len(p) == 7 and all(map(math.isfinite, p)) and 0 < p[-1] < 180,
                f"invalid camera at frame {i}")
        center = (26.6, r["y"], 3.11)
        coverage.append(in_frame(p, center))
        if 360 <= i < 1080:
            require(math.dist(p[:3], center) > RADIUS and coverage[-1],
                    f"invalid chase camera at frame {i}")
            if i > 360:
                close(p[1]-poses[i-1][1], r["y"]-rows[i-1]["y"], f"chase frame {i}")
        else:
            require(p == poses[1080 if 1080 <= i < 1440 else 0], f"fixed view drift at frame {i}")
    require(any(coverage[:360]) and any(coverage[1080:1440]), "ball outside fixed camera frustum")


def verify(folder, scenario, n, no_video=False, raw=None, offsets=None):
    if offsets is None:
        offsets = inventory(folder.parent / "data.json")
    path = folder / "poses.json"
    pose_hash = digest(path)
    live = timings(folder, "ppt", scenario, n, offsets, pose_hash)
    indexed = timings(folder, "full", scenario, n, offsets, pose_hash)
    paired(live, indexed)
    sparse, dense = districts(folder, live, offsets), districts(folder, indexed, offsets)
    # A late pulse from outside the solved prefix can still affect its far
    # boundary. Only the observed district and its open lane mate need to
    # agree at the final tick, unless both solves cover the entire world.
    shared = n if len(sparse) == n else (2 if scenario == "strong" else 1)
    require(sparse[:shared] == dense[:shared], "mismatched final district states")
    cameras(load(path), live[1])
    report = scores(folder, scenario, n, raw)
    decode = not no_video and n == SIZES[-1]
    if decode:
        video(folder / "comparison.mp4")
    ppt, full = live[0], indexed[0]
    return (f"PASS {scenario} {n}, PPT {ppt['fps']:.2f} FPS, indexed {full['fps']:.2f} FPS, "
            f"{full['seconds']/ppt['seconds']:.2f}×, {ppt['late_frames']} late frames, "
            f"{int(indexed[1][-1]['active_districts'])}/{n} damaged districts, "
            f"{report['shots'][-1]['damage_px']:,} changed pixel samples on return"
            + (f", {N} decoded frames" if decode else ""))


def extra_checks(root):
    """Recompute all paired timings and delayed replays from the saved tables."""
    from hashlib import sha256
    from statistics import median
    import struct

    pairs = table(root/"physics.csv", ("scenario", "districts", "repetitions"), 18)
    reps = int(pairs[0]["repetitions"])
    trials = table(root/"trials.csv", ("scenario", "districts", "trace_sha256"), 36*reps)
    expected = {(s,n) for s in SCENARIOS for n in SIZES}
    require(expected == {(r["scenario"], int(r["districts"])) for r in pairs}, "missing timing pair")
    for case in pairs:
        name, n = case["scenario"], int(case["districts"])
        folder = root / f"{name}_{n}"
        records = [r for r in trials if r["scenario"] == name and int(r["districts"]) == n]
        costs = {}
        for tag in ("ppt", "full"):
            # Reconstruct the repeat signature in the native little-endian
            # format from the initial live run, without the GPU library.
            meta = load(folder/f"{tag}.json")
            frames = table(folder/f"{tag}.csv", ("frame", "y"), N)
            states = table(folder/f"{tag}_districts.csv", STATE, meta["simulated_districts"])
            h = sha256()
            for f in frames:
                values = list(f.values())[4:]
                h.update(struct.pack(f"<{len(values)}d", *map(float, values)))
            for s in states:
                h.update(struct.pack("<Q", int(s["digest"], 16)))
            for s in states:
                h.update(struct.pack("<10d", *(float(s[key]) for key in STATE)))
            subset = sorted((r for r in records if r["solver"] == tag), key=lambda r:int(r["repeat"]))
            require([int(r["repeat"]) for r in subset] == list(range(reps)), "missing repeat")
            require(all(r["trace_sha256"] == h.hexdigest() for r in subset), f"replay error {folder} {tag}")
            costs[tag] = [float(r["seconds"]) for r in subset]
            require(min(costs[tag])>0, "invalid repeat time")
            close(median(costs[tag]), float(case[f"{tag}_median_s"]), "median timing")
        ratios = [f/p for f,p in zip(costs["full"], costs["ppt"])]
        for fn in (median,min,max):
            close(fn(ratios), float(case["speedup_"+fn.__name__]), "repeat ratio")

        run = load(folder/"crossover.json")
        records = table(folder/"crossover.csv", ("start_frame", "solver", "first", "seconds"), 240)
        require(run["block"] == 15 and run["exact_rgb"] and run["exact_bare"], "interleaved replay")
        for i in range(0,240,2):
            a,b = records[i:i+2]
            require(int(a["start_frame"]) == int(b["start_frame"]) == i//2*15
                    and {a["solver"], b["solver"]} == {"ppt", "full"}
                    and (a["first"], b["first"]) == ("True", "False"), "timing block order")
        for tag in ("ppt","full"):
            rows = [r for r in records if r["solver"] == tag]
            require(sum(r["first"] == "True" for r in rows)==60, "unbalanced timing order")
            close(sum(float(r["seconds"]) for r in rows),run["seconds"][tag],"block total")
        close(run["seconds"]["full"]/run["seconds"]["ppt"],run["speedup"],"interleaved speedup")

        if n==1024 and name!="independent":
            ctrl = load(folder/"control.json")
            hashes = load(folder/"scores.json")["sha256"]
            for key in ("full.rgb","intact.rgb"):
                require(ctrl["sha256"][key] == hashes[key], "control image hash mismatch")
            rows = table(folder/"control.csv", ("indexed_y_m","isolated_y_m","position_error_m"), N)
            for i,row in enumerate(rows):
                close(float(row["indexed_y_m"]),float(frames[i]["y"]),"control trajectory")
                close(abs(float(row["isolated_y_m"])-float(frames[i]["y"])),
                      float(row["position_error_m"]),"control position error")
            for shot in ctrl["shots"]+[ctrl["total"],ctrl["contact_window"]]:
                if not shot:
                    continue
                selection = rows[shot["start_frame"]:shot["end_frame_exclusive"]]
                close(max(float(r["position_error_m"]) for r in selection),
                      shot["max_position_error_m"], "control max error")
                for key,px in (("rgb","pixels"),("foreground","foreground_px")):
                    sse = sum(int(r[key+"_sse"]) for r in selection)
                    count = sum(int(r[px]) for r in selection)
                    require((sse,count)==(shot[key+"_sse"],shot[px]),"control RGB8 totals")
                    score = shot["psnr_db" if key=="rgb" else "foreground_psnr_db"]
                    if count:
                        db = 10*math.log10(3*255**2*count/sse) if sse else math.inf
                        close(db,float(score),"control PSNR")
    print(f"PASS {36*reps} randomized replays, 18 interleaved pairs and two isolation controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--single", nargs=2, metavar=("SCENARIO", "N"))
    parser.add_argument("--no-video", action="store_true", help="audit reports without local video files")
    parser.add_argument("--raw-dir", type=Path, help="rehash retained raw RGB files for --single")
    parser.add_argument("--extras", action="store_true", help="also check the full repeat, control and interleaved experiments")
    args = parser.parse_args()
    if args.single and args.extras:
        parser.error("--extras requires a complete sweep")
    if args.single:
        scenario, n = args.single
        if scenario not in SCENARIOS or n not in map(str, SIZES):
            parser.error(f"--single needs a scenario in {SCENARIOS} and a size in {SIZES}")
        cases = [(scenario, int(n))]
    else:
        if args.raw_dir:
            parser.error("--raw-dir needs --single")
        cases = [(s, n) for s in SCENARIOS for n in SIZES]
    try:
        offsets = inventory(args.root / "data.json")
    except (ValueError, KeyError, TypeError, OSError) as err:
        print(f"FAIL inventory   {err}")
        return 1
    failed = False
    for scenario, n in cases:
        folder = args.root / f"{scenario}_{n}"
        try:
            print(verify(folder, scenario, n, args.no_video, args.raw_dir, offsets), flush=True)
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError, OSError,
                subprocess.CalledProcessError) as err:
            print(f"FAIL {folder}   {err}", flush=True)
            failed = True
    if args.extras and not failed:
        extra_checks(args.root)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
