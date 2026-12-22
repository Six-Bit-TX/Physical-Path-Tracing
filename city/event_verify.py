"""Audit the MatrixCity event benchmark from saved measurements, without CUDA.

python3 -B event_verify.py reports/events
python3 -B event_verify.py results/events-smoke --partial

The image audit recomputes per-sample and pooled PSNR from recorded RGB8
squared errors. Hash comparisons check consistency of the recorded streams.
No raw images are reconstructed from the lossy preview.
"""
import argparse
from functools import lru_cache
from hashlib import sha256
import itertools
import math
from pathlib import Path
import re
import struct

from district_verify import inventory
from stress_verify import load, number
from verify import H, W, close, require, table

HZ, PERIOD, DELAY = 120, 4, 960
SOLVERS = {"full", "regional", "event", "analytic", "pruned", "frozen"}
CASES = ({(n, 128, 7200) for n in (1, 4, 16, 64, 256, 1024)}
         | {(1024, 128, t) for t in (1200, 2400, 4800, 7200, 10240)}
         | {(1024, k, 7200) for k in (16, 64, 256)})
VISUAL = (1024, 128, 10240)
VIEWS = ("follow", "junction")
RGB_SOLVERS = ("regional", "event", "control")
LOCAL = ("launch_tick", "visitor_tick", "local_broken", "grain", "encounters",
         "arrivals", "digest", "timeline")
COUNTS = ("districts", "particles", "balls", "k", "ticks", "repeat", "resident", "planned_ticks",
          "launch_tick", "visitor_tick", "chain_contacts", "local_broken", "grain", "encounters",
          "arrivals", "broken", "rail_contacts", "launched", "grain_total", "encounters_total")


def hexcode(value, size):
    return re.fullmatch("[a-f0-9]{%d}" % size, value) is not None


def mix(x):
    """Reproduce the experiment's unsigned 32-bit seed and contact tag."""
    x &= 0xffffffff
    x = ((x ^ (x >> 16)) * 0x7feb352d) & 0xffffffff
    x = ((x ^ (x >> 15)) * 0x846ca68b) & 0xffffffff
    return x ^ (x >> 16)


@lru_cache(maxsize=None)
def chain(d, k, stop=math.inf):
    """Independent integer replay of an offscreen queue.

    The fast impulse covers all gaps to ball i plus i's own displacement.
    Speeds are in mm/s and one tick spans 1/120 s. Round each impact up
    only once, so sub-tick travel is retained from one hit to the next.
    """
    rear = (3240 if d % 2 else 1480) + (mix(d) % 240 if d >= 2 else 0)
    gap = stamp = last = 0
    for i in range(1, k):
        gap += 35 + mix((d << 10) + i - 1) % 111
        relative = rear - (2 + 18*i//(k-1))
        tick = -(-HZ*gap // relative)
        if tick > stop:
            return 0, f"{stamp:08x}", i-1
        require(tick > last, "multiple contacts in a single tick")
        last = tick
        stamp ^= mix(0x9e3779b9*i + tick)
    return last, f"{stamp:08x}", k-1


def rails(row):
    """Check the solved subset against all launches and remaining work."""
    method, k, end = row["solver"], row["k"], row["ticks"]
    total = launches = 0
    none = (0, "00000000", 0)
    observed = [none, none]
    for d in range(row["resident"]):
        deadline = end-DELAY*(d//2) if method == "event" else end
        sample = chain(d, k)
        if sample[0] > deadline:
            # Forward stepping visits partial chains. The analytic query
            # leaves an approach untouched when the handoff is too late.
            sample = none if method in ("event", "analytic", "frozen") else chain(d, k, deadline)
        total += sample[2]
        launches += int(sample[0] > 0)
        if d < 2:
            observed[d] = sample
    require((row["launch_tick"], row["chain_hash"], row["chain_contacts"]) == observed[0]
            and (row["visitor_tick"], row["visitor_hash"]) == observed[1][:2],
            f"wrong observed rail contact history for {method}, K={k}, T={end}")
    require((row["rail_contacts"], row["launched"]) == (total, launches),
            f"wrong resident rail contact count for {method}, K={k}, T={end}")


def budget(solver, n, ticks):
    # Both members of a pair have zero-delay contact. Crossing from one
    # pair to the next costs 960 ticks. A zero deadline requires no work.
    deadlines = [ticks - DELAY*(d//2) for d in range(n)]
    resident = n if solver in ("full", "analytic") else sum(t > 0 for t in deadlines)
    work = sum(max(0, t) for t in deadlines) if solver == "event" else resident*ticks
    return resident, work


def measurements(root, run, partial):
    offsets = inventory(root/"data.json")
    cases = {tuple(c) for c in run["cases"]}
    solvers, reps = set(run["solvers"]), run["repeats"]
    require(len(cases) == len(run["cases"]) > 0 and len(solvers) == len(run["solvers"]) > 0
            and reps > 0 and solvers <= SOLVERS, "invalid sweep manifest")
    require(run["hz"] == HZ and run["gpu"] and hexcode(run["binary_sha256"], 64)
            and hexcode(run["ptx_sha256"], 64), "wrong tick rate or missing GPU/build identity")
    if not partial:
        require(cases == CASES and solvers == SOLVERS and reps >= 3, "incomplete production sweep")
    expected = set(itertools.product(cases, solvers, range(reps)))
    rows = table(root/"measurements.csv", (*COUNTS, *LOCAL, "chain_hash", "visitor_hash",
                 "solver", "setup_s", "physics_s", "fps"),
                 len(expected))
    if not partial:
        samples = run["start_observations"]
        require(len(samples) == len(rows)//len(solvers), "missing trial metadata")
        for index, (rep, case, gpu) in enumerate(samples):
            require(gpu.split(",")[:2] == run["gpu"].split(",")[:2], "GPU or driver changed during run")
            block = rows[index*len(solvers):(index+1)*len(solvers)]
            require(all([int(r[f]) for f in ("districts", "k", "ticks")] == case
                        and int(r["repeat"]) == rep for r in block), "unpaired timing block")
    states, totals, grains, references = {}, {}, {}, {}
    for row in rows:
        for field in COUNTS:
            row[field] = int(row[field])
        case = n, k, t = row["districts"], row["k"], row["ticks"]
        tag = row["solver"]
        key = case, tag, row["repeat"]
        require(key in expected, f"unexpected or duplicate measurement {key}")
        expected.remove(key)
        require(1 <= n <= 1024 and (n == 1 or n % 2 == 0) and 8 <= k <= 1024 and k & (k-1) == 0
                and t > 0 and t % PERIOD == 0, f"bad world dimensions {key}")
        resident, work = budget(tag, n, t)
        require((row["particles"], row["balls"], row["resident"], row["planned_ticks"])
                == (offsets[n], n*k, resident, work), f"wrong site count, ball count or deadlines {key}")
        seconds = number(row["physics_s"])
        require(seconds > 0 and number(row["setup_s"]) >= 0, f"invalid timing {key}")
        close(number(row["fps"]), (t//PERIOD)/seconds, f"physics FPS {key}")
        require(hexcode(row["digest"], 16) and hexcode(row["timeline"], 64)
                and int(row["timeline"], 16) and bool(int(row["digest"], 16)) == bool(row["local_broken"]),
                f"invalid state fingerprint {key}")
        require(0 <= row["local_broken"] <= min(offsets[1], row["broken"])
                and row["broken"] <= offsets[resident] and min(row[f] for f in COUNTS) >= 0
                and row["arrivals"] <= max(0, t-DELAY), f"impossible counters {key}")
        if n == 1:
            require(row["encounters"] == row["arrivals"] == 0, f"unexpected coupling {key}")
        rails(row)
        require(row["grain_total"] >= row["grain"] and row["encounters_total"] >= row["encounters"],
                f"inconsistent encounter totals {key}")
        if tag in ("event", "pruned", "frozen"):
            require(row["grain_total"] == row["grain"], f"unexpected remote grain contacts {key}")
        else:
            require(grains.setdefault((case, resident), row["grain_total"]) == row["grain_total"],
                    f"different grain contacts for identical extent {key}")
        # Larger worlds beyond the maximum possible signal radius must
        # also give identical observed states at the same horizon.
        group = (budget("regional", n, t)[0], k, t)
        local = tuple(row[f] for f in LOCAL)
        require(states.setdefault(group, local) == local, f"observed timeline or debris differs {key}")
        total_key = (case, resident, work)
        total = row["broken"], row["encounters_total"]
        require(totals.setdefault(total_key, total) == total, f"inconsistent schedule totals {key}")
        if tag == "full":
            references[case] = row
    if VISUAL in references:
        trajectory(root/"observed.csv", {t: r for (n, k, t), r in references.items()
                                         if (n, k) == VISUAL[:2]})
    if not partial:
        target = references[VISUAL]
        for field in ("encounters", "arrivals", "grain", "local_broken"):
            require(target[field] > 0, f"no observed {field} in long run")
        history = [references[c] for c in sorted(cases) if c[:2] == VISUAL[:2]]
        for field in ("encounters", "arrivals", "grain", "local_broken", "broken"):
            values = [r[field] for r in history]
            require(values == sorted(values), f"cumulative {field} decreased with horizon")
    return len(rows)


def trajectory(path, references):
    """Rehash all timestamps of the 30 Hz recorded pair and local counters."""
    counters = ("local_broken", "moving", "grain", "encounters", "arrivals")
    fields = ("y", "speed", "angle", *counters, "visitor_y", "visitor_speed", "visitor_angle")
    rows = table(path, ("tick", *fields), max(references)//PERIOD)
    digest = sha256()
    for i, r in enumerate(rows):
        require(int(r["tick"]) == (i+1)*PERIOD, f"missing observation {i}")
        for f in fields:
            # Twelve significant digits recover the original binary32
            # kinematics exactly, including the sign of zero. The exported
            # GPU frame uses doubles for both those values and integer counts.
            value = number(r[f])
            if f in counters:
                require(value.is_integer() and value >= 0, f"bad {f} at frame {i}")
                if f != "moving" and i:
                    require(value >= rows[i-1][f], f"decreasing {f} at frame {i}")
            else:
                value, = struct.unpack("<f", struct.pack("<f", value))
            r[f] = value
        digest.update(struct.pack("<11d", *(r[f] for f in fields)))
        require(r["moving"] <= r["local_broken"] and r["visitor_y"]-r["y"] >= 5-1e-4,
                f"impossible trajectory at frame {i}")
        if i and r["encounters"] > rows[i-1]["encounters"]:
            prev = rows[i-1]
            travel = (abs(prev["speed"]) + abs(prev["visitor_speed"]))*PERIOD/HZ
            require(r["visitor_y"]-r["y"]-5 <= travel+1e-4,
                    f"reported encounter out of contact range at frame {i}")
        tick = int(r["tick"])
        if tick in references:
            target = references[tick]
            require(digest.hexdigest() == target["timeline"], f"trajectory SHA-256 mismatch at {tick}")
            require(all(r[f] == target[f] for f in counters if f != "moving"),
                    f"counters disagree with trajectory at {tick}")


def psnr(sse, pixels):
    return 10*math.log10(3*255**2*pixels/sse) if sse else math.inf


def aggregate(report, rows):
    require(set(report) == set(RGB_SOLVERS), "missing image comparison")
    for tag, score in report.items():
        subset = [r for r in rows if r["solver"] == tag]
        sse = sum(r["rgb_sse"] for r in subset)
        pixels = len(subset)*W*H
        worst = min(r["psnr_db"] for r in subset)
        require((score["samples"], score["pixels"], score["rgb_sse"], score["changed_px"],
                 score["max_abs"], score["pass_rgb"]) ==
                (len(subset), pixels, sse, sum(r["changed_px"] for r in subset),
                 max(r["max_abs"] for r in subset), worst > 25), f"invalid {tag} image totals")
        close(float(score["psnr_db"]), psnr(sse, pixels), f"pooled {tag} PSNR")
        close(float(score["min_psnr_db"]), worst, f"worst {tag} PSNR")


def visuals(folder, ticks, partial):
    require(ticks and ticks == sorted(set(ticks)) and all(t > 0 and t % PERIOD == 0 for t in ticks),
            "bad image sample times")
    if not partial:
        require(ticks[-1] == VISUAL[2], "missing terminal visual sample")
    report = load(folder/"scores.json")
    count = len(ticks)*len(VIEWS)
    require((report["width"], report["height"], report["hz"], report["samples"],
             report["rgb_threshold_db"], set(report["views"])) == (W, H, HZ, count, 25, set(VIEWS)),
            "wrong RGB comparison dimensions")
    expected = set(itertools.product(ticks, VIEWS, RGB_SOLVERS))
    rows = table(folder/"frames.csv", ("tick", "view", "solver", "pixels", "changed_px", "max_abs",
                 "rgb_sse", "psnr_db", "pass_rgb", "time_s", "sha256", "full_sha256"), len(expected))
    hashes = {}
    for r in rows:
        for f in ("tick", "pixels", "changed_px", "max_abs", "rgb_sse"):
            r[f] = int(r[f])
        key = r["tick"], r["view"], r["solver"]
        require(key in expected, f"unexpected or duplicate RGB sample {key}")
        expected.remove(key)
        close(number(r["time_s"]), key[0]/HZ, f"image clock {key}")
        ref = r["full_sha256"]
        require(hexcode(ref, 64) and hexcode(r["sha256"], 64) and hashes.setdefault(key[:2], ref) == ref,
                f"unmatched full image {key}")
        changed, m, sse = r["changed_px"], r["max_abs"], r["rgb_sse"]
        require(r["pixels"] == W*H and 0 <= changed <= W*H and 0 <= m <= 255
                and (changed == 0) == (m == 0) == (sse == 0) == (r["sha256"] == ref)
                and max(0, m*m+changed-1) <= sse <= 3*m*m*changed, f"impossible RGB errors {key}")
        db = psnr(sse, W*H)
        close(float(r["psnr_db"]), db, f"RGB PSNR {key}")
        r["psnr_db"] = db
        require(r["pass_rgb"] == str(db > 25), f"wrong RGB pass flag {key}")
        if key[2] != "control":
            require(db > 25, f"RGB quality below threshold {key}")
        elif not partial and key[0] < chain(1, VISUAL[1])[0]:
            require(not sse, f"control affected image before visitor launch {key}")
    aggregate(report["total"], rows)
    for view in VIEWS:
        subset = [r for r in rows if r["view"] == view]
        aggregate(report["views"][view], subset)
        if not partial:
            require(report["views"][view]["control"]["changed_px"] > 0, f"inert intervention in {view}")
    require(report["passed"] is True, "incorrect overall RGB verdict")
    return count


def live(folder, measurements_path):
    """Audit the time-synchronized path independently of sampled PSNR."""
    import csv
    from statistics import quantiles
    with measurements_path.open() as fp:
        ref=next(r for r in csv.DictReader(fp)
                 if tuple(int(r[k]) for k in ("districts","k","ticks"))==VISUAL and r["solver"]=="full")
    meta=load(folder/"live.json")
    n=VISUAL[2]//PERIOD
    tags=("full","regional","event")
    summary=table(folder/"live.csv",("tick","solver","frame_ms","physics_ms","render_ms","rgb_sha256"),n*3)
    hashes={}
    for name in tags:
        records=[r for r in summary if r["solver"]==name]
        require(len(records)==n, f"live frame count {name}")
        for i,r in enumerate(records):
            tick=int(r["tick"])
            require(tick==PERIOD*(i+1) and hexcode(r["rgb_sha256"],64)
                    and hashes.setdefault(tick,r["rgb_sha256"])==r["rgb_sha256"], f"live hash {tick} {name}")
            close(number(r["physics_ms"])+number(r["render_ms"]),number(r["frame_ms"]),"live timers")
        a=meta[name]
        for k in ("digest","timeline"):
            require(a[k]==ref[k],f"live state {name} {k}")
        times=[number(r["frame_ms"]) for r in records]
        for k in ("physics","render"):
            close(sum(number(r[k+"_ms"]) for r in records)/1000,a[k+"_s"],"live "+k)
        close(sum(times)/1000,a["wall_s"],"live duration")
        close(n*1000/sum(times),a["fps"],"live fps")
        close(max(times),a["worst_ms"],"live worst")
        close(quantiles(times,n=100,method="inclusive")[94],a["p95_ms"],"live p95")
        require(a["frames"]==n and a["late"]==sum(t>1000/30 for t in times),"live deadlines")
    with (folder/"frames.csv").open() as fp:
        for r in csv.DictReader(fp):
            if r["view"]=="follow":
                require(hashes[int(r["tick"])]==r["full_sha256"],"unmatched live and sampled renders")
    expected=set(itertools.product(CASES,("regional","event"),VIEWS))
    terminal={}
    for r in table(folder/"grid.csv",("districts","k","ticks","view","solver","sha256",
                                      "full_sha256","rgb_sse","psnr_db"),len(expected)):
        case=tuple(int(r[k]) for k in ("districts","k","ticks"))
        expected.remove((case,r["solver"],r["view"]))
        rgb=r["full_sha256"]
        require(hexcode(rgb,64) and terminal.setdefault((case,r["view"]),rgb)==rgb and
                r["sha256"]==rgb and int(r["rgb_sse"])==0 and float(r["psnr_db"])==math.inf,
                "terminal RGB comparison failed")
    require(terminal[VISUAL,"follow"]==hashes[VISUAL[2]],"terminal capture differs from live")
    require(meta["control"]["encounters"]==0 and meta["control"]["visitor_tick"]==0
            and meta["control"]["digest"]!=ref["digest"], "inert visitor control")
    require(meta["without_2"]["first_difference_tick"]>DELAY and
            meta["without_22"]["first_difference_tick"] is None and
            meta["without_22"]["digest"]==ref["digest"],"wrong pressure control")
    return n


def head_turn(folder, run):
    from statistics import median
    meta=load(folder/"summary.json")
    require(meta["binary"]==run["binary_sha256"] and meta["ptx"]==run["ptx_sha256"],"turn build mismatch")
    ref=meta["uncached_reference"]
    require(ref["ground"]!=ref["street"] and meta["case"]==[1024,128,5764],"turn reference")
    rows=table(folder/"runs.csv",("solver","mode","repeat","ground","street","turn_ms","total_ms","before_ms"),18)
    expected=set(itertools.product(("full","regional","event"),("stream","defer"),range(3)))
    for r in rows:
        expected.remove((r["solver"],r["mode"],int(r["repeat"])))
        close(number(r["total_ms"]),number(r["turn_ms"])+number(r["before_ms"]),"head turn timing")
        for k in ("timeline","digest","ground","street"):
            require(r[k]==ref[k],"head turn result "+k)
    for label,record in meta["medians"].items():
        selected=[r for r in rows if r["solver"]+"_"+r["mode"]==label]
        for k,value in record.items():
            close(median(number(r[k]) for r in selected),value,"head turn median")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--partial", action="store_true", help="audit a declared smoke-test subset")
    args = parser.parse_args()
    try:
        meta = load(args.root/"run.json")
        trials = measurements(args.root, meta, args.partial)
        samples = 0
        if meta["visual_ticks"] or not args.partial:
            samples = visuals(args.root/"visual", meta["visual_ticks"], args.partial)
        if not args.partial:
            frames = live(args.root/"visual", args.root/"measurements.csv")
            head_turn(args.root/"turn", meta)
            print(f"PASS {frames} live frames per solver and 18 head-turn trials")
        print(f"PASS {trials} measurements and {samples} camera samples")
    except (ArithmeticError, IndexError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"FAIL {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
