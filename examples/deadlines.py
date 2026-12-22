"""Plan a recorded view from its rectangles and road layout. Python 3.10+, no packages."""
from argparse import ArgumentParser
from csv import DictReader
from json import loads
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "city" / "reports" / "overhead"
TICKS = 10_240
DELAY = 960


def demand(roads, view, horizon):
    """The 2 m overhead grid and half-open road bounds used by the renderer."""
    times = view["positions"][:horizon // 4]
    if 4 * len(times) != horizon:
        raise ValueError("Observation records are incomplete")
    # A later use of an identical rectangle supersedes the earlier deadline.
    latest = {tuple(xy): 4 * frame for frame, xy in enumerate(times, 1)}
    rectangles = sorted(((t, x, y) for (x, y), t in latest.items()), reverse=True)
    width, height = view["view_w"], view["view_h"]
    for west, south, rotated in roads:
        left = (west + 3152) // 2
        bottom = (4864 - south) // 2
        right = left + 32 * (1 + rotated)
        top = bottom - 32 * (2 - rotated)
        yield next((t for t, x, y in rectangles if
                    x < right and x + width > left and y < bottom and y + height > top), 0)


def trace(last, delay):
    """For each road, include all demands that can travel down the pressure chain."""
    drivers = list(last)
    for i in range(1, len(last)):
        drivers[i] = max(drivers[i], drivers[i - 1] - delay)
    for i in range(len(last) - 2, -1, -1):
        drivers[i] = max(drivers[i], drivers[i + 1] - delay)
    return drivers


def verify(last, drivers, view):
    # Brute force over all target roads, independent of the sweeps.
    for i, result in enumerate(drivers):
        target = max(t - DELAY * abs(i - j) for j, t in enumerate(last))
        if result != target:
            raise ValueError(f"Incorrect deadline for road {i}")
    found = [sum(t > 0 for t in last), sum(t > 0 for t in drivers), sum(last), sum(drivers)]
    expected = [view[k] for k in ("unique_roads", "driver_roads", "grain_ticks", "driver_ticks")]
    if found != expected:
        raise ValueError(f"Camera record disagrees with recomputed work {found} vs {expected}")


def timings(stem):
    # Queue-dispatch trials are a different experiment from the camera geometry log.
    methods = {"full": [], "region": [], "deadline": []}
    with (DATA / f"queues_{stem}.csv").open() as stream:
        for row in DictReader(stream):
            series = methods[row["method"]]
            if int(row["trial"]) != len(series):
                raise ValueError(f"Trial order mismatch for {stem}")
            series.append(float(row["ms"]))
    if any(len(values) != 4 for values in methods.values()):
        raise ValueError("An archived trial is missing")
    flags = (DATA / f"queues_{stem}.txt").read_text().splitlines()
    if flags != ["region mismatches 0", "deadline mismatches 0"]:
        raise ValueError(f"Mismatch in the archived GPU outputs for {stem}")
    return [median(times) for times in methods.values()]


def main():
    roads = loads((DATA / "roads.json").read_text())["roads"]
    views = {r["name"]: r for r in loads((DATA / "cameras.json").read_text())}
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=list(views), help="Default is all six cameras")
    parser.add_argument("--ticks", type=int, default=TICKS, help="Prefix length, a multiple of four")
    parser.add_argument("--delay", type=int, default=DELAY, help="Pressure delay per edge in ticks")
    args = parser.parse_args()
    if args.delay < 0 or not 4 <= args.ticks <= TICKS or args.ticks % 4:
        parser.error("Use nonnegative delay and a four-tick multiple in [4,10240]")
    recorded = (args.ticks, args.delay) == (TICKS, DELAY)
    print(f"{len(roads):,} roads  |  {args.ticks:,} ticks  |  {args.delay:,} ticks per pressure link")
    print("Camera             In view   Hidden  Skipped  Driver updates" +
          ("   Full / PPT  Region / PPT" if recorded else ""))
    for name, view in views.items():
        if args.view and name != args.view:
            continue
        last = list(demand(roads, view, args.ticks))
        drivers = trace(last, args.delay)
        visible = sum(t > 0 for t in last)
        active = sum(t > 0 for t in drivers)
        text = (f"{view['label']:<19} {visible:6d}  {active-visible:7d}  {len(roads)-active:7d}"
                f"  {sum(drivers) / (args.ticks*len(roads)):12.2%}")
        if recorded:
            verify(last, drivers, view)
            full, region, ppt = timings(name)
            text += f"    {full/ppt:8.2f}x    {region/ppt:8.2f}x"
        print(text)
    if recorded:
        print("Work recomputed. Speedups use archived median GPU times, excluding setup and readback.")
    else:
        print("Hypothetical schedule. No GPU time is estimated or recorded.")


if __name__ == "__main__":
    main()
