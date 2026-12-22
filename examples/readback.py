"""Audit 24 lossless readback streams of the GPU intervention. No external dependencies."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "contact" / "results"
STRIDE = 320 * 180 * 3
EXACT = ("active", "region", "last", "prefix", "demand")


def compare(delay):
    stem = f"n16_r12_c2_v0_s17_d{delay}_"

    def image(mode):
        rgb = (ROOT / f"{stem}{mode}.rgb").read_bytes()
        if len(rgb) != 12 * STRIDE:
            raise ValueError(f"{mode} has the wrong number of bytes at delay {delay}")
        return rgb

    def trace(mode):
        with (ROOT / f"{stem}{mode}.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        if [int(row["epoch"]) for row in rows] != list(range(1, 13)):
            raise ValueError("Missing or repeated observation")
        return [{k: v for k, v in row.items() if k != "ms"} for row in rows]

    reference = image("full")
    state = trace("full")
    for mode in EXACT:
        if image(mode) != reference or trace(mode) != state:
            raise ValueError(f"Different requested observations for {mode}, delay {delay}")
    at_112 = state[6]
    fb, ba = int(at_112["fb"]), int(at_112["ba"])
    release = int(state[-1]["release"])
    if (fb, ba) != ((56, 96) if delay == 0 else (0, 0)) or release != 24 + delay:
        raise ValueError("Unexpected contact sequence")
    print(f"Delay {delay:>3}   tether release at {release:>3}   "
          f"F/B by tick 112 {fb or 'none'}   B/A by tick 112 {ba or 'none'}")
    print(f"  {len(EXACT)} schedules agree with full on all 12 RGB frames and logged fields.")
    for mode in ("locked", "mute"):
        rgb = image(mode)
        different = sum(a != b for a, b in zip(rgb, reference))
        if mode == "locked" and not different:
            raise ValueError("Locking the fragment did not change the recorded images")
        print(f"  {mode:6s}   {different:,} different channel samples")
    return reference


if __name__ == "__main__":
    runs = [compare(delay) for delay in (0, 24, 100)]
    if len(set(runs)) != 3 or len({rgb[:4 * STRIDE] for rgb in runs}) != 1:
        raise ValueError("The launch intervention should first become visible after the chase")
    print("All three chase sequences agree. The later observations distinguish the launches.")
    print("Mute suppresses delayed boundary inputs. Locked disables fragment contacts.")
