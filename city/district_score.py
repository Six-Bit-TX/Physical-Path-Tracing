"""Grade a MatrixCity district pair before compression, on the CPU.

python -Bu district_score.py --dir results/districts/strong_1024 \
    --raw-dir /dev/shm/district_pair --scenario strong --districts 1024

Each input is 1,800 packed RGB8 frames at 1280x720. The full.rgb and
full_bare.rgb streams are from the indexed solver advancing all districts.
Reports always include all four shots and exposed damage on the return.
Only the 1,024-district cases also produce comparison.mp4 by default.
"""
import argparse
import os
from pathlib import Path

from stress_score import VideoLabels, grade_streams


SCENARIOS = {
    "independent": "Independent activity",
    "weak": "Weak coupling",
    "strong": "Strong coupling",
}
# Five workers stream SHA-256 in source order. Leave several more for
# independent frame comparisons, plus room for libx264 and the simulator.
THREADS = min(12, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
              else os.cpu_count() or 1)


def score(directory, raw, scenario, districts, video=True, threads=THREADS):
    if scenario not in SCENARIOS or districts < 1:
        raise ValueError(f"Invalid district case {scenario} / {districts}")
    labels = None
    if video and districts == 1024:
        labels = VideoLabels(f"MatrixCity   /   {districts:,} districts   /   {SCENARIOS[scenario]}",
                             "Indexed simulation")
    metadata = dict(scenario=scenario, districts=districts, reference="indexed")
    return grade_streams(directory, raw, metadata, labels=labels, threads=threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="Report directory")
    parser.add_argument("--raw-dir", type=Path, help="Raw RGB directory (defaults to --dir)")
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--districts", type=int, required=True)
    parser.add_argument("--no-video", action="store_true", help="Skip encoding even at 1,024 districts")
    parser.add_argument("--threads", type=int, default=THREADS, help="CPU grading workers")
    args = parser.parse_args()
    report = score(args.dir, args.raw_dir or args.dir, args.scenario, args.districts,
                   video=not args.no_video, threads=args.threads)
    for r in report["shots"]:
        print(r["shot"], "RGB", r["psnr_db"], "damage", r["damage_psnr_db"],
              "changed pixels", r["damage_px"])
    print("RGB pass", report["pass_rgb"], "return pass", report["pass_return"],
          "minimum exposed pixels", report["min_exposed_return_px"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
