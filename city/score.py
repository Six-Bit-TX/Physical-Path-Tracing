"""Score a MatrixCity run before encoding, with five synchronized RGB8 streams.

From city/, run python3 score.py --dir results/4. To separate temporary raw
data from the reports, supply --raw-dir /path/to/streams as well. Each input
holds 300 consecutive packed RGB frames, 1280x720, with no header or padding.
"""
import argparse
from contextlib import ExitStack, contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 1280, 720, 30
SHOTS = (
    ("street", "Fixed A   /   Street level", 0, 90),
    ("chase", "Third person   /   Ball chase", 90, 180),
    ("elevated", "Fixed B   /   Elevated", 180, 240),
    ("return", "Fixed A   /   Return", 240, 300),
)
FRAMES = SHOTS[-1][-1]
STREAMS = ("ppt", "full", "ppt_bare", "full_bare", "intact")
THRESHOLD = 25.0


def psnr(sse, pixels):
    """For RGB8 squared-error sums. An empty mask has no score."""
    if not pixels:
        return None
    if not sse:
        return "inf"
    return 10 * math.log10(255**2 * 3 * pixels / sse)


def difference(image, intact):
    values = cv2.absdiff(image, intact)
    mask = cv2.bitwise_not(cv2.inRange(values, (0, 0, 0), (0, 0, 0)))
    return mask, int(cv2.norm(values, cv2.NORM_L2SQR))


def measure(ppt, full, ppt_bare, full_bare, intact):
    """Compare against exactly the same intact image with the ball hidden."""
    a, e1 = difference(ppt_bare, intact)
    b, e2 = difference(full_bare, intact)
    damage = cv2.bitwise_or(a, b)
    return dict(
        pixels=int(ppt.shape[0] * ppt.shape[1]),
        ppt_changed_px=cv2.countNonZero(a),
        full_changed_px=cv2.countNonZero(b),
        damage_px=cv2.countNonZero(damage),
        rgb_sse=int(cv2.norm(ppt, full, cv2.NORM_L2SQR)),
        damage_sse=int(cv2.norm(ppt_bare, full_bare, cv2.NORM_L2SQR, damage)),
        ppt_damage_energy=e1,
        full_damage_energy=e2,
    )


def pool(shot, start, rows):
    # Sum integer errors and denominators first. A perfectly matched frame
    # cannot hide a different frame as it would when averaging dB values.
    totals = {k: sum(r[k] for r in rows) for k in rows[0]}
    rgb = psnr(totals["rgb_sse"], totals["pixels"])
    return dict(shot=shot, start_frame=start, end_frame_exclusive=start + len(rows),
                frames=len(rows), **totals, psnr_db=rgb,
                damage_psnr_db=psnr(totals["damage_sse"], totals["damage_px"]),
                pass_rgb=rgb == "inf" or rgb > THRESHOLD)


def summarize(rows, diameter):
    if len(rows) != FRAMES:
        raise ValueError(f"Expected {FRAMES} frames, received {len(rows)}")
    shots = [pool(name, a, rows[a:b]) for name, _, a, b in SHOTS]
    passed = all(s["pass_rgb"] for s in shots)
    persistent = all(row["ppt_changed_px"] > 0 and row["full_changed_px"] > 0
                     for row in rows[SHOTS[-1][2]:])
    return dict(
        diameter_m=diameter, frames=FRAMES, width=WIDTH, height=HEIGHT, fps=FPS,
        rgb_threshold_db=THRESHOLD,
        units="RGB8. Pixel counts include repetitions across frames. SSE and "
              "damage energy are sums of squared channel differences in byte units.",
        damage="Ball hidden. Count each pixel differing in any channel from "
               "the intact view in either solve. Damage PSNR compares both "
               "solves there. Energy compares each solve with the intact view.",
        interpretation="inf means exact at RGB8 precision. null means empty "
                       "damage mask. pass_return requires changes in both runs "
                       "on every return frame. Check visibility in the video.",
        shots=shots, total=pool("all", 0, rows), pass_rgb=passed,
        pass_return=persistent, passed=bool(passed and persistent),
    )


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


class Comparison:
    """Two unscaled views. All text and tracking bars lie in the margins."""
    header, footer, gap = 80, 72, 8
    width, height = 2 * WIDTH + gap, HEIGHT + header + footer
    bg, text, muted = "#101720", "#f2f6fa", "#a3b2c5"
    aqua, amber = "#54e0cb", "#ffbf73"

    def __init__(self, diameter):
        from PIL import Image, ImageDraw, ImageFont

        def font(name, size):
            for path in (f"/usr/share/fonts/opentype/inter/Inter-{name}.otf",
                         "DejaVuSans-Bold.ttf" if name == "Bold" else "DejaVuSans.ttf"):
                try:
                    return ImageFont.truetype(path, size)
                except OSError:
                    continue
            return ImageFont.load_default(size=size)

        title = font("Bold", 36)
        sub = font("Medium", 28)
        base = Image.new("RGB", (self.width, self.header), self.bg)
        pen = ImageDraw.Draw(base)
        for x, label, color in [(0, "Physical Path Tracing", self.aqua),
                                (WIDTH + self.gap, "Full simulation", self.amber)]:
            pen.rectangle((x+26, 20, x+32, 59), fill=color)
            pen.text((x+52, 40), label, font=title, fill=self.text, anchor="lm")
        pen.text((WIDTH - 24, 40), f"MatrixCity    /    {diameter} m ball",
                 font=sub, fill=self.muted, anchor="rm")
        self.counters = []
        for i in range(FRAMES):
            stamp = Image.new("RGB", (480, self.header), self.bg)
            ImageDraw.Draw(stamp).text(
                (456, 40), f"Frame {i+1:03d}    /    {i/FPS:04.2f} s",
                font=sub, fill=self.muted, anchor="rm")
            self.counters.append(np.asarray(stamp))
        self.feet = []
        for active in range(len(SHOTS)):
            foot = Image.new("RGB", (self.width, self.footer), self.bg)
            draw = ImageDraw.Draw(foot)
            for j, (_, label, a, b) in enumerate(SHOTS):
                x0, x1 = a*self.width//FRAMES, b*self.width//FRAMES
                draw.rectangle((x0, 0, x1-1, 5), fill="#384759")
                draw.text(((x0+x1)//2, 39), label, font=sub,
                          fill=self.aqua if j == active else self.muted, anchor="mm")
            self.feet.append(np.asarray(foot))
        self.board = np.empty((self.height, self.width, 3), np.uint8)
        self.board[:self.header] = np.asarray(base)
        self.board[self.header:-self.footer, WIDTH:WIDTH+self.gap] = self.board[0, 0]

    def compose(self, i, shot_index, ppt, full):
        self.board[:self.header, -480:] = self.counters[i]
        self.board[self.header:-self.footer, :WIDTH] = ppt
        self.board[self.header:-self.footer, -WIDTH:] = full
        footer = self.board[-self.footer:]
        footer[:] = self.feet[shot_index]
        footer[:6, :(i+1)*self.width//FRAMES] = (84, 224, 203)
        for _, _, a, _ in SHOTS[1:]:
            x = a*self.width//FRAMES
            footer[:6, x-4:x+4] = (16, 23, 32)
        return self.board


@contextmanager
def encoder(directory, diameter):
    screen = Comparison(diameter)
    target = directory / "comparison.mp4"
    tmp = target.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{screen.width}x{screen.height}",
        "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-crf", "15", "-preset", "veryfast", "-threads", "8",
        "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709",
        "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries",
        "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        def write(i, shot, ppt, full):
            proc.stdin.write(memoryview(screen.compose(i, shot, ppt, full)))
        yield write
    if proc.returncode:
        raise RuntimeError(f"ffmpeg exited with status {proc.returncode}")
    tmp.replace(target)


def score(directory, raw, diameter, video=True):
    paths = [raw / f"{name}.rgb" for name in STREAMS]
    expected = WIDTH * HEIGHT * 3
    for path in paths:
        if path.stat().st_size != FRAMES * expected:
            raise ValueError(f"{path} must contain {FRAMES * expected} bytes")
    directory.mkdir(parents=True, exist_ok=True)
    checksums = [hashlib.sha256() for _ in paths]
    rows, frames = [], []
    with ExitStack() as stack:
        sources = [stack.enter_context(p.open("rb")) for p in paths]
        write = stack.enter_context(encoder(directory, diameter)) if video else None
        for j, (name, _, a, b) in enumerate(SHOTS):
            for i in range(a, b):
                images = []
                for source, h in zip(sources, checksums):
                    data = source.read(expected)
                    h.update(data)
                    images.append(np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3))
                row = measure(*images)
                rows.append(row)
                frames.append(pool(name, i, [row]))
                if write:
                    write(i, j, *images[:2])
    report = summarize(rows, diameter)
    report["sha256"] = {p.name: h.hexdigest() for p, h in zip(paths, checksums)}
    write_csv(directory / "scores.csv", report["shots"])
    write_csv(directory / "frames.csv", frames)
    (directory / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True, help="Reports directory, e.g. results/4")
    parser.add_argument("--raw-dir", type=Path, help="Raw input directory (defaults to --dir)")
    parser.add_argument("--diameter", type=int, choices=(2, 4, 8),
                        help="Ball diameter in m (defaults to --dir basename)")
    parser.add_argument("--no-video", action="store_true", help="Only score the raw streams")
    args = parser.parse_args()
    if not args.diameter and args.dir.name not in ("2", "4", "8"):
        parser.error("Supply --diameter or use a directory ending in 2, 4 or 8")
    report = score(args.dir, args.raw_dir or args.dir,
                   args.diameter or int(args.dir.name), not args.no_video)
    for r in report["shots"]:
        print(r["shot"], "RGB", r["psnr_db"], "damage", r["damage_psnr_db"],
              "changed pixels", r["damage_px"])
    print("RGB pass", report["pass_rgb"], "return pass", report["pass_return"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
