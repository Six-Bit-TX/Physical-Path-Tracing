"""Grade five synchronized 60 s RGB8 streams, before compression.

python -Bu stress_score.py --dir results/run --raw-dir /dev/shm/run --diameter 16 --speed 20

Use the same damage mask, integer error sums and strict per-shot RGB test as
score.py. Reading the files through memory maps lets grading, hashing and
optional video encoding run concurrently without copying entire streams.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from score import WIDTH, HEIGHT, FPS, STREAMS, THRESHOLD, difference, pool, write_csv


SHOTS = (
    ("street", "Fixed A   /   Impact", 0, 360),
    ("chase", "Third person   /   Ball chase", 360, 1080),
    ("elevated", "Fixed B   /   Elevated", 1080, 1440),
    ("return", "Fixed A   /   Return", 1440, 1800),
)
FRAMES = SHOTS[-1][-1]


def measure(ppt, full, ppt_bare, full_bare, intact):
    # Both bare images equal intact outside the damage union. Summing their
    # squared differences everywhere gives exactly the masked numerator,
    # while avoiding OpenCV 4.8.1's masked norm read past the last mmap page.
    a, e1 = difference(ppt_bare, intact)
    b, e2 = difference(full_bare, intact)
    return dict(
        pixels=int(ppt.shape[0] * ppt.shape[1]),
        ppt_changed_px=cv2.countNonZero(a),
        full_changed_px=cv2.countNonZero(b),
        damage_px=cv2.countNonZero(cv2.bitwise_or(a, b)),
        rgb_sse=int(cv2.norm(ppt, full, cv2.NORM_L2SQR)),
        damage_sse=int(cv2.norm(ppt_bare, full_bare, cv2.NORM_L2SQR)),
        ppt_damage_energy=e1,
        full_damage_energy=e2,
    )


def summarize(rows, diameter, speed):
    return summarize_streams(rows, dict(diameter_m=diameter, speed_mps=speed))


def summarize_streams(rows, metadata):
    if len(rows) != FRAMES:
        raise ValueError(f"Expected {FRAMES} frames, received {len(rows)}")
    shots = [pool(name, a, rows[a:b]) for name, _, a, b in SHOTS]
    passed = all(s["pass_rgb"] for s in shots)
    persistent = all(row["ppt_changed_px"] > 0 and row["full_changed_px"] > 0
                     for row in rows[SHOTS[-1][2]:])
    return dict(
        **metadata, frames=FRAMES, width=WIDTH, height=HEIGHT,
        fps=FPS, rgb_threshold_db=THRESHOLD,
        units="RGB8. Pixel counts include repetitions across frames. SSE and "
              "damage energy are sums of squared channel differences in byte units.",
        damage="Both solvers hide all balls and their shadows. Damage PSNR uses the "
               "union of pixels changed from the intact view in either solver. "
               "Damage energy compares each solver against the intact view.",
        interpretation="inf means exact RGB8 agreement. null means an empty "
                       "damage mask. pass_return requires changes in both runs "
                       "on every return frame. Check exposed damage in visibility.csv.",
        shots=shots, total=pool("all", 0, rows), pass_rgb=passed,
        pass_return=persistent, passed=passed and persistent,
    )


class VideoLabels:
    """Only the two margins go through Python. FFmpeg reads both views directly."""
    header, footer, gap = 80, 72, 8
    width, height = 2 * WIDTH + gap, header + footer
    bg, text, muted = "#101720", "#f2f6fa", "#a3b2c5"
    aqua, amber = "#54e0cb", "#ffbf73"

    def __init__(self, caption, reference):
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
        head = Image.new("RGB", (self.width, self.header), self.bg)
        pen = ImageDraw.Draw(head)
        for x, label, color in [(0, "Physical Path Tracing", self.aqua),
                                (WIDTH + self.gap, reference, self.amber)]:
            pen.rectangle((x+26, 20, x+32, 59), fill=color)
            pen.text((x+52, 40), label, font=title, fill=self.text, anchor="lm")
        pen.text((WIDTH-24, 40), caption, font=sub, fill=self.muted, anchor="rm")

        self.feet = []
        for active in range(len(SHOTS)):
            foot = Image.new("RGB", (self.width, self.footer), self.bg)
            draw = ImageDraw.Draw(foot)
            draw.rectangle((0, 0, self.width-1, 5), fill="#384759")
            for j, (_, label, a, b) in enumerate(SHOTS):
                center = (a+b) * self.width // (2*FRAMES)
                draw.text((center, 39), label, font=sub,
                          fill=self.aqua if j == active else self.muted, anchor="mm")
            self.feet.append(np.asarray(foot))

        self.board = np.empty((self.height, self.width, 3), np.uint8)
        self.board[:self.header] = np.asarray(head)
        self.stamp = Image.new("RGB", (540, self.header), self.bg)
        self.draw = ImageDraw.Draw(self.stamp)
        self.sub = sub

    def compose(self, i, shot_index):
        # Each frame shows the state after the corresponding simulation steps.
        self.stamp.paste(self.bg, (0, 0, self.stamp.width, self.header))
        self.draw.text((self.stamp.width-24, 40),
                       f"Frame {i+1:04d} / {FRAMES}    ·    {(i+1)/FPS:05.2f} s",
                       font=self.sub, fill=self.muted, anchor="rm")
        self.board[:self.header, -self.stamp.width:] = np.asarray(self.stamp)
        footer = self.board[self.header:]
        footer[:] = self.feet[shot_index]
        footer[:6, :(i+1)*self.width//FRAMES] = (84, 224, 203)
        for _, _, a, _ in SHOTS[1:]:
            x = a*self.width//FRAMES
            footer[:6, x-4:x+4] = (16, 23, 32)
        return self.board


class Labels(VideoLabels):
    def __init__(self, diameter, speed):
        super().__init__(f"MatrixCity    /    {diameter} m ball    /    {speed} m/s launch",
                         "Full simulation")


def encode(directory, raw, diameter, speed, frames=FRAMES):
    encode_streams(directory, raw, Labels(diameter, speed), frames)


def encode_streams(directory, raw, labels, frames=FRAMES):
    target = directory / "comparison.mp4"
    tmp = target.with_suffix(".part.mp4")
    cmd = ["ffmpeg", "-loglevel", "error", "-y"]
    for source, w, h in [(raw / "ppt.rgb", WIDTH, HEIGHT), (raw / "full.rgb", WIDTH, HEIGHT),
                         ("pipe:0", labels.width, labels.height)]:
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                "-framerate", str(FPS), "-i", str(source)]
    graph = (
        "[2:v]split[top][bottom];"
        f"[top]crop={labels.width}:{labels.header}:0:0[head];"
        f"[bottom]crop={labels.width}:{labels.footer}:0:{labels.header}[foot];"
        f"[0:v]pad={WIDTH+labels.gap}:{HEIGHT}:0:0:0x{labels.bg[1:]}[left];"
        "[left][1:v]hstack[views];"
        "[head][views][foot]vstack=inputs=3:shortest=1,"
        "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p[out]"
    )
    cmd += ["-filter_complex_threads", "3", "-filter_complex", graph, "-map", "[out]",
            "-an", "-c:v", "libx264", "-crf", "15", "-preset", "veryfast", "-threads", "8",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for j, (_, _, a, b) in enumerate(SHOTS):
            for i in range(a, min(frames, b)):
                proc.stdin.write(memoryview(labels.compose(i, j)))
    if proc.returncode:
        raise RuntimeError(f"ffmpeg exited with status {proc.returncode}")
    tmp.replace(target)


def visible_damage(lit, bare, intact):
    """Conservative appearance check on the actual RGB return footage.

    At least one channel changed by 8 codes from the intact view and
    adding the sphere with its shadow changed no channel at this pixel.
    """
    changed = cv2.bitwise_not(cv2.inRange(cv2.absdiff(bare, intact), (0,0,0), (7,7,7)))
    same = cv2.inRange(cv2.absdiff(lit, bare), (0,0,0), (0,0,0))
    return cv2.countNonZero(cv2.bitwise_and(changed, same))


def score(directory, raw, diameter, speed, video=True, threads=5):
    labels = Labels(diameter, speed) if video else None
    return grade_streams(directory, raw, dict(diameter_m=diameter, speed_mps=speed),
                         labels=labels, threads=threads)


def grade_streams(directory, raw, metadata, *, labels=None, threads=5):
    """Pool raw RGB8 metrics and optionally encode a labeled comparison in parallel."""
    directory, raw = Path(directory), Path(raw)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [raw / f"{s}.rgb" for s in STREAMS]
    size = FRAMES*HEIGHT*WIDTH*3
    for p in paths:
        if p.stat().st_size != size:
            raise ValueError(f"{p} must contain {size} bytes")
    sources = [np.memmap(p, dtype=np.uint8, mode="r", shape=(FRAMES, HEIGHT, WIDTH, 3))
               for p in paths]

    # OpenCV and hashlib release the GIL on these contiguous RGB arrays.
    # Submit entire streams for hashing so that byte order never depends on
    # worker scheduling. map preserves frame order when pooling the errors.
    visibility = [None] * FRAMES
    def compare(i):
        images = [s[i] for s in sources]
        if i >= SHOTS[-1][2]:
            visibility[i] = dict(frame=i, ppt_px=visible_damage(images[0], images[2], images[4]),
                                full_px=visible_damage(images[1], images[3], images[4]))
        return measure(*images)

    with ThreadPoolExecutor(max_workers=threads) as workers:
        hashes = {p.name: workers.submit(hashlib.sha256, s) for p, s in zip(paths, sources)}
        work = workers.map(compare, range(FRAMES))
        if labels is not None:
            encode_streams(directory, raw, labels)
        rows = list(work)
        report = summarize_streams(rows, metadata)
        report["sha256"] = {k: v.result().hexdigest() for k, v in hashes.items()}
    frames = [pool(name, i, [rows[i]]) for name, _, a, b in SHOTS for i in range(a, b)]
    visible = visibility[SHOTS[-1][2]:]
    write_csv(directory / "visibility.csv", visible)
    report["min_exposed_return_px"] = {k: min(r[k] for r in visible) for k in ("ppt_px", "full_px")}
    write_csv(directory / "scores.csv", report["shots"])
    write_csv(directory / "frames.csv", frames)
    (directory / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, help="Defaults to --dir")
    parser.add_argument("--diameter", type=int, required=True, help="Ball diameter in metres")
    parser.add_argument("--speed", type=int, required=True, help="Initial speed in m/s")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--threads", type=int, default=5, help="CPU grading workers")
    args = parser.parse_args()
    report = score(args.dir, args.raw_dir or args.dir, args.diameter, args.speed,
                   video=not args.no_video, threads=args.threads)
    for r in report["shots"]:
        print(r["shot"], "RGB", r["psnr_db"], "damage", r["damage_psnr_db"],
              "changed pixels", r["damage_px"])
    print("RGB pass", report["pass_rgb"], "return pass", report["pass_return"])
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
