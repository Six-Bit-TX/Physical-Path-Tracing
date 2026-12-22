"""Show seven synchronized PPT views from the 40 m/s, 120 Hz runs.

    python3 -B stress_overview.py results/stress

The input movies are the native side-by-side exports from stress_score.py.
Only the left 1280 × 720 viewport is shown. This offline edit uses Pillow
for labels and CPU FFmpeg filters for all video processing.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont, features


DIAMETERS = (16, 32, 64, 128, 256, 512, 1024)
FPS, FRAMES = 30, 1800
CHAPTERS = ((0, "Impact", "Fixed A"), (360, "Chase", "Third person"),
            (1080, "Elevated", "Fixed B"), (1440, "Return", "Fixed A"))
BG, LINE = "#0b1017", "#354658"
TEXT, MUTED, MINT, AMBER = "#f3f7fb", "#a4b5c6", "#54e0cb", "#ffbf73"
W, H = 640, 360
TAG_W, TAG_H = 228, 50
TABULAR = ["tnum", "-kern"] if features.check("raqm") else None


def check_movie(path, size, frames):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,duration,start_time", "-of", "json", str(path)])
    track, = json.loads(data)["streams"]
    if ((track["width"], track["height"]) != size or track["avg_frame_rate"] != "30/1"
            or int(track["nb_frames"]) != frames or float(track["start_time"]) != 0
            or abs(float(track["duration"]) - frames/FPS) > 1e-5):
        raise ValueError(f"Incorrect format or timing in {path}")


def read_case(root, diameter):
    folder = root / f"{diameter}_40"
    times = []
    for name in ("ppt", "full"):
        r = json.loads((folder / f"{name}.json").read_text())
        if ((r["diameter"], r["speed_mps"], r["ticks"], r["frames"], r["solver"],
             r["physics_only"], r["width"], r["height"]) !=
                (diameter, 40, 7200, FRAMES, name, False, 1280, 720)
                or not (0 < r["seconds"] < math.inf)):
            raise ValueError(f"Unexpected launch or timing in {folder}/{name}.json")
        times.append(r["seconds"])
    source = folder / "comparison.mp4"
    check_movie(source, (2568, 872), FRAMES)
    return source, times[1]/times[0]


@lru_cache(None)
def font(size, bold=False):
    weight = "Bold" if bold else "Medium"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/opentype/inter/Inter-{weight}.otf", size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def tag_origin(j):
    return j % 2 * TAG_W, 2*H + (j//2)*TAG_H


class Labels:
    """One RGB stream contains two panels and seven small caption strips."""

    def __init__(self, ratios):
        self.image = Image.new("RGB", (W, 2*H + 4*TAG_H), BG)
        pen = self.pen = ImageDraw.Draw(self.image)
        pen.line((38, 46, 88, 46), fill=MINT, width=5)
        pen.text((105, 46), "MATRIXCITY    /    BIG CITY", TEXT, font(23, True), anchor="lm")
        pen.text((36, 114), "Physical Path Tracing", TEXT, font(48, True), anchor="lm")
        pen.text((38, 168), "Seven ball diameters at 40 m/s launch speed", MUTED,
                 font(24), anchor="lm")
        pen.line((38, 209, 602, 209), fill=LINE, width=2)
        pen.text((38, 251), "120 Hz physics    ·    30 FPS playback", MINT, font(27, True),
                 anchor="lm")
        pen.text((38, 302), "PPT views only. Framing varies by size.", MUTED, font(24),
                 anchor="lm")
        for j, (d, ratio) in enumerate(zip(DIAMETERS, ratios, strict=True)):
            x, y = tag_origin(j)
            pen.text((x+58, y+25), f"{d:,} m", TEXT, font(25, True), anchor="mm")
            pen.line((x+116, y+12, x+116, y+38), fill=LINE, width=2)
            pen.text((x+172, y+25), f"{ratio:.2f}×", MINT, font(25, True), anchor="mm")

        x = 38
        for label, color in (("Speedup", MINT), ("  =  ", MUTED), ("Full time", AMBER),
                             ("  ÷  ", MUTED), ("PPT time", TEXT)):
            pen.text((x, H+212), label, color, font(29, True), anchor="lm")
            x += pen.textlength(label, font(29, True))
        pen.text((38, H+258), "Times include simulation and rendering.", TEXT, font(24),
                 anchor="lm")
        pen.text((38, H+300), "1× means equal total time for the minute.", MUTED,
                 font(24), anchor="lm")

    def frame(self, i):
        # Frame zero follows the first four physics steps, just as in the
        # comparison movies. The last label therefore reads exactly 60 s.
        pen = self.pen
        _, shot, camera = next(row for row in reversed(CHAPTERS) if row[0] <= i)
        pen.rectangle((0, H, W-1, H+168), fill=BG)
        pen.text((38, H+43), "SIMULATED TIME", MUTED, font(19, True), anchor="lm")
        pen.text((36, H+98), f"{(i+1)/FPS:05.2f} s", TEXT, font(53, True),
                 anchor="lm", features=TABULAR)
        pen.text((602, H+43), camera.upper(), MUTED, font(19, True), anchor="rm")
        pen.text((602, H+98), shot, MINT, font(40, True), anchor="rm")
        pen.rectangle((38, H+149, 601, H+156), fill=LINE)
        pen.rectangle((38, H+149, 38+563*(i+1)//FRAMES, H+156), fill=MINT)
        for cut, *_ in CHAPTERS[1:]:
            x = 38 + 564*cut//FRAMES
            pen.rectangle((x-3, H+149, x+2, H+156), fill=BG)
        return self.image.tobytes()


def encode(sources, ratios, destination, frames=FRAMES):
    labels = Labels(ratios)
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-y"]
    for source in sources:
        cmd += ["-threads", "2", "-i", str(source)]
    cmd += ["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
            f"{W}x{labels.image.height}", "-framerate", str(FPS), "-i", "pipe:0"]
    graph = [
        "[7:v]scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p,"
        "split=9[title][clock]" + "".join(f"[tag{i}]" for i in range(7)),
        "[title]crop=640:360:0:0[t0]",
        "[clock]crop=640:360:0:360[t8]",
    ]
    for i in range(7):
        x, y = tag_origin(i)
        graph += [
            f"[{i}:v]crop=1280:720:0:80,scale=640:360:flags=lanczos,"
            f"drawbox=x=0:y=0:w=iw:h=ih:color=0x{BG[1:]}:t=2[v{i}]",
            f"[tag{i}]crop={TAG_W}:{TAG_H}:{x}:{y}[label{i}]",
            f"[v{i}][label{i}]overlay=14:14:shortest=1[t{i+1}]",
        ]
    layout = "|".join(f"{i%3*W}_{i//3*H}" for i in range(9))
    graph.append("".join(f"[t{i}]" for i in range(9)) +
                 f"xstack=inputs=9:layout={layout}:shortest=1,setsar=1[out]")
    tmp = destination.with_suffix(".part.mp4")
    cmd += ["-filter_complex_threads", "4", "-filter_complex", ";".join(graph),
            "-map", "[out]", "-an", "-fps_mode", "passthrough", "-pix_fmt", "yuv420p",
            "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-threads", "6",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(frames):
            proc.stdin.write(labels.frame(i))
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    check_movie(tmp, (3*W, 3*H), frames)
    tmp.replace(destination)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    sources, ratios = zip(*(read_case(args.root, d) for d in DIAMETERS))
    destination = args.root / "overview.mp4"
    encode(sources, ratios, destination)
    print(f"{destination}  ·  {FRAMES} frames at {FPS} FPS")


if __name__ == "__main__":
    main()
