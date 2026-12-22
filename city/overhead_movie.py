"""Make a synchronized overview and street detail from the full reference film.

Usage: python overhead_movie.py results/overhead [--stream -]
The stream begins with a 2904 x 3400 intact city (packed LE uint32 RGB).
Each frame then gives an LE uint32 count and that many uint64 replacements
with a flat pixel number in the upper word. Deltas are relative to the intact
image, never to the previous frame. This program also accepts pipes.
"""
import argparse
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


W, H = 2904, 3400
P, Q = W//2, H//2
CW, CH = P//4, Q//4
WIDTH, HEIGHT = 3072, 1920
MARGIN, TOP = 56, 142
SECOND = WIDTH-MARGIN-P
FRAMES, STEP, HZ = 640, 16, 120
BG = (10, 17, 25)
PALE = (232, 239, 246)
MUTE = (156, 179, 198)
ACCENT = (104, 232, 213)


def read_array(stream, dtype, size):
    data = bytearray(size * np.dtype(dtype).itemsize)
    dst = memoryview(data)
    while dst:
        n = stream.readinto(dst)
        if not n:
            raise EOFError(f"Truncated film, still need {len(dst)} bytes")
        dst = dst[n:]
    return np.frombuffer(data, dtype)


def detail(roads):
    """Choose the largest number of complete lane footprints before playback."""
    x, y, flip = roads.T
    cx = (x+3152)//2 + 16*(1+flip)
    cy = (4864-y)//2 - 16*(2-flip)
    u = np.arange(8, W-CW-8, 8)
    v = np.arange(8, H-CH-8, 8)
    h = np.abs(2*(cx-u[:, None])-CW)
    k = np.abs(2*(cy-v[:, None])-CH)
    a = np.where(h <= CW-32*(1+flip), 4, h < CW).astype('f')
    b = np.where(k <= CH-32*(2-flip), 4, k < CH).astype('f')
    score = cv2.gemm(b, a, 1, None, 0, flags=cv2.GEMM_2_T)
    j, i = np.unravel_index(score.argmax(), score.shape)
    return int(u[i]), int(v[j])


def font(size, weight="Regular"):
    for name in (f"InterDisplay-{weight}.otf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise FileNotFoundError("Install Inter or DejaVu Sans")


def bgra(image):
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGRA)


def layout(roads, left, top):
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    pen = ImageDraw.Draw(image)

    def label(x, y, value, size, color, weight="Regular", anchor="lm"):
        pen.text((x, y), value, font=font(size, weight), fill=color, anchor=anchor)

    label(MARGIN, 35, "PHYSICAL PATH TRACING     /     FULL SIMULATION", 22, ACCENT, "SemiBold")
    label(MARGIN, 89, f"MatrixCity   /   {len(roads)*2:,} rolling balls", 56, PALE, "SemiBold")
    label(SECOND, 57, f"{len(roads):,} roads     ·     10 m diameter     ·     4× playback",
          34, PALE, "Medium")
    label(SECOND, 101, "Orthographic camera   /   Static scenery muted", 27, MUTE)
    label(WIDTH-MARGIN-10, 35, "SIMULATED TIME", 22, ACCENT, "SemiBold", "rm")

    for x, title, note, length, scale in (
            (MARGIN, "Entire city", "5.81 × 6.80 km", 250, "1 km"),
            (SECOND, "Street detail", "8× magnification", 200, "100 m")):
        y = TOP+Q+38
        label(x, y, title, 32, PALE, "SemiBold")
        label(x+210, y, note, 29, MUTE)
        x += P
        label(x-length-24, y, scale, 26, MUTE, anchor="rm")
        pen.line((x-length, y, x-1, y), fill=PALE, width=3)
        for pos in (x-length, x-1):
            pen.line((pos, y-9, pos, y+9), fill=PALE, width=3)
    pen.rectangle((SECOND-2, TOP-2, SECOND+P+1, TOP+Q+1), outline=ACCENT, width=2)
    pen.line((MARGIN, HEIGHT-6, WIDTH-MARGIN, HEIGHT-6), fill=(49, 67, 82), width=5)
    frame = bgra(image)
    x, y = MARGIN+left//2, TOP+top//2
    rectangle = (x-2, y-2), (x+(CW+1)//2+1, y+(CH+1)//2+1)
    return frame, rectangle


def grade(pixels):
    """Slightly desaturate and darken only the unchanged city for legibility."""
    raw = pixels.view('u1').reshape(H, W, 4)
    gray = cv2.cvtColor(raw, cv2.COLOR_BGRA2GRAY)
    neutral = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGRA)
    out = cv2.addWeighted(raw, .42, neutral, .29, 0)
    cv2.add(out, (14, 8, 4, 0), dst=out)
    out[pixels == 0] = (*BG[::-1], 0)
    return out.view('<u4').reshape(-1)


def render(stream, roads, output):
    cv2.setNumThreads(4)
    left, top = detail(roads)
    print(f"Detail pixel origin ({left}, {top}), extent {CW} × {CH}", flush=True)
    frame, rectangle = layout(roads, left, top)
    timefont = ImageFont.truetype('DejaVuSansMono.ttf', 49)
    scene = grade(read_array(stream, '<u4', W*H).reshape(H, W))
    atlas = scene.view('u1').reshape(H,W,4)[:,:,:3]
    if not cv2.imwrite(str(output/'city.jpg'),cv2.resize(atlas,(P,Q),interpolation=cv2.INTER_AREA)):
        raise OSError('Could not save map')
    pixels = scene.copy()
    raw = pixels.view('u1').reshape(H, W, 4)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{WIDTH}x{HEIGHT}",
           "-framerate", "30", "-i", "-", "-an", "-c:v", "libx264",
           "-pix_fmt", "yuv420p", "-preset", "veryfast", "-threads", "10",
           "-crf", "16", "-maxrate", "16M", "-bufsize", "14M", "-g", "320",
           "-movflags", "+faststart", str(output/"overhead.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for f in range(1, FRAMES+1):
            count = int(read_array(stream, '<u4', 1)[0])
            if count > W*H:
                raise ValueError(f"Frame {f} has invalid delta count {count}")
            edits = read_array(stream, '<u4', count*2).reshape(-1, 2)
            idx = edits[:, 1]
            pixels[idx] = edits[:, 0]
            cv2.resize(raw, (P, Q), dst=frame[TOP:TOP+Q, MARGIN:MARGIN+P],
                       interpolation=cv2.INTER_AREA)
            cv2.resize(raw[top:top+CH, left:left+CW], (P, Q),
                       dst=frame[TOP:TOP+Q, SECOND:SECOND+P],
                       interpolation=cv2.INTER_LINEAR)
            pixels[idx] = scene[idx]
            cv2.rectangle(frame, *rectangle, (*BG[::-1], 255), 6)
            cv2.rectangle(frame, *rectangle, (*ACCENT[::-1], 255), 3)
            clock = Image.new("RGB", (270, 72), BG)
            ImageDraw.Draw(clock).text((260, 36), f"{f*STEP/HZ:.2f} s", font=timefont,
                                       fill=PALE, anchor="rm")
            frame[53:125, WIDTH-MARGIN-270:WIDTH-MARGIN] = bgra(clock)
            end = MARGIN+round((WIDTH-2*MARGIN)*f/FRAMES)
            cv2.line(frame, (MARGIN, HEIGHT-6), (end, HEIGHT-6), (*ACCENT[::-1], 255), 5)
            if f == 32 and not cv2.imwrite(str(output/"overhead.jpg"), frame,
                                           [cv2.IMWRITE_JPEG_QUALITY, 96]):
                raise OSError("Failed to save poster")
            encoder.stdin.write(memoryview(frame))
            if f % 160 == 0:
                print(f"Encoded {f}/{FRAMES}", flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stream", help="Use - for standard input, default OUTPUT/film.bin")
    args = parser.parse_args()
    records = np.fromfile(args.output/"roads.bin", "<i4").reshape(-1, 3)
    inp = nullcontext(sys.stdin.buffer) if args.stream == "-" else open(
        args.stream or args.output/"film.bin", "rb")
    with inp as source:
        render(source, records, args.output)
