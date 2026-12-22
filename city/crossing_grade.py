"""Grade two packed RGB8 streams before compression.

python -Bu crossing_grade.py --out results/crossing/hit --raw /dev/shm/crossing
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from score import FPS, HEIGHT, THRESHOLD, WIDTH, psnr, write_csv
from stress_score import encode_streams


SHOTS = (("chase_out", 0, 360), ("junction", 360, 690), ("chase_return", 690, 900))
CONTACT = ("contact_window", 587, 648)
FRAMES = SHOTS[-1][2]


def pool(name, start, end, errors):
    pixels = WIDTH * HEIGHT * (end - start)
    sse = sum(errors[start:end])
    db = psnr(sse, pixels)
    return dict(shot=name, start_frame=start, end_frame_exclusive=end, frames=end-start,
                pixels=pixels, rgb_sse=sse, psnr_db=db, pass_rgb=float(db) > THRESHOLD)


class CrossingLabels:
    """FFmpeg reads the original views. Only the two margins travel through Python."""
    header, footer, gap = 76, 62, 8
    width, height = WIDTH*2 + gap, header + footer
    bg = "#101720"

    def __init__(self, case):
        from PIL import Image, ImageDraw, ImageFont

        title = ImageFont.truetype("DejaVuSans-Bold.ttf", 34)
        self.sub = ImageFont.truetype("DejaVuSans.ttf", 27)
        board = Image.new("RGB", (self.width, self.height), self.bg)
        pen = ImageDraw.Draw(board)
        pen.text((28, 38), "PPT  •  on demand", font=title, fill="#54e0cb", anchor="lm")
        pen.text((WIDTH+28+self.gap, 38), "Forward  •  every tick", font=title,
                 fill="#ffbf73", anchor="lm")
        caption = "Collision" if case == "hit" else "Delayed arrival"
        pen.text((WIDTH-28, 38), f"MatrixCity    /    {caption}", font=self.sub,
                 fill="#c2cede", anchor="rm")
        for label, (_, a, b) in zip(("Third-person chase", "Junction camera", "Third-person chase"), SHOTS):
            pen.text(((a+b)*self.width//(2*FRAMES), self.header+34), label,
                     font=self.sub, fill="#c2cede", anchor="mm")
        self.board = np.array(board)
        self.stamp = Image.new("RGB", (530, self.header), self.bg)
        self.draw = ImageDraw.Draw(self.stamp)

    def compose(self, i, _):
        self.stamp.paste(self.bg, (0, 0, self.stamp.width, self.header))
        self.draw.text((self.stamp.width-28, 38),
                       f"Frame {i+1:03d} / {FRAMES}    ·    {(i+1)/FPS:05.2f} s",
                       font=self.sub, fill="#f2f6fa", anchor="rm")
        self.board[:self.header, -self.stamp.width:] = np.asarray(self.stamp)
        bar = self.board[self.header:self.header+5]
        bar[:] = (57, 73, 89)
        bar[:, :(i+1)*self.width//FRAMES] = (84, 224, 203)
        for _, start, _ in SHOTS[1:]:
            x = start*self.width//FRAMES
            bar[:, x-4:x+4] = (16, 23, 32)
        return self.board


def grade(out, raw, video=True):
    case = out.name
    if case not in ("hit", "late"):
        raise ValueError("The output directory must end in hit or late")
    out.mkdir(parents=True, exist_ok=True)
    shape = (FRAMES, HEIGHT, WIDTH, 3)
    files = [raw/"ppt.rgb", raw/"full.rgb"]
    for path in files:
        if path.stat().st_size != np.prod(shape):
            raise ValueError(f"{path} must hold exactly {FRAMES} packed {WIDTH} × {HEIGHT} RGB8 frames")
    views = [np.memmap(p, dtype=np.uint8, mode="r", shape=shape) for p in files]

    def measure(i):
        delta = cv2.absdiff(views[0][i], views[1][i])
        # 255² fits in uint16. Sum all RGB channel errors without float rounding.
        squares = cv2.multiply(delta, delta, dtype=cv2.CV_16U)
        return int(squares.sum(dtype=np.uint64))

    with ThreadPoolExecutor(max_workers=5) as workers:
        hashes = {p.name: workers.submit(hashlib.sha256, v) for p, v in zip(files, views)}
        errors = list(workers.map(measure, range(FRAMES)))
        sha = {k: f.result().hexdigest() for k, f in hashes.items()}

    shots = [pool(*shot, errors) for shot in SHOTS]
    window = pool(*CONTACT, errors)
    total = pool("all", 0, FRAMES, errors)
    passed = all(s["pass_rgb"] for s in shots)
    if (total["rgb_sse"] == 0) != (sha["ppt.rgb"] == sha["full.rgb"]):
        raise ValueError("Stream digests disagree with RGB errors")
    report = dict(case=case, frames=FRAMES, width=WIDTH, height=HEIGHT, fps=FPS,
                  rgb_threshold_db=THRESHOLD, sha256=sha, shots=shots,
                  contact_window=window, total=total, exact_rgb=total["rgb_sse"] == 0,
                  pass_rgb=passed, passed=passed and window["pass_rgb"],
                  interpretation="Zero-based frames. inf means exact RGB8 agreement. "
                  "The contact window covers frames 587–647 in both cases, including "
                  "the delayed arrival control. It is excluded from the total as a separate shot.")
    frames = [dict(frame=i, time_s=(i+1)/FPS, **pool(name, i, i+1, errors))
              for name, a, b in SHOTS for i in range(a, b)]
    write_csv(out/"frames.csv", frames)
    (out/"scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if video:
        encode_streams(out, raw, CrossingLabels(case), FRAMES)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    result = grade(args.out, args.raw, video=not args.no_video)
    for shot in [*result["shots"], result["contact_window"], result["total"]]:
        print(result["case"], shot["shot"], shot["psnr_db"], "dB")
    print("Passed", result["passed"])
