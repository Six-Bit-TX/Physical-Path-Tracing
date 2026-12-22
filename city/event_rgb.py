"""Score simultaneous MatrixCity RGB8 samples before resizing or encoding.

Call RGB.add(tick, view, full, regional, event, control) with the same camera
in all four renders. Omit control to compare just the three solvers. RGB keeps
only sample metrics and one preview per camera, so source buffers are reusable.
"""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from score import HEIGHT, THRESHOLD, WIDTH, psnr, write_csv


def _digest(frame):
    if frame.dtype != np.uint8 or frame.shape != (HEIGHT, WIDTH, 3):
        raise ValueError(f"Expected {WIDTH} × {HEIGHT} RGB8 frames")
    return sha256(np.ascontiguousarray(frame)).hexdigest()


def _measure(full, full_hash, image):
    digest = _digest(image)
    delta = cv2.absdiff(full, image)
    maximum = int(delta.max())
    if (maximum == 0) != (digest == full_hash):
        raise ValueError("RGB hashes disagree with the reference comparison")
    changed = sse = 0
    pixels = HEIGHT * WIDTH
    if maximum:
        changed = pixels - cv2.countNonZero(cv2.inRange(delta, (0, 0, 0), (0, 0, 0)))
        sse = int(cv2.multiply(delta, delta, dtype=cv2.CV_16U).sum(dtype=np.uint64))
    db = psnr(sse, pixels)
    return dict(pixels=pixels, changed_px=changed, max_abs=maximum, rgb_sse=sse,
                psnr_db=db, pass_rgb=float(db) > THRESHOLD,
                full_sha256=full_hash, sha256=digest)


def _pool(rows):
    totals = {}
    for solver in dict.fromkeys(r["solver"] for r in rows):
        group = [r for r in rows if r["solver"] == solver]
        sums = {key: sum(r[key] for r in group) for key in ("pixels", "changed_px", "rgb_sse")}
        totals[solver] = dict(samples=len(group), **sums,
                              max_abs=max(r["max_abs"] for r in group),
                              psnr_db=psnr(sums["rgb_sse"], sums["pixels"]),
                              min_psnr_db=min((r["psnr_db"] for r in group), key=float),
                              pass_rgb=all(r["pass_rgb"] for r in group))
    return totals


def _quality(db):
    return "Exact RGB" if db == "inf" else f"{db:.2f} dB"


def _font(style, size):
    try:
        return ImageFont.truetype(f"/usr/share/fonts/opentype/inter/Inter-{style}.otf", size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if style == "Bold" else "DejaVuSans.ttf", size)


def _sheet(path, title, previews, report):
    width, height = WIDTH // 2, HEIGHT // 2
    margin, gap, header, band = 42, 40, 136, 80
    right = margin + 3 * width + 2 * gap
    sheet = Image.new("RGB", (right + margin, header + len(previews)*(height + band) + 86),
                      "#0e1722")
    pen = ImageDraw.Draw(sheet)
    heading, label, body = _font("Bold", 36), _font("Bold", 25), _font("Regular", 23)
    white, muted, teal, orange = "#f2f6fb", "#b0bed0", "#6ce5d5", "#ffc277"
    pen.text((margin, 46), title, font=heading, fill=white, anchor="lm")
    pen.text((right, 46), f"{report['samples']:,} samples   /   {WIDTH} × {HEIGHT} RGB",
             font=body, fill=muted, anchor="rm")
    x = margin
    for key in ("event", "regional"):
        value = _quality(report["total"][key]["min_psnr_db"])
        pen.text((x, 99), f"{key.title()} PPT    ·    {value}", font=label, fill=teal, anchor="lm")
        x += width + gap
    pen.text((right, 99), "Worst sample vs. full simulation", font=body, fill=muted, anchor="rm")
    y = header
    for view, (_, time_s, metrics, images) in previews.items():
        pen.line((margin, y, right, y), fill="#344257", width=2)
        x = margin
        for key, thumb in images.items():
            name = dict(full="Full simulation", event="Event PPT", regional="Regional PPT",
                        control="Rear impulse disabled")[key]
            color = dict(full=white, event=teal, regional=teal, control=orange)[key]
            note = (f"{view.replace('_', ' ').title()}    /    {time_s:.2f} s" if key == "full"
                    else _quality(metrics[key]["psnr_db"]))
            pen.text((x, y+40), name, font=label, fill=color, anchor="lm")
            pen.text((x+width, y+40), note, font=body, fill=muted, anchor="rm")
            sheet.paste(Image.fromarray(thumb), (x, y+band))
            x += width + gap
        y += band + height
    note = ("For each camera, the preview shows the largest sampled change from disabling the rear impulse "
            "or the largest solver error if no control was run.")
    pen.text((margin, y+40), note, font=body, fill=muted, anchor="lm")
    sheet.save(path, quality=94, subsampling=0)


class RGB:
    """Compare each solver against the full run. Control is a separate intervention."""

    def __init__(self, out, *, hz=120, title="MatrixCity"):
        self.out = Path(out)
        self.hz, self.title = hz, title
        self.rows, self.samples, self.previews = [], set(), {}

    def add(self, tick, view, full, regional, event, control=None):
        tick = int(tick)
        if (tick, view) in self.samples:
            raise ValueError(f"Duplicate camera sample {tick} / {view}")
        ref = _digest(full)
        solvers = dict(regional=regional, event=event)
        if control is not None:
            solvers["control"] = control
        metrics = {name: _measure(full, ref, image) for name, image in solvers.items()}
        self.samples.add((tick, view))
        self.rows.extend(dict(tick=tick, time_s=tick/self.hz, view=view, solver=name, **score)
                         for name, score in metrics.items())
        # Prefer a visible causal difference, or the largest solver error without a control.
        third = "control" if control is not None else "regional"
        error = metrics["control"]["rgb_sse"] if control is not None else max(
            score["rgb_sse"] for score in metrics.values())
        rank = (control is not None, error, tick)
        if view not in self.previews or rank > self.previews[view][0]:
            shown = {"full": full, "event": event, third: solvers[third]}
            thumbs = {name: cv2.resize(image, (WIDTH//2, HEIGHT//2), interpolation=cv2.INTER_AREA)
                      for name, image in shown.items()}
            self.previews[view] = rank, tick/self.hz, metrics, thumbs

    def finish(self):
        if not self.rows:
            raise ValueError("No camera samples to grade")
        self.out.mkdir(parents=True, exist_ok=True)
        total = _pool(self.rows)
        views = {view: _pool([r for r in self.rows if r["view"] == view])
                 for view in self.previews}
        report = dict(samples=len(self.samples), width=WIDTH, height=HEIGHT, hz=self.hz,
                      rgb_threshold_db=THRESHOLD, total=total, views=views,
                      passed=all(total[key]["pass_rgb"] for key in ("event", "regional")),
                      preview_ticks={view: item[0][-1] for view, item in self.previews.items()},
                      interpretation=f"Each event and regional sample must exceed {THRESHOLD:g} dB against "
                      "the full run. inf means exact RGB8. Pooled PSNR uses summed squared "
                      "channel errors. The suppressed impulse control is excluded from the gate.")
        write_csv(self.out/"frames.csv", self.rows)
        (self.out/"scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        _sheet(self.out/"comparison.jpg", self.title, self.previews, report)
        return report
