"""Make the two-camera intervention clip from matched raw RGB8 frames.

The film is an excerpt of the 128-ball, 1024-district experiment. Each
sample uses the same camera transform at the same simulated instant on both
sides. The 30 Hz simulation output is sampled every 40 physics ticks. The
only inserted frames repeat a measured frame for the labeled impact hold.
"""
from functools import lru_cache
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

START, CONTACT, END = 2160, 4176, 7560
W, H, FPS = 1920, 808, 10
TEXT, MUTED, AQUA, GOLD = "#f1f6fc", "#b6c6d7", "#63e4cf", "#ffc37f"


@lru_cache(None)
def font(size, weight="Regular"):
    try:
        return ImageFont.truetype(f"/usr/share/fonts/opentype/inter/Inter-{weight}.otf", size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if weight=="Bold" else "DejaVuSans.ttf",size)


def caption(tick):
    if tick < 2960:
        return "Offscreen, 127 collisions have passed an impulse to the blue ball."
    if tick < 3800:
        return "The blue ball approaches from the far end of the street."
    if tick < CONTACT:
        return "The two balls are closing in. Both cameras show the same stretch of road."
    if tick == CONTACT:
        return "Impact reverses the orange ball. Without the offscreen impulse, it rolls straight through."
    if tick < 5240:
        return "The camera follows the orange ball on the left. The control uses exactly the same camera."
    if tick < 6280:
        return "The orange ball rebounds at the street boundary and heads back toward the impact site."
    return "The return trip reveals the damage left by the earlier pass."


def frame(tick, view, event, control):
    canvas = Image.new("RGB", (W,H), "#0d1925")
    pen = ImageDraw.Draw(canvas)
    pen.text((32,45), "MatrixCity    /    Offscreen collision chains",font=font(37,"Bold"),
             fill=TEXT,anchor="lm")
    angle = "Follow camera" if view=="follow" else "Fixed camera"
    speed = "Impact hold" if tick==CONTACT else "3.33× speed"
    pen.text((W-32,45), f"{angle}     /     {speed}     /     {tick/120:05.2f} s",
             font=font(27,"Medium"),fill=GOLD if tick==CONTACT else MUTED,anchor="rm")
    pen.line((32,88,W-32,88),fill="#354553",width=2)
    for x,color,heading,img in (
        (32,AQUA,"Event PPT    /    Both chains active",event),
        (960+16,GOLD,"Control    /    Blue ball’s rear impulse removed",control)
    ):
        if img.shape!=(720,1280,3) or img.dtype!=np.uint8:
            raise ValueError("Expected 1280 × 720 RGB8")
        pen.text((x,121),heading,font=font(29,"Bold"),fill=color,anchor="lm")
        canvas.paste(Image.fromarray(cv2.resize(img,(912,513),interpolation=cv2.INTER_AREA)),(x,155))
    pen.text((32,717),caption(tick),font=font(30,"Medium"),fill=TEXT,anchor="lm")
    def x_at(t):
        return round(32 + (W-64)*(t-START)/(END-START))
    pen.line((32,771,W-32,771),fill="#314655",width=6)
    pen.line((32,771,x_at(tick),771),fill=AQUA,width=6)
    pen.line((x_at(CONTACT),760,x_at(CONTACT),782),fill=GOLD,width=4)
    x=x_at(tick)
    pen.ellipse((x-7,764,x+7,778),fill=TEXT)
    return canvas


class Movie:
    """Supply sorted samples for both angles. Frame encoding is outside timing."""

    def __init__(self, out):
        self.path=Path(out)/"comparison.mp4"
        self.proc=None
        self.last=0
        self.held=False

    def add(self, tick, view, event, control):
        if not START <= tick <= END:
            return
        angle="junction" if 3320<=tick<4660 else "follow"
        if angle!=view:
            return
        if tick <= self.last:
            raise ValueError("Out-of-order sample")
        self.last=tick
        if self.proc is None:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            self.proc=subprocess.Popen([
                "ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                "-s",f"{W}x{H}","-r",str(FPS),"-i","-","-an","-c:v","libx264",
                "-threads","4","-preset","veryfast","-crf","16","-pix_fmt","yuv420p",
                "-movflags","+faststart",str(self.path)
            ],stdin=subprocess.PIPE)
        buf=frame(tick,view,event,control).tobytes()
        self.held |= tick==CONTACT
        for _ in range(25 if tick==CONTACT else 1):
            self.proc.stdin.write(buf)

    def finish(self):
        if not self.proc:
            raise ValueError("No matched RGB samples for the clip")
        self.proc.stdin.close()
        if self.proc.wait():
            raise RuntimeError("Could not encode comparison clip")
        if not self.held:
            raise ValueError(f"Missing impact sample at tick {CONTACT}")
        return self.path
