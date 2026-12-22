"""Side-by-side closure and visible-lanes-only intervention for MatrixCity.

Usage: python overhead_causal_movie.py results/overhead
The two source planes contain real simultaneous samples at 2 m per camera
pixel. The reference contour is a presentation overlay on the second plane.
"""
import argparse
from functools import lru_cache
from pathlib import Path
from subprocess import PIPE, Popen

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from overhead_movie import ACCENT, BG, MUTE, PALE, FRAMES, STEP, HZ, font


W, H = 2304, 1296
IW, IH = 363, 425
PW, PH = 816, 956
LEFT, RIGHT, TOP = 48, 888, 199
PANEL, PWIDTH = 1752, 504
AMBER = (255, 165, 85)
FAINT = (59, 79, 98)
BASE = (21, 35, 48)
SECOND = (175, 199, 219)
END = FRAMES*STEP/HZ


@lru_cache(maxsize=None)
def face(points, weight):
    if weight == "Mono":
        return ImageFont.truetype("DejaVuSansMono.ttf", points)
    return font(points, weight)


def text(draw, x, y, s, size=25, color=PALE, weight="Regular", anchor="lm"):
    draw.text((x, y), s, fill=color, font=face(size, weight), anchor=anchor)


def bgr(im):
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def layout(count):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    text(d, LEFT, 38, "PHYSICAL PATH TRACING     /     MATRIXCITY     /     WATERFRONT", 21, ACCENT, "SemiBold")
    text(d, LEFT, 96, "How far can offscreen pressure move a ball?", 54, PALE, "SemiBold")
    text(d, W-LEFT, 38, "SIMULATED TIME     /     4× PLAYBACK", 21, ACCENT, "SemiBold", "rm")
    for x, title, caption, color in (
        (LEFT, "Full simulation", "PPT matches every pixel", ACCENT),
        (RIGHT, "Local streets only", "Offscreen inputs removed", AMBER),
    ):
        d.ellipse((x, 159, x+14, 173), fill=color)
        text(d, x+31, 166, title, 31, PALE, "SemiBold")
        text(d, x+PW, 166, caption, 25, color, "Medium", "rm")
        d.rectangle((x-1, TOP-1, x+PW, TOP+PH), outline=FAINT)
    text(d, PANEL, 166, "Ball displacement", 31, PALE, "SemiBold")

    text(d, LEFT, 1199, f"{count:,} balls on the {count//2} streets crossing this view", 26, PALE, "Medium")
    text(d, LEFT, 1241, "The full network links 1,024 streets by synthetic pressure signals.", 24, MUTE)
    d.ellipse((RIGHT, 1190, RIGHT+20, 1210), outline=ACCENT, width=3)
    text(d, RIGHT+33, 1199, "Mint outlines mark displaced reference silhouettes.", 25, PALE, "Medium")
    text(d, RIGHT, 1241, "Static scenery muted   ·   One camera ray per 2 m pixel", 24, MUTE)
    text(d, W-LEFT, 1199, "726 × 850 m per view", 24, MUTE, "Medium", "rm")
    text(d, W-LEFT-135, 1241, "100 m", 24, PALE, "Medium", "rm")
    x0, x1 = W-LEFT-round(PW*50/IW), W-LEFT
    d.line((x0, 1241, x1, 1241), fill=PALE, width=3)
    for x in (x0, x1):
        d.line((x, 1234, x, 1248), fill=PALE, width=3)
    d.line((LEFT, H-6, W-LEFT, H-6), fill=FAINT, width=5)
    return bgr(img)


def side_panel(rows):
    img = Image.new("RGB", (PWIDTH, PH), BG)
    d = ImageDraw.Draw(img)
    text(d, 0, 21, "Distance from each full-simulation position", 24, MUTE)
    for x, color, title in ((0, AMBER, "MAXIMUM"), (274, ACCENT, "MEAN")):
        text(d, x, 93, title, 21, color, "SemiBold")
    # Fixed axes for the entire duration. All 2,560 measured samples enter
    # the history curves, although the video presents one in four frames.
    top = float(np.ceil(rows['ball_max_m'].max()/10)*10)
    if top <= 0:
        raise ValueError("No measurable effect from offscreen pressure")
    x0, x1, y0, y1 = 78, 484, 233, 490
    for value in (top, top/2, 0):
        y = round(y1-(y1-y0)*value/top)
        d.line((x0, y, x1, y), fill=FAINT, width=1)
        text(d, x0-11, y, f"{value:g} m", 20, MUTE, "Regular", "rm")
    for n in (0, 20, 40, 60, 80):
        x = round(x0+(x1-x0)*n/END)
        text(d, x, y1+28, f"{n} s", 20, MUTE, "Regular", "mm")
    x8 = round(x0+(x1-x0)*8/END)
    for y in range(y0, y1, 11):
        d.line((x8, y, x8, y+5), fill=SECOND, width=2)
    text(d, x8+9, y0-20, "8 s delay", 20, SECOND, "Medium")
    d.line((0, 571, PWIDTH, 571), fill=FAINT, width=2)
    text(d, 0, 620, "Pixels differing from full", 30, PALE, "SemiBold")
    text(d, 0, 664, f"Out of {IW*IH:,} rays at the current time", 24, MUTE)
    text(d, 0, 723, "Local streets only", 26, AMBER, "Medium")
    text(d, 0, 766, "PPT", 26, ACCENT, "Medium")
    d.rectangle((0, 814, PWIDTH-1, PH-1), fill=BASE)
    text(d, 22, 852, "WHY THEY SEPARATE", 20, SECOND, "SemiBold")
    text(d, 22, 895, "After 8 s, signals from other streets", 25)
    text(d, 22, 929, "can change the balls’ rolling drag.", 25)
    xx = x0+(x1-x0)*(rows['tick']/HZ)/END
    histories = []
    for col, color in (("ball_max_m",AMBER), ("ball_mean_m",ACCENT)):
        yy = y1-(y1-y0)*rows[col]/top
        histories.append((np.round(np.c_[xx,yy]).astype('i4'), color[::-1]))
    return img, histories


def panel(source, histories, row, stop):
    img = source.copy()
    d = ImageDraw.Draw(img)
    for x, name, color in ((0, 'ball_max_m', AMBER), (274, 'ball_mean_m', ACCENT)):
        text(d, x, 159, f"{row[name]:.2f}", 50, color, "Mono")
        text(d, x+round(face(50,"Mono").getlength(f"{row[name]:.2f}"))+7, 164, "m", 27, color, "Medium")
    for name, y, c in (('wrong_pixels',723,AMBER), ('ppt_errors',766,ACCENT)):
        text(d, PWIDTH-3, y, f"{int(row[name]):,}", 30, c, "Mono", "rm")
    result = bgr(img)
    for pts, color in histories:
        cv2.polylines(result, [pts[:stop]], False, color, 3, lineType=cv2.LINE_AA)
        cv2.circle(result, tuple(pts[stop-1]), 6, color, -1, cv2.LINE_AA)
    return result


def photograph(words):
    # The layer classification is used for the presentation grade only.
    raw = words.view('u1').reshape(IH,IW,4)
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    luma = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    graded = cv2.addWeighted(rgb,.42,luma,.29,0)
    cv2.add(graded,(14,8,4,0),dst=graded)
    graded[words == 0] = BG[::-1]
    cv2.copyTo(rgb, raw[:,:,3], graded)
    return cv2.resize(graded, (PW,PH), interpolation=cv2.INTER_LINEAR)


def contour(reference, local, dest):
    # Draw only on the exterior of the reference ball. Keep the actual
    # local ball pixels intact even for two almost-overlapping silhouettes.
    ref = cv2.resize(((reference>>24)==3).astype('u1'),(PW,PH),interpolation=cv2.INTER_NEAREST)
    here = cv2.resize(((local>>24)==3).astype('u1'),(PW,PH),interpolation=cv2.INTER_NEAREST)
    displaced = cv2.bitwise_and(ref, 1-here)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    ring = cv2.dilate(displaced, kernel)
    ring &= 1-ref
    ring &= 1-here
    dest[ring!=0] = ACCENT[::-1]


def load(root):
    rows = np.genfromtxt(root/'causal.csv', names=True, delimiter=',')
    if (len(rows)!=FRAMES*4 or not np.array_equal(rows['tick'],4*np.arange(1,len(rows)+1))
        or rows['ppt_errors'].any() or np.any(rows['ball_count'] != 98)
        or np.any(rows['wrong_pixels'][rows['tick']<=8*HZ])):
        raise ValueError("Incomplete or inconsistent intervention")
    frames = np.memmap(root/'causal.bin','<u4',mode='r')
    return rows, frames.reshape(FRAMES,2,IH,IW)


def render(root):
    cv2.setNumThreads(3)
    rows, frames = load(root)
    frame = layout(int(rows['ball_count'][0]))
    panel_bg, histories = side_panel(rows)
    cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24',
           '-s',f'{W}x{H}','-framerate','30','-i','-','-an','-c:v','libx264',
           '-pix_fmt','yuv420p','-preset','veryfast','-threads','8','-crf','16',
           '-maxrate','14M','-bufsize','14M','-g','120','-movflags','+faststart',
           str(root/'causal.mp4')]
    with Popen(cmd,stdin=PIPE) as encoder:
        for index, (ref, local) in enumerate(frames,1):
            row = rows[4*index-1]
            if np.count_nonzero((ref^local)&0xffffff) != row['wrong_pixels']:
                raise ValueError(f"Wrong-pixel count failed at frame {index}")
            clock = Image.new("RGB",(430,70),BG)
            text(ImageDraw.Draw(clock),429,35,f"{STEP*index/HZ:5.2f} s",47,PALE,"Mono","rm")
            frame[61:131,W-LEFT-430:W-LEFT] = bgr(clock)
            frame[TOP:TOP+PH,LEFT:LEFT+PW] = photograph(ref)
            right = frame[TOP:TOP+PH,RIGHT:RIGHT+PW]
            right[:] = photograph(local)
            contour(ref,local,right)
            frame[TOP:TOP+PH,PANEL:PANEL+PWIDTH] = panel(panel_bg,histories,row,4*index)
            length = round((W-2*LEFT)*index/FRAMES)
            cv2.line(frame,(LEFT,H-6),(LEFT+length,H-6),ACCENT[::-1],5)
            if index==FRAMES and not cv2.imwrite(str(root/'causal.jpg'),frame,[cv2.IMWRITE_JPEG_QUALITY,96]):
                raise OSError("Could not save poster")
            encoder.stdin.write(memoryview(frame))
            if index%160==0:
                print(f"Verified and encoded {index}/{FRAMES}",flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,nargs="?",default=Path("results/overhead"))
    render(parser.parse_args().output)
