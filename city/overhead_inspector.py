"""Extract one fixed diagnostic window from paired overhead GPU snapshots.

A deliberately busy crop helps inspection, not measurement of aggregate quality.
Read the ten interleaved pairs as LE uint32, keeping RGB bytes unmodified.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


TICKS = (16, 256, 512, 768, 1024, 1280, 2048, 3072, 6144, 10240)
WIDTH, HEIGHT = 1024, 640
CW, CH = 480, 300
GAIN = 6


def bgr(words):
    """Packed 0xTTRRGGBB viewed as BGR, ignoring the optional layer tag TT."""
    return words.view('u1').reshape(*words.shape, 4)[..., :3]


def ball_pixels(words):
    if np.any(words >> 24):
        return (words >> 24) == 3
    # Untagged inputs only need a visual proxy to help choose a busy window.
    b, g, r = bgr(words).astype(np.int16).transpose(2, 0, 1)
    return ((r-b > 125) & (r-g > 55)) | ((b-r > 115) & (g-r > 95))


def select(pairs):
    def sums(values):
        a = cv2.integral(values.astype('f'), sdepth=cv2.CV_64F)
        return a[CH:, CW:] - a[:-CH, CW:] - a[CH:, :-CW] + a[:-CH, :-CW]

    # Weight all ticks equally, including the first frames with little debris.
    # 2/3 weight for the visibility of the error, 1/3 for ball coverage.
    scores = np.zeros((HEIGHT-CH+1, WIDTH-CW+1))
    for full, coarse in pairs:
        diff = cv2.absdiff(bgr(full), bgr(coarse))
        error = sums(np.minimum(diff.max(axis=2).astype('f')*GAIN, 255))
        objects = sums(ball_pixels(full))
        scores += 2*error/max(1, error.max()) + objects/max(1, objects.max())
    y, x = np.unravel_index(scores.argmax(), scores.shape)
    return int(x), int(y)


def generate(root, origin):
    samples = np.memmap(root/'inspect.bin', '<u4', mode='r')
    pairs = samples.reshape(len(TICKS), 2, HEIGHT, WIDTH)
    x, y = select(pairs)
    xy = dict(x=origin[0]+x, y=origin[1]+y)
    print('Inspector crop', xy, CW, CH)
    out = root/'inspector'
    out.mkdir(exist_ok=True)
    manifest = []
    for tick, pair in zip(TICKS, pairs):
        full, coarse = bgr(pair[:, y:y+CH, x:x+CW])
        error = cv2.absdiff(full, coarse)
        amplified = cv2.convertScaleAbs(error, alpha=GAIN)
        frame = dict(tick=tick, **xy, gain=GAIN)
        for key, pixels in [('full', full), ('coarse', coarse), ('difference', amplified)]:
            path = out / f'{key}_{tick}.png'
            if not cv2.imwrite(str(path), pixels, [cv2.IMWRITE_PNG_COMPRESSION, 5]):
                raise OSError(f'Could not write {path}')
            if not np.array_equal(cv2.imread(str(path)), pixels):
                raise ValueError(f'PNG round trip mismatch in {path}')
            frame[key] = path.relative_to(root).as_posix()
        print('tick', tick, 'changed pixels', np.count_nonzero(np.any(error, axis=2)))
        manifest.append(frame)
    (root/'inspector.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path('results/overhead'))
    parser.add_argument('--origin', type=int, nargs=2, default=(860, 428),
                        help='Top-left pixel of the GPU snapshots in the city camera')
    args = parser.parse_args()
    generate(args.root, args.origin)
