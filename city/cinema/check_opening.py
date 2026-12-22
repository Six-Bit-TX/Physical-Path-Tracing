"""Check the colors at all 2,048 projected centers in the encoded 1080p opening."""
import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np


def centers(row):
    # Mirror the quarter turns in giant.cu. The initial camera is vertical.
    i, j = np.meshgrid(np.arange(-32, 32), np.arange(-16, 16))
    key = ((j + 16) * 64 + i + 32 + 23197).astype('u4')
    key ^= key >> 16
    key *= 0x7feb352d
    key ^= key >> 15
    key *= 0x846ca68b
    key ^= key >> 16
    rotation = key >> 30
    hero = (i == 0) & (j == 0)
    rotation[hero] = 0
    dy = float(row['ball_y']) + float(row['dt']) * float(row['speed']) + 320
    x = -84 + 3072 * i + ((rotation == 3).astype(int) - (rotation == 1)) * dy
    y = -320 + 3072 * j + ((rotation == 0).astype(int) - (rotation == 2)) * dy
    scale = float(row['focal']) / (float(row['z']) - 512.61)
    px = 959.5 + scale * (x - float(row['x']))
    py = 539.5 - scale * (y - float(row['y']))
    return np.rint(px).astype(int), np.rint(py).astype(int), hero


def check(image, row):
    px, py, hero = centers(row)
    if np.any((px < 4) | (px > 1915) | (py < 4) | (py > 1075)):
        raise ValueError('An opening ball is outside the frame')
    # Use only the inner disk. The closest two spheres have a small gap, so a
    # global connected-component count can merge their edges after encoding.
    delta = image[:, :, 2].astype('i2') - image[:, :, 0]
    votes = np.zeros_like(px)
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            if dx*dx + dy*dy <= 16:
                color = delta[py + dy, px + dx]
                votes += np.where(hero, -color, color) > 65
    if votes.min() < 6:
        raise ValueError(f'Missing expected paint at {np.sum(votes < 6)} projected centers')
    print(f'Opening paint confirmed at {votes.size} centers '
          f'({hero.sum()} orange and {(~hero).sum()} blue)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--log', type=Path, default=Path('build/cinema/giant.csv'))
    args = parser.parse_args()
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(args.video),
                                   '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'])
    with args.log.open() as stream:
        check(np.frombuffer(raw, dtype='u1').reshape(1080, 1920, 3), next(csv.DictReader(stream)))
