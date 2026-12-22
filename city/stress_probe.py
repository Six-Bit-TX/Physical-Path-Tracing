"""Small optical and timing probe. Skip most renders, never skip physics ticks.

This script is for development only. Reported runs use stress_run.py.
"""
from stress_run import BUILD, DATA, PACK, library, STEP, DRAW, SHAPE, camera, now
import sys, os, argparse
from pathlib import Path
import numpy as np
from PIL import Image
from stress_camera import start_y, pose


def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',type=Path,default=BUILD/'probe')
    ap.add_argument('--pack',type=Path,default=PACK)
    ap.add_argument('--ptx',type=Path,default=BUILD/'stress.ptx')
    ap.add_argument('--diameters',nargs='+',type=int,default=[16,1024,128])
    ap.add_argument('--speeds',nargs='+',type=int,default=[30])
    ap.add_argument('--stride',type=int,default=180)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    lib=library(BUILD/'stress_120.so')
    t=now()
    lib.load(os.fsencode(DATA),os.fsencode(args.pack),os.fsencode(args.ptx))
    print('Load',now()-t)
    print('diameter speed frame sim_ms render_ms',*DRAW)
    rgb,bare=np.empty((2,*SHAPE),np.uint8)
    stats,draw=np.empty(len(STEP)),np.empty(len(DRAW))
    for diameter in args.diameters:
        for speed in args.speeds:
            lib.reset(diameter,speed,0,start_y(diameter))
            with (args.output/f'{diameter}_{speed}.tsv').open('w') as out:
                print('frame',*STEP,*DRAW,sep='\t',file=out)
                for f in range(1800):
                    t=now()
                    lib.step(stats.ctypes.data)
                    step=now()-t
                    if f%args.stride not in (0,1,2) and f not in (60,61,62,120,121,122,1797,1798,1799): continue
                    cam=camera(pose(f,diameter,speed,stats[0]))
                    t=now()
                    lib.draw(cam.ctypes.data,0,rgb.ctypes.data,bare.ctypes.data,draw.ctypes.data)
                    print(diameter,speed,f,round(1000*step,2),round((now()-t)*1000,2),*np.round(draw,2))
                    print(f,*stats,*draw,sep='\t',file=out)
                    if f%3==0:
                        Image.fromarray(rgb).save(args.output/f'{diameter}_{speed}_{f}.jpg',quality=94)
                        Image.fromarray(bare).save(args.output/f'{diameter}_{speed}_{f}_bare.jpg',quality=90)
    lib.close_world()


if __name__ == '__main__':
    run()
