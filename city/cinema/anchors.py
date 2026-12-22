"""Average the original full30 colors onto one-metre anchors in stress CSR order."""
import os
from pathlib import Path
from time import monotonic
import numpy as np
from numba import njit, prange, get_num_threads, set_num_threads

@njit(parallel=True)
def average(first, ids, pixels, lut, dst):
    bad = 0
    for i in prange(len(dst)):
        lo, hi = first[i], first[i+1]
        if hi <= lo or hi > len(ids):
            bad += 1
            continue
        r = g = b = 0.
        for j in range(lo,hi):
            k = ids[j]
            if k >= len(pixels):
                bad += 1
                continue
            r += lut[pixels[k,0]]
            g += lut[pixels[k,1]]
            b += lut[pixels[k,2]]
        scale = 255. / (hi-lo)
        dst[i,0] = min(255,max(0,int(r*scale+.5)))
        dst[i,1] = min(255,max(0,int(g*scale+.5)))
        dst[i,2] = min(255,max(0,int(b*scale+.5)))
        dst[i,3] = 1
    return bad

def main():
    start = monotonic()
    source = Path(os.getenv('MATRIX_FULL30','data/full30'))
    index = Path('data/stress')
    out = Path('build/cinema/anchor.rgba')
    set_num_threads(min(get_num_threads(),12))
    print('Reading full30 RGB',flush=True)
    rgb = np.fromfile(source/'rgb.f16','<u2').reshape(-1,4)
    first = np.memmap(index/'first.bin','<u4',mode='r')
    ids = np.memmap(index/'ids.bin','<u4',mode='r')
    assert len(first)==112428922 and first[0]==0
    assert first[-1]==len(ids)==len(rgb)==1440672488
    lut = np.arange(65536,dtype='u2').view('f2').astype('f8')
    dst = np.empty((len(first)-1,4),dtype='u1')
    print('Computing colors',monotonic()-start,flush=True)
    if average(first,ids,rgb,lut,dst):
        raise ValueError('Invalid CSR offsets or original site IDs')
    for a in np.linspace(0,len(dst)-1,1024,dtype='i8'):
        vals = rgb[ids[first[a]:first[a+1]],:3].view('f2').astype('f8')
        assert np.array_equal(dst[a,:3],np.clip(255*vals.mean(axis=0)+.5,0,255).astype('u1'))
    assert np.all(dst[:,3]==1)
    out.parent.mkdir(parents=True,exist_ok=True)
    dst.tofile(out)
    assert out.stat().st_size==449715684
    print(out,out.stat().st_size,monotonic()-start)

if __name__=='__main__':
    main()
