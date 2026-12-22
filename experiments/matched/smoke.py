"""Generate a small checkpoint-free road fixture and test the five CUDA schedules.

This uses the original camera and road placement. All actual geometry is
synthetic. Because the unchanged solver allocates its full bucket tables,
allow at least 12 GiB free GPU memory even on this small fixture.
"""
import csv
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory


def fixture(work):
    roads=json.loads(Path('roads.json').read_text())['roads']
    if len(roads)!=1024:
        raise ValueError('wrong road count')
    with (work/'fixed.bin').open('wb') as out:
        out.truncate(8*2904*3400)
    with (work/'roads.bin').open('wb') as layout,(work/'candidates.bin').open('wb') as output:
        for i,(x,y,flip) in enumerate(roads):
            layout.write(struct.pack('<iii',x,y,flip))
            for half in (0,1):
                for v in (7,17,27,37,47,57):
                    for u in (31,33):
                        w=128-v if half else v
                        a,b=(w,u) if flip else (u,w)
                        color=0x9bddef if half else 0xea7230
                        output.write(struct.pack('<fffII',x+a,y+b,3.,color,2*i+half))
    if (work/'candidates.bin').stat().st_size!=20*24576:
        raise ValueError('incorrect fixture size')


def main():
    binary=Path('work/match')
    if not binary.is_file():
        raise SystemExit('Run bash build.sh first.')
    with TemporaryDirectory(prefix='synthetic-',dir='work') as folder:
        root=Path(folder)
        fixture(root)
        subprocess.run(['flock','/tmp/ppt-paper-gpu.lock',str(binary),
                        str(root),str(root),'check','0','0','1'],check=True)
        with (root/'shore1024_check.csv').open() as f:
            rows=list(csv.DictReader(f))
        if [r['rule'] for r in rows]!=list('FRLHP'):
            raise RuntimeError('missing schedule')
        for row in rows:
            if (int(row['keys'])!=39494400 or int(row['states'])!=25088 or
                any(int(row[k]) for k in ('key_errors','rgb_errors','state_errors'))):
                raise RuntimeError('failed comparison')
        print('Synthetic 24,576-site geometry passed. This is a functional check only.')


if __name__=='__main__':
    main()
