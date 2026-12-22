"""Reuse the exact wave benchmark with preallocated host output storage."""
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
import os
os.chdir(Path(__file__).resolve().parent)
sp.run(['sha256sum','-c','protocol.sha256'],check=True)
src=Path('../wave.cu').read_text()
header='Trial run(Spec s,Schedule mode){\n    Trial z;'
if src.count(header)!=1:raise ValueError('Unexpected timing harness')
src=src.replace(header,'''Trial run(Spec s,Schedule mode,Trial slot=Trial{}){
    Trial z;
    z.states = std::move(slot.states);
    z.frames = std::move(slot.frames);
    z.time = std::move(slot.time);
    z.time.clear();''')
src=src.split('int testGpu(')[0]+'\n#endif\n'
src+=Path('steady.cu').read_text()
with TemporaryDirectory() as tmp:
    f=Path(tmp)/'timed.cu'
    f.write_text(src)
    sp.run(['nvcc','-I..','-std=c++17','-O3','--fmad=false','-arch='+(sys.argv[1] if len(sys.argv)>1 else 'sm_120'),str(f),'-o','steady'],check=True)
