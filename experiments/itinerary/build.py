"""Compile the original contact solvers and wave driver against one live root."""
import os, sys
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory

os.chdir(Path(__file__).resolve().parent)
sp.run(['sha256sum','-c','protocol.sha256'],check=True)
c=Path('../contact/contact.cu').read_text().split('void save(')[0]+'\n#endif\n'
c=c.replace('R,coupling,view,seed,delay;','R,coupling,view,seed,delay,root;')
cam=c[c.index('HD int camera('):c.index('HD Box observed(')]
c=c.replace(cam,'HD int camera(int,Spec s){return s.root;}\n')
# The only physical kernel difference for D is this active-interval predicate.
d=c[c.index('__global__ void forward('):c.index('__global__ void ask(')]
d=d.replace('void forward(', 'void known(').replace('Mode m){','Mode m,const int* until){')
d=d.replace('if(i>=cols*s.rows)return;', 'if(i>=cols*s.rows||r>until[i/s.rows])return;')
w=Path('../wave/wave.cu').read_text()
w=w[w.index('struct Prefixes'):w.index('Trial run(')]+'\n#endif\n'
with TemporaryDirectory() as tmp:
    path=Path(tmp)/'combined.cu'
    path.write_text(c+'\n'+w+'\n'+d+'\n'+Path('itinerary.cu').read_text())
    sp.run(['nvcc','-std=c++17','-O3','--fmad=false','-arch='+(sys.argv[1] if len(sys.argv)>1 else 'sm_120'),str(path),'-o','itinerary'],check=True)
