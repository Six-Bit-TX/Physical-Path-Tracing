"""Generate a fresh translation unit without modifying the original benchmark."""
import argparse, os, subprocess, tempfile, sys
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
p=argparse.ArgumentParser()
p.add_argument('--check',action='store_true')
p.add_argument('--gpu',action='store_true')
p.add_argument('--compile-only',action='store_true')
a=p.parse_args()
text=Path('../contact/contact.cu').read_text().split('int main(int argc,char** argv)')[0]
def once(old,new):
    global text
    assert text.count(old)==1,old
    text=text.replace(old,new)
once('view,seed,delay;};','view,seed,delay,which;};\nHD Spec command(Spec s,int i){if(i!=s.which)s.delay=0;return s;}')
once('evolve(q,r,s,bit,m==LOCKED)','evolve(q,r,command(s,i),bit,m==LOCKED)')
once('evolve(temp,e,s,bit)','evolve(temp,e,command(s,i),bit)')
one=text.index('HD unsigned pixel')
two=text.index('#ifndef CPU_ONLY',one)
project=text[one:two].replace('pixel(', 'all_disks(').replace('(chase?1:4)','4')
text=text[:two]+project+text[two:]
once('HD Spec command(', 'HD int isolated_bit(Spec s,int i,int e,int bit){return s.which==-2 && i==0 && e==8 && bit>=0?0:bit;}\nHD Spec command(')
once('command(s,i),bit,m==LOCKED','command(s,i),isolated_bit(s,i,r,bit),m==LOCKED')
once('command(s,i),bit);','command(s,i),isolated_bit(s,i,e,bit));')
once('retry,reads,depth;', 'retry,reads,depth,remote;')
once('if(m==DEMAND)++ctr.retry;', 'if(m==DEMAND)++ctr.retry; if(i==0&&src==s.rows&&e==8&&missing)++ctr.remote;')
once('z.c.updates+=d.updates;', 'z.c.updates+=d.updates;z.c.remote+=d.remote;')
with tempfile.TemporaryDirectory() as d:
    src=Path(d)/'control.cu'
    src.write_text(text+Path('driver.inc').read_text().replace('#include "read.inc"',Path('read.inc').read_text()))
    exe=Path(d)/'control'
    opts=(['nvcc','-arch='+os.getenv('ARCH','sm_120'),'--fmad=false'] if a.gpu else
          ['g++','-x','c++','-DCPU_ONLY','-ffp-contract=off'])
    subprocess.run([*opts,'-O3','-std=c++17',src,'-o',exe],check=True)
    if a.compile_only:sys.exit()
    data=Path(d)/'out'
    data.mkdir()
    # Use the original RGB data via a read-only path relative to this script.
    (Path(d)/'contact').symlink_to(Path('../contact').resolve(),target_is_directory=True)
    table=subprocess.check_output([exe],text=True,cwd=data)
    for filename in ('read.csv','pair.rgb'):
        b=(data/filename).read_bytes()
        if a.check:
            if Path(filename).read_bytes()!=b:raise ValueError(filename+' differs')
        elif a.gpu:Path(filename).write_bytes(b)
    if a.check and Path('results.csv').read_text()!=table:raise ValueError('table differs')
    print(table,end='')
