"""Rebuild and score the experiment in a fresh directory. No cached reference poses required."""
from pathlib import Path
import argparse,os,shutil,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('CITY_DATA',ROOT/'data')).resolve()
SOURCE=Path(os.environ.get('FULL30','data/full30')).resolve()
def run(*cmd,cwd=ROOT):
    print('+',*cmd,flush=True)
    subprocess.run(list(map(str,cmd)),cwd=cwd,check=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('--diameter',type=int,choices=[4,2,8])
    ap.add_argument('--baseline-survey',action='store_true')
    ap.add_argument('--scratch',type=Path,default=Path('/dev/shm'))
    args=ap.parse_args()
    d=args.output.resolve()
    d.mkdir(exist_ok=True,parents=True)
    report=ROOT/'reports'
    if not args.baseline_survey:report=report/'refined'
    if d.is_relative_to(ROOT/'reports'):raise SystemExit('Choose an output outside the published measurements')
    sizes=[args.diameter] if args.diameter else [4,2,8]
    if any((d/str(k)).exists() for k in sizes):raise SystemExit('Choose a fresh output directory')
    if shutil.disk_usage(args.scratch).free<5*2**30:raise SystemExit('Need 5 GiB of scratch space')
    run('make','-j3','all','build/test_dynamics','build/test_candidates')
    if not (DATA/'meta.json').exists():
        run('build/inventory',SOURCE/'xyzr.f32',DATA)
    run('sha256sum','-c',ROOT/'reports/inventory.sha256',cwd=DATA)
    run('build/test_dynamics')
    for p in [report/'survey.json',DATA/'meta.json']:
        target=d/p.name
        if target.exists() and target.read_bytes()!=p.read_bytes():raise SystemExit('Inconsistent run configuration')
        shutil.copyfile(p,target)
    for k in sizes:
        run('build/test_candidates',DATA/'particles.bin',k)
        with tempfile.TemporaryDirectory(dir=args.scratch,prefix='city-benchmark-') as buf:
            for method in ['ppt','full']:
                run(sys.executable,'-Bu','bench.py',k,method,'--raw-dir',buf,'--output',d,'--survey',d/'survey.json')
            run(sys.executable,'-Bu','score.py','--dir',d/str(k),'--raw-dir',buf)
        run(sys.executable,'-B','verify.py',d,'--diameter',k)
if __name__=='__main__':main()
