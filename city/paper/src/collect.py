"""Refresh the portable input set from local MatrixCity archives (optional)."""
from pathlib import Path
import csv, json, shutil, subprocess

here=Path(__file__).resolve().parents[1]
src=here.parent
dest=here/'inputs'
dest.mkdir(exist_ok=True)
def copy(name, out=None):
    target=dest/(out or Path(name).name)
    shutil.copyfile(src/name,target)
def frames(movie, filt, name):
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(src/movie),
                    '-vf',filt,'-fps_mode','vfr',str(dest/name)],check=True)
copy('results/stress/64_30/ppt_360.png')
copy('results/stress/64_30/scores.json','stress.json')
for name in ['ppt','frames']:
    with (src/f'results/stress/64_30/{name}.csv').open() as f:
        rows=list(csv.DictReader(f))
    out=rows if name=='ppt' else [rows[360]]
    with (dest/f'stress_{name}.csv').open('w') as f:
        writer=csv.DictWriter(f,out[0].keys()); writer.writeheader(); writer.writerows(out)
for key in ['hit','late']:
    for name in ['ppt','scores','inputs']:
        copy(f'results/crossing/{key}/{name}.json',f'{key}_{name}.json')
copy('results/crossing/hit/ppt.csv','crossing.csv')
copy('results/overhead/city.jpg')
# The two planes were enlarged and the reference outlines added in the original film.
frames('results/overhead/causal.mp4',
       "select='eq(n,639)',format=yuv444p,crop=1656:956:48:199",'pressure_%d.png')
for name in ['full','coarse','difference']:
    copy(f'results/overhead/inspector/{name}_10240.png')
for name in ['roads.json','cameras.json','causal.csv','summary.json','audit.csv','queues.json',
             'predict.json','predict_reveal.txt']:
    copy('reports/overhead/'+name)
for row in json.loads((dest/'queues.json').read_text()):
    for fn in ["queues_{}.csv","check_{}.txt"]:
        copy('reports/overhead/'+fn.format(row['name']))
copy('reports/events/measurements.csv')
copy('results/overhead/predict_reveal.csv')
copy('reports/events/visual/live.json')

# Unlabelled scopes from the full reference movie. The planned solver
# matches the full crop before encoding at each camera observation.
frames('results/overhead/overhead.mp4',
       "select='eq(n,0)+eq(n,319)+eq(n,639)',crop=1452:1700:1564:142,scale=580:-2",'view_%d.png')
