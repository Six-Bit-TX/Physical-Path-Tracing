"""Compare pre-timing predictions against measured work and summarize all trials."""
import csv
import hashlib
import sys
from pathlib import Path
from statistics import median

here=Path(__file__).resolve().parent

def require(ok,why):
    if not ok:raise ValueError(why)

def verify(path):
    for line in path.read_text().splitlines():
        digest,rel=line.split(maxsplit=1)
        require(hashlib.sha256((here/rel).read_bytes()).hexdigest()==digest,rel)

def read(path):
    with path.open() as stream:return list(csv.DictReader(stream))

def summary(rows,path):
    if not path.exists():
        with path.open('w') as stream:
            out=csv.DictWriter(stream,list(rows[0]),lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
    require(read(path)==[{k:str(v) for k,v in row.items()} for row in rows],path.name)

def main(folder):
    verify(here/'protocol.sha256')
    verify(folder/'source.sha256')
    predicted=read(here/'predicted.csv')
    measured=read(folder/'observed.csv')
    epochs=[int(x['first_epoch']) for x in read(here/'route.csv')]
    require(len(predicted)==len(measured)==640,'length')
    for p,m in zip(predicted,measured):
        require(all(p[k]==m[k] for k in ['epoch','root','first_virtual','dispatches','W_total','Q_total']),'audit mismatch at '+p['epoch'])
    last=predicted[-1]
    expected={m:int(last[('Q' if m=='D' else m)+'_total']) for m in 'FDWQ'}
    trials=read(folder/'trials.csv')
    frames=read(folder/'frames.csv')
    require(len(trials)==40 and len(frames)==25600,'trial counts')
    rows={m:[] for m in 'FDWQ'}
    traces={m:[] for m in 'FDWQ'}
    for i,t in enumerate(trials):
        m=t['mode']
        require(int(t['rep'])==i//4==len(rows[m]) and int(t['rank'])==i%4,'ordering')
        require(int(t['updates'])==expected[m],'unexpected updates')
        require(int(t['launches'])==(int(last['W_launches']) if m=='W' else 640),'launch counts')
        require(int(t['state_errors'])==int(t['pixel_errors'])==0,'grade failed')
        seq=frames[i*640:(i+1)*640]
        for p,f in zip(predicted,seq):
            require(f['mode']==m and f['rep']==t['rep'] and f['epoch']==p['epoch'] and f['root']==p['root'],'frame identity')
            require(f['dispatches']==(p['dispatches'] if m=='W' else '1') and f['first_virtual']==(p['first_virtual'] if m=='W' else '0'),'dispatch sequence')
        ms=[float(x['wall_ms']) for x in seq]
        require(min(ms)>0 and sum(ms)+float(t['setup_ms'])<=float(t['total_ms'])+1e-4,'clock consistency')
        traces[m].append(ms)
        rows[m].append(t)
    print('All 640 predictions and 25,600 exposures passed. No recorded state or pixel mismatches.')
    sums=[]
    def q(x):return round(x,6)
    for m in rows:
        z=rows[m]
        ratios=[float(a['total_ms'])/float(b['total_ms']) for a,b in zip(z,rows['W'])]
        out=dict(mode=m,updates=expected[m],launches=int(z[0]['launches']))
        for k in ['total_ms','setup_ms','physics_ms','draw_ms','bytes']:
            out[k]=q(median(float(x[k]) for x in z))
        for p in (50,95,99):
            out[f'p{p}_ms']=q(median(sorted(x)[(640*p+99)//100-1] for x in traces[m]))
        out.update(max_ms=max(max(x) for x in traces[m]),misses=sum(t>1000/30 for x in traces[m] for t in x),
                   paired_over_W=q(median(ratios)),low=q(min(ratios)),high=q(max(ratios)),wins_W=sum(x>1 for x in ratios))
        sums.append(out)
        print(out)
    summary(sums,folder/'summary.csv')
    cuts=[]
    print('epoch root waves W updates, then F D W Q wall ms [range]')
    for e in epochs[1:]:
        p=predicted[e-1]
        row={k:p[k] for k in ['epoch','root','first_virtual','dispatches','W_delta','Q_delta']}
        msg=[p[k] for k in ['epoch','root','dispatches','W_delta']]
        for m in rows:
            x=[t[e-1] for t in traces[m]]
            row[m+'_ms']=q(median(x))
            row[m+'_min']=min(x)
            row[m+'_max']=max(x)
            msg.append(f'{median(x):.3f} [{min(x):.3f},{max(x):.3f}]')
        cuts.append(row)
        print(*msg)
    summary(cuts,folder/'cuts.csv')

if __name__=='__main__':
    main(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
