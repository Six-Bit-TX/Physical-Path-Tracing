"""Summarize and validate the retained paired trials. Python 3.10+ standard library."""
import csv, math, sys, statistics as stats, json
from pathlib import Path
from collections import defaultdict
def check(ok, why):
    if not ok: raise ValueError(why)
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def db(sse,n):
    return None if n==0 else ('exact' if sse==0 else round(10*math.log10(255*255*n/sse),5))
def main(folder,partial=False):
    trials=list(sorted(folder.glob('n*.trials')))
    if not partial:check(len(trials)==32,f'{len(trials)} of 32 cases')
    result=[];shots=[]
    for path in trials:
        groups=defaultdict(list)
        for row in read(path): groups[row['mode']].append(row)
        R=int(row['epochs']);N=int(row['n']);view=int(row['view']);c=int(row['coupling'])
        meta={k:int(row[k]) for k in ['n','rows','epochs','coupling','view','seed','delay']}
        full=groups['full']
        for key in ('full','active','region','last','prefix','demand','mute'):
            vals=groups[key]
            check(len(vals)==(1 if R==12 or key=='mute' else 5),f'{path} {key}')
            if key!='mute':
                check(all(int(t['wrong_states'])==0 and int(t['wrong_pixels'])==0 for t in vals), f'{path} {key} failed')
            for field in ('updates','retries','depth','wrong_states','wrong_pixels'):
                check(len(set(t[field] for t in vals))==1,'unstable '+field)
            tt=[float(t['total_ms']) for t in vals]
            ratios=[float(b['total_ms'])/t for t,b in zip(tt,full)]
            details={k:stats.median(float(v[k]) for v in vals) for k in ['total_ms','setup_ms','physics_ms','render_ms','p50','p95','p99','max','miss','bytes','rss_kib','updates','retries','requests','depth','wrong_states','wrong_pixels']}
            if key=='last' and not view:
                expected=sum(min(N,1+(R-e)//2) if c else 1 for e in range(1,R+1))*64
                check(expected==details['updates'],'last-use shape')
            result.append({**meta,'mode':key,**details,'ratio':stats.median(ratios),'min_ratio':min(ratios),'max_ratio':max(ratios),'worst':max(float(t['max']) for t in vals)})
        if R==12:
            first=str(path.with_suffix(''))
            traces=read(Path(first+'_full.csv'))
            D=meta['delay']
            check(int(traces[-1]['release'])==24+D,'release')
            check(int(traces[6]['fb'])==(56 if D==0 else 0),'fragment to B')
            check(int(traces[6]['ba'])==(96 if D==0 else 0),'B to A')
            # The lossless frames are small. The source is an exact readback, not video.
            raw=lambda k:Path(first+'_'+k+'.rgb').read_bytes()
            base=raw('full'); neg=raw('locked'); candidate=raw('demand')
            stride=320*180*3;check(len(base)==12*stride and base==candidate,'raw mismatch')
            for shot,start,end in [('chase',0,4),('junction',4,7),('return',7,12)]:
                ref=base[start*stride:end*stride]
                for mode,b in [('demand',candidate[start*stride:end*stride]),('locked',neg[start*stride:end*stride]),('frozen',ref[:stride]*(end-start))]:
                    err=changed=damage=nm=nd=0
                    for j in range(0,len(ref),3):
                        a=ref[j:j+3];b3=b[j:j+3]
                        e=sum((u-v)**2 for u,v in zip(a,b3));err+=e
                        if a!=neg[start*stride+j:start*stride+j+3]: changed+=e;nm+=3
                        if a in (b'\x0a\x10\x18',b'\xe6\x4e\x25'):damage+=e;nd+=3
                    shots.append(dict(delay=D,shot=shot,mode=mode,psnr=db(err,len(ref)),changed=db(changed,nm),damage=db(damage,nd),changed_pixels=nm//3,damage_pixels=nd//3))
    for key,data in [('summary',result),('shots',shots)]:
        if data:
            with (folder/(key+'.csv')).open('w') as f:
                w=csv.DictWriter(f,list(data[0].keys()));w.writeheader();w.writerows(data)
    print(len(trials),'validated cases,',len(shots),'shot and control checks')
    for r in result:
        if r['n']==1024 and r['epochs']==640 and r['view']==0 and r['seed']==17:
            print('%d %-7s %9d epochs %7d retries %8.2f ms %.3fx (%.3f to %.3f)'%(r['coupling'],r['mode'],r['updates'],r['retries'],r['total_ms'],r['ratio'],r['min_ratio'],r['max_ratio']))
if __name__=='__main__':main(Path(sys.argv[1] if len(sys.argv)>1 else 'results'),'--partial' in sys.argv)
