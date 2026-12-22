"""Audit all six cases and compute paired statistics from the raw host timings."""
from pathlib import Path
import csv
from collections import defaultdict
import hashlib
from statistics import median
import sys

def require(ok, message):
    if not ok:
        raise ValueError(message)

def check_hashes(path):
    for line in path.read_text().splitlines():
        digest,rel = line.split(maxsplit=1)
        source = Path(__file__).resolve().parent / rel
        require(hashlib.sha256(source.read_bytes()).hexdigest()==digest, str(source))

def commits(view,c,mode):
    # Independent posterior enumeration over every district and pose.
    if mode=='F' or (mode=='L' and view): return 1024*640*64
    if not c: return (640 + (560 if view else 0))*64
    step=1 if mode=='W' else 2
    return 64*sum(max(0,640-step*j,560-step*((j-512)%1024) if view else 0) for j in range(1024))

def read(path):
    with path.open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

def analyze(folder):
    check_hashes(Path(__file__).resolve().parent/'protocol.sha256')
    check_hashes(folder/'source.sha256')
    summary=[]
    for case in range(6):
        view=case//3
        c=case%3
        data = read(folder/f'case{case}.csv')
        require(len(data)==30,'30 timed trials per case')
        frames=defaultdict(list)
        for t in read(folder/f'case{case}_frames.csv'):
            key=(int(t['rep']),t['schedule'])
            require(int(t['case'])==case and int(t['epoch'])==len(frames[key])+1,'raw frame order')
            frames[key].append(float(t['wall_ms']))
        require(len(frames)==30,'unexpected latency traces')
        methods=defaultdict(list)
        for j,row in enumerate(data):
            m=row['schedule']
            rep=int(row['rep'])
            require(m in ['F','L','W'] and rep==j//3==len(methods[m]) and int(row['order'])==j%3,'pair order')
            require([int(row[k]) for k in ['case','view','seed','coupling']]==[case,view,7919 if view else 17,c],'wrong configuration')
            require(int(row['commits'])==commits(view,c,m),'unexpected epoch counts')
            require(int(row['state_errors'])==int(row['pixel_errors'])==0,'observations differ')
            times=frames[rep,m]
            require(len(times)==640 and all(t>0 for t in times),'missing frames')
            expected={'cut_ms':times[480],'return_ms':times[560],'late':sum(t>1000/30 for t in times),'worst_ms':max(times)}
            for p in [50,95,99]:
                expected[f'p{p}_ms']=sorted(times)[(p*640+99)//100-1]
            for k,x in expected.items():
                require(float(row[k])==x, k+' latency')
            require(float(row['total_ms'])+0.0001 >= sum(times)+float(row['setup_ms']),'clock inconsistency')
            methods[m].append(row)
        for m in 'FLW':
            seq=methods[m]
            totals=[float(t['total_ms']) for t in seq]
            ratios=[a/float(b['total_ms']) for a,b in zip(totals,methods['W'])]
            row={'view':view,'coupling':c,'mode':m,'commits':commits(view,c,m)}
            for k in ['total_ms','setup_ms','physics_ms','render_ms','p50_ms','p95_ms','p99_ms','worst_ms','cut_ms','return_ms','device_bytes']:
                row[k]=round(median([float(x[k]) for x in seq]),6)
            row.update(worst_ever_ms=max(float(x['worst_ms']) for x in seq),misses=sum(int(x['late']) for x in seq),
                       paired_time_over_wave=round(median(ratios),6),min_ratio=round(min(ratios),6),max_ratio=round(max(ratios),6),wave_wins=sum(x>1 for x in ratios))
            summary.append(row)
    return summary

if __name__=='__main__':
    target=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
    summary=analyze(target)
    destination=target/'summary.csv'
    if not destination.exists():
        with destination.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,list(summary[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(summary)
    require(read(destination)==[{k:str(v) for k,v in row.items()} for row in summary],'derived summary mismatch')
    print('No state or pixel discrepancies in the 180 reported runs. All 115,200 frame latencies checked.')
    print('view c mode    epochs   total ms  p99 ms   worst ms  paired time/W [min, max]  W wins')
    for row in summary:
        print('{view}    {coupling}   {mode}  {commits:9} {total_ms:8.2f}  {p99_ms:6.3f}  {worst_ever_ms:8.3f}  {paired_time_over_wave:.3f} [{min_ratio:.3f}, {max_ratio:.3f}]  {wave_wins}/10'.format(**row))
