"""Offline validation of the registered continuous-dispatch sensitivity analysis."""
from pathlib import Path
from statistics import median
import csv, runpy, sys
root=Path(__file__).resolve().parent
common=runpy.run_path(str(root.parent/'analyze.py'))
require=common['require']
read=common['read']
commits=common['commits']

def hashes(path):
    import hashlib
    for line in path.read_text().splitlines():
        expected,rel=line.split(maxsplit=1)
        require(hashlib.sha256((root/rel).read_bytes()).hexdigest()==expected,'bad hash for '+rel)

def analyze(folder):
    hashes(root/'protocol.sha256')
    hashes(folder/'source.sha256')
    rows=[]
    for n in range(6):
        data=read(folder/f'case{n}.csv')
        trace=read(folder/f'case{n}_frames.csv')
        require(len(data)==40 and len(trace)==40*640,'incomplete timing files')
        require(len(set((r['warm_ms'],r['warm_runs'],r['batch_wall_ms']) for r in data))==1,'inconsistent batch')
        require(float(data[0]['warm_ms'])>=1500 and int(data[0]['warm_runs'])%2==0,'bad warmup')
        require(float(data[0]['batch_wall_ms'])>sum(float(x['total_ms']) for x in data),'bad batch time')
        for i,r in enumerate(data):
            m='F' if (i//2+i)%2==0 else 'W'
            require(r['schedule']==m and int(r['pair'])==i//2 and int(r['order'])==i%2,'bad pair order')
            require([int(r[k]) for k in ('case','view','coupling','seed')]==[n,n//3,n%3,7919 if n//3 else 17],'unexpected experiment')
            require(int(r['commits'])==commits(n//3,n%3,m),'wrong work')
            require(int(r['state_errors'])==int(r['pixel_errors'])==0,'incorrect observations')
            frames=trace[i*640:(i+1)*640]
            require(all(int(x['case'])==n and x['schedule']==m and int(x['pair'])==i//2 and int(x['epoch'])==j+1 for j,x in enumerate(frames)),'bad exposure')
            times=[float(x['wall_ms']) for x in frames]
            require(min(times)>0 and float(r['total_ms'])>=sum(times)+float(r['setup_ms'])-0.0001,'bad clock')
            stats={'late':sum(x>1000/30 for x in times),'cut_ms':times[480],'return_ms':times[560],'worst_ms':max(times)}
            for p in [50,95,99]:stats[f'p{p}_ms']=sorted(times)[(640*p+99)//100-1]
            for k,v in stats.items():require(float(r[k])==v,'latency reporting '+k)
        def vals(m,k):return [float(x[k]) for x in data if x['schedule']==m]
        ratio=[a/b for a,b in zip(vals('F','total_ms'),vals('W','total_ms'))]
        out={'case':n,'view':n//3,'coupling':n%3,'warm_ms':float(data[0]['warm_ms']),'warm_runs':int(data[0]['warm_runs'])}
        for m in 'FW':
            for k in ['total_ms','physics_ms','p99_ms','cut_ms','return_ms']:
                out[m+'_'+k]=round(median(vals(m,k)),6)
            out[m+'_worst_ms']=max(vals(m,'worst_ms'))
            out[m+'_late']=int(sum(vals(m,'late')))
        out.update(F_over_W=round(median(ratio),6),min_ratio=round(min(ratio),6),max_ratio=round(max(ratio),6),
                   FW=round(median(ratio[::2]),6),WF=round(median(ratio[1::2]),6),wins=sum(x>1 for x in ratio))
        rows.append(out)
    return rows

if __name__=='__main__':
    target=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
    summary=analyze(target)
    output=target/'summary.csv'
    if not output.exists():
        with output.open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,list(summary[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(summary)
    require(read(output)==[{k:str(v) for k,v in row.items()} for row in summary],'stored summary differs')
    print('Checked 240 runs with 153,600 exposures. No logged state or pixel errors.')
    print('Case       F ms     W ms     F/W [min, max]         FW    WF    wins    cut ms      worst ms')
    for row in summary:
        print('{case}        {F_total_ms:6.2f}   {W_total_ms:6.2f}    {F_over_W:.3f} [{min_ratio:.3f}, {max_ratio:.3f}]    {FW:.3f} {WF:.3f}  {wins:2}/20   {W_cut_ms:6.3f}      {W_worst_ms:6.3f}'.format(**row))
