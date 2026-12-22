"""CPU-only reconstruction of numerical claims from the accompanying raw log tables."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
TICKS, HZ, STEP, DELAY = 10240, 120, 4, 960
FRAME_BUDGET = 1000 / 30
SIZES = (1, 4, 16, 64, 256, 1024)


def require(ok, where):
    if not ok:
        raise ValueError(f"Inconsistent data at {where}")


def text(file):
    return gzip.decompress((ROOT / 'data' / (file + '.gz')).read_bytes()).decode()


def data(stem):
    return json.loads(text(stem + '.json'))


def rows(stem):
    return list(csv.DictReader(io.StringIO(text(stem + '.csv'))))


def group(table, *keys):
    out = defaultdict(list)
    for row in table:
        name = tuple(row[k] for k in keys)
        out[name[0] if len(keys) == 1 else name].append(row)
    return out


def sequence(records, field, n, step=1, start=0):
    require([float(r[field]) for r in records] == list(range(start, start+step*n, step)), field)


def psnr(error, pixels):
    require(error >= 0 and pixels > 0, "PSNR denominator")
    return math.inf if error == 0 else 10*math.log10(3*255**2*pixels/error)


def pct(values, q):
    a = sorted(values)
    i = (len(a)-1)*q/100
    j = int(i)
    return a[j] + (i-j)*(a[min(j+1, len(a)-1)]-a[j])


def interval(values):
    return f"{median(values):.3f} [{min(values):.3f}, {max(values):.3f}]"


def manifest():
    listed = (ROOT/'tables.sha256').read_text().splitlines()
    hashes = {line.split()[1]:line.split()[0] for line in listed}
    require(len(hashes) == len(listed) == 49, "table inventory")
    require(set(hashes) == {'data/'+p.name for p in (ROOT/'data').iterdir()}, "file inventory")
    for path, digest in hashes.items():
        require(hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, path)


def crossing():
    # Compute the first root of the approaching-contact quadratic for two flights.
    def impact(a,b):
        t0 = max(a['time'], b['time'])
        v = [a['v'+k]-b['v'+k] for k in 'xy']
        d = [a[k]+a['v'+k]*(t0-a['time'])-b[k]-b['v'+k]*(t0-b['time']) for k in 'xy']
        aa = sum(x*x for x in v)
        bb = sum(x*y for x,y in zip(d,v))
        cc = sum(x*x for x in d) - 5**2
        disc = bb*bb - aa*cc
        return t0+(-bb-math.sqrt(disc))/aa if disc >= 0 and bb < 0 else None

    print('Analytic crossing | seconds')
    for name, lag in [('hit',0),('late',6)]:
        launches = data(name+'_inputs')
        a,b,c = [launches[x] for x in 'ABC']
        bc = impact(b,c)
        require(abs(bc-10-lag)<1e-10 and impact(a,b) is None, name)
        ab = impact(a,dict(b,time=bc,y=b['y']+b['vy']*(bc-b['time']),vy=c['vy']))
        require(ab is None if lag else abs(ab-20.6)<1e-10, name)
        p,f = [data(name+'_'+k) for k in ('ppt','full')]
        for rec in (p, f):
            times = {r['event']:r['at'] for r in rec['trace']}
            require(abs(times['BC']-bc)<1e-10, "B-C time")
            require('AB' not in times if lag else abs(times['AB']-ab)<1e-10, "A-B time")
        query = p['trace'][0]['at']
        require(p['trace'][1]['resolved_at'] == query > bc, "query order")
        body = data(name+'_body_only')
        require(body[0]['with_c'] and not body[1]['with_c'], "body interventions")
        require(not any(e['event']=='AB' for e in body[1]['trace']), "no C")
        pq, fq, scores = [rows(name+'_'+s) for s in ['ppt','full','image']]
        for rec in (pq, fq, scores):
            sequence(rec, 'frame', 900)
        for x,y,s in zip(pq,fq,scores):
            require(all(abs(float(x[k])-float(y[k]))<1e-8 for k in ('x','y','broken','contact')), name)
            require(int(s['pixels'])==1280*720 and int(s['rgb_sse'])==0, name)
        broken = int(pq[-1]['broken'])
        require(broken == p['broken'] == (0 if lag else 2572), name)
        print(f"{name}: BC {bc:.2f}, query {query:.3f}, body only {body[0]['trace'][0]['at']:.3f}, "
              f"AB {round(ab,3) if ab else 'none'}, sites {broken}, 900 exact RGB8 frames")


def launches(verbose):
    meta = data('runs')
    all_rows = group(rows('shots'), 'run')
    controls = group(rows('controls'), 'run','solver')
    print('Per-sequence wall rate after setup | camera-matched 1280 x 720 RGB8')
    expected = {'refined/'+str(d) for d in (2,4,8)}
    for s,ds,vs in [('stress',(16,32,64,128,256,512,1024),(14,30,40)), ('challenge',(16,128,1024),(40,))]:
        expected |= {f'{s}/{d}_{v}' for d in ds for v in vs}
    require(set(all_rows)==set(meta)==expected, "launch grid")
    totals = defaultdict(list)
    shot_table = []
    for name, items in all_rows.items():
        spec = meta[name]
        series = name.split('/')[0]
        core = series=='refined'
        n = 300 if core else 1800
        hz = 960 if series=='challenge' else 120
        sequence(items, 'frame', n)
        records = {s:[float(r[s+'_ms']) for r in items] for s in ('ppt','full')}
        for s,t in records.items():
            m = spec[s]
            require((m['width'],m['height'],m['frames'])==(1280,720,n), name)
            require(abs(1/m['dt']-hz)<1e-6 and min(t)>0, name)
            require(abs(sum(t)/1000-m['seconds'])<.0001, name+' timers')
        require(spec['ppt']['poses_source']=='live' and spec['full']['poses_source']=='PPT poses', name)
        for r in items:
            require(float(r['ppt_broken'])==float(r['full_broken']), name)
            require(int(r['pixels'])==1280*720, name)
            require(int(r['ppt_changed_px'])==int(r['full_changed_px'])==int(r['damage_px']), name)
        byshot = group(items, 'shot')
        lengths = (90,90,60,60) if core else (360,720,360,360)
        require([r['shot'] for r in items] == [k for k,c in zip(('street','chase','elevated','return'),lengths) for _ in range(c)], name)
        scores = []
        for label, clip in byshot.items():
            pix, damage, err, err_d = [sum(int(r[key]) for r in clip) for key in ('pixels','damage_px','rgb_sse','damage_sse')]
            q, qd = psnr(err,pix), psnr(err_d,damage)
            require(q>25 and err_d==0, name)
            scores.append(q)
            t = [float(r['ppt_ms']) for r in clip]
            shot_table.append(f"{name},{label},{len(clip)},{pix},{damage},{err},{err_d},{q:.6f},{qd:.6f},"
                              f"{1000*len(t)/sum(t):.3f},{sum(v>FRAME_BUDGET for v in t)}")
        require(min(int(r['damage_px']) for r in byshot['return'])>0, name+' return')
        h = spec['hashes']
        require(h['full_bare.rgb']==h['ppt_bare.rgb'], name)
        require((h['full.rgb']==h['ppt.rgb']) == (min(scores)==math.inf), name)
        if core:
            require(min(scores)==math.inf,name)
        if name=='stress/64_30':
            require(sum(int(r['rgb_sse']) for r in items)==86 and int(items[360]['rgb_sse'])==0, name)
            require(all(int(r['rgb_sse'])==0 for r in byshot['return']), name)
        t = records['ppt']
        late = sum(v>FRAME_BUDGET for v in t)
        fps, ref = [n/spec[s]['seconds'] for s in ('ppt','full')]
        totals[series].append((fps,min(scores),late,max(t),sum(int(r['rgb_sse']) for r in items),spec['ppt']['peak_vram_bytes']/2**30))
        print(f"{name:20} PPT/full {fps:7.2f}/{ref:6.2f} fps, PPT p50/95/99/max ms "
              f"{median(t):.2f}/{sorted(t)[math.ceil(.95*n)-1]:.2f}/{pct(t,99):.2f}/{max(t):.2f}, late {late:3d}, "
              f"min RGB {min(scores):.3f} dB, zero damage SSE")
        for s,base in [('eager','full'),('shared','ppt')]:
            if s not in spec:
                continue
            control = controls[name,s]
            sequence(control, 'frame', n)
            elapsed = spec[s]['seconds']
            require(abs(sum(float(r['ms']) for r in control)/1000-elapsed)<.0001,name)
            for key,suffix in [('rgb',''),('bare','_bare')]:
                require(spec[s][key+'_sha256']==h[base+suffix+'.rgb'], name)
            print(f"  {s:10} {elapsed:.4f} s / PPT {spec['ppt']['seconds']:.4f} s = {elapsed/spec['ppt']['seconds']:.3f}x")
    for series, v in totals.items():
        fps, quality, late, worst, error, mem = zip(*v)
        print(f"{series:10} {len(v)} runs, fps {min(fps):.3f} to {max(fps):.3f}, "
              f"min shot {min(quality):.3f} dB, {sum(late)} late, worst {max(worst):.3f} ms, "
              f"RGB SSE {sum(error)}, sampled peak VRAM {min(mem):.2f} to {max(mem):.2f} GiB")
    if verbose:
        print('run,shot,frames,pixels,damage_px,rgb_sse,damage_sse,rgb_db,damage_db,ppt_fps,ppt_late')
        print(*shot_table,sep='\n')


def giant():
    states = group(rows('state'), 'run','solver')
    inventory = data('inventory')
    print('Inventory:',inventory)
    require(inventory['sites']==1440672488 and inventory['particles']==112428921,'inventory')
    for run in ['stress/64_30','stress/1024_40']:
        p,f = states[run,'ppt'],states[run,'full']
        sequence(p,'frame',1800)
        sequence(f,'frame',1800)
        require(all(all(float(a[k])==float(b[k]) for k in a if k not in ('run','solver')) for a,b in zip(p,f)), run)
        print(f"{run} 15 selected fields agree. Frame 360 broken/moving {p[360]['broken']}/{p[360]['moving']}, "
              f"final broken/sites {p[-1]['broken']}/{p[-1]['fragment_sites']}")
    probe, movie = rows('probe'), rows('film')
    sequence(probe,'frame',1800)
    sequence(movie,'frame',5400)
    require(all(int(r['tick'])==round((i+1)*4/3) for i,r in enumerate(movie)), "film ticks")
    names = {'angle':'spin_rad','sites':'fragment_sites'}
    for snap, sample, film in zip(p, probe, movie[2::3]):
        require(all(float(v)==float(snap[k]) for k,v in sample.items()), "probe")
        require(all(float(v)==float(snap[names.get(k,k)]) for k,v in film.items() if k not in ('tick','frame')), "film")
    print("Giant film: seven fields and probe: eleven fields agree at 1800 aligned times. One shared trajectory.")


def districts():
    bytrial = group(rows('districts'),'scenario','districts','solver')
    blocks = group(rows('blocks'),'run','solver')
    state = group(rows('district_state'),'run')
    print('Regional activation | median and range of five paired physics ratios, then interleaved total speedup')
    for scenario in ('independent','weak','strong'):
        for n in SIZES:
            tag = scenario+'_'+str(n)
            p,f = [sorted(bytrial[scenario,str(n),s],key=lambda x:int(x['repeat'])) for s in ('ppt','full')]
            for r in p,f:
                sequence(r,'repeat',5)
                require(len({i['trace_sha256'] for i in r})==1,tag)
            sequence(state[tag],'frame',1800)
            for r in state[tag]:
                require(r['ppt_y']==r['full_y'] and r['ppt_broken']==r['full_broken'],tag)
                require(int(r['rgb_sse'])==int(r['damage_sse'])==0, tag)
            ratios = [float(y['seconds'])/float(x['seconds']) for x,y in zip(p,f)]
            px,fx = [blocks[tag,s] for s in ('ppt','full')]
            for r in px,fx:
                sequence(r,'start_frame',120,15)
                require(sum(i['first']=='True' for i in r)==60,tag)
            require(all(x['first']!=y['first'] for x,y in zip(px,fx)),tag)
            speedup = sum(float(x['seconds']) for x in fx) / sum(float(x['seconds']) for x in px)
            print(f"{tag:19} {interval(ratios)}x, interleaved {speedup:.3f}x")


def events():
    batched = rows('events')
    cases = group(batched,'districts','k','ticks')
    print('Event physics | ms, median [min, max] of three trials')
    for (d,k,t), case in sorted(cases.items(),key=lambda q:tuple(map(int,q[0]))):
        if k!='128':
            continue
        solvers = group(case,'solver')
        require(len(solvers)==6, (d,t))
        for field in ['timeline','digest','local_broken','grain','arrivals','encounters']:
            require(len({r[field] for r in case})==1, (d,t,field))
        times = {}
        for s in ['full','regional','event','pruned','frozen','analytic']:
            trial = sorted(solvers[s], key=lambda r:r['repeat'])
            sequence(trial,'repeat',3)
            times[s] = [1000*float(r['physics_s']) for r in trial]
        ratio = median(times['full'])/median(times['event'])
        print(f"{d:>4} districts, {t:>5} ticks | full {interval(times['full'])}, regional {interval(times['regional'])}, "
              f"event {interval(times['event'])}, full/event {ratio:.3f}x")
        if t=='10240':
            for s in ('pruned','frozen','analytic'):
                print(f"  {s:10} {interval(times[s])}")
            require(round(ratio,2)==8.51 and int(case[0]['particles'])==215014471, 'batched physics')
            require(int(case[0]['balls'])==131072, 'ball count')
    live = group(rows('live'),'solver')
    totals = {}
    for s in ('full','regional','event'):
        r = live[s]
        sequence(r,'tick',2560,STEP,STEP)
        require(all(a['rgb_sha256']==b['rgb_sha256'] for a,b in zip(live['full'],r)), s+' live frame')
        t = [float(x['frame_ms']) for x in r]
        require(all(abs(float(x['physics_ms'])+float(x['render_ms'])-v)<1e-6 for v,x in zip(t,r)),s)
        totals[s] = sum(t)/1000
        print(f"{s} live {totals[s]:.5f} s, p99/max {pct(t,99):.3f}/{max(t):.3f} ms, "
              f"{sum(x>FRAME_BUDGET for x in t)} missed budgets")
    print(f"Live full/event {totals['full']/totals['event']:.4f}x | 2560 matching frame hashes")


def planned():
    roads = data('roads')
    require(len(roads)==1024,"road count")
    bounds = []
    for x,y,flip in roads:
        u,v = (x+3152)//2, (4864-y)//2
        bounds.append((u,v-32*(2-flip),u+32*(1+flip),v))
    paths = data('paths')
    require(len(paths)==6,'camera paths')
    print('Planned GPU ms | four trials with the same prescribed path, ratio of medians')
    for q in paths:
        name, positions, w, h = [q[k] for k in ('name','positions','view_w','view_h')]
        require(len(positions)==TICKS//STEP, name)
        # Visiting equal rectangles more than once can only extend a deadline.
        last = [0]*len(roads)
        latest = {tuple(p):(i+1)*STEP for i,p in enumerate(positions)}
        for (x,y),tick in latest.items():
            for j,(l,b,r,t) in enumerate(bounds):
                if x<r and x+w>l and y<t and y+h>b:
                    last[j]=max(last[j],tick)
        candidates = [(j,l) for j,l in enumerate(last) if l>0]
        # Independent direct maximum, with no two-pass assumption.
        deadline = [max(0,max(l-abs(i-j)*DELAY for j,l in candidates)) for i in range(len(roads))]
        groups = group(rows('queues_'+name),'method')
        result = []
        for solver in ('full','region','deadline'):
            a = sorted(groups[solver], key=lambda x:x['trial'])
            sequence(a,'trial',4)
            result.append([float(x['ms']) for x in a])
        require(text('queues_'+name+'.txt').splitlines()==['region mismatches 0','deadline mismatches 0'],name)
        f,r,p = map(median,result)
        print(f"{name:11} {w}x{h} | " + ' / '.join(interval(z) for z in result) +
              f" | full/PPT {f/p:.3f}x, region/PPT {r/p:.3f}x, PPT wins vs region "
              f"{sum(a>b for a,b in zip(result[1],result[2]))}/4")
        if name=='waterfront':
            require((len(candidates),sum(v>0 for v in deadline),sum(last),sum(deadline))==
                    (49,567,501760,3513600),'waterfront total')
            queue = [sum(v>5116 for v in last),sum(l<=5116<d for l,d in zip(last,deadline)),sum(v<=5116 for v in deadline)]
            require(queue==[49,326,649] and len(latest)==1, 'batch')
            hops=max(min(abs(i-j) for j,_ in candidates) for i in range(len(roads)))
            require(hops*DELAY+STEP==53764,'saturation')
            print(f"  {len(candidates)} projected roads with {sum(last)} debris ticks, "
                  f"{sum(v>0 for v in deadline)} causal candidates with {sum(deadline)} driver ticks, "
                  f"queues at 5116 {queue}. All drivers by tick {hops*DELAY+STEP} (fixed graph extrapolation).")
        if name=='city':
            require(f/p<1, 'whole-city loss')
    bymethod = group([r for r in rows('factorial') if int(r['repeat'])>=0],'method')
    packed = []
    for s in ('sweep','sweep_reuse','packed_reuse'):
        samples = sorted(bymethod[s],key=lambda x:x['repeat'])
        sequence(samples,'repeat',8)
        packed.append(median([float(v['ms']) for v in samples]))
    print(f"Separate all-street factorial: redraw/packed+reuse {packed[0]/packed[2]:.3f}x, "
          f"reuse/packed+reuse {packed[1]/packed[2]:.3f}x")


def fidelity():
    cause, errors = rows('causal'), rows('audit')
    for log in cause,errors:
        sequence(log,'tick',TICKS//STEP,STEP,STEP)
    require(all(int(x['ball_count'])==98 and int(x['ppt_errors'])==0 for x in cause), "intervention")
    first = next(r for r in cause if int(r['wrong_pixels']))
    require((int(first['tick']),int(first['wrong_pixels']))==(964,4),"first disagreement")
    print(f"Removing hidden pressure: {first['wrong_pixels']} pixels first differ at tick {first['tick']}, "
          f"peak {max(float(r['ball_max_m']) for r in cause):.4f} m, final mean/max "
          f"{cause[-1]['ball_mean_m']}/{cause[-1]['ball_max_m']} m. PPT matched {len(cause)*363*425} samples.")
    count = sum(int(r['foreground']) for r in errors)
    for key,desc in [('blank_sse','Frozen'),('sse','No grains')]:
        sse = sum(int(r[key]) for r in errors)
        a,b = psnr(sse,len(errors)*2904*3400), psnr(sse,count)
        require(a>25>b,desc)
        print(f"{desc}: global {a:.4f} dB, changed-region {b:.4f} dB ({count} changed samples)")


def latency():
    print("Live GPU ms | trial median for total and tick 9220, all frames pooled for tails")
    for route in ('reveal','scan','turns'):
        methods = ('full','demand','forecast','bounded')
        prefix = 'predict_'+route
        require(text(prefix+'.txt').splitlines()==[f'{s} mismatches 0 rays 394944000' for s in methods[1:]], route)
        d = group(rows(prefix),'method','trial')
        for s in methods:
            costs = []
            for trial in range(3):
                t = d[s,str(trial)]
                sequence(t,'tick',TICKS//STEP,STEP,STEP)
                costs.append([float(x['ms']) for x in t])
            frames = sum(costs,[])
            totals, cuts = [sum(t) for t in costs], [t[9220//4-1] for t in costs]
            print(f"{route:7} {s:8} total {interval(totals)}, tick 9220 {interval(cuts)}, "
                  f"p99/max {pct(frames,99):.3f}/{max(frames):.3f}, {sum(x>FRAME_BUDGET for x in frames)} late")
            if route=='reveal' and s in ('bounded','demand'):
                require(round(median(cuts),2)==(1.91 if s=='bounded' else 183.68), s+' cut')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shots',action='store_true',help='include all individual shot measurements')
    args = parser.parse_args()
    manifest()
    crossing()
    launches(args.shots)
    giant()
    districts()
    events()
    planned()
    fidelity()
    latency()
    print("Validated archived measurements. No CUDA runs or raw image regrading were performed.")
