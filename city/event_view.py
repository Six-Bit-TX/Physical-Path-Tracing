"""Write a portable, offline viewer next to the measured RGB and timing data."""
import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median


def make(root):
    subprocess.run(["ffmpeg","-y","-v","error","-ss","5.2","-i",str(root/"visual/comparison.mp4"),
                    "-frames:v","1","-q:v","2",str(root/"visual/impact.jpg")],check=True)
    groups=defaultdict(lambda: defaultdict(list))
    sites={}
    with (root/"measurements.csv").open() as fp:
        for row in csv.DictReader(fp):
            key=tuple(int(row[s]) for s in ("districts","k","ticks"))
            groups[key][row["solver"]].append(float(row["physics_s"])*1000)
            sites[key]=int(row["particles"])
    cases=[dict(n=n, k=k, t=t, sites=sites[n,k,t],
                times={s:median(v) for s,v in groups[n,k,t].items()})
           for n,k,t in sorted(groups)]
    turn=json.loads((root/"turn/summary.json").read_text())["medians"]
    live=json.loads((root/"visual/live.json").read_text())
    page=HTML.replace("@CASES@",json.dumps(cases)).replace("@TURN@",json.dumps(turn))
    replay='<a href="../traverse/collision.mp4">Watch the new replay</a> · '
    page=page.replace("@REPLAY@",replay if (root.parent/"traverse/collision.mp4").is_file() else "")
    for key in ("event","full","regional"):
        page=page.replace("@"+key+"@",f'{live[key]["fps"]:.1f}')
    (root/"index.html").write_text(page)


HTML="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MatrixCity · When a hidden collision matters</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101923;color:#f1f6fa;font:17px/1.55 system-ui,sans-serif}
main{width:min(1140px,92vw);margin:44px auto 70px}h1,h2{line-height:1.1;letter-spacing:-.035em}
h1{font-size:clamp(32px,5vw,61px);margin:14px 0 20px}h2{font-size:clamp(26px,3vw,38px);margin:0 0 18px}
p{max-width:84ch;color:#bfccdb}a,b,small{color:#6fe3d0}b{font-weight:640}a{text-underline-offset:4px}
small{font-weight:700;letter-spacing:.16em}section{padding:38px 0;border-top:1px solid #415262}
video,img{display:block;width:100%;border-radius:8px}video{aspect-ratio:1920/808;background:#0d1925}
nav,header,footer{display:flex;flex-wrap:wrap;gap:12px 23px;align-items:center}header{justify-content:space-between}
nav a,footer a,.note{font-size:15px}nav{margin:16px 0 34px}
.bar{display:grid;align-items:center;grid-template-columns:minmax(120px,25%) 1fr 110px;gap:14px;margin:14px 0;font-variant-numeric:tabular-nums}
.bar span:last-child{text-align:right}.rail{background:#253545;height:19px;border-radius:3px}.rail div{height:100%;border-radius:3px}
select,button{font:inherit;font-size:16px;border-radius:6px;background:#1c2b3a;color:#f1f6fa;padding:9px 14px;border:1px solid #577082;cursor:pointer}
select{max-width:100%}button[aria-pressed=true]{background:#6fe3d0;color:#101923}#finding{font-size:22px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:24px;align-items:center}#turn{display:flex;flex-wrap:wrap;gap:10px}
summary{cursor:pointer;color:#6fe3d0;margin:20px 0}footer{border-top:1px solid #415262;padding-top:20px}
@media(max-width:700px){.cols{grid-template-columns:1fr}.bar{font-size:13px;grid-template-columns:99px 1fr 78px;gap:6px}header{gap:4px}}
</style><main>
<header><small>PHYSICAL PATH TRACING</small><small>GPU STUDY &nbsp; / &nbsp; MATRIXCITY</small></header>
<p class="note"><a href="http://127.0.0.1:8791/">Explore the full city locally</a> · @REPLAY@The archived benchmark below rendered a 64 m square of scenery.</p>
<h1>When a hidden collision matters</h1>
<p>One impulse travels through 127 hidden contacts. At 34.8 seconds the blue ball reverses the orange ball.
Remove that impulse on the right and watch what changes from the same camera.</p>
<video controls playsinline preload="none" poster="visual/impact.jpg" src="visual/comparison.mp4"></video>
<nav><a href="visual/comparison.mp4">Open video</a><a href="visual/comparison.jpg">RGB comparison</a><a href="visual/frames.csv">Camera samples</a><a href="visual/live.csv">Frame times</a></nav>
<section><h2>What the observer receives</h2>
<p>The follow camera matched the full simulation on every one of 2,560 frame hashes. Both cameras also matched pixel for pixel in 516 direct RGB comparisons. Disabling the blue ball’s impulse brought the worst sample down to 16.54 dB.</p>
<p><b>@event@ FPS</b> event PPT &nbsp; · &nbsp; @regional@ regional PPT &nbsp; · &nbsp; @full@ full simulation</p>
<p class="note">One live run per solver at 1280 × 720 including GPU synchronization, camera, OptiX and readback. The renderer consumed most of the time.</p></section>
<section><h2>How much physics can we skip?</h2>
<label for="case">Choose a measured world and duration &nbsp;</label><select id="case"></select>
<div aria-live="polite"><p id="params"></p><div id="bars"></div><p id="finding"></p></div>
<p>Each district has a single-file approach. One ball from each queue can enter its destructible street. Regional PPT steps all streets in reach. Event PPT gives each road a deadline and reconstructs launches on demand. Loose grains cannot transfer momentum back to the balls in this model.</p>
<p class="note">Median batched physics over three shuffled trials on a shared RTX PRO 6000 Blackwell. Excludes setup and rendering. The queue length also affects launch time.</p>
<details><summary>Show scaling and controls for all 13 cases</summary><img src="scaling.png" alt="Scaling with sites, time and approach length"></details>
<a href="measurements.csv">Physics trials</a> &nbsp; · &nbsp; <a href="scaling.png">Scaling plot</a></section>
<section><h2>What happens when you look up?</h2><div class="cols"><div>
<img src="turn/down.jpg" id="eye" alt="Measured ground or street view">
<p id="turn"><button aria-pressed="true" id="down">48.000 s · Ground</button><button aria-pressed="false" id="up">48.033 s · Street</button></p></div>
<div><label for="metric">Compare deferred schedules</label> <select id="metric"><option value="turn_ms">First street request</option><option value="total_ms">Total through reveal</option></select>
<div id="delays"></div><p>The simulation clock advances by one frame. A real observer can still feel a stall. Both solvers can batch the hidden interval and use the same verified ground image.</p>
<a href="turn/runs.csv">Head-turn trials</a></div></div></section>
<footer><a href="../../EVENTS.md">Methods and limits</a><a href="visual/grid.csv">All final views</a><a href="observed.csv">Trajectory</a><a href="data.json">Checkpoint inventory</a></footer>
</main><script>
const data=@CASES@, turn=@TURN@;
const id=s=>document.getElementById(s), labels=['Indexed full','Regional PPT','Event PPT','Regional, local debris','Fixed set, analytic'];
const keys=['full','regional','event','pruned','frozen'], colors=['#72acf9','#ffba76','#6fe3d0','#99a8bc','#99a8bc'];
const fmt=n=>n.toLocaleString('en-US');
function plot(box,values){
 const max=Math.max(...values);
 id(box).innerHTML=values.map((v,i)=>'<div class="bar"><span>'+labels[i]+'</span><div class="rail"><div style="width:'+100*v/max+'%;background:'+colors[i]+'"></div></div><span>'+v.toFixed(2)+' ms</span></div>').join('');
}
const select=id('case');
data.forEach((c,i)=>select.add(new Option(fmt(c.n)+' × '+c.k+' balls · '+fmt(c.t/120)+' s',i)));
select.value=data.findIndex(c=>c.t===10240);
function update(){
 const c=data[select.value], x=c.times;
 id('params').textContent=fmt(c.sites)+' city sites · '+fmt(c.n*c.k)+' balls · '+fmt(c.t)+' ticks';
 plot('bars',keys.map(k=>x[k]));
 id('finding').innerHTML='Speed ratio &nbsp; <b>'+(x.full/x.event).toFixed(2)+'×</b> full / event &nbsp; · &nbsp; <b>'+(x.regional/x.event).toFixed(2)+'×</b> regional / event';
}
select.onchange=update;update();
function reveal(){plot('delays',keys.slice(0,3).map(k=>turn[k+'_defer'][id('metric').value]))}
id('metric').onchange=reveal;reveal();
for (let s of ['up','down'])id(s).onclick=()=>{
 id('eye').src='turn/'+s+'.jpg';
 for(let b of ['up','down'])id(b).setAttribute('aria-pressed',s===b);
};
</script></html>"""


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    make(parser.parse_args().root)
