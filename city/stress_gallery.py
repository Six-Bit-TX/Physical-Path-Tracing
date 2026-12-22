"""Create a portable, offline viewer for completed stress pairs.

python3 stress_gallery.py results/stress

Distribute index.html and each NUMBER_SPEED/{poster.jpg,comparison.mp4}.
All measurements shown on the page are embedded in index.html.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess

TIMING = ("seconds", "physics_s", "render_s", "fps", "p95_ms", "worst_ms",
          "late_frames", "peak_vram_bytes", "visited_anchors")


def collect(folder, refresh):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    d, v = map(int, folder.name.split("_"))
    data = dict(d=d, v=v)
    for key in ("ppt", "full", "eager", "shared"):
        if key in ("eager","shared") and not (folder / f"{key}_paired.json").exists():
            continue
        result = read(key)
        if ((result["diameter"], result["speed_mps"]) != (d, v) or
                result["physics_only"] or result["frames"] != 1800 or result["ticks"] != round(60/result["dt"])):
            raise ValueError(f"{folder}/{key}.json is not a 60 s render for this case")
        data[key] = {field: result[field] for field in TIMING}
        if key == "ppt":
            data.update(ticks=result["ticks"], broken=result["broken"], secondary=result["secondary"],
                        sites=result["fragment_sites"], gpu=result["gpu"], load=result["load_s"])
    scores = read("scores")
    if ((scores["diameter_m"], scores["speed_mps"]) != (d, v) or
            scores["frames"] != 1800 or scores["fps"] != 30 or
            [(s["start_frame"], s["end_frame_exclusive"]) for s in scores["shots"]] !=
            [(0, 360), (360, 1080), (1080, 1440), (1440, 1800)]):
        raise ValueError(f"{folder}/scores.json has unexpected camera cuts or metadata")
    data['exposed']=scores.get('min_exposed_return_px')
    if (folder/"shadow_check"/"check.json").is_file():
        data['shadow']=read("shadow_check/check")
    for solver in ("ppt","full"):
        with (folder/(solver+".csv")).open() as f:
            timings = [float(r['ms']) for r in csv.DictReader(f)]
        if len(timings) != 1800:
            raise ValueError(f"Missing {solver} timing samples")
        for shot in scores['shots']:
            shot[solver+'_ms'] = sum(timings[shot['start_frame']:shot['end_frame_exclusive']])
    data.update(shots=scores["shots"], rgb=scores["pass_rgb"], persist=scores["pass_return"])
    movie, poster = folder / "comparison.mp4", folder / "poster.jpg"
    if refresh or not poster.exists() or poster.stat().st_mtime_ns < movie.stat().st_mtime_ns:
        # The live follow view always frames the ball, even on wide angles.
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-ss", "15",
                        "-i", str(movie), "-frames:v", "1", "-vf", "scale=1926:654",
                        "-q:v", "2", str(poster)], check=True)
        if not poster.is_file():
            raise RuntimeError(f"Missing poster for {movie}")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--refresh", action="store_true", help="Regenerate every video poster")
    args = ap.parse_args()
    rows = [collect(p, args.refresh) for p in args.root.iterdir()
            if re.fullmatch(r"[1-9][0-9]*_[1-9][0-9]*", p.name)
            and (p / "comparison.mp4").is_file() and (p / "scores.json").is_file()]
    if not rows:
        ap.error("No completed 60 s comparisons found")
    rows.sort(key=lambda r: (r["d"], r["v"]))
    if len({r["ticks"] for r in rows}) != 1:
        raise ValueError("Separate galleries by tick rate")
    data = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    dest = args.root / "index.html"
    switch = ""
    root = args.root
    other = {"stress": "challenge", "challenge": "stress"}.get(root.name)
    if other:
        rates = {json.loads(p.read_text())["ticks"] // 60
                 for p in (root.parent/other).glob("*_*/ppt.json")}
        if len(rates) == 1:
            switch = f'<a class="rate" href="../{other}/index.html">View {rates.pop()} Hz tests →</a>'
    overview = '<a class="rate" href="overview.mp4">Watch all sizes at 40 m/s ↗</a>' if (root/"overview.mp4").is_file() else ""
    dest.write_text(PAGE.replace("__SWITCH__", switch).replace("__OVERVIEW__", overview)
                    .replace("__DATA__", data), encoding="utf-8")
    print(f"{dest}  ·  {len(rows)} comparisons")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>Physical Path Tracing · MatrixCity stress test</title>
<style>
:root{--bg:#0b1017;--slate:#111b27;--line:#283643;--text:#f3f7fb;--muted:#a4b5c6;--mint:#54e0cb;--amber:#ffbf73;--faint:#6b8298}
*{box-sizing:border-box}
body{margin:0 auto;padding:24px clamp(14px,3.2vw,44px) 45px;max-width:1340px;background:var(--bg);color:var(--text);font:15px/1.5 Inter,system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,dl,p{margin:0}h1{font-size:clamp(22px,2vw,28px);letter-spacing:-.045em;line-height:1.16}h2{font-size:21px;letter-spacing:-.035em}
small,.sub,.meta,p,dt{color:var(--muted)}small{font-size:12px}p,.meta{font-size:13px}p{max-width:95ch;margin:6px 0}
.row,header,nav,.switch,.toolbar,.brand,.legend,.tools{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header,.toolbar,.row,nav{justify-content:space-between}
header{padding-bottom:19px;border-bottom:1px solid var(--line)}
.brand>svg{width:44px;height:44px}.brand .sub{font-size:13px;margin-top:2px}
.meta{display:flex;gap:14px;flex-wrap:wrap;align-items:center}.rate{color:var(--mint);text-underline-offset:4px}.meta span+span{border-left:1px solid var(--line);padding-left:14px}
button,a{font:inherit;color:inherit;cursor:pointer;touch-action:manipulation}
button{background:none;border:1px solid transparent;border-radius:5px;padding:7px 12px;white-space:nowrap;line-height:1.35}
button:hover:not(:disabled){color:white;background:#20303f}
button:focus-visible,a:focus-visible,video:focus-visible,.scroll:focus-visible{outline:2px solid var(--mint);outline-offset:3px}
button:disabled{opacity:.33;cursor:default}
button[aria-pressed=true]{background:var(--mint);border-color:var(--mint);color:#06211f;font-weight:650}
.toolbar{margin:16px 0;gap:10px}
.tools{font-size:14px;gap:10px}.switch{padding:3px;border:1px solid var(--line);border-radius:7px;background:var(--slate);gap:2px}
.tools>span{font-size:13px;color:var(--muted);font-weight:500}
video{display:block;background:#101720;width:100%;aspect-ratio:2568/872;border-radius:7px 7px 0 0}
nav{padding:8px;background:var(--slate);border-radius:0 0 7px 7px;gap:4px;font-size:13px}
nav button{font-weight:550;color:#dce6ef;display:flex;gap:9px;align-items:center;justify-content:center}
nav button span{color:var(--muted);font-size:12px;font-weight:450}
nav button[aria-current=true]{color:var(--mint);background:#1e353b}
nav .switch{border:0;padding:0;gap:4px}nav a{display:flex;align-items:center;gap:7px;color:var(--muted);padding:6px 8px;text-decoration:none}
nav a:hover{color:var(--mint)}
#notice{margin:8px;color:var(--amber)}.green{color:var(--mint)}.gold{color:var(--amber)}
dl{display:grid;grid-template-columns:repeat(4,1fr);margin:24px 0 26px;gap:16px}
dl>div{border-left:1px solid var(--line);padding-left:clamp(12px,2.5vw,34px)}dl>div:first-child{border:none;padding:0}
dt{font-size:13px}dd{margin:3px 0 1px;font-size:clamp(25px,2.15vw,32px);font-weight:630;letter-spacing:-.045em;line-height:1.25}
dd span{font-weight:500;font-size:16px;letter-spacing:-.02em}
section{border-top:1px solid var(--line);padding:24px 0}
section:last-child{padding-bottom:0}
.scroll{overflow-x:auto;margin:12px 0;scrollbar-color:#3e556b var(--bg)}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
th,td{font-weight:450;text-align:right;padding:10px 12px;border-bottom:1px solid var(--line)}
thead th{color:var(--muted);font-size:12px}
th:first-child{text-align:left;padding-left:0}
th:last-child,td:last-child{padding-right:0}
tbody th{font-weight:600}
.legend{font-size:13px;margin-top:14px;gap:18px;color:var(--muted)}
.legend i{display:inline-block;width:14px;height:4px;margin:0 6px 3px 0}
.legend span:last-child{margin-left:auto}
#chart{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));gap:28px;margin-top:10px}
#chart h3{font-size:14px;font-weight:600;margin:0;padding:8px 0;border-block:1px solid var(--line)}
button.pair{display:grid;align-items:center;grid-template-columns:65px minmax(4px,1fr) 66px 68px;gap:0 10px;width:100%;padding:6px 8px;font-size:13px;text-align:right}
.pair b:first-child{text-align:left}
.pair b{font-weight:550}
.pair>span{display:grid;gap:4px;align-items:center;font-size:12px;line-height:1.1}
.pair>span:nth-child(2){gap:10px}
.pair i{display:block;height:6px;border-radius:0 2px 2px 0}
.mintbar{background:var(--mint)}.goldbar{background:var(--amber)}
button.pair[aria-current=true]{background:#132a30;border-color:#25504e}
.pair[aria-current=true] b{color:var(--mint)}
.shots{display:grid;grid-template-columns:1.12fr 1fr;gap:40px}
.shots p{font-size:13px}.shots th,.shots td{padding-inline:6px}
.shots th:first-child{padding-left:0}.shots td:last-child,.shots th:last-child{padding-right:0}
#summary{max-width:40ch;line-height:1.28;font-size:clamp(21px,2.1vw,27px);font-weight:570;letter-spacing:-.035em;margin:8px 0 14px}
#model{margin:12px 0;color:var(--muted);font-size:13px;overflow-wrap:anywhere}
#compact{display:none}
@media(max-width:960px){
.shots{grid-template-columns:1fr;gap:16px}
#wide{display:none}#compact{display:table}#compact th,#compact td{padding:8px 4px}
.tools{gap:5px}.switch button{padding:6px 9px}
.meta{font-size:12px}.switch{gap:1px}.toolbar .tools{flex-direction:column;align-items:flex-start}
}
@media(max-width:750px){
header{gap:10px;padding-bottom:12px}body{padding-top:14px}.toolbar{margin:12px 0}
.meta{width:100%;justify-content:space-between;gap:6px}.meta span+span{padding-left:8px}
nav{gap:4px;flex-wrap:nowrap}nav .switch{flex:1;justify-content:space-between}
nav button{flex-direction:column;gap:3px}nav a span{display:none}
dl{grid-template-columns:1fr 1fr;gap:18px 8px}dl>div:nth-child(odd){border:none;padding:0}dt,small{font-size:12px}
.legend span:last-child{margin-left:0}.legend{gap:8px 15px}
section{padding-block:18px}table{font-size:13px}button.pair{grid-template-columns:58px minmax(4px,1fr) 59px 62px;gap:6px}
}
@media(max-width:510px){
.brand>svg{width:33px;height:33px}.brand{gap:8px}.brand .sub{font-size:12px}
.tools:first-child{width:100%}#diam{width:100%;justify-content:space-between;gap:0}
#diam button{padding:8px 4px;flex:1;font-size:13px}nav{padding:4px}nav .switch button{padding:6px 3px;font-size:12px}
#stage button{padding:6px 8px}.tools:last-child{flex-direction:row;align-items:center;gap:12px}
.shots th,.shots td{font-size:12px;padding-inline:4px}#compact th,#compact td{font-size:12px;padding-inline:3px}
}
</style>
</head>
<body>
<header>
 <div class="brand">
  <svg viewBox="0 0 48 48" fill="none" stroke="#54e0cb" stroke-width="1.9" stroke-linejoin="round" aria-hidden="true">
   <path d="M3 13 23 2l21 11v22L23 46 3 35Z M3 13l20 11 21-11M23 24v22" stroke="#51717f"/>
   <path d="M3 35 15 20l10 11 13-21"/>
   <circle cx="15" cy="20" r="2.5" fill="#54e0cb"/><circle cx="25" cy="31" r="2.5" fill="#54e0cb"/>
   <circle cx="38" cy="10" r="5.5" stroke="none" fill="#ffbf73"/>
  </svg>
  <div><h1>Physical Path Tracing</h1><div class="sub">MatrixCity · Big City stress test</div></div>
 </div>
 <div class="meta"><span>60 s per run</span><span><span id="hz"></span> Hz physics</span><span>720p · 30 FPS</span>__SWITCH__</div>
</header>
<main>
 <div class="toolbar">
  <div class="tools"><span id="dlabel">Ball diameter (m)</span><div class="switch" id="diam" role="group" aria-labelledby="dlabel"></div></div>
  <div class="tools"><span id="vlabel">Launch speed</span><div class="switch" id="speed" role="group" aria-labelledby="vlabel"></div></div>
 </div>
 <noscript>Enable JavaScript to switch between the local videos and view measurements.</noscript>
 <video id="film" controls playsinline muted preload="none" aria-label="PPT and full simulation, shown side by side"></video>
 <nav aria-label="Jump to camera shot">
  <div id="chapters" class="switch"></div>
  <a id="save" aria-label="Save comparison video" title="Save comparison video" download>
   <svg width="16" height="16" viewBox="0 0 24 24" stroke="currentColor" fill="none" stroke-width="2" aria-hidden="true"><path d="M12 2v13m-6-6 6 6 6-6M3 15v6h18v-6"/></svg><span>Save MP4</span>
  </a>
 </nav>
 <p role="alert" id="notice" hidden>Video unavailable. Keep each comparison folder beside this page, or open the saved MP4 with a local video player.</p>
 <dl id="stats" aria-live="polite"></dl>
 <section aria-labelledby="timing">
  <div class="row"><h2 id="timing">Time to simulate and render</h2><span id="case" class="meta"></span></div>
  <div class="scroll" tabindex="0" role="region" aria-label="Runtime comparison">
   <table id="wide"></table>
   <table id="compact"></table>
  </div>
  <p id="timeNote"></p><p id="control"></p>
 </section>
 <section aria-labelledby="sizes">
  <div class="row">
   <h2 id="sizes">Timing by ball diameter</h2>__OVERVIEW__
   <div class="tools"><div id="stage" class="switch" role="group" aria-label="Timing to compare"></div></div>
  </div>
  <div class="legend"><span><i class="mintbar"></i>PPT</span><span><i class="goldbar"></i>Full simulation</span><span>Seconds · Lower is faster</span></div>
  <div id="chart"></div>
  <p>Select a row to load that run at the same point in the video. Each ratio divides the full simulation time by the PPT time.</p>
 </section>
 <section class="shots" aria-labelledby="accuracy">
  <div>
   <h2 id="accuracy">Speed and accuracy by camera shot</h2>
   <div class="scroll" tabindex="0" role="region" aria-label="Camera accuracy">
    <table><thead><tr><th>Camera</th><th>Frames</th><th>Speedup</th><th>Changed area</th><th>RGB PSNR</th><th>Damage PSNR</th></tr></thead><tbody id="scores"></tbody></table>
   </div>
   <p>PSNR uses the raw RGB frames before video compression. The damage test hides the ball and its shadow, then includes pixels where either simulation differs from the intact city. ∞ means zero error. A dash means the mask was empty.</p>
  </div>
  <div>
   <h2>Lasting damage</h2>
   <div id="summary"></div><p id="damage"></p><p id="quality"></p>
   <div id="model"></div>
   <p>The ball rolls on a level track through a reconstructed surface. Loose pieces use sampled contacts. The scores test agreement with the same discrete physics and renderer. Each pairing was timed once, with PPT first.</p>
   <p id="rateNote"></p>
  </div>
 </section>
</main>
<script>
'use strict';
const data=__DATA__;
const byId=id=>document.getElementById(id);
const film=byId('film'), fmt=x=>x.toLocaleString('en-US'), fixed=x=>x.toFixed(2);
const seconds=x=>fixed(x)+' s', ratio=(a,b)=>fixed(a/b)+'×', db=x=>x==='inf'?'∞':x==null?'—':fixed(x)+' dB';
const dims=[...new Set(data.map(r=>r.d))], speeds=[...new Set(data.map(r=>r.v))].sort((a,b)=>a-b);
const key=r=>r.d+'_'+r.v;
const find=(d,v)=>data.find(r=>r.d===d&&r.v===v);
const chapter=['Impact','Chase','Elevated','Return'], times=[0,12,36,48];
const labels=['Fixed A','Chase','Fixed B','Return'];
const stages={seconds:'Total',physics_s:'Physics',render_s:'Rendering'};
let stage='seconds',run;
function toggle(group,options,action) {
  const nodes=new Map();
  for(const [id,text] of options){
    const b=document.createElement('button');
    b.textContent=text;
    b.onclick=()=>action(id);
    group.append(b);nodes.set(id,b);
  }
  return nodes;
}
const dd=toggle(byId('diam'),dims.map(d=>[d,d]),d=>choose(find(d,run.v)||data.find(r=>r.d===d)));
const vv=toggle(byId('speed'),speeds.map(v=>[v,v+' m/s']),v=>choose(find(run.d,v)));
const ss=toggle(byId('stage'),Object.entries(stages),s=>{stage=s; chart()});
const cc=toggle(byId('chapters'),chapter.map((c,i)=>[i,c]),i=>seek(times[i]+.001,true));
for(const [i,b] of cc){
  const t=document.createElement('span');
  t.textContent='00:'+String(times[i]).padStart(2,'0');b.prepend(t);
}
function mark(t){
  for(const [i,b] of cc)b.setAttribute('aria-current',t>=times[i] && t<(times[i+1]||61));
}
film.ontimeupdate=()=>mark(film.currentTime);
film.onerror=()=>{byId('notice').hidden=false};
function seek(time,play){
  const target=Math.min(time,59.995);
  mark(target);
  if(film.readyState){film.onloadedmetadata=null;film.currentTime=target}
  else{film.onloadedmetadata=()=>{film.currentTime=target;film.onloadedmetadata=null};film.preload='metadata'}
  if(play)film.play().catch(()=>{});
}
function stat(title,value,note,color=''){
  return '<div><dt>'+title+'</dt><dd class="'+color+'">'+value+'</dd><small>'+note+'</small></div>';
}
function timingTable(run){
  const names=['<span class="green">PPT</span>','<span class="gold">Full simulation</span>','Indexed eager','Eager + reuse'];
  const rows=[['Solver','Physics','Rendering','Total','FPS','P95','Worst','Late frames','Peak VRAM']];
  [run.ppt,run.full,run.eager,run.shared].forEach((r,i)=>{
    if(r)rows.push([names[i],seconds(r.physics_s),seconds(r.render_s),seconds(r.seconds),r.fps.toFixed(1),
                    fixed(r.p95_ms)+' ms',fixed(r.worst_ms)+' ms',fmt(r.late_frames)+' / 1,800',fixed(r.peak_vram_bytes/2**30)+' GiB']);
  });
  const table=([head,...lines])=>'<thead><tr><th>'+head.join('</th><th>')+'</th></tr></thead><tbody>'+
    lines.map(([name,...row])=>'<tr><th>'+name+'</th><td>'+row.join('</td><td>')+'</td></tr>').join('')+'</tbody>';
  byId('wide').innerHTML=table(rows);
  rows[0][0]='Metric';
  rows[2][0]='<span class="gold">Full</span>';
  if(run.eager)rows[3][0]='Indexed eager';
  byId('compact').innerHTML=table(rows[0].map((_,i)=>rows.map(row=>row[i])));
}
function metrics(r){
  const p=r.ppt,f=r.full;
  byId('hz').textContent=r.ticks/60;
  byId('rateNote').textContent='Each tick can transmit strain by one bond. Changing the physics rate also changes the material response. Compare the two methods at the same rate.';
  byId('stats').innerHTML=stat('Total speedup',ratio(f.seconds,p.seconds),seconds(p.seconds)+' vs '+seconds(f.seconds),'green')+
    stat('PPT throughput',p.fps.toFixed(1)+' <span>FPS</span>',fmt(p.late_frames)+' late '+(p.late_frames===1?'frame':'frames')+' of 1,800')+
    stat('Physics speedup',ratio(f.physics_s,p.physics_s),seconds(p.physics_s)+' vs '+seconds(f.physics_s))+
    stat('Broken bonds',fmt(r.broken),fmt(r.secondary)+' secondary breaks');
  byId('case').textContent=fmt(r.d)+' m diameter  ·  '+r.v+' m/s launch';
  timingTable(r);
  byId('timeNote').textContent='Total time includes synchronized readback. Shared loading ('+seconds(r.load)+'), setup, grading and encoding are excluded. Late frames took longer than 33⅓ ms. Playback stays at 30 FPS.';
  byId('control').textContent=r.eager?'The indexed eager control also limits the search for intact particles, then checks all released fragments each tick. Its total time divided by PPT’s was '+ratio(r.eager.seconds,p.seconds)+'.':'';
  if(r.shared)byId('control').textContent+=' With the same path reuse as PPT, its ratio was '+ratio(r.shared.seconds,p.seconds)+'.';
  byId('scores').innerHTML=r.shots.map((s,i)=>'<tr><th>'+labels[i]+'</th><td>'+s.frames+'</td><td>'+ratio(s.full_ms,s.ppt_ms)+'</td><td>'+fixed(100*s.damage_px/s.pixels)+'%</td><td>'+db(s.psnr_db)+'</td><td>'+db(s.damage_psnr_db)+'</td></tr>').join('');
  const back=r.shots[3],pct=100*back.damage_px/back.pixels;
  byId('summary').textContent=fixed(pct)+'% of pixels differed from the intact city in the return shot.';
  if(r.shadow)byId('summary').textContent+=' With the ball and shadow visible in both scenes, at least '+fmt(r.shadow.min_px)+' pixels still changed by 8 or more RGB levels on every return frame.';
  else if(r.exposed)byId('summary').textContent+=' In every return frame, at least '+fmt(Math.min(r.exposed.ppt_px,r.exposed.full_px))+' pixels changed by 8 or more RGB levels and stayed the same when the ball and shadow were added.';
  byId('damage').textContent='The impact displaced '+fmt(r.sites)+' optical sites. Across '+fmt(r.ticks)+' ticks, PPT checked '+fmt(p.visited_anchors)+' anchors and the full solver checked '+fmt(f.visited_anchors)+'.';
  byId('quality').textContent=(r.rgb?'All four shots exceeded 25 dB RGB PSNR.':'At least one shot missed the 25 dB RGB target.')+' '+(r.persist?'Both solvers showed damage throughout the return shot.':'At least one return frame lacked visible damage.');
  byId('model').textContent=r.gpu;
}
function chart(){
  for(const [s,b] of ss)b.setAttribute('aria-pressed',s===stage);
  const container=byId('chart'),scale=Math.max(...data.flatMap(r=>[r.ppt[stage],r.full[stage]]));
  container.replaceChildren();
  for(const v of speeds){
    const col=document.createElement('div');
    col.innerHTML='<h3>'+v+' m/s launch</h3>';
    for(const r of data.filter(row=>row.v===v)){
      const btn=document.createElement('button'),p=r.ppt[stage],f=r.full[stage];
      btn.className='pair';btn.dataset.run=key(r);btn.setAttribute('aria-current',r===run);
      btn.setAttribute('aria-label',r.d+' m diameter, '+v+' m/s launch. '+stages[stage]+' time. PPT '+seconds(p)+', full '+seconds(f)+', ratio '+ratio(f,p));
      btn.innerHTML='<b>'+fmt(r.d)+' m</b><span aria-hidden="true"><i class="mintbar" style="width:'+100*p/scale+'%"></i><i class="goldbar" style="width:'+100*f/scale+'%"></i></span><span><span class="green">'+seconds(p)+'</span><span class="gold">'+seconds(f)+'</span></span><b>'+ratio(f,p)+'</b>';
      btn.onclick=()=>{choose(r);dd.get(r.d).focus({preventScroll:true});window.scrollTo({top:0})};
      col.append(btn);
    }
    container.append(col);
  }
}
function choose(r){
  if(!r||run===r)return;
  const old=run,play=old&&!film.paused&&!film.ended,time=old&&!film.ended?film.currentTime:0;
  run=r;
  for(const [d,b] of dd)b.setAttribute('aria-pressed',d===r.d);
  for(const [v,b] of vv){b.setAttribute('aria-pressed',v===r.v);b.disabled=!find(r.d,v)}
  for(const b of document.querySelectorAll('.pair'))b.setAttribute('aria-current',b.dataset.run===key(r));
  byId('notice').hidden=true;film.pause();film.onloadedmetadata=null;
  film.poster=key(r)+'/poster.jpg';film.preload='none';film.src=key(r)+'/comparison.mp4';
  film.load();byId('save').href=film.src;byId('save').download='MatrixCity-'+r.d+'m-'+r.v+'mps.mp4';
  if(time||play)seek(time,play);else mark(0);
  metrics(r);
  if(old)location.replace('#'+key(r));
}
choose(data.find(r=>key(r)===location.hash.slice(1))||data[data.length-1]);chart();
window.onhashchange=()=>choose(data.find(r=>key(r)===location.hash.slice(1)));
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
