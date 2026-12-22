"""Build the offline crossing viewer from the measured traces and video files."""
import csv
import json
from pathlib import Path
import sys


def case(folder):
    def read(name):
        return json.loads((folder/name).read_text())

    def log(name):
        with (folder/name).open() as stream:
            return list(csv.DictReader(stream))

    ppt, full = log("ppt.csv"), log("full.csv")
    trace = read("ppt.json")["trace"]
    scores = read("scores.json")
    if len(ppt) != 900 or len(full) != 900 or not scores["exact_rgb"]:
        raise ValueError("Expected the measured 900-frame matched RGB streams")
    return dict(query=trace[0]["at"], hidden=trace[1]["at"],
                body=read("body_only.json")[0]["trace"][0]["at"],
                frames=[[int(a["b_render_samples"]), int(a["broken"]), int(a["contact"]),
                         int(b["b_ticks"])+int(b["c_ticks"])] for a,b in zip(ppt,full)])


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Physical Path Tracing · The crossing</title>
<style>
body{margin:0 auto;max-width:1280px;padding:26px 3vw;background:#0b111a;color:#f1f5fc;
font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,nav,section{display:flex;align-items:center;flex-wrap:wrap;gap:9px}
header{justify-content:space-between}h1{font-size:28px;letter-spacing:-1px;margin:0}
p,small{color:#b9cadd}button{background:#1c293b;color:inherit;border:1px solid #314056;
padding:10px 13px;font:bold 14px system-ui;border-radius:6px;cursor:pointer}
button:hover{border-color:#58e4cc}button[aria-pressed=true]{background:#58e4cc;color:#0b111a}
video{width:100%;border-radius:8px;display:block;background:#111b26;aspect-ratio:2568/858}
nav{margin-top:12px}section{margin:22px 0}section div{background:#121e2b;border-radius:8px;
padding:14px;flex:1 1 180px}b{display:block;font-size:24px;color:#58e4cc}
article{border-left:3px solid #e6b865;padding:0 14px}article p{margin:6px 0}a{color:#58e4cc}
</style>
<header><h1>Physical Path Tracing · The crossing</h1>
<nav><button data-case="hit">Original launch</button><button data-case="late">Launch 6 s later</button></nav></header>
<p>Follow orange A. Blue B approaches from the south. Off-screen, a third ball C catches B and changes its speed.
Switch launches at the same time to test whether A and B meet.</p>
<video muted controls playsinline preload="metadata"></video>
<nav id="chapters"></nav>
<section><div><small>Forward · B and C ticks</small><b id="forward"></b></div>
<div><small>PPT · B and C ticks</small><b>0</b></div>
<div><small>PPT · B poses submitted</small><b id="samples"></b></div>
<div><small>Released MatrixCity sites</small><b id="broken"></b></div></section>
<article><strong id="stage"></strong><p id="explain"></p></article>
<p id="probe"></p>
<small>30 s · 120 Hz forward control · All 900 raw RGB frames match before video compression in each case.
The counters measure work on B and C only. Both runs simulate local damage after the turn.
<a id="download" download>Save video</a></small>
<script>
const data=__DATA__, get=id=>document.getElementById(id), video=document.querySelector('video');
let key;
function update(){
 const d=data[key], i=Math.min(899,Math.floor(video.currentTime*30)), t=(i+1)/30;
 const [samples,broken,hit,steps]=d.frames[i];
 get('forward').textContent=steps.toLocaleString('en-US');
 get('samples').textContent=samples; get('broken').textContent=broken.toLocaleString('en-US');
 let title='B is a launch constraint', note='No downstream query has required the incoming motion yet.';
 if(t>=d.hidden) {title='C has struck B off-screen';note='The forward solver has processed the impact. PPT has not yet been asked to reconstruct it.'}
 if(t>=d.query){title='The camera could be affected';note='At '+d.query.toFixed(2)+' s the visibility bound requests B. PPT traces back to the impact at '+d.hidden+' s and recovers a northbound speed of 3 m/s.'}
 if(samples){title='The incoming path is available';note='PPT evaluates B directly at camera times and tests for a simultaneous intersection with A.'}
 if(hit){title='A and B collide';note='The impulse invalidates both predicted paths. A turns north and B rolls east.'}
 if(broken){title='The impact changes the street';note='The new path of A reaches the facade. Released sites move and remain in the scene.'}
 if(key==='late'&&t>=20.6){title='The same paths cross at different times';note='A passes the junction before B reaches it. No impulse is applied and the facade stays intact.'}
 get('stage').textContent=t.toFixed(2)+' s  ·  '+title;get('explain').textContent=note;
}
function choose(name){
 if(name===key)return;
 const time=video.currentTime,play=!video.paused;key=name;const d=data[key];
 document.querySelectorAll('[data-case]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.case===key));
 video.src=key+'/comparison.mp4';get('download').href=video.src;
 video.onloadedmetadata=()=>{video.currentTime=time;update();if(play)video.play()};
 get('probe').textContent='Separate test with the camera disabled — A alone requests B at '+d.body.toFixed(2)+' s. '+(key==='hit'?'The collision still occurs at 20.60 s. Removing C prevents it.':'The candidate is rejected because the arrival times differ.');
 get('chapters').replaceChildren();
 for(const [title,at] of [['Chase',0],['Hidden impact',d.hidden],['Backtrace',d.query],['A reaches junction',20.6],['Aftermath',26]]){
  const b=document.createElement('button');b.textContent=title+' · '+at.toFixed(2)+' s';
  b.onclick=()=>{video.currentTime=Math.max(0,at-0.015);video.play()};get('chapters').appendChild(b)
 }
 update()
}
document.querySelectorAll('[data-case]').forEach(b=>b.onclick=()=>choose(b.dataset.case));
video.ontimeupdate=video.onseeked=update;choose('hit');
</script></html>"""


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv)>1 else "results/crossing")
    data = {key:case(root/key) for key in ("hit","late")}
    (root/"index.html").write_text(PAGE.replace("__DATA__",json.dumps(data)))
