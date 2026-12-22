"""Generate an offline viewer from verified result files, without a web server."""
import csv, json, sys, subprocess
from pathlib import Path

page="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Physical Path Tracing · MatrixCity</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;background:#0d151e;color:#f1f5fa;font:16px/1.5 system-ui,sans-serif;max-width:1450px;padding:3vw 5vw 5vw}header,nav,.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:24px}h1{font-size:clamp(28px,4vw,48px);letter-spacing:-.05em;margin:4px 0}
h2{font-size:21px;letter-spacing:-.025em;margin:32px 0 8px}small,.dim,p{color:#a7bacb}small{font-size:12px;text-transform:uppercase;letter-spacing:.13em}p{margin:8px 0 16px;max-width:83ch}
a{color:#67e7d6;text-underline-offset:3px}button{font:inherit;color:#c7d4e1;background:transparent;cursor:pointer;border:1px solid #405265;border-radius:6px;padding:8px 18px}
button:hover{color:white;border-color:white}button[aria-pressed=true]{color:#10242a;background:#67e7d6;border-color:#67e7d6;font-weight:650}
video{width:100%;display:block;background:#101721;aspect-ratio:2568/872}section[hidden]{display:none}
nav{margin:15px 0}nav button{font-size:14px;padding:6px 12px}nav a{margin-left:auto;font-size:14px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:20px;border-block:1px solid #364553;margin:24px 0;padding:20px 0}
strong{font-variant-numeric:tabular-nums}strong span{display:block;font-weight:500;color:#afbfcb;font-size:14px}
.stats strong{font-size:26px;letter-spacing:-.025em}.mint{color:#69e3d2}.orange{color:#ffbd68}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:right;border-bottom:1px solid #273747;padding:10px 12px}td:first-child,th:first-child{text-align:left;padding-left:0}th{color:#b4c6d6;font-weight:500}
.wrap{overflow-x:auto}.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}.two img{width:100%}figure{margin:0}figcaption{color:#bacbdd;font-size:14px}
@media(max-width:750px){.two{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}.wrap{font-size:14px}nav a{margin:0}}
</style><header><div><small>MatrixCity &nbsp; / &nbsp; Big City &nbsp; / &nbsp; Core 4</small>
<h1>Physical Path Tracing</h1><div class="dim">112,428,921 breakable particles · 120 Hz physics · RTX PRO 6000</div></div>
<div><small>Ball diameter</small><div class="row" style="margin-top:8px">"""
for d in (2,4,8):
    page+=f'<button data-d="{d}" aria-pressed="{str(d==4).lower()}">{d} m</button>'
page+='</div></div></header>'
root=Path(sys.argv[1])
def read(f):return json.loads(f.read_text())
def db(v):return '∞' if v=='inf' else ('—' if v is None else f'{v:.2f} dB')
for d in (4,2,8):
    f=root/str(d)
    m,ref,g=[read(f/(i+'.json')) for i in ['ppt','full','scores']]
    subprocess.run(['ffmpeg','-loglevel','error','-y','-ss','1.25','-i',str(f/'comparison.mp4'),
                    '-frames:v','1','-vf','scale=1926:654','-q:v','2',str(f/'poster.jpg')],check=True)
    page+=f'''<section id="d{d}" {"" if d==4 else "hidden"}>
    <video controls playsinline preload="none" poster="{d}/poster.jpg" src="{d}/comparison.mp4"></video>
    <nav><button data-t="1.25">Impact</button><button data-t="3.1">Chase</button>
    <button data-t="6.1">Elevated</button><button data-t="8.1">Return</button>
    <a href="{d}/comparison.mp4" download="MatrixCity-{d}m.mp4">Save comparison ↓</a></nav>
    <div class="stats"><strong class="mint">{m["fps"]:.1f} FPS<span>Physical Path Tracing</span></strong>
    <strong class="orange">{ref["fps"]:.1f} FPS<span>Full simulation</span></strong>
    <strong>{m['primary']+m['secondary']:,.0f}<span>Broken bonds</span></strong>
    <strong>{g['total']['rgb_sse']:,}<span>Summed squared RGB error</span></strong></div>
    <h2>Damage after the camera returns</h2>
    <div class="two"><figure><img alt="Street corner before the main collision" src="{d}/ppt_0.png"><figcaption>Frame 1 · Approach</figcaption></figure>
    <figure><img alt="Visible breakage and debris after the ball has gone" src="{d}/ppt_299.png"><figcaption>Frame 300 · Same camera</figcaption></figure></div>
    <h2>Accuracy by shot</h2><p>We compared 1280 × 720 RGB frames before encoding. The damage test hides the ball and includes pixels that differ from the intact city in either simulation. Infinite PSNR means zero measured pixel error.</p>
    <div class="wrap"><table><tr><th>Camera</th><th>Frames</th><th>Changed area¹</th><th>RGB PSNR</th><th>Damage PSNR</th></tr>'''
    for name,row in zip(['Street','Chase','Elevated','Return'],g['shots']):
        page+=f'<tr><td>{name}</td><td>{row["frames"]}</td><td>{row["damage_px"]*100/row["pixels"]:.2f}%</td><td>{db(row["psnr_db"])}</td><td>{db(row["damage_psnr_db"])}</td></tr>'
    page+='''</table></div><p>¹ Average share of pixels in the damage mask across the shot.</p>
    <h2>End-to-end cost</h2><div class="wrap"><table>
    <tr><th>Solver</th><th>Setup</th><th>10 s run</th><th>P95</th><th>Worst</th><th>Late frames²</th><th>Peak VRAM</th><th>Peak RAM</th></tr>'''
    for name,x in [('PPT',m),('Full',ref)]:
        with (f/(x['solver']+'.csv')).open() as src:
            late=sum(float(r['ms'])>1000/30 for r in csv.DictReader(src))
        page+=f'''<tr><td>{name}</td><td>{x['setup_s']:.2f} s</td><td>{x['seconds']:.2f} s</td><td>{x['p95_ms']:.1f} ms</td><td>{x['worst_ms']:.1f} ms</td>
        <td>{late} / 300</td><td>{x['peak_vram_bytes']/2**30:.2f} GiB</td><td>{x['peak_rss_bytes']/2**30:.2f} GiB</td></tr>'''
    page+=f'''</table></div><p>² Frames taking more than 33.33 ms. The videos play at a uniform 30 FPS. Timings include physics, page faults, rendering and readback after initial loading. Memory peaks are sampled per process. Other work shared the GPU.</p>
    <p>Each original cell belongs to a one-metre group with a breakable anchor. Spherical contacts release moving groups. The reference checks every group each tick. Both solvers use the same simplified physics, including a fixed ground plane. Their agreement measures numerical fidelity to that model.</p>
    <nav><a style="margin:0" href="{d}/ppt.csv">PPT timings</a> · <a style="margin:0" href="{d}/full.csv">Full timings</a> · <a style="margin:0" href="{d}/scores.csv">Shot scores</a></nav></section>'''
page+='''<script>
const tabs=document.querySelectorAll('button[data-d]');
tabs.forEach(b=>b.onclick=()=>{
  tabs.forEach(t=>t.setAttribute('aria-pressed',String(t===b)));
  document.querySelectorAll('section').forEach(s=>{s.hidden=s.id!=='d'+b.dataset.d;if(s.hidden)s.querySelector('video').pause()});
});
document.querySelectorAll('button[data-t]').forEach(b=>b.onclick=()=>{
  const v=b.closest('section').querySelector('video');
  v.currentTime=Number(b.dataset.t); v.play();
});
</script></html>'''
(root/'index.html').write_text(page)
