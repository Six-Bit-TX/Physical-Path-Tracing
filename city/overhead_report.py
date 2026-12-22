"""Check the matched trial records and write the offline MatrixCity viewer."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


PIXELS = 2904 * 3400
METHODS = ("indexed", "sweep", "coarse_indexed", "coarse")
LABELS = ("Full · street bins", "Full · swept contacts", "No debris · street bins",
          "No debris · swept contacts")


def psnr(sse, n):
    return 10 * math.log10(3 * 255**2 * n / sse) if sse else float("inf")


def analyze(folder):
    rows = list(csv.DictReader((folder/"paired.csv").open()))
    stats = {}
    for kind, size in (("physics", 256), ("physics", 1024), ("physics", 2048), ("frames", 2048)):
        chosen = [r for r in rows if r["kind"] == kind and int(r["balls"]) == size and int(r["repeat"]) >= 0]
        assert all(int(r["ticks"]) == 10240 for r in chosen)
        assert len({(r["broken"], r["contacts"]) for r in chosen}) == 1
        assert len({r["grain"] for r in chosen if r["method"] in METHODS[:2]}) == 1
        ms = {k: [float(r["ms"]) for r in chosen if r["method"] == k] for k in METHODS}
        count = len(ms["indexed"])
        assert count and all([int(r["repeat"]) for r in chosen if r["method"] == k] == list(range(count)) for k in METHODS)
        med = {k: median(x) for k, x in ms.items()}
        ratios = {}
        for a, b in (("indexed", "sweep"), ("sweep", "coarse"), ("indexed", "coarse"),
                     ("coarse_indexed", "coarse")):
            r = [x/y for x, y in zip(ms[a], ms[b])]
            ratios[a+"_over_"+b] = dict(ratio_of_medians=med[a]/med[b], paired_median=median(r),
                                        paired_range=[min(r), max(r)], wins=sum(i>1 for i in r))
        ref = next(r for r in chosen if r["method"] == "indexed")
        stats[f"{kind}_{size}"] = dict(ms=med, ratios=ratios, trials=count,
                                       **{k:int(ref[k]) for k in ("contacts","broken","direct","grain")})
    audit = [{k:int(v) for k,v in row.items()} for row in csv.DictReader((folder/"audit.csv").open())]
    assert [r["tick"] for r in audit] == list(range(4,10241,4))
    assert all(r["changed"] <= r["foreground"] <= PIXELS and 0 <= r["ten_pixels"] <= r["visible_balls"] <= 2048 for r in audit)
    for key in ("sse","blank_sse"):
        for region in ("frame", "foreground"):
            counts = [PIXELS if region=="frame" else r["foreground"] for r in audit]
            losses = [r[key] for r in audit]
            value = psnr(sum(losses),sum(counts))
            worst = min(psnr(e,n) for e,n in zip(losses,counts))
            stats[f"{key}_{region}_psnr_db"] = dict(pooled=value, worst=worst)
    stats["means"] = {k:mean(r[k] for r in audit) for k in audit[0] if k not in ("tick","sse","blank_sse")}
    stats["visits"] = {s.split()[0]:int(s.split()[-1]) for s in (folder/"verification.txt").read_text().splitlines() if "candidate visits" in s}
    checks = (folder/"render_check.txt").read_text().splitlines()
    assert len(checks)==3 and all(s.endswith("mismatches 0") for s in checks[-2:])
    return stats, audit


def page(data, audit):
    timings = ""
    for method,label in zip(METHODS,LABELS):
        timings += f'<tr><th>{label}</th>'
        for scope in ("physics_2048","frames_2048"):
            timings += f'<td>{data[scope]["ms"][method]:,.1f} ms</td>'
        timings += '</tr>'
    compact = [[round(psnr(r["sse"],PIXELS),2), round(psnr(r["sse"],r["foreground"]),2),
                r["visible_balls"],r["moving_px"],r["settled_px"]] for r in audit]
    return TEMPLATE.replace("@TIME@",timings).replace("@DATA@",json.dumps(compact,separators=(",",":"))).replace(
        "@N@",str(data["frames_2048"]["trials"])).replace("@PSNR@",f'{data["sse_frame_psnr_db"]["pooled"]:.2f}').replace(
        "@MASK@",f'{data["sse_foreground_psnr_db"]["pooled"]:.2f}').replace(
        "@EMPTY@",f'{data["blank_sse_frame_psnr_db"]["pooled"]:.2f}')


TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Physical Path Tracing · Citywide observation</title>
<style>
:root{color-scheme:dark}body{margin:0;background:#0a1119;color:#ecf2f8;font:17px/1.54 system-ui,sans-serif}
main{max-width:1180px;width:93%;margin:40px auto}nav,header,.metrics{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px 20px}
header{color:#68e8d5;letter-spacing:.14em;font-size:13px;font-weight:650}
h1,h2{letter-spacing:-.04em;line-height:1.1;margin:18px 0}h1{font-size:clamp(31px,4.7vw,57px)}h2{font-size:30px}
a,b{color:#79e4d4}p{color:#b5c5d5;max-width:82ch}video{width:100%;aspect-ratio:1.6;display:block;background:#0a1119}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th{text-align:left;font-weight:500}td,th{padding:13px 8px;border-bottom:1px solid #304052}td,th:not(:first-child){text-align:right}
thead{color:#92afc7}section{border-top:1px solid #344355;padding:18px 0 30px;margin-top:28px}
.metrics{background:#12202e;padding:14px 20px;border-radius:8px}.metrics span{font-size:13px;color:#aac1d1}
strong{display:block;font:600 22px/1.6 ui-monospace,monospace;color:#fff}small{color:#9fb5ca}nav{justify-content:flex-start}
@media(max-width:640px){table{font-size:13px}main{margin-top:20px}.metrics span{width:42%}}
</style><main>
<header><span>PHYSICAL PATH TRACING</span><span>MATRIXCITY / 10,240 TICKS</span></header>
<h1>How much can a citywide camera miss?</h1>
<p>Two balls share each of 1,024 streets. The left view covers the full city. The right enlarges the same pixels around the northern waterfront. The recording shows the full debris simulation.</p>
<video id="film" controls preload="metadata" playsinline poster="overhead.jpg" src="overhead.mp4"></video>
<div class="metrics">
<span>Visible balls<strong id="n"></strong></span><span>Moving debris pixels<strong id="moving"></strong></span><span>Settled debris pixels<strong id="still"></strong></span>
<span>Whole frame<strong id="all"></strong></span><span>Changed region<strong id="mask"></strong></span>
</div>
<p>Scrub to see how the error changes if we drop all loose debris. Both PSNR readings use the raw 2,904 × 3,400 image before contrast adjustments and video compression. The film plays at 4× speed.</p>
<section><h2>A static city can pass 25 dB</h2>
<p>The intact city with no balls scores <b>@EMPTY@ dB</b> against the full run. Keeping the balls and damage but dropping debris scores <b>@PSNR@ dB</b>. On pixels changed from the intact city in either simulation, that drops to <b>@MASK@ dB</b>. This region includes the persistent tracks.</p>
<p>Both contact searches reproduce the same raw RGB, depth and surface class on every ray. The faster approximation preserves ball motion and release times because the model excludes feedback from loose debris to the balls.</p></section>
<section><h2>Time to simulate 85.33 seconds</h2>
<table><thead><tr><th>GPU method</th><th>Physics only</th><th>With 2,560 frames</th></tr></thead><tbody>@TIME@</tbody></table>
<p>Median of @N@ interleaved GPU runs on a shared RTX PRO 6000. The second column of times includes GPU rendering and RGB output. The two workloads use different step batches. Initial indexing, transfers to the host and video encoding are excluded.</p>
<small>The simulation constrains each pair to its 128 m lane. The overhead camera uses one vertical ray per 2 m pixel and opaque first hits. The street simulation uses a controlled pressure network between lanes.</small></section>
<nav><a href="overhead.mp4">Film</a><a href="paired.csv">GPU trials</a><a href="audit.csv">All camera samples</a><a href="summary.json">Summary</a><a href="render_check.txt">Pixel comparison</a></nav>
<script>
const v=document.getElementById('film'),samples=@DATA@;
function update(t){
const a=samples[Math.min(samples.length-1,Math.floor(t*30)*4+3)];
['n','moving','still'].forEach((id,i)=>document.getElementById(id).textContent=a[i+2].toLocaleString('en-US'));
['all','mask'].forEach((id,i)=>document.getElementById(id).textContent=a[i].toFixed(2)+' dB')
}
update(0);
if(v.requestVideoFrameCallback){
function next(_,frame){update(frame.mediaTime);v.requestVideoFrameCallback(next)}
v.requestVideoFrameCallback(next)
}
v.addEventListener('seeked',()=>update(v.currentTime));
if(!v.requestVideoFrameCallback)v.addEventListener('timeupdate',()=>update(v.currentTime));
</script></main></html>"""

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    dest=parser.parse_args().folder
    stats,frames=analyze(dest)
    (dest/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    (dest/"index.html").write_text(page(stats,frames))
    for key,value in stats.items():
        print(key,value.get("ms",value))
