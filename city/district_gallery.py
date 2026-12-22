"""Build a self-contained results page for the district sweep.

python3 -B district_gallery.py results/districts

Keep index.html and the three *_1024 folders with their MP4, JPG and PNG files together.
Figures and playback controls are embedded, as are optional measurements
from full_districts.csv, control.json, crossover.json and physics.csv.
"""
import argparse
import csv
from html import escape
import json
import math
from pathlib import Path

SCENARIOS = {
    "independent": ("Independent", "Each ball rolls through its own district. Nothing crosses the boundary, so only district 0 can affect the camera."),
    "weak": ("Weak coupling", "Pulses travel in both directions, losing strength every 64 m. Each hop takes 8 s, so at most seven hops can reach the camera in 60 s."),
    "strong": ("Strong coupling", "Pulses still travel between districts. Open lanes also connect pairs of neighbours. The blue ball from district 1 rolls into district 0 and strikes the orange ball."),
}
SIZES = (1, 4, 16, 64, 256, 1024)
STAGES = {"interleaved": "Interleaved", "repeats": "Physics repeats",
          "seconds": "Live total", "physics_s": "Live physics"}
SHOTS = (("Fixed A", 0, 360), ("Chase", 360, 1080), ("Fixed B", 1080, 1440), ("Return", 1440, 1800))
MINT, AMBER, MUTED = "#54e0cb", "#ffbf73", "#a4b5c6"


def read_case(root, scenario, districts):
    folder = root / f"{scenario}_{districts}"

    def read(name):
        path = folder / f"{name}.json"
        record = json.loads(path.read_text())
        if (record["scenario"], record["districts"]) != (scenario, districts):
            raise ValueError(f"Case mismatch in {path}")
        return record

    ppt, full = read("ppt"), read("full")
    if (ppt["particles"] != full["particles"] or full["simulated_districts"] != districts
            or not 1 <= ppt["simulated_districts"] <= districts):
        raise ValueError(f"World mismatch in {folder}")
    for solver in (ppt, full):
        if not all(math.isfinite(solver[k]) and solver[k] > 0 for k in ("seconds", "physics_s")):
            raise ValueError(f"Expected positive measured times in {folder}")
    return ppt, full


def add_trials(root, sweep):
    """Publish a timing mode only once every point has a matched pair."""
    pairs = {(s, n): pair for s, cases in sweep.items() for n, pair in zip(SIZES, cases)}
    notes = ["Changing load on the shared GPU affected the original live runs."]

    def attach(key, stage, ppt, full):
        for solver, seconds in zip(pairs[key], (ppt, full)):
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"Invalid {stage} time for {key}")
            solver[stage] = seconds

    paths = {k: root / f"{k[0]}_{k[1]}" / "crossover.json" for k in pairs}
    if all(p.is_file() for p in paths.values()):
        blocks = set()
        for key, path in paths.items():
            trial = json.loads(path.read_text())
            if ((trial["scenario"], trial["districts"]) != key or trial["frames"] != 1800
                    or not trial["exact_rgb"] or not trial["exact_bare"]):
                raise ValueError(f"Unmatched interleaved run in {path}")
            blocks.add(trial["block"])
            attach(key, "interleaved", trial["seconds"]["ppt"], trial["seconds"]["full"])
        if len(blocks) != 1:
            raise ValueError("Mixed interleaved block lengths")
        notes.append(f"Interleaved timings sum matched {blocks.pop()}-frame blocks, with each solver first half the time.")

    path = root / "physics.csv"
    if path.is_file():
        with path.open(newline="") as f:
            rows = {(r["scenario"], int(r["districts"])): r for r in csv.DictReader(f)}
        if pairs.keys() <= rows.keys():
            reps = {int(rows[k]["repetitions"]) for k in pairs}
            if len(reps) != 1 or min(reps) <= 0:
                raise ValueError(f"Unequal or missing physics repeats in {path}")
            for key in pairs:
                r = rows[key]
                attach(key, "repeats", float(r["ppt_median_s"]), float(r["full_median_s"]))
                speedup = float(r["speedup_median"])
                if not math.isfinite(speedup) or speedup <= 0:
                    raise ValueError(f"Invalid paired speedup for {key}")
                pairs[key][0]["paired_speedup"] = speedup
            notes.append(f"Physics repeats show each solver’s median time and the median of {reps.pop()} paired speedups per size.")
    return " ".join(notes)


def read_scores(folder, scenario, districts):
    scores = json.loads((folder / "scores.json").read_text())
    if ((scores["scenario"], scores["districts"], scores["frames"], scores["fps"])
            != (scenario, districts, 1800, 30)
            or [(s["start_frame"], s["end_frame_exclusive"]) for s in scores["shots"]]
            != [(a, b) for _, a, b in SHOTS]):
        raise ValueError(f"Unexpected shot boundaries or metadata in {folder}")
    return scores


def read_movie(root, scenario):
    folder = root / f"{scenario}_{SIZES[-1]}"
    movie = folder / "comparison.mp4"
    if not movie.stat().st_size:
        raise ValueError(f"Empty video in {folder}")
    scores = read_scores(folder, scenario, SIZES[-1])
    for method in ("ppt", "full"):
        with (folder / f"{method}.csv").open(newline="") as f:
            timing = [float(r["ms"]) for r in csv.DictReader(f)]
        if len(timing) != scores["frames"] or not all(math.isfinite(t) and t > 0 for t in timing):
            raise ValueError(f"Missing or invalid {method} frame timings in {folder}")
        for shot, (_, a, b) in zip(scores["shots"], SHOTS):
            shot[method] = sum(timing[a:b]) / 1000
    return scores


def ticks(sweep, stage):
    """Use a common logarithmic axis across scenarios for each time metric."""
    times = [m[stage] for cases in sweep.values() for pair in cases for m in pair]
    lo, hi = min(times), max(times)
    step = math.ceil((math.log10(hi) - math.log10(lo)) / 5)
    multiples = (1, 2, 5) if hi / lo < 100 else (1,)
    values = [k * 10**e for e in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + max(2, step),
                                       max(1, step)) for k in multiples]
    while values[1] <= lo:
        values.pop(0)
    while len(values) > 2 and values[-2] >= hi:
        values.pop()
    return values


def chart(cases, stage, levels):
    """Keep SVG styling intrinsic so it also works as a standalone download."""
    def y(t):
        return 207 - 175 * math.log(t / levels[0]) / math.log(levels[-1] / levels[0])

    xs = [58 + 100 * i for i in range(len(cases))]
    label = f'{SCENARIOS[cases[0][0]["scenario"]][0]} · {STAGES[stage]} seconds'
    out = [f'<svg viewBox="0 0 612 254" xmlns="http://www.w3.org/2000/svg" role="img" '
           f'aria-label="{label} by district count, both axes logarithmic" '
           f'font-family="Inter,system-ui,sans-serif" font-size="13" fill="{MUTED}">',
           '<rect width="612" height="254" rx="8" fill="#111b27"/>',
           f'<text x="15" y="19" fill="#f3f7fb">{label}</text>',
           f'<text x="354" y="19" fill="{MINT}">● PPT</text>',
           f'<text x="433" y="19" fill="{AMBER}">◆ Indexed full</text>']
    for t in levels:
        out.extend([f'<path d="M49 {y(t):.2f}H586" stroke="#304050"/>',
                    f'<text x="41" y="{y(t)+4:.2f}" text-anchor="end">{t:g}</text>'])
    for x, n in zip(xs, SIZES):
        out.append(f'<text x="{x}" y="227" text-anchor="middle">{n:,}</text>')
    out.append('<text x="306" y="246" text-anchor="middle">Districts</text>')
    for method, color in [(1, AMBER), (0, MINT)]:
        points = [(x, y(pair[method][stage])) for x, pair in zip(xs, cases)]
        coords = " ".join(f"{x},{b:.2f}" for x, b in points)
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{coords}"/>')
        for x, b in points:
            if method:
                out.append(f'<path fill="{color}" d="M{x} {b-7:.2f}l7 7-7 7-7-7Z"/>')
            else:
                out.append(f'<circle cx="{x}" cy="{b:.2f}" r="4.5" fill="{color}" '
                           'stroke="#111b27" stroke-width="1.4"/>')
    return "".join(out) + "</svg>"


def diagram(scenario, count):
    """Show the observed end of the chain, including all potentially active districts."""
    out = [f'<svg viewBox="0 0 480 64" role="img" aria-label="Observed district 0 at left. '
           f'PPT simulates {count} of 1,024 districts.">']
    for i in range(16):
        x = 2 + 28 * i
        color = MINT if i < count else "#607589"
        if i and scenario != "independent":
            out.append(f'<path d="M{x-9} 16H{x}" stroke="{color}" stroke-dasharray="2 2"/>')
        if i % 2 and scenario == "strong":
            out.append(f'<path d="M{x-9} 13H{x}M{x-9} 19H{x}" stroke="{color}"/>')
        out.append(f'<rect x="{x}" y="5" width="19" height="22" rx="3" stroke="{color}" '
                   f'fill="{color}" fill-opacity="{.23 if i < count else .06}"/>')
        if not i or (i == 1 and scenario == "strong"):
            ball = "#63aeff" if i else "#ff9a4e"
            out.append(f'<circle cx="{x+9.5}" cy="16" r="6" fill="{ball}"/>')
        out.append(f'<text x="{x+9.5}" y="40" text-anchor="middle" fill="{color}">{i}</text>')
    out.extend([f'<text x="452" y="18" fill="{MUTED}">…</text>',
                f'<text x="2" y="61" fill="{AMBER}" font-size="13">Observed ball in district 0</text>',
                f'<text x="478" y="61" text-anchor="end" fill="{MINT}" font-size="13">'
                f'PPT simulates {count:,} of 1,024</text></svg>'])
    return "".join(out)


def db(value):
    if value is None:
        return "—"
    return "∞" if value == "inf" else f"{value:.2f} dB"


def seconds(value):
    return f"{value:.3f}" if value < 1 else f"{value:,.2f}"


def speedup(ppt, full, stage):
    # As in district_repeat.summarize, preserve pairs when computing speedup.
    return ppt["paired_speedup"] if stage == "repeats" else full[stage] / ppt[stage]


def scale_table(cases, stage, min_rgb):
    rows = []
    for ppt, full in cases:
        p, f = ppt[stage], full[stage]
        rows.append(f'<tr><th scope="row">{ppt["districts"]:,}</th><td>{ppt["particles"]:,}</td>'
                    f'<td>{ppt["simulated_districts"]:,}</td><td>{seconds(p)}</td>'
                    f'<td>{seconds(f)}</td><td>{speedup(ppt, full, stage):.2f}×</td>'
                    f'<td>{min_rgb[ppt["districts"]]}</td></tr>')
    return f"""<div class="scroll" role="region" aria-label="{STAGES[stage]} time by world size" tabindex="0">
    <table><thead><tr><th>Districts</th><th>Particles</th><th>In PPT</th>
    <th class="ppt">PPT (s)</th><th class="full">Full (s)</th><th>Speedup</th><th>Min RGB</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>"""


def shot_table(scores):
    rows = []
    for shot, (name, _, _) in zip(scores["shots"], SHOTS):
        p, f = shot["ppt"], shot["full"]
        rows.append(f'<tr><th scope="row">{name}</th><td>{seconds(p)}</td><td>{seconds(f)}</td>'
                    f'<td>{f/p:.2f}×</td><td>{100*shot["damage_px"]/shot["pixels"]:.2f}%</td>'
                    f'<td>{db(shot["psnr_db"])}</td><td>{db(shot["damage_psnr_db"])}</td></tr>')
    return f"""<div class="scroll" role="region" aria-label="Camera shot timing and error" tabindex="0">
    <table><thead><tr><th>Shot</th><th class="ppt">PPT (s)</th><th class="full">Full (s)</th>
    <th>Speedup</th><th>Changed</th><th>RGB PSNR</th><th>Damage PSNR</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>"""


def timing_table(ppt, full):
    rows = []
    for name, cls, m in (("PPT", "ppt", ppt), ("Indexed full", "full", full)):
        rows.append(f'<tr><th scope="row" class="{cls}">{name}</th><td>{m["fps"]:.1f}</td>'
                    f'<td>{m["p95_ms"]:.2f}</td><td>{m["worst_ms"]:.2f}</td>'
                    f'<td>{m["late_frames"]:,}</td><td>{m["peak_vram_bytes"]/2**30:.2f}</td></tr>')
    return f"""<div class="scroll" role="region" aria-label="Frame times and memory" tabindex="0">
    <table><thead><tr><th>Solver</th><th>FPS</th><th>P95 (ms)</th><th>Worst (ms)</th>
    <th>Late</th><th>GiB</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"""


def activity(folder, ppt, full):
    path = folder / "full_districts.csv"
    if not path.exists():
        return ""
    fields = ("first_break_tick", "broken", "direct", "grain_contacts", "ball_contacts")
    data = []
    with path.open(newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            values = [int(float(row[k])) for k in fields]
            if (int(row["district"]) != i or not 0 <= values[0] <= 7200
                    or (values[0] < 7200) != bool(values[1])):
                raise ValueError(f"Bad district or first release at row {i} in {path}")
            data.append(values)
    if len(data) != 1024 or sum(r[1] for r in data) != full["broken"]:
        raise ValueError(f"Inconsistent district totals in {path}")
    return f"""
  <details hidden data-map="{json.dumps(data, separators=(',', ':'))}" data-count="{ppt['simulated_districts']}">
    <summary>Inspect all 1,024 districts <small>· {full['broken']:,} particles released in the indexed run</small></summary>
    <div class="matrix">
      <canvas width="640" height="640" aria-label="First releases in district ID order. Use the district number to inspect a cell."></canvas>
      <div>
        <h2 data-progress></h2>
        <p>Select a cell or enter its ID. District IDs run left to right, then top to bottom.
           Cell positions are independent of real geography.
           A cell turns <b class="full">amber</b> at the first particle release and stays lit.
           <b class="ppt">Mint outlines</b> mark districts simulated by PPT.</p>
        <div class="transport"><button data-play>Play</button>
          <input data-frame type="range" min="0" max="1799" value="0" aria-label="Video frame">
          <output data-clock></output></div>
        <label>District <input data-id type="number" min="0" max="1023" value="1023"></label>
        <strong data-method></strong>
        <p data-event></p>
        <p data-totals></p>
      </div>
    </div>
  </details>"""


def control_panel(folder, scenario, full, scores):
    path = folder / "control.json"
    if scenario == "independent" or not path.exists():
        return ""
    c = json.loads(path.read_text())
    if ((c["scenario"], c["districts"], c["simulated_districts"], c["frames"], c["fps"])
            != (scenario, 1024, 1, 1800, 30) or c["poses_sha256"] != full["poses_sha256"]
            or c["sha256"]["full.rgb"] != scores["sha256"]["full.rgb"]):
        raise ValueError(f"Control and video reference differ in {folder}")

    example = folder/"example.json"
    photos = ""
    if example.exists():
        at = json.loads(example.read_text())
        photos = f"""<div class="split" style="grid-column:1/-1">
          <div><p>Indexed and PPT · {at['time_s']:.2f} s</p>
          <a href="{folder.name}/indexed.png"><img alt="The tracked ball with off-screen influences"
             loading="lazy" style="width:100%" src="{folder.name}/indexed.png"></a></div>
          <div><p>District 0 alone · same camera · {at['psnr_db']:.2f} dB</p>
          <a href="{folder.name}/isolated.png"><img alt="Only the observer district simulated"
             loading="lazy" style="width:100%" src="{folder.name}/isolated.png"></a></div></div>"""

    def distance(x):
        return f"{x:.2f} m" if x >= 1 else f"{x * 100:.2f} cm"

    def cell(value):
        warn = ' class="full"' if value is not None and float(value) <= 25 else ""
        return f'<td{warn}>{db(value)}</td>'

    samples = [(name, s) for (name, _, _), s in zip(SHOTS, c["shots"])]
    event = f'The first pulse reaches district 0 at {c["first_weak_arrival_s"]:.2f} s.'
    if scenario == "strong":
        samples.append(("Contact ±1 s", c["contact_window"]))
        event = (f'The isolated road ends at 64 m. It misses the collision at {c["first_contact_s"]:.2f} s.')
    rows = []
    for name, s in samples:
        rows.append(f'<tr><th scope="row">{name}</th>{cell(s["psnr_db"])}'
                    f'{cell(s["foreground_psnr_db"])}<td>{distance(s["max_position_error_m"])}</td></tr>')
    return f"""
  <section class="split control">
    <div>
      <h2>What if we simulate district 0 alone?</h2>
      <p>In a separate test, we replay the same cameras with neighbours removed and compare the result with the
         indexed run. {event}</p>
      <p>The orange ball deviates by up to <b class="full">{distance(c['max_position_error_m'])}</b>
         at {(c['max_position_error_frame']+1)/30:.2f} s.
         The foreground score includes balls, shadows and damage where either image differs from
         the intact city by at least 8 levels in an RGB channel. Amber marks scores at or below 25 dB.</p>
    </div>
    <div class="scroll" role="region" aria-label="Isolated district compared with the indexed solver" tabindex="0">
      <table><thead><tr><th>Isolation test</th><th>RGB PSNR</th><th>Foreground PSNR</th><th>Max error</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table>
    </div>
    {photos}
  </section>"""


def panel(root, scenario, cases, axes, total, note):
    name, description = SCENARIOS[scenario]
    ppt, full = cases[-1]
    scores = read_movie(root, scenario)
    shots = scores["shots"]
    min_rgb = {}
    for n in SIZES:
        folder = root / f"{scenario}_{n}"
        if (folder / "scores.json").exists():
            run = scores if n == SIZES[-1] else read_scores(folder, scenario, n)
            min_rgb[n] = db(min((s["psnr_db"] for s in run["shots"]), key=float))
        else:
            min_rgb[n] = "—"
    exposed = min(scores["min_exposed_return_px"].values())
    visible = (f"At least {exposed:,} pixels showed damage clear of the balls and shadows "
               "in both runs on every return frame." if exposed else
               "Some return frames had no visible damage clear of the balls and shadows.")
    grade = ("All four shots exceed 25 dB RGB PSNR." if scores["pass_rgb"] else
             "At least one shot missed the 25 dB RGB target.")
    controls = []
    for s, (label, a, _) in zip(shots, SHOTS):
        controls.append(f'<button data-time="{a//30}"><small>00:{a//30:02d}</small> {label}'
                        f'<span>{s["full"]/s["ppt"]:.2f}× · {db(s["psnr_db"])}</span></button>')
    figures = []
    toggles = []
    for stage in axes:
        toggles.append(f'<button data-stage="{stage}">{STAGES[stage]}</button>')
        figures.append(f'<div data-plot="{stage}" class="split">'
                       f'{chart(cases, stage, axes[stage])}{scale_table(cases, stage, min_rgb)}</div>')
    physics = "repeats" if "repeats" in axes else "physics_s"
    physics_label = "Paired physics speedup" if physics == "repeats" else "Live physics speedup"
    folder = root / f"{scenario}_1024"
    movie = f"{folder.name}/comparison.mp4"
    poster = f'poster="{folder.name}/poster.jpg"' if (folder / "poster.jpg").is_file() else ""
    detail = ""
    if scenario == "strong":
        hits = ppt["ball_contacts"]
        detail = f'The tracked ball made {hits:,} contact{"s" if hits != 1 else ""} with its neighbour. '
    gpu = escape(ppt.get("gpu", ""))
    return f"""
<article data-case="{scenario}" aria-label="{name}">
  <div class="intro split">
    <div><h2>{name} <small>· Live run · 1,024 districts</small></h2><p>{description}</p></div>
    {diagram(scenario, ppt["simulated_districts"])}
  </div>
  <video controls playsinline muted preload="none" {poster} aria-label="{name}, PPT and indexed full simulation side by side"
         src="{movie}"></video>
  <nav aria-label="Play a camera shot, with live total speedup and RGB PSNR">
    {''.join(controls)}
    <a href="{movie}" download="MatrixCity-{scenario}-1024.mp4">Save MP4 ↓</a>
  </nav>
  <p class="full" role="alert" hidden>Unable to play the comparison. Check the local MP4 or open it in a video player.</p>
  <dl>
    <div><dt>{STAGES[total]} speedup</dt><dd class="ppt">{full[total]/ppt[total]:.2f}×</dd>
      <small>{seconds(ppt[total])} s vs {seconds(full[total])} s</small></div>
    <div><dt>{physics_label}</dt><dd>{speedup(ppt, full, physics):.2f}×</dd>
      <small>{seconds(ppt[physics])} s vs {seconds(full[physics])} s</small></div>
    <div><dt>Live PPT throughput</dt><dd>{ppt["fps"]:.1f} <span>FPS</span></dd>
      <small>{ppt["late_frames"]:,} late frames of 1,800</small></div>
    <div><dt>Particles in PPT</dt><dd>{ppt["simulated_particles"]:,}</dd>
      <small>of {ppt["particles"]:,} in the world</small></div>
  </dl>
  {activity(folder, ppt, full)}
  <section>
    <div class="row">
      <div class="title"><h2>Time as the city grows</h2><a data-save download>Save SVG ↓</a></div>
      <div class="tools" role="group" aria-label="Timing to compare">
        {''.join(toggles)}
      </div>
    </div>
    {''.join(figures)}
    <p class="method">{note}</p>
    <p>Each step quadruples the number of active districts. Both axes use logarithmic scales shared across scenarios.
       The indexed solver advances all districts. “In PPT” counts the districts that PPT advances.
       Speedup divides indexed time by PPT time. Values below 1× favour the indexed solver.
       Min RGB is the lowest shot PSNR for each world size.</p>
    <p>These nonoverlapping MatrixCity crops form a synthetic network. The observation window stays at 60 s.
       Longer runs can involve more districts. Both methods use the same indexed physics.
       This comparison measures the benefit of skipping unreachable districts.
       Applying the same selection to the indexed solver could yield the same savings.</p>
  </section>
  {control_panel(folder, scenario, full, scores)}
  <section class="split">
    <div>
      <h2>Live camera shots <small>· 1,024 districts</small></h2>
      {shot_table(scores)}
      <p>{grade} {visible}</p>
      <p>PSNR compares RGB frames before video compression. The damage test hides balls and shadows.
         It includes every pixel that differs from the intact view in either run. ∞ means identical pixels.
         A dash in the damage column means the mask was empty.</p>
    </div>
    <div>
      <h2>Live frame times and memory <small>· 1,024 districts</small></h2>
      {timing_table(ppt, full)}
      <p>{gpu} · Each solver renders only district 0. Real-time throughput requires 30 FPS.
         A late frame takes over 33⅓ ms. P95 is the 95th percentile. Memory is peak GPU use.</p>
      <p>Live totals include planning, simulation, rendering and readback.
         They exclude loading, setup, grading and video encoding.</p>
      <p>{detail}In district 0, PPT recorded {ppt["local_broken"]:,} breaks and the indexed solver recorded {full["local_broken"]:,}.
         The indexed solver recorded {full["broken"]:,} across the city.
         At full resolution, the same particle handles collisions and contributes colour and opacity to camera rays.</p>
    </div>
  </section>
</article>"""


def build(root):
    sweep = {s: [read_case(root, s, n) for n in SIZES] for s in SCENARIOS}
    note = add_trials(root, sweep)
    axes = {k: ticks(sweep, k) for k in STAGES
            if all(k in m for cases in sweep.values() for pair in cases for m in pair)}
    total = "interleaved" if "interleaved" in axes else "seconds"
    controls = []
    for scenario, (name, _) in SCENARIOS.items():
        ppt, full = sweep[scenario][-1]
        controls.append(f'<button data-choose="{scenario}">{name} '
                        f'<b>{full[total]/ppt[total]:.2f}×</b></button>')
    panels = "".join(panel(root, s, sweep[s], axes, total, note) for s in ("strong", "weak", "independent"))
    return (PAGE.replace("__CONTROLS__", "".join(controls)).replace("__DEFAULT__", total)
            .replace("__HEADLINE__", STAGES[total]).replace("__PANELS__", panels))


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>Physical Path Tracing · MatrixCity district scaling</title>
<style>
:root{--bg:#0b1017;--panel:#111b27;--line:#293846;--muted:#a4b5c6;--mint:#54e0cb;--amber:#ffbf73}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0 auto;max-width:1390px;padding:24px clamp(14px,3vw,44px);background:var(--bg);color:#f3f7fb;
     font:15px/1.5 Inter,system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p,dl,dd{margin:0}
h1,h2,dd{letter-spacing:-.035em;line-height:1.22}
h1{font-size:clamp(24px,2.25vw,32px)}h2{font-size:20px}
small,p,dt,.tools,nav{font-size:13px;color:var(--muted)}
small{letter-spacing:0;font-weight:450}p{margin-top:7px}
header,.row,.toolbar,.tools,nav{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,.row,.toolbar,nav{justify-content:space-between}
header{padding-bottom:18px;border-bottom:1px solid var(--line)}
header small{display:block;margin-top:4px}
.ppt{color:var(--mint)}.full{color:var(--amber)}
button,a{font:inherit;color:inherit;cursor:pointer;touch-action:manipulation}
button{background:transparent;border:1px solid transparent;border-radius:6px;padding:8px 14px;white-space:nowrap}
button:hover{background:#203344;color:white}
:focus-visible{outline:2px solid var(--mint);outline-offset:2px}
a{text-decoration:none;padding:7px;color:var(--muted)}a:hover{color:var(--mint)}
button[aria-pressed=true]{background:var(--mint);color:#052723;font-weight:650}
.toolbar{margin:14px 0;gap:6px}
.tools,nav{padding:4px;border:1px solid var(--line);border-radius:8px;gap:3px;background:var(--panel)}
.toolbar .tools{font-size:14px}
.tools b{font-size:12px;margin-left:6px}
.split{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:28px}
.intro{margin:17px 0;align-items:center}
svg{width:100%;display:block}
.intro svg{width:min(100%,510px);justify-self:end;font-size:11px}
video{display:block;background:var(--panel);width:100%;aspect-ratio:2568/872;border-radius:8px 8px 0 0}
video:not([poster]):not([data-loaded]){height:64px}
nav{border-radius:0 0 8px 8px}
nav button{color:#f3f7fb;font-weight:600;flex:auto;padding:5px 9px}
nav button small{font-size:12px;margin-right:5px}
nav span{font-size:12px;font-weight:450;margin-left:10px;color:var(--muted)}
nav button[aria-current=true]{background:#1d353b;color:var(--mint)}
dl{display:grid;grid-template-columns:repeat(4,1fr);margin:22px 0 26px;gap:16px}
dl div{padding-left:clamp(12px,2vw,30px);border-left:1px solid var(--line)}
dl div:first-child{padding-left:0;border:0}
dd{font-size:clamp(22px,2.12vw,31px);font-weight:620;margin:4px 0}
dd span{font-size:16px;font-weight:500}
section{padding:24px 0;border-top:1px solid var(--line)}
details{padding:12px 16px;background:var(--panel);border-radius:8px;margin:0 0 22px;font-size:14px}
summary{cursor:pointer;font-weight:600}summary::marker{color:var(--mint)}
.matrix{display:grid;grid-template-columns:minmax(220px,310px) minmax(0,1fr);align-items:center;gap:24px;margin:18px 0 4px}
canvas{width:100%;max-width:340px;cursor:crosshair}
.matrix p{max-width:80ch}
.transport{display:flex;gap:12px;align-items:center;margin:15px 0}
.transport button,input[type=number]{border:1px solid #527181;background:var(--bg);border-radius:5px;padding:6px;color:var(--mint);width:72px}
input[type=number]{font:inherit;margin:0 8px}
input[type=range]{min-width:40px;flex:1;accent-color:var(--mint)}
output{min-width:60px;text-align:right}
.control .scroll{margin:0}
.row{margin-bottom:14px}
.title{display:flex;gap:12px;align-items:center;flex-wrap:wrap;font-size:13px}
.method{color:#dbe6ef;margin-top:14px}
[data-plot]{align-items:center}
.scroll{overflow-x:auto;margin:10px 0;scrollbar-color:#425468 var(--bg)}
table{width:100%;border-collapse:collapse;font-size:13px;white-space:nowrap}
td,th{text-align:right;border-bottom:1px solid var(--line);padding:8px 7px;font-weight:450}
th:first-child{text-align:left;padding-left:0}
th:last-child,td:last-child{padding-right:0}
thead th{font-size:12px;color:var(--muted)}tbody th{font-weight:600}
tbody tr:hover{background:var(--panel)}
@media(max-width:1140px){nav span{display:block;margin-left:0}.split{gap:18px}dl small{font-size:12px}}
@media(max-width:980px){.split{grid-template-columns:minmax(0,1fr)}.intro svg{justify-self:start}
[data-plot] svg{max-width:700px;justify-self:center}.intro{gap:10px}
dl{grid-template-columns:repeat(2,1fr)}dl div:nth-child(3){border:0;padding-left:0}}
@media(max-width:650px){body{padding-top:16px}.toolbar .tools{font-size:12px;display:grid;grid-template-columns:repeat(3,1fr);width:100%}
.title{gap:3px;justify-content:space-between;width:100%}
.row .tools{display:grid;grid-template-columns:1fr 1fr;width:100%;font-size:12px}
.row button{white-space:normal;padding:7px 4px}
th:first-child{position:sticky;left:0;background:var(--bg)}
.matrix{grid-template-columns:1fr;gap:15px}.matrix canvas{justify-self:center}summary small{display:block}
.toolbar button{padding:6px 0;white-space:normal}.toolbar b{display:block;margin:3px 0 0}
nav{display:grid;grid-template-columns:repeat(2,1fr)}nav a{grid-column:span 2;text-align:center;padding:3px}
section{padding:17px 0}h2{font-size:18px}dl{gap:12px;margin:15px 0}dd{font-size:20px}
h2 small{font-size:12px}dt{font-size:12px}header{gap:0}}
</style>
</head>
<body>
<header>
  <div><h1>Physical Path Tracing</h1><small>MatrixCity · One orange ball, 5 m in diameter · 1 to 1,024 active districts</small></div>
  <small>60 s per run · 120 Hz physics · 720p at 30 FPS</small>
</header>
<div class="toolbar">
  <div class="tools" role="group" aria-label="Coupling and total speedup for 1,024 districts">__CONTROLS__</div>
  <small>__HEADLINE__ speedup at 1,024 districts</small>
</div>
<noscript>All scenarios are shown below. Enable JavaScript for synchronized switching and camera shortcuts.</noscript>
<main>__PANELS__</main>
<script>
'use strict';
const all=(selector,parent=document)=>Array.from(parent.querySelectorAll(selector));
const panels=all('[data-case]'), tabs=all('[data-choose]');
let current, stage='__DEFAULT__';
function bindActivity(panel,film){
  const map=panel.querySelector('[data-map]');
  if(!map)return;
  const data=JSON.parse(map.dataset.map), count=+map.dataset.count;
  const get=selector=>map.querySelector(selector), fmt=x=>x.toLocaleString('en-US');
  const canvas=get('canvas'), pen=canvas.getContext('2d'), frame=get('[data-frame]');
  const id=get('[data-id]'), play=get('[data-play]');
  function draw(){
    if(!map.open)return;
    // Frame 0 contains ticks 0 through 3. A first release of 7200 means no break.
    const f=Math.min(1799,Math.floor(film.currentTime*30)), end=4*(f+1);
    const selected=Number(id.value);
    frame.value=f;
    get('[data-clock]').textContent=(end/120).toFixed(2)+' s';
    play.textContent=film.paused?'Play':'Pause';
    let released=0;
    for(let i=0;i<data.length;i++){
      const x=20*(i%32),y=20*Math.floor(i/32), hit=data[i][0]<end;
      if(hit)released++;
      pen.fillStyle=hit?'#ffbf73':'#344555';
      pen.fillRect(x+2,y+2,16,16);
      if(i<count||i===selected){
        pen.lineWidth=4;
        pen.strokeStyle=i<count?'#54e0cb':'#ffffff';
        pen.strokeRect(x+4,y+4,12,12);
      }
      pen.fillStyle='#111b27';
      if(i===selected)pen.fillRect(x+7,y+7,6,6);
    }
    get('[data-progress]').textContent=fmt(released)+' of 1,024 districts with damage';
    if(!data[selected])return;
    const [first,total,direct,grains,balls]=data[selected];
    get('[data-method]').textContent=selected<count?'PPT and full':'Full only';
    get('[data-event]').textContent=total?'First release at '+((first+1)/120).toFixed(3)+' s.':'No releases.';
    get('[data-totals]').textContent='In 60 s the indexed run recorded '+fmt(total)+' releases ('+
      fmt(direct)+' direct), '+fmt(grains)+' debris contacts and '+fmt(balls)+' ball contacts.';
  }
  canvas.onclick=e=>{
    const box=canvas.getBoundingClientRect();
    const cell=(x,n)=>Math.min(31,Math.max(0,Math.floor(x*32/n)));
    id.value=cell(e.clientX-box.left,box.width)+32*cell(e.clientY-box.top,box.height);
    draw();
  };
  id.oninput=draw;
  play.onclick=()=>film.paused?film.play().catch(()=>{}):film.pause();
  frame.oninput=()=>{film.pause();seek(panel,+frame.value/30+.001,false)};
  map.hidden=false;
  map.ontoggle=film.onplay=film.onpause=film.onseeked=draw;
  film.addEventListener('timeupdate',draw);
}
function plot(){
  for(const b of all('[data-stage]',current))b.setAttribute('aria-pressed',b.dataset.stage===stage);
  for(const part of all('[data-plot]',current)){
    part.hidden=part.dataset.plot!==stage;
    if(!part.hidden){
      const save=current.querySelector('[data-save]');
      save.href='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(part.querySelector('svg').outerHTML);
      save.download='MatrixCity-'+current.dataset.case+'-'+stage+'.svg';
    }
  }
}
function mark(panel,t){
  const buttons=all('[data-time]',panel);
  buttons.forEach((b,i)=>b.setAttribute('aria-current',t>=+b.dataset.time &&
                                        (!buttons[i+1] || t<+buttons[i+1].dataset.time)));
}
function seek(panel,time,play){
  const film=panel.querySelector('video');
  mark(panel,time);
  film.onloadedmetadata=null;
  if(film.readyState)film.currentTime=time;
  else{
    film.onloadedmetadata=()=>{film.onloadedmetadata=null;film.currentTime=time};
    film.preload='metadata';
  }
  if(play)film.play().catch(()=>{});
}
function choose(name){
  const next=panels.find(p=>p.dataset.case===name)||panels.find(p=>p.dataset.case==='strong');
  if(current===next)return;
  const old=current&&current.querySelector('video');
  const play=old&&!old.paused&&!old.ended;
  const time=old&&!old.ended?old.currentTime:0;
  if(old)old.pause();
  current=next;
  for(const panel of panels)panel.hidden=panel!==current;
  for(const b of tabs)b.setAttribute('aria-pressed',b.dataset.choose===current.dataset.case);
  const nextFilm=current.querySelector('video');
  if(!time&&!play&&!nextFilm.currentTime&&nextFilm.poster)mark(current,0);
  else seek(current,time,play);
  plot();
}
for(const panel of panels){
  const film=panel.querySelector('video');
  bindActivity(panel,film);
  film.onloadeddata=()=>{film.dataset.loaded='true'};
  film.ontimeupdate=()=>mark(panel,film.currentTime);
  film.onerror=()=>{panel.querySelector('[role=alert]').hidden=false};
  for(const b of all('[data-time]',panel))b.onclick=()=>seek(panel,+b.dataset.time+.001,true);
  for(const b of all('[data-stage]',panel))b.onclick=()=>{stage=b.dataset.stage;plot()};
}
for(const b of tabs)b.onclick=()=>{choose(b.dataset.choose);location.replace('#'+b.dataset.choose)};
window.onhashchange=()=>choose(location.hash.slice(1));
choose(location.hash.slice(1));
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    dest = args.root / "index.html"
    dest.write_text(build(args.root), encoding="utf-8")
    print(f"{dest} · {len(SCENARIOS)*len(SIZES)} pairs · {len(SCENARIOS)} videos")


if __name__ == "__main__":
    main()
