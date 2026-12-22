"""Build a compact summary from verified paired frame and shot records."""
import argparse
import csv
import io
import json
import math
import statistics
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('--target', type=Path)
    args = ap.parse_args()
    dest = args.target or args.source
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    by_shot = []
    for file in args.source.glob('*_*/scores.json'):
        case = file.parent
        get = lambda tag: json.loads((case/(tag+'.json')).read_text())
        p, f = get('ppt'), get('full')
        record = get('scores')
        scores = record['shots']
        def optional(t):
            return get(t)['seconds'] if (case/(t+'_paired.json')).exists() else None
        key = dict(diameter_m=p['diameter'], launch_mps=p['speed_mps'], hz=round(1/p['dt']))
        parts = []
        for tag in ['ppt','full']:
            with (case/(tag+'.csv')).open() as g:
                parts.append(list(csv.DictReader(g)))
        audits = [r for r in parts[0] if float(r['audit'])]
        for s in scores:
            a,b = s['start_frame'],s['end_frame_exclusive']
            by_shot.append(dict(**key, shot=s['shot'], frames=b-a,
                           ppt_s=sum(float(r['ms']) for r in parts[0][a:b])/1000,
                           full_s=sum(float(r['ms']) for r in parts[1][a:b])/1000,
                           ppt_physics_s=sum(float(r['physics_ms']) for r in parts[0][a:b])/1000,
                           full_physics_s=sum(float(r['physics_ms']) for r in parts[1][a:b])/1000,
                           ppt_render_s=sum(float(r['render_ms']) for r in parts[0][a:b])/1000,
                           full_render_s=sum(float(r['render_ms']) for r in parts[1][a:b])/1000,
                           peak_moving=int(max(float(r['moving']) for r in parts[0][a:b])),
                           reuse_pct=100*sum(float(r['reused_rays']) for r in parts[0][a:b])/s['pixels'],
                           changed_pct=100*s['damage_px']/s['pixels'],
                           rgb_db=s['psnr_db'], damage_db=s['damage_psnr_db'],
                           rgb_sse=s['rgb_sse'], damage_sse=s['damage_sse']))
        rows.append(dict(**key, ppt_s=p['seconds'], full_s=f['seconds'], speedup=f['seconds']/p['seconds'],
                     ppt_fps=p['fps'], full_fps=f['fps'], ppt_p95_ms=p['p95_ms'], full_p95_ms=f['p95_ms'],
                     ppt_worst_ms=p['worst_ms'], late_frames=p['late_frames'],
                     ppt_physics_s=p['physics_s'], full_physics_s=f['physics_s'],
                     ppt_render_s=p['render_s'], full_render_s=f['render_s'],
                     indexed_eager_s=optional('eager'), eager_reuse_s=optional('shared'),
                     broken=int(p['broken']), secondary=int(p['secondary']), sites=int(p['fragment_sites']),
                     travel_m=p['ball_y']-p['start_y'], final_mps=p['speed'],
                     anchors_pct=100*p['visited_anchors']/f['visited_anchors'],
                     reuse_pct=100*p['reused_rays']/get('scores')['total']['pixels'],
                     min_rgb_db=min(float(s['psnr_db']) for s in scores),
                     min_damage_db=min(float(s['damage_psnr_db']) for s in scores),
                     return_pct=100*scores[-1]['damage_px']/scores[-1]['pixels'],
                     min_exposed_return_px=min(record['min_exposed_return_px'].values()),
                     peak_moving=int(max(float(r['moving']) for r in parts[0])),
                     ball_work_J=p['ball_work_J'], correction_J=p['correction_J'], drag_J=p['drag_J'],
                     max_energy_residual_J=max(abs(float(r['energy_error_J'])) for r in audits),
                     max_momentum_residual_Ns=max(abs(float(r['momentum_error_Ns'])) for r in audits),
                     ppt_load_s=p['load_s'], ppt_setup_s=p['setup_s'],
                     full_worst_ms=f['worst_ms'], full_late_frames=f['late_frames'],
                     ppt_GiB=p['peak_vram_bytes']/2**30, full_GiB=f['peak_vram_bytes']/2**30))
    if not rows:
        ap.error('No graded pairs')
    for table, name in [(rows,'summary'),(by_shot,'shots')]:
        table.sort(key=lambda r:(r['diameter_m'],r['launch_mps']))
        with (dest/(name+'.csv')).open('w', newline='') as f:
            writer=csv.DictWriter(f,list(table[0])); writer.writeheader(); writer.writerows(table)

    def db(x):
        return '∞' if math.isinf(x) else f'{x:.2f}'

    stream = io.StringIO()
    def line(t=''):
        print(t, file=stream)
    line('# Sixty seconds of destruction in MatrixCity')
    line()
    hz = rows[0]['hz']
    if any(r['hz'] != hz for r in rows):
        raise ValueError('Use one report directory per tick rate')
    line(f'Each pair simulated {hz*60:,} ticks at {hz} Hz and produced 1,800 synchronized 1280 × 720 images. '
         'Wall times include simulation, observation, acceleration structure updates, tracing and readback. '
         'They exclude loading, encoding and scoring. The speedup is full time divided by PPT time. '
         'See [methods](../../STRESS.md), [measurements](summary.csv) and [shot detail](shots.csv).')
    line()
    line('| Diameter | Launch | Broken | PPT | Full | Speedup | FPS, PPT / full | PPT P95 | Late | Min dB, RGB / damage | Return area |')
    line('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in rows:
        d,v = r['diameter_m'],r['launch_mps']
        line(f"| [{d} m]({d}_{v}) | {v} m/s | {r['broken']:,} | {r['ppt_s']:.2f} s | {r['full_s']:.2f} s "
             f"| {r['speedup']:.2f}× | {r['ppt_fps']:.1f} / {r['full_fps']:.1f} | {r['ppt_p95_ms']:.2f} ms "
             f"| {r['late_frames']} | {db(r['min_rgb_db'])} / {db(r['min_damage_db'])} | {r['return_pct']:.2f}% |")
    line()
    line('Late counts frames over 33⅓ ms. The minimum is across the four separately scored shots. '
         '∞ means zero RGB8 error before encoding. Return area measures the percentage of pixels '
         'that differ from the intact scene when both the ball and its shadow are hidden.')
    line()
    line('## Where the time went')
    line()
    line('| Diameter | Launch | Physics, PPT / full | Rendering, PPT / full | Tested anchors | Reused rays | PPT VRAM |')
    line('|---:|---:|---:|---:|---:|---:|---:|')
    for r in rows:
        line(f"| {r['diameter_m']} m | {r['launch_mps']} m/s | {r['ppt_physics_s']:.2f} / {r['full_physics_s']:.2f} s "
             f"| {r['ppt_render_s']:.2f} / {r['full_render_s']:.2f} s | {r['anchors_pct']:.4f}% "
             f"| {r['reuse_pct']:.1f}% | {r['ppt_GiB']:.2f} GiB |")
    line()
    line('Tested anchors is the fraction of the full solver’s bond checks that PPT evaluated. Reused rays '
         'include only previously recorded power intervals that remained valid. Lighting is updated on each use.')
    line()
    line('## Where the view matters')
    line()
    line('Times below sum the same shot across all launches in this report. Only the chase camera moves every frame. '
         'Damage and the number of moving fragments also vary between shots.')
    line()
    line('| Camera | PPT / full physics | PPT / full rendering | Reused rays | Overall speedup |')
    line('|---|---:|---:|---:|---:|')
    for shot, title in [('street','Fixed A'),('chase','Third person'),('elevated','Fixed B'),('return','Return to A')]:
        group = [s for s in by_shot if s['shot']==shot]
        def total(key):
            return sum(s[key] for s in group)
        line(f"| {title} | {total('ppt_physics_s'):.2f} / {total('full_physics_s'):.2f} s "
             f"| {total('ppt_render_s'):.2f} / {total('full_render_s'):.2f} s "
             f"| {total('reuse_pct')/len(group):.1f}% | {total('full_s')/total('ppt_s'):.2f}× |")
    controls = [r for r in rows if r['indexed_eager_s'] and r['eager_reuse_s']]
    if controls:
        line()
        line('## What a spatial index and optical reuse save')
        line()
        line('These controls use the same active tiles as PPT, scan every detached fragment each tick and '
             'advance all active orientations. The second also retains unchanged ray intervals.')
        line()
        line('| Diameter | Launch | Full | Indexed eager | Eager + reuse | PPT |')
        line('|---:|---:|---:|---:|---:|---:|')
        for r in controls:
            line(f"| {r['diameter_m']} m | {r['launch_mps']} m/s | {r['full_s']:.2f} s "
                 f"| {r['indexed_eager_s']:.2f} s | {r['eager_reuse_s']:.2f} s | {r['ppt_s']:.2f} s |")
    (dest/'README.md').write_text(stream.getvalue())
    print(f"{len(rows)} runs, {len(by_shot)} shots, {sum(r['late_frames'] for r in rows)} late frames, "
          f"median total speedup {statistics.median(r['speedup'] for r in rows):.2f}x")


if __name__ == '__main__':
    main()
