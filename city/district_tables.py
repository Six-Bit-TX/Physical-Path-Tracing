"""Summarize rendered pairs and randomized repeats, using only the standard library."""
import argparse
import csv
import json
from pathlib import Path

SCENARIOS = ("independent", "weak", "strong")
SIZES = (1, 4, 16, 64, 256, 1024)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(data[0]))
        table.writeheader()
        table.writerows(data)


def changes(x, y):
    diff = [abs(float(a["y"])-float(b["y"])) for a,b in zip(x,y,strict=True)]
    first = next((i for i,d in enumerate(diff) if d), None)
    return ((first+1)/30 if first is not None else None, max(diff))


def summarize(root):
    repeats = {}
    if (root/"physics.csv").exists():
        for x in rows(root/"physics.csv"):
            repeats[x["scenario"], int(x["districts"])] = x
    data = []
    for scenario in SCENARIOS:
        ref = rows(root/f"{scenario}_1024"/"full.csv")
        for n in SIZES:
            folder = root/f"{scenario}_{n}"
            p, f, g = (read(folder/(s+".json")) for s in ("ppt", "full", "scores"))
            fr = rows(folder/"full.csv")
            onset, yerr = changes(fr, ref)
            if p["digest"] != f["digest"] or p["physics_only"] or f["physics_only"]:
                raise ValueError(f"Wrong pair {folder}")
            if (scenario == "independent" or n >= 16) and yerr:
                raise ValueError(f"Unexpected distant influence at {folder}")
            r = repeats.get((scenario,n),{})
            alt = folder/"crossover.json"
            crossover = read(alt) if alt.exists() else {}
            data.append(dict(
                scenario=scenario, districts=n, sites=p["particles"], ppt_districts=p["simulated_districts"],
                ppt_sites=p["simulated_particles"], ppt_s=p["seconds"], indexed_s=f["seconds"],
                speedup=f["seconds"]/p["seconds"], ppt_fps=p["fps"], indexed_fps=f["fps"],
                ppt_late=p["late_frames"], indexed_late=f["late_frames"], ppt_p95_ms=p["p95_ms"],
                ppt_physics_s=p["physics_s"], indexed_physics_s=f["physics_s"],
                ppt_render_s=p["render_s"], indexed_render_s=f["render_s"],
                ppt_gpu_GiB=p["peak_vram_bytes"]/2**30, indexed_gpu_GiB=f["peak_vram_bytes"]/2**30,
                released_full=f["broken"], released_ppt=p["broken"], districts_damaged=f["active_districts"],
                peak_moving_full=int(max(float(x["moving"]) for x in fr)),
                contacts_full=f["total_ball_contacts"], grain_contacts_full=f["total_grain_contacts"],
                min_rgb_dB=min(float(x["psnr_db"]) for x in g["shots"]),
                min_damage_dB=min(float(x["damage_psnr_db"]) for x in g["shots"]),
                min_visible_px=min(g["min_exposed_return_px"].values()),
                exact_rgb=g["sha256"]["ppt.rgb"]==g["sha256"]["full.rgb"],
                exact_bare=g["sha256"]["ppt_bare.rgb"]==g["sha256"]["full_bare.rgb"],
                first_y_change_vs_largest_s=onset, max_y_change_vs_largest_m=yerr,
                alternating_ppt_s=crossover.get("seconds",{}).get("ppt"),
                alternating_indexed_s=crossover.get("seconds",{}).get("full"),
                alternating_speedup=crossover.get("speedup"),
                repeat_ppt_s=r.get("ppt_median_s"), repeat_indexed_s=r.get("full_median_s"),
                repeat_physics_speedup=r.get("speedup_median")))
    write(root/"summary.csv",data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    data = summarize(args.root)
    for r in data:
        print("{scenario:12} {districts:4}, PPT {ppt_fps:6.1f} vs indexed {indexed_fps:6.1f} FPS, "
              "ratio {speedup:5.2f}, RGB {min_rgb_dB:.2f} dB, "
              "max |y-y1024| {max_y_change_vs_largest_m:.6f} m".format(**r))
    for k in ["ppt_fps","ppt_late","speedup","min_rgb_dB","min_damage_dB","min_visible_px","exact_rgb","exact_bare"]:
        values = [r[k] for r in data]
        total = [sum(values)] if k in ("ppt_late", "exact_rgb", "exact_bare") else []
        print(k, min(values), max(values), *total)


if __name__ == "__main__":
    main()
