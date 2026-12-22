"""Compare exact, separately dispatched GPU kernels under the same camera."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from overhead_cameras import SCENARIOS


def analyze(folder,name):
    text=(folder/f"queues_{name}.txt").read_text().splitlines()
    if text!=["region mismatches 0","deadline mismatches 0"]:
        raise ValueError("Observation mismatches for "+name)
    elapsed={method:[] for method in ("full","region","deadline")}
    with (folder/f"queues_{name}.csv").open() as f:
        for r in csv.DictReader(f):
            series=elapsed[r["method"]]
            if len(series)!=int(r["trial"]):
                raise ValueError("Unmatched trial")
            series.append(float(r["ms"]))
    if not elapsed["full"] or len({len(s) for s in elapsed.values()})!=1:
        raise ValueError("Incomplete run")
    medians={k:median(v) for k,v in elapsed.items()}
    ref=elapsed["full"]
    ppt=elapsed["deadline"]
    ratios=[a/b for a,b in zip(ref,ppt)]
    return dict(name=name,label=SCENARIOS[name],ms=medians,n=len(ref),equal=True,
                full_speedup=medians["full"]/medians["deadline"],
                regional_speedup=medians["region"]/medians["deadline"],
                median_paired=median(ratios),wins=sum(r>1 for r in ratios))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    root=cli.parse_args().folder
    rows=[analyze(root,k) for k in SCENARIOS]
    for r in rows:
        print(r["name"], *(round(v,2) for v in r["ms"].values()),"ms",round(r["full_speedup"],3),r["wins"])
    (root/"queues.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
