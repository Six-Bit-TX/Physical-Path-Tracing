"""Summarize online camera tests at the requested timestamp granularity."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


POLICIES = ("full","demand","forecast","bounded")
ROUTES = (("scan","North to south"),("reveal","Late cut"),("turns","Curved route"))


def summarize(costs):
    """Trial median for totals and the jump. Tail metrics include every frame."""
    x=np.asarray(costs,dtype=float)
    if x.ndim!=2 or x.shape[1]!=2560 or np.any(x<=0) or not np.isfinite(x).all():
        raise ValueError("Invalid or incomplete GPU samples")
    out=dict(ms=np.median(x.sum(axis=1)), p99_ms=np.percentile(x,99), worst_ms=x.max(),
             worst_tick=int(np.unravel_index(x.argmax(),x.shape)[1]+1)*4,
             over_33ms=int((x>1000/30).sum()), cut_ms=np.median(x[:,2304]),
             return_ms=np.median(x[:,2432]))
    return out


def analyze(folder,name,label):
    checks=(folder/f"predict_{name}.txt").read_text().splitlines()
    if checks!=[f"{k} mismatches 0 rays {363*425*2560}" for k in POLICIES[1:]]:
        raise ValueError(f"Missing validation for {name}")
    data={k:{} for k in POLICIES}
    with (folder/f"predict_{name}.csv").open() as f:
        for r in csv.DictReader(f):
            a=data[r["method"]].setdefault(int(r["trial"]),[])
            if int(r["tick"])!=4*(len(a)+1):
                raise ValueError("Out of order GPU samples")
            a.append(float(r["ms"]))
    n=len(data["full"])
    if not n or not all(sorted(r)==list(range(n)) for r in data.values()):
        raise ValueError("Inconsistent trial counts")
    return dict(label=label,name=name,equal=True,trials=n,
                **{m:summarize([v[k] for k in range(n)]) for m,v in data.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    root=parser.parse_args().folder
    rows=[analyze(root,*p) for p in ROUTES]
    (root/"predict.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for row in rows:
        print(row["name"],[(m,round(row[m]["ms"],1),round(row[m]["worst_ms"],2)) for m in POLICIES])
