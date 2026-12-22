"""Compare fused and separate-kernel sweeps without requiring a GPU."""
import argparse
import csv
from pathlib import Path
from statistics import median

from event_verify import load, measurements, require


def read(folder):
    measurements(folder, load(folder/"run.json"), False)
    with (folder/"measurements.csv").open() as f:
        return {(int(r["districts"]),int(r["k"]),int(r["ticks"]),r["solver"],int(r["repeat"])):r
                for r in csv.DictReader(f)}


def compare(source, target):
    a, b = read(source), read(target)
    require(a.keys()==b.keys(), "Different experiment grids")
    for key,row in a.items():
        for field,value in row.items():
            if field not in ("physics_s","fps","setup_s"):
                require(b[key][field]==value, f"Fusion mismatch for {key} in {field}")
    print(f"PASS {len(a)} pairs agree on telemetry and hashes")
    for n,k,t in sorted({key[:3] for key in b}):
        def ms(grid, solver):
            return median(float(row["physics_s"])*1000 for key,row in grid.items()
                          if key[:4]==(n,k,t,solver))
        speedups=[ms(a,s)/ms(b,s) for s in ("full","regional","event")]
        print(n,k,t,"  ".join(f"{s:.2f}x" for s in speedups))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path)
    args=p.parse_args()
    compare(args.source,args.target)
