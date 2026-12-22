"""Keep numerical metadata from the one-time projection without local paths."""
from pathlib import Path
import argparse,json,re

def parse(path):
    data=path.read_text()
    def extract(regex):
        m=re.search(regex,data)
        if m is None:
            raise RuntimeError(f'Incomplete projection log at {regex}')
        return m.group(1)
    def time(pattern):
        return float(extract(pattern))*1000
    pack=time(r'Packing took ([.0-9]+) s')
    total=time(r'of 9873600 rays, ([.0-9]+) s total')
    return dict(full_ms=total,packing_ms=pack,projection_ms=round(total-pack,3),
        source_sites=1440672488,
        candidates=int(extract(r'1440672488 sites, (\d+) candidates')),
        fixed_hits=int(extract(r'Fixed hits (\d+) of')),
        host_peak_kib=int(extract(r'Maximum resident set size \(kbytes\):\s+(\d+)')))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('raw',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    result=parse(args.raw)
    if result['candidates']!=18025124:
        raise SystemExit('Checkpoint or ordering differs from reference')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:
        f.write(json.dumps(result,indent=2)+'\n')
    print(result)
