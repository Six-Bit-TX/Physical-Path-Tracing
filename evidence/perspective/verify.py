"""Verify unencoded numerical RGB samples from a matched-ball return control."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
for line in (root/'SHA256SUMS').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
for frame,changed,sse in [(1440,3288,0),(1799,6762,1)]:
    samples=[(root/f'{tag}_{frame}.rgb').read_bytes() for tag in ('intact','full','ppt')]
    assert all(len(s)==384*160*3 for s in samples)
    intact,full,ppt=samples
    for a in (full,ppt):
        count=sum(any(abs(a[j+k]-intact[j+k])>=8 for k in range(3)) for j in range(0,len(a),3))
        assert count==changed
    assert sum((f-p)**2 for f,p in zip(full,ppt))==sse
    print(f'Frame {frame}, {changed} changed pixels per method, full vs PPT RGB8 SSE {sse}')
