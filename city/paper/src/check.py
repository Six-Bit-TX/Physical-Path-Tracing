"""Validate the exported paper assets and ensure no crossing photograph is present."""
from build import figs, PDF, PNG, OUT, I, W
from pathlib import Path
from PIL import Image
from pypdf import PdfReader
import subprocess

def checkfonts(path):
    out=subprocess.check_output(['pdffonts',str(path)],text=True)
    lines=out.splitlines()[2:]
    assert lines and all(line.split()[-5:-2]==['yes','yes','yes'] for line in lines),out

for name,h,fn,lead,caption,alt in figs:
    p=PDF/(name+'.pdf')
    checkfonts(p)
    page=PdfReader(p).pages[0]
    assert (float(page.mediabox.width),float(page.mediabox.height))==(W,h)
    if name=='01-query':
        assert not list(page.images)
    if name=='03-pipeline':
        # The four embedded images must be the map and three clean, unlabeled
        # scopes from the full reference. Everything else stays vector.
        assert sorted(pic.image.size for pic in page.images)==[(580,680)]*3+[(1452,1700)]
        assert all(term in page.extract_text() for term in
                   ['Backward pass','Forward pass','Full dynamics','Reduced dynamics','649 skipped'])
    with Image.open(PNG/(name+'.png')) as im:
        assert im.width==2100 and abs(im.height-h*300/72)<1.01
    code=(OUT/'tex'/(name+'.tex')).read_text()
    assert p.name in code and alt in code and 'Description' in code
allowed={'city.jpg','pressure_1.png','ppt_360.png','coarse_10240.png','full_10240.png','difference_10240.png'}
allowed.update(f'view_{j}.png' for j in (1,2,3))
assert {p.name for p in I.iterdir() if p.suffix in ['.jpg','.png','.mp4']}==allowed
proof=PDF/'Physical-Path-Tracing-Figures.pdf'
checkfonts(proof)
doc=PdfReader(proof)
assert len(doc.pages)==4
assert len(list(PDF.glob('*.pdf')))==len(figs)+1
assert len(list(PNG.glob('*.png')))==len(figs)
print('Verified all nine graphics, embedded fonts, TeX descriptions, four proof pages and the source image list.')
