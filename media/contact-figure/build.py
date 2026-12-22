"""Plot the three hidden-launch interventions. Requires only ReportLab and bundled files."""
import argparse
import csv
import io
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

HERE = Path(__file__).resolve().parent
DELAYS = (0, 24, 100)
FIELDS = ('release', 'fb', 'ba', 'scar')
READS = ('epoch', 'ax', 'ay', *FIELDS)
WIDTH, HEIGHT = 504, 126

def check(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def extract(folder):
    """Keep emitted row-zero state and independently test visibility in the unencoded RGB."""
    buf = io.StringIO()
    out = csv.writer(buf, lineterminator='\n')
    out.writerow(('delay', 'tick', 'ax', 'ay', *FIELDS, 'a_pixels'))
    for delay in DELAYS:
        stem = folder / f'n16_r12_c2_v0_s17_d{delay}'
        rows = read(stem.with_suffix('.trials'))
        trial, = [row for row in rows if row['mode'] == 'demand' and row['rep'] == '0']
        keys = ('n', 'rows', 'epochs', 'coupling', 'view', 'seed', 'delay', 'wrong_states', 'wrong_pixels')
        check(tuple(int(trial[k]) for k in keys) == (16,64,12,2,0,17,delay,0,0), 'GPU agreement')
        full = read(Path(str(stem) + '_full.csv'))
        demand = read(Path(str(stem) + '_demand.csv'))
        raw = Path(str(stem) + '_demand.rgb').read_bytes()
        check(raw == Path(str(stem) + '_full.rgb').read_bytes(), 'raw RGB mismatch')
        stride = 320 * 180 * 3
        check(len(raw) == 12 * stride and len(demand) == len(full) == 12, 'incomplete run')
        for i, record in enumerate(demand):
            check(all(record[k] == full[i][k] for k in record if k != 'ms'), 'state mismatch')
            check(int(record['epoch']) == i + 1, 'unexpected epoch order')
            # The A disk is the only primitive marked RGB #FF852E by pixel().
            frame = raw[i*stride:(i+1)*stride]
            count = sum(frame[j:j+3] == b'\xff\x85\x2e' for j in range(0, stride, 3))
            out.writerow((delay, 16 * int(record['epoch']), *(int(record[k]) for k in READS[1:]), count))
    return buf.getvalue()

def records():
    rows = [{k:int(v) for k,v in row.items()} for row in read(HERE/'samples.csv')]
    data = {delay:[r for r in rows if r['delay'] == delay] for delay in DELAYS}
    for delay, r in data.items():
        check([s['tick'] for s in r] == list(range(16,193,16)), 'timing')
        check(all(s[k] == 0 for s in r[:4] for k in FIELDS), 'chase must expose only A')
        check([r[-1][k] for k in FIELDS] == ([24,56,96,124] if delay==0 else [delay+24,0,0,0]), 'contact sequence')
        for k in FIELDS:
            t = r[-1][k]
            if t:
                first = next(s for s in r if s[k])
                check(first[k] == t and first['tick'] == max(80, 16*((t+15)//16)), 'replay time')
        check([s['tick'] for s in r if s['a_pixels']] == list(range(16, (112 if delay else 96)+1, 16)), 'visibility')
    for field in ('ax','ay','a_pixels'):
        check([r[field] for r in data[24]] == [r[field] for r in data[100]], 'delayed cases should coincide')
        check([r[field] for r in data[0][:6]] == [r[field] for r in data[24][:6]], 'motion before B hits A')
    return data

INK, MUTED, GRID = '#17283B', '#405468', '#D1DADF'
ORANGE, TEAL, VIOLET, BLUE = '#C84B17', '#007D77', '#754BA0', '#355CC4'
WHITE = '#FFFFFF'

def draw(data):
    for key,name in [('R','Lato-Regular'), ('B','Lato-Bold'), ('H','Lato-Heavy'), ('T','LiberationSerif-Bold')]:
        pdfmetrics.registerFont(TTFont(key, str(HERE/'fonts'/(name+'.ttf'))))
    c = canvas.Canvas(str(HERE/'contact.pdf'), pagesize=(WIDTH, HEIGHT),
                      invariant=True, pageCompression=1, initialFontName='R')
    c.setCreator(''); c.setAuthor(''); c.setTitle('Launch delay and contact outcomes')
    c.setSubject(''); c.setKeywords(''); c.setLineCap(1); c.setLineJoin(1)
    def text(x,y,msg,size=7.6,font='R',color=INK,anchor='l'):
        msg = str(msg)
        w = pdfmetrics.stringWidth(msg,font,size)
        x -= dict(l=0, c=.5, r=1)[anchor]*w
        check(x >= -.05 and x+w <= WIDTH+.05, f'text outside page {msg}')
        c.setFont(font,size); c.setFillColor(HexColor(color)); c.drawString(x,HEIGHT-y,msg)
    def line(x1,y1,x2,y2,color=GRID,width=.5,dash=()):
        c.setDash(dash); c.setStrokeColor(HexColor(color)); c.setLineWidth(width)
        c.line(x1,HEIGHT-y1,x2,HEIGHT-y2); c.setDash([])
    def shape(x,y,key,color,size=2.6,visible=True):
        y=HEIGHT-y
        c.setFillColor(HexColor(color if visible else WHITE)); c.setStrokeColor(HexColor(color))
        c.setLineWidth(1 if not visible else .45)
        if key=='circle':
            c.circle(x,y,size,fill=1,stroke=1)
            return
        points = {'diamond':[(0,1.24),(1.24,0),(0,-1.24),(-1.24,0)],
                  'square':[(-1,1),(1,1),(1,-1),(-1,-1)],
                  'triangle':[(0,1.29),(1.25,-1),(-1.25,-1)]}[key]
        p=c.beginPath()
        for i,(dx,dy) in enumerate(points):
            (p.moveTo if not i else p.lineTo)(x+size*dx, y+size*dy)
        p.close(); c.drawPath(p,fill=1,stroke=1)
    def title(x,letter,name):
        text(x,9,letter,9,'T'); text(x+14,9,name,8.8,'H')
    def axis(x):
        line(x(0),103,x(192),103,MUTED,.6)
        for n in range(0,193,32):
            a=x(n)
            line(a,103,a,105,MUTED,.6)
            text(a,113.5,n,7.3,'R',MUTED,'c')
        text(x(96),124,'Simulation tick',7.7,'B',INK,'c')
    # Event times come from the persistent first-hit fields at the final readback.
    # A zero record before the first replay never stands for a contact at time zero.
    title(1,'(a)','Contact times by launch delay of C')
    style = {'release':('diamond',VIOLET,'C releases F'), 'fb':('triangle',BLUE,'F hits B'),
             'ba':('circle',ORANGE,'B hits A'), 'scar':('square',INK,'A hits wall')}
    for start,(geom,col,name) in zip((5,74,130,186),style.values()):
        shape(start,21,geom,col,2.2)
        text(start+6,23.5,name,7.6,'B',MUTED)
    x=lambda t:51+191*t/192
    for t in (0,32,64,96,128,160,192):
        line(x(t),30,x(t),103,GRID,.4)
    for delay,label,y in zip(DELAYS,('Hit','Miss','Late'),(45,70,95)):
        text(1,y+2.5,label,8,'B')
        text(45,y+2.5,'+'+str(delay),7.7,'R',MUTED,'r')
        line(x(0),y,x(192),y,GRID,.7)
        for key,(geom,col,name) in style.items():
            t=data[delay][-1][key]
            if t:
                shape(x(t),y,geom,col,2.5)
                text(x(t),y-5.4,t,7.7,'H',col,'c')
    line(x(80),30,x(80),103,'#80909D',.7,[2,2.4])
    c.setFillColor(HexColor(WHITE)); c.rect(x(80)+2,HEIGHT-79,45,20,fill=1,stroke=0)
    text(x(80)+4,66,'First replay',7.4,'B',MUTED)
    text(x(80)+4,76,'at tick 80',7.4,'R',MUTED)
    axis(x)
    # Rows below are emitted positions, not inferred trajectories.
    title(263,'(b)','A’s vertical position')
    for x0,visible,msg in [(385,True,'In frame'),(440,False,'Off camera')]:
        shape(x0,6.5,'circle',INK,2.1,visible)
        text(x0+5.5,9,msg,7.4,'B',MUTED)
    x=lambda t:284+174*t/192
    y=lambda h:103-72*h/160
    for t0,t1,name in ((8,72,'Chase A'),(72,120,'Junction'),(120,200,'Return')):
        text(x((t0+t1)/2),23.5,name,7.6,'B',MUTED,'c')
    for t in (72,120):
        line(x(t),17,x(t),103,'#80909D',.65,[2,2.45])
    for h in range(0,161,32):
        line(x(0),y(h),x(192),y(h),GRID,.44)
        text(x(0)-4,y(h)+2.4,h,7.3,'R',MUTED,'r')
    axis(x)
    # Connect only samples within confirmed free-flight intervals. A toggles
    # direction at the lower wall between observations at 112 and 128.
    for group,col in [(data[0][:6],INK),(data[24][5:],TEAL),(data[0][5:],ORANGE)]:
        for a,b in zip(group,group[1:]):
            if col==ORANGE and a['tick']==112: continue
            line(x(a['tick']),y(a['ay']),x(b['tick']),y(b['ay']),col,1.1)
    for group,geom,col in [(data[0][:6],'circle',INK),(data[24][6:],'square',TEAL),(data[0][6:],'circle',ORANGE)]:
        for r in group:
            shape(x(r['tick']),y(r['ay']),geom,col,2.4, bool(r['a_pixels']))
    text(x(96),y(64)-8,'B hits A',7.4,'B',ORANGE,'c')
    text(x(192)+6,y(data[0][-1]['ay'])+2.5,'Hit',7.9,'H',ORANGE)
    text(x(192)+6,y(data[24][-1]['ay'])+2.5,'Miss, late',7.8,'H',TEAL)
    c.save()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',type=Path,help='Check the saved table against the GPU results folder')
    parser.add_argument('--extract',type=Path,help='Refresh samples.csv from the GPU results folder')
    args=parser.parse_args()
    if args.extract:
        (HERE/'samples.csv').write_text(extract(args.extract))
    if args.verify:
        check((HERE/'samples.csv').read_text()==extract(args.verify),'data drift')
    draw(records())
