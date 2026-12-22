"""Small print-graphics vocabulary, measured in PDF points from the top left."""
from pathlib import Path
import math, json, csv, os, shutil, subprocess
import numpy as np
from statistics import median
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

ROOT=Path(__file__).resolve().parents[1]
I=ROOT/'inputs'
OUT=ROOT/'output'
PDF=OUT/'pdf'
PNG=OUT/'png'
for p in (PDF,PNG): p.mkdir(exist_ok=True,parents=True)
FONTS={'R':('Lato','Regular'),'B':('Lato','Bold'),'S':('Lato','Semibold'),
       'H':('Lato','Heavy'),'I':('Lato','Italic'),'T':('Liberation Serif','Regular'),
       'TB':('Liberation Serif','Bold'),'TI':('Liberation Serif','Italic')}
for name,(family,weight) in FONTS.items():
    fn=family.replace(' ','')+'-'+weight+'.ttf'
    file=ROOT/'fonts'/fn
    if not file.exists():
        file=Path('/usr/share/fonts/truetype')/('lato' if family=='Lato' else 'liberation')/fn
    if not file.exists():
        file=Path(subprocess.check_output(['fc-match','-f','%{file}',f'{family}:style={weight}'],text=True))
    fm.registerFont(TTFont(name,str(file)))
W=504
ink='#17283B'; muted='#405468'; faint='#7F8F9B'; grid='#D1DADF'; white='#FFFFFF'
orange='#CC501C'; amber='#FF8F42'; teal='#007D77'; aqua='#4AE1CD'
blue='#355CC4'; violet='#754BA0'; sky='#88BFED'; ochre='#9C5C00'
def data(name):
    return json.loads((I/(name+'.json')).read_text())
def rows(name):
    with (I/(name+'.csv')).open() as f: return list(csv.DictReader(f))
def width(s,z,font='R'): return fm.stringWidth(str(s),font,z)
def tint(col,t):
    return '#'+''.join(f'{round(255+(int(col[i:i+2],16)-255)*t):02x}' for i in [1,3,5])
def init(file,w,h,title):
    global C,H
    C=Canvas(str(file),pagesize=(w,h),pageCompression=1,invariant=1,initialFontName='R')
    C.setCreator('Physical Path Tracing'); C.setTitle(title); C.setAuthor(''); C.setSubject('MatrixCity experiments')
    H=h; C.setLineCap(1); C.setLineJoin(1)
def page(): C.showPage(); C.setLineCap(1); C.setLineJoin(1)
def finish(): C.save()
def place(x,y): C.saveState(); C.translate(x,-y)
def restore(): C.restoreState()
def txt(x,y,s,z=8,font='R',col=ink,a='l',halo=0,bg='#111923'):
    s=str(s)
    x-=width(s,z,font)*{'c':.5,'r':1,'l':0}[a]
    C.saveState()
    if halo:
        C.setLineWidth(halo); C.setStrokeColor(HexColor(bg)); C.setStrokeAlpha(.88)
        b=C.beginText(x,H-y); b.setFont(font,z); b.setTextRenderMode(1); b.textOut(s); b.setTextRenderMode(0); C.drawText(b)
    C.setFillColor(HexColor(col)); C.setFont(font,z); C.drawString(x,H-y,s); C.restoreState()
def title(x,y,mark,s):
    txt(x,y,mark,9,'TB'); txt(x+14,y,s,8.8,'H')
def paint(fill,stroke,lw,dash=None):
    if fill: C.setFillColor(HexColor(fill))
    if stroke: C.setStrokeColor(HexColor(stroke)); C.setLineWidth(lw)
    C.setDash(dash or [])
    return dict(stroke=int(bool(stroke)),fill=int(bool(fill)))
def box(x,y,w,h,fill=None,s=None,lw=.6):
    C.rect(float(x),float(H-y-h),float(w),float(h),**paint(fill,s,lw))
def dot(x,y,r,fill=None,s=None,lw=.6):
    C.circle(float(x),float(H-y),r,**paint(fill,s,lw))
def path(points,s=ink,lw=.6,fill=None,dash=None,close=False):
    p=C.beginPath(); p.moveTo(float(points[0][0]),H-float(points[0][1]))
    for x,y in points[1:]: p.lineTo(float(x),H-float(y))
    if close: p.close()
    C.drawPath(p,**paint(fill,s,lw,dash))
def line(x,y,x1,y1,s=ink,lw=.6,dash=None): path([(x,y),(x1,y1)],s,lw,dash=dash)
def head(x,y,dx,dy,col=ink,size=4):
    m=size/math.hypot(dx,dy); dx*=m;dy*=m
    path([(x,y),(x-dx-.39*dy,y-dy+.39*dx),(x-dx+.39*dy,y-dy-.39*dx)],None,fill=col,close=True)
def arrow(x,y,x1,y1,s=ink,lw=.8,size=4,dash=None):
    line(x,y,x1,y1,s,lw,dash);head(x1,y1,x1-x,y1-y,s,size)
def curve(x,y,xa,ya,xb,yb,x1,y1,col=ink,lw=1,dash=None,tip=0):
    p=C.beginPath(); p.moveTo(x,H-y); p.curveTo(xa,H-ya,xb,H-yb,x1,H-y1)
    C.drawPath(p,**paint(None,col,lw,dash))
    if tip: head(x1,y1,x1-xb,y1-yb,col,tip)
def photo(name,x,y,w,h,crop=None):
    file=I/name
    with Image.open(file) as im: a,b=im.size
    left,top,sw,sh=crop or (0,0,a,b)
    scale=max(w/sw,h/sh)
    sx=x+(w-sw*scale)/2-left*scale; sy=y+(h-sh*scale)/2-top*scale
    C.saveState(); p=C.beginPath();p.rect(x,H-y-h,w,h); C.clipPath(p,stroke=0,fill=0)
    C.drawImage(str(file),sx,H-sy-b*scale,width=a*scale,height=b*scale);C.restoreState()
def glyph(x,y,key,r=2.3,c=None):
    color=c or COL[key]
    if key in ['event','deadline','demand']: dot(x,y,r,color,white,.6)
    elif key=='full': box(x-r,y-r,2*r,2*r,color,white,.55)
    elif key in ['forecast','pruned']:
        path([(x-r*1.14,y),(x,y-r*1.14),(x+r*1.14,y),(x,y+r*1.14)],white,.45,color,close=True)
    else: path([(x-r*1.25,y+r),(x,y-r*1.25),(x+r*1.25,y+r)],white,.5,color,close=True)
def keymark(x,y,key,s,z=7.8):
    line(x,y-2.4,x+14,y-2.4,COL[key],1.2)
    glyph(x+7,y-2.4,key,2.4);txt(x+18,y,s,z,'S')
COL=dict(full=ink,regional=orange,region=orange,deadline=teal,event=teal,pruned=blue,
         frozen=violet,demand=orange,forecast=violet,bounded=teal)
def scale(x,y,length,s):
    for col,d in [(ink,2.4),(white,1.1)]:
        line(x,y,x+length,y,col,d)
        for u in (x,x+length): line(u,y-1.6,u,y+1.6,col,d)
    txt(x+length/2,y-4,s,7,'B',white,'c',1.25)
def wordwrap(words,w,font,z):
    out=['']
    for word in words.split():
        trial=(out[-1]+' '+word).strip()
        if width(trial,z,font)>w: out.append(word)
        else: out[-1]=trial
    return out
