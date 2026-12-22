"""Computational graph for planned PPT. All the intermediate samples are
schematic except for the registered camera footprint, time mask and counts."""
import draw
import numpy as np
from draw import (ink, white, muted, teal, orange, box, line, dot, path,
                  txt, arrow, head, tint, photo, width, data)
from method import deadlines

HEIGHT=186
PUR='#66469D'; EDGE='#9683BF'; DARK='#22324C'
GREEN='#007D77'; PEACH='#D9581F'; PINK='#EA712F'
QUIET='#B7C7D3'; GRAY='#52697D'
L,D=deadlines['waterfront']
# The four-tick batch that produces observation 1,280.
T=5116
sl=np.arange(67,90)
qfull=L>T
qred=(L<=T)&(T<D)
num=(int(qfull.sum()),int(qred.sum()),int((T>=D).sum()))
assert num==(49,326,649)

def validate():
    t=L.copy()
    for i in range(1,len(t)): t[i]=max(t[i],t[i-1]-960)
    for i in range(len(t)-2,-1,-1): t[i]=max(t[i],t[i+1]-960)
    assert (t==D).all() and (D>=L).all()
    assert not (qfull&qred).any() and np.all(qfull|qred|(T>=D))
    assert 'deadline mismatches 0 rays 394944000' in (draw.I/'check_waterfront.txt').read_text()
    c=next(c for c in data('cameras') if c['name']=='waterfront')
    assert set(map(tuple,c['positions']))=={(1216,392)} and (c['view_w'],c['view_h'])==(363,425)
validate()

def block(x,y,w,h,fill,edge=None,lw=.6,r=2.2,dash=None):
    draw.C.roundRect(x,draw.H-y-h,w,h,r,**draw.paint(fill,edge,lw,dash))

def polygon(pts,co,s=None,lw=.35):
    path(pts,s,lw,co,close=True)

def flow(pts,col=DARK,lw=.96,size=4.,dash=None):
    # Circular elbows keep branches distinct from the algorithm's operators.
    p=draw.C.beginPath();p.moveTo(pts[0][0],draw.H-pts[0][1])
    for a,b,c in zip(pts,pts[1:],pts[2:]):
        x,y=b
        def unit(v):
            u,v=v[0]-x,v[1]-y
            n=max(.00001,(u*u+v*v)**.5)
            return u/n,v/n,n
        u,v,m=unit(a);s,t,n=unit(c)
        r=min(m/2,n/2,3.8)
        p.lineTo(x+r*u,draw.H-y-r*v)
        p.curveTo(x+r*u*.45,draw.H-y-r*v*.45,x+r*s*.45,draw.H-y-r*t*.45,x+r*s,draw.H-y-r*t)
    x,y=pts[-1];a,b=pts[-2]
    p.lineTo(x,draw.H-y)
    draw.C.drawPath(p,**draw.paint(None,col,lw,dash))
    if size: head(x,y,x-a,y-b,col,size)

def section(x,w,title,col,bg):
    block(x,6,w,141,bg,tint(col,.72),.69,5,[3,2.3])
    ww=width(title,9.5,'TB')
    box(x+w/2-ww/2-4,0,ww+8,11,white)
    txt(x+w/2,8.7,title,9.5,'TB',col,'c')

def italic(x,y,base,sub='',col=DARK,size=9.6):
    n=width(base,size,'TI')+width(sub,6.45,'TI')
    xx=x-n/2
    txt(xx,y,base,size,'TI',col,'l',2.2,white)
    txt(xx+width(base,size,'TI')+.3,y+1.6,sub,6.45,'TI',col,'l',2.1,white)

def camera():
    # Orthographic footprint on the actual registered city map.
    x,y,w,h=4,18,50,58.55
    box(x-1,y-1,w+2,h+2,white,QUIET,.53)
    photo('city.jpg',x,y,w,h)
    ax=x+w*1216/2904;ay=y+h*392/3400
    box(ax,ay,w/8,h/8,None,'#FFB332',1.05)
    for px,py in zip([ax,ax+w/8,ax,ax+w/8],[ay,ay,ay+h/8,ay+h/8]):
        dot(px,py,.82,white)


    txt(29,87,'Camera view',8.3,'TB',ink,'c')

def network():
    # Physical inputs are a chain of streets with ball pairs and a fixed delay.
    for i in range(3):
        x=10+i*19
        polygon([(x-7,112),(x+3,105),(x+7,107),(x-3,114)],'#D8E0EB','#9DAEC1',.4)
        line(x-4.9,112.3,x+4.9,106,white,.6,[1.15,.85])
        dot(x-2.7,109.7,2.35,PINK,white,.5)
        dot(x+2,106.8,2.35,'#386BC2',white,.5)
        line(x,114,x,120,'#71869A',.53,[1,1.3])
    line(1,121,57,121,muted,.65,[.75,1.25])
    for x in [10,29]:
        line(x,121,x+19,121,muted,1)
    for x in [10,29,48]:
        dot(x,121,2.65,GREEN,white,.6)
    txt(29,135,'Street network',8.55,'TB',ink,'c')
    txt(29,144,'Ball launches',7.15,'S',GRAY,'c')

def projection():
    block(80,22,69,41,white,EDGE,.7,2)
    txt(114.5,32.2,'View overlap',8.2,'H',PUR,'c')
    # Street vs. frame overlap sampled at 12 IDs and four observations,
    # with frames down the rows. The example uses a fixed viewport.
    samples=[56,63,69,75,78,79,82,86,103,104,105,109]
    for i in range(12):
        for j in range(4):
            box(89+i*4.27,37.1+j*4.76,3.72,4.2,
                '#8465B6' if L[samples[i]]>0 else '#E5E0F2')
    flow([(55,42.5),(79.5,42.5)])
    italic(62.5,38.5,'V','f')
    # The current lane catalog also feeds the overlap test.
    flow([(51,121),(61,121),(61,74),(91,74),(91,63.7)],muted,.8,3.6)
    italic(78,70,'R','i',muted,8.9)

def backward():
    block(80,85,81,52,white,EDGE,.74,2)
    txt(120.5,96,'Trace dependencies',7.9,'H',PUR,'c')
    # A dependency graph fragment. The query seeds a backward cone, with
    # one inter-street pressure hop per time column. No invented measurements.
    X=lambda j:92+j*14.25
    Y=lambda i:116+i*6.8
    for j in range(4):
        for i in range(-2,3):
            for d in (-1,0,1):
                if abs(i+d)<=2:
                    line(X(j),Y(i),X(j+1),Y(i+d),'#DFE4EC',.35)
    for j in range(4,0,-1):
        for u in (-1,1):
            n=min(2,4-j); a=n*u; b=min(2,n+1)*u
            arrow(X(j)-1.4,Y(a)+(b-a)*.65,X(j-1)+2.4,Y(b)-(b-a)*1.1,PUR,.87,3.2)
    for j in range(5):
        for i in range(-2,3):
            inside=abs(i)<=4-j
            color=PEACH if i==0 else GREEN
            dot(X(j),Y(i),1.85 if inside else 1.15,color if inside else '#CDD6E2',white,.44)
    dot(X(4),Y(0),3.18,None,PEACH,.8)
    flow([(61,112),(79.4,112)],muted,.81,3.6)
    italic(65.5,108,'τ','',muted,9)
    dot(61,112,1.35,muted)

def mask():
    # Data intermediate: an exact 23-row cut of the street-time assignment.
    x,y,w,h=188,49,47,63
    txt(x+w/2,28,'Work mask',8.5,'H',ink,'c')
    txt(x+w/2,37.1,'Street × time',7.35,'S',GRAY,'c')
    for j in [2,1]:
        box(x+j*2.7,y-j*2.7,w,h,'#E7EAF1','#A6B4C7',.47)
    box(x-.8,y-.8,w+1.6,h+1.6,white,'#8C9FB3',.52)
    for j,i in enumerate(sl):
        for a,b,col in [(0,L[i],PINK),(L[i],D[i],'#4FB3AB'),(D[i],10240,'#DBE2EC')]:
            if b>a: box(x+w*a/10240,y+h*j/len(sl),w*(b-a)/10240,h/len(sl)-.32,col)
    for j in range(1,12):
        u=x+j*w/12;line(u,y,u,y+h,white,.24)
    u=x+w*T/10240
    box(u-.92,y-1,1.84,h+1.7,None,white,.82)
    box(u-.92,y-1,1.84,h+1.7,None,ink,.45)
    arrow(u,y+h+7.5,u,y+h+2.25,ink,.72,3.2)
    txt(u,130,'Slice at t = 5,116',7.35,'S',DARK,'c')
    txt(u,139.5,'649 skipped',7.05,'S',GRAY,'c')
    flow([(149,42),(173,42),(173,60),(187,60)])
    dot(173,60,1.45,DARK)
    flow([(173,60),(173,74),(121,74),(121,84.6)],PUR,.96,4.4)
    italic(159,38,'L')

    flow([(161,108),(172,108),(172,101),(187,101)])
    italic(171,96,'D')
    # Upper and lower end points on the same side are distinct queues.
    flow([(236,80),(253,80)],DARK,.94,0)
    flow([(253,80),(253,44),(271,44)],PEACH,1.1,4.8)
    flow([(253,80),(253,114),(271,114)],GREEN,1.1,4.8)
    dot(253,80,1.7,DARK)

def joblist(x,y,col,n):
    # Three-dimensional array glyphs represent compacted street IDs.
    for i in range(6):
        yy=y-15+5*i
        polygon([(x,yy),(x+6.6,yy),(x+9.4,yy-2),(x+2.8,yy-2)],tint(col,.28),white,.24)
        polygon([(x+6.6,yy),(x+9.4,yy-2),(x+9.4,yy+2.45),(x+6.6,yy+4.45)],col,white,.23)
        box(x,yy,6.6,4.45,tint(col,.7))
    txt(x+4.4,y+24,f'{n} IDs',7.2,'H',orange if col==PEACH else teal,'c')
    arrow(x+10.7,y,x+20.4,y,DARK,.86,3.6)

def kernel(y,full):
    tone=PEACH if full else GREEN
    tag=orange if full else GREEN
    x=294;w=88;h=46 if full else 34
    v=y-h/2
    block(x,v,w,h,tint(tone,.092),tint(tone,.89),.75,2)
    txt(x+w/2,v+10.1,'Full dynamics' if full else 'Reduced dynamics',8.35,'H',tag,'c')
    for k,label in enumerate(['Ball contacts','Fracture + pressure']+(['Debris contacts'] if full else [])):
        box(x+4,v+13+10.25*k,w-8,9.4,tint(tone,.23 if k!=2 else .34))
        txt(x+w/2,v+20.1+10.25*k,label,7.37,'S',ink,'c')
    joblist(273,y,tone,num[0 if full else 1])
    flow([(382,y),(404.5,y),(404.5,68.9 if full else 92)],DARK,.95,4)

def state():
    # The external state input initializes the shared state buffer. The read
    # edge branches to the two kernels and the disjoint writes rejoin here.
    cx,cy=404.5,80
    flow([(29,149),(29,159),(423,159),(423,87),(415.1,87)],GRAY,.87,3.8)
    box(176,151,109,15,white)
    txt(223,161.5,'Initialize shared state',7.9,'S',GRAY,'c')
    italic(267,161.7,'X','0',GRAY)
    head(352,159,1,0,GRAY,4.6)
    # Cylindrical state store.
    rx,ry=10,3.4
    for j in [5,0,-5]:
        y=cy+j
        p=draw.C.beginPath()
        p.moveTo(cx-rx,draw.H-y)
        p.lineTo(cx-rx,draw.H-y-4)
        p.curveTo(cx-rx,draw.H-y-4-ry,cx+rx,draw.H-y-4-ry,cx+rx,draw.H-y-4)
        p.lineTo(cx+rx,draw.H-y)
        draw.C.drawPath(p,**draw.paint(tint(GRAY,.17),DARK,.65))
    draw.C.ellipse(cx-rx,draw.H-cy+5-ry,cx+rx,draw.H-cy+5+ry,**draw.paint(white,DARK,.65))
    flow([(414.7,77),(447,77)],ink,1.05,4.4)
    italic(438,72.8,'X','t+4',DARK,8.7)
    # Recurrence is read right-to-left. Both queues use the same tick.
    flow([(394.3,80),(328,80)],GREEN,1,4.5,[2.6,1.8])
    line(328,80,326,80,GREEN,.88)
    flow([(326,80),(326,67.5)],GREEN,.9,3.8)
    flow([(326,80),(326,96.6)],GREEN,.9,3.8)
    dot(326,80,1.38,GREEN)
    italic(378,75,'X','t',GREEN)
    txt(358,90,'4 ticks per batch',7.3,'B',GREEN,'c')
    txt(278,83,'Queues',7.5,'B',GRAY,'c')


def images():
    txt(473,24,'Nearest-hit',8.55,'TB',ink,'c')
    txt(473,34,'rendering',8.55,'TB',ink,'c')
    for j in range(3):
        x=448+j*5.45;y=45+j*8.15
        box(x-.8,y-.8,39+1.6,45.72+1.6,white,'#97A9B7',.5)
        photo(f'view_{j+1}.png',x,y,39,45.72)
    txt(473,122,'Output frames',8.1,'TB',ink,'c')
    txt(473,132.5,'30 Hz',7.5,'S',GRAY,'c')

def pipeline():
    draw.place(0,19)
    flow([(29,17),(29,-10),(473,-10),(473,13)],PUR,.8,4)
    box(182,-18,100,16,white)
    txt(232,-7.55,'Requested camera path',7.75,'S',PUR,'c')
    section(70,176,'Backward pass · CPU',PUR,'#F9F7FD')
    section(263,166,'Forward pass · GPU',GREEN,'#F3FAF9')
    camera();network();projection();backward();mask()
    kernel(44,True);kernel(114,False)
    state();images();draw.restore()
