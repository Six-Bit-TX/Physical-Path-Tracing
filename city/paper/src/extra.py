from results import *
import draw

def schematic():
    # An oblique projection of the two analytic approach lanes.
    # Architectural context, the aperture and glyphs are schematic.
    sa=data('hit_inputs')
    x0=sa['B']['x']; y0=sa['A']['y']
    def pr(x,y,h=0): return (232+3.45*(x+y),65+1.57*(x-y)-3*h)
    def quad(a,b,c,d,z,fill,edge=white,lw=.42):
        path([pr(a,b,z),pr(c,b,z),pr(c,d,z),pr(a,d,z)],edge,lw,fill,close=True)
    def block(a,b,c,d,h):
        # Visible faces of a massing model.
        p,q,r,s=pr(a,b),pr(c,b),pr(c,d),pr(a,d)
        P,Q,R,S=pr(a,b,h),pr(c,b,h),pr(c,d,h),pr(a,d,h)
        path([p,q,Q,P],white,.45,'#CAD6DF',close=True)
        path([q,Q,R,r],white,.45,'#B2C4D0',close=True)
        for z in range(2,h,2):
            line(*pr(c,b,z),*pr(c,d,z),'#DCE6ED',.33)
            line(*pr(a,b,z),*pr(c,b,z),'#EDF2F6',.33)
        for v in np.arange(b+1.4,d,1.8):
            line(*pr(c,v,.15),*pr(c,v,h),'#D6E0E7',.36)
        quad(a,b,c,d,h,'#E8EEF1')
        if c-a>5 and d-b>6: quad(a+1.4,b+1.4,a+4,b+4,h+.1,'#D6E1EA',white,.4)
    for a,b,c,d in [(-14,-49,-5,-5),(-22,5,-5,9),(5,-47,12,-5),(5,5,11,10)]:
        quad(a,b,c,d,0,'#EDF2F5')
    quad(-5,-58,5,10,0,'#DBE3EA')
    quad(-24,-5,10,5,0,'#DBE3EA')
    for u in [-4.25,4.25]:
        line(*pr(u,-58),*pr(u,-5),white,.77)
        line(*pr(-24,u),*pr(-5,u),white,.77)
        line(*pr(5,u),*pr(10,u),white,.77)
        line(*pr(u,5),*pr(u,10),white,.77)
    for v in np.arange(-3.7,3.8,1.15):
        for d in (-6.2,5.25):
            quad(v,d,v+.59,d+1,0,white,None)
            quad(d,v,d+1,v+.59,0,white,None)
    for a,b,c,d,h in [(-14,-47,-7,-37,4),(-13,-36,-7,-30,3),(-14,-29,-7,-20,7),
                      (-14,-19,-7,-13,4),(-14,-12,-7,-6.8,6),(-16,6.6,-7,9.8,3),
                      (6.6,-31,10,-16,3),(6.6,-15,11,-7,4),(7,7,10,10,5)]:
        block(a,b,c,d,h)
    def ball(x,y,r,co):
        dot(x,y+r*.59,r*.89,'#8DA1AF')
        dot(x,y,r+.45,white)
        draw.C.saveState()

        # PDF shading coordinates are bottom-up.
        t=draw.C.beginPath();t.circle(x,draw.H-y,r)
        draw.C.clipPath(t,stroke=0,fill=0)
        draw.C.radialGradient(x-.32*r,draw.H-y+.45*r,1.51*r,
            [HexColor(tint(co,.55)),HexColor(co),HexColor('#162638')],[0,.44,1])
        curve(x-r,y-.61*r,x-.7*r,y+.36*r,x+.4*r,y+.88*r,x+r,y+.12*r,ink,r*.22)
        curve(x-r,y-.7*r,x-.7*r,y+.27*r,x+.4*r,y+.79*r,x+r,y+.03*r,white,.4)
        dot(x-.3*r,y-.5*r,.1*r,white)
        draw.C.restoreState()
    # Colored paths show travel direction. Markers at the two impact times.
    ay=8; bx=sa['B']['x']; b0=sa['B']['y']-ay; c0=sa['C']['y']-ay
    b1=b0+10; c1=c0+15; b2=b1+31.8
    a0=sa['A']['x']-bx; a1=a0+20.6
    def track(a,b,c,d,co):
        line(*pr(a,b,1.65),*pr(c,d,1.65),white,3.3)
        arrow(*pr(a,b,1.65),*pr(c,d,1.65),co,1.8,5.5)
    track(0,c0,0,c1-2,teal);track(0,b1,0,b2-2,blue)
    track(a0,0,a1-2,0,orange)
    track(a1,0,a1,10,orange);track(0,b2,11,b2,blue)
    for u,v,lab,c in [(a0,0,'A',orange),(0,b0,'B',blue),(0,c0,'C',teal)]:
        x,y=pr(u,v,1.65);dot(x,y,5.1,c,white,.6)
        txt(x,y+2.35,lab,7.15,'H',white,'c')
    for u,v,c,r in [(0,c1,teal,8.48),(0,b1,blue,8.48),(a1,0,'#F26421',7.23),(0,b2,blue,7.23)]:
        ball(*pr(u,v,2.4),r,c)
    # Backward request points to the impact, separate from motion in the street.
    xx,yy=pr(0,(b1+c1)*.5,2.4)
    curve(200,111,183,148,133,156,xx+4,yy+11,violet,1.15,[3.2,2.4],5.3)
    path([(192,100),(200,96),(207,101),(199,105)],white,.45,violet,close=True)
    path([(192,100),(199,105),(199,111),(192,106)],white,.45,'#603780',close=True)
    path([(199,105),(207,101),(207,107),(199,111)],white,.45,'#4E3466',close=True)
    path([(196,101),(191,95),(186,101),(193,104)],white,.5,violet,close=True)
    txt(221,116,'Camera query',8,'B',violet)
    txt(221,126,'12.03 s',7.7,'S',violet)
    line(208,107,218,113,violet,.68)
    txt(4,37,'Hidden contact',8.4,'B')
    txt(4,47,'10.00 s',7.8,'S',muted)
    path([(37,50),(37,65),(xx-2,yy-9)],muted,.65)
    txt(293,13,'Visible impact',8.4,'B',ink,'r')
    txt(293,23,'20.60 s',7.8,'S',muted,'r')
    path([(247,18),(228,18),(222,45)],muted,.65)
    txt(147,154,'Recover prior impact',7.8,'B',violet)
    txt(7,170,'Schematic',7.4,'I',muted)


def approach():
    title(0,8,'(a)','Backward query at a street crossing')
    draw.C.saveState()
    draw.C.translate(0.5,draw.H-11)
    draw.C.scale(.908,.908)
    draw.C.translate(0,-draw.H)
    schematic()
    draw.C.restoreState()
    place(281,0)
    crossing()
    restore()

def fidelity():
    raw=rows('audit')
    assert len(raw)==2560
    count=sum(int(r['foreground']) for r in raw)
    series=[]
    for sse in ['sse','blank_sse']:
        series.append([10*math.log10(3*255**2*n/sum(int(r[sse]) for r in raw)) for n in (2904*3400*2560,count)])
    assert np.allclose(series,[[35.04,17.34],[29.97,12.27]],atol=.005)
    for j,(im,lab) in enumerate([('full','Full simulation'),('coarse','Debris omitted'),('difference','Difference ×6')]):
        x=j*112
        title(x,8,['(a)','(b)','(c)'][j],lab)
        photo(im+'_10240.png',x,15,110,110,(0,0,190,190))
    title(348,8,'(d)','Pooled PSNR (dB)')
    x=lambda v:351+v*3.6
    for v in [0,10,20,30,40]:
        line(x(v),19,x(v),110,grid,.42)
        txt(x(v),122,v,7.5,'R',muted,'c')
    line(x(25),17,x(25),110,muted,.65,[2,1.5])
    for j,pair in enumerate(series):
        yy=26+46*j
        txt(351,yy,['Debris omitted','Static image'][j],7.9,'B')
        for k,z in enumerate(pair):
            v=yy+10+k*15
            col=[teal,orange][k]
            box(351,v-4,x(z)-351,9,col)
            txt(x(z)+2,v+3,f'{z:.2f}',7.3,'B',col)
    for x0,col,lab in [(347,teal,'Whole frame'),(421,orange,'Changed pixels')]:
        box(x0,133,7,6,col);txt(x0+10,139,lab,7.7,'S')
    txt(0,139,'Same 380 m × 380 m crop at 85.33 s',7.8,'S',muted)
    scale(311,118,110/190*25,'50 m')

def latency():
    stats=next(r for r in data('predict') if r['name']=='reveal')
    times=rows('predict_reveal')
    assert stats['equal'] and len(times)==4*3*2560
    title(0,8,'(a)','GPU cost of the first frame after the cut (ms)')
    title(296,8,'(b)','Total GPU time for 2,560 frames (s)')
    xl=lambda ms:91+189*(math.log10(ms)+2)/5
    xr=lambda s:299+s*62.8
    for t in [.01,.1,1,10,100,1000]:
        line(xl(t),22,xl(t),122,grid,.5)
        txt(xl(t),134,f'{t:g}',7.4,'R',muted,'c')
    for t in [0,1,2,3]:
        line(xr(t),22,xr(t),122,grid,.5)
        txt(xr(t),134,t,7.4,'R',muted,'c')
    line(xl(100/3),25,xl(100/3),122,muted,.73,[2,1.8])
    txt(xl(100/3),20.5,'33.3 ms',7.4,'S',muted,'c')
    for j,(key,label) in enumerate([('full','Full simulation'),('demand','On demand'),('forecast','Forecast'),('bounded','Bounded lag')]):
        r=stats[key]; c=COL[key]
        vals=[q for q in times if q['method']==key]
        cut=[float(q['ms']) for q in vals if int(q['tick'])==9220]
        total=[sum(float(q['ms']) for q in vals if int(q['trial'])==k)/1000 for k in range(3)]
        assert abs(median(cut)-r['cut_ms'])<1e-6 and abs(median(total)*1000-r['ms'])<1e-6
        v=34+25*j
        txt(0,v+2.5,label,8.1,'B',c)
        for drawx,trial in [(xl,cut),(xr,total)]:
            p=drawx(median(trial))
            line(drawx(min(trial)),v,drawx(max(trial)),v,c,1.2)
            for t in trial: dot(drawx(t),v,1.85,white,c,.7)
            glyph(p,v,key,3.45)
            lab=f'{median(trial):.2f}'
            if drawx==xl:
                isleft=p>224
                txt((drawx(min(trial))-6 if isleft else drawx(max(trial))+7),v+2.3,lab,7.6,'B',c,'r' if isleft else 'l',1.8,white)
            else:
                isleft=p>453
                txt(drawx(min(trial))-7 if isleft else drawx(max(trial))+8,v+2.3,lab,7.6,'B',c,'r' if isleft else 'l',1.8,white)
    txt(184,147,'Frame time (log scale)',7.7,'S',ink,'c')
    txt(393,147,'Total time (linear scale)',7.7,'S',ink,'c')
