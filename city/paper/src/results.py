from method import *

def intervention():
    d=rows('causal')
    assert len(d)==2560 and sum(int(r['ppt_errors']) for r in d)==0
    assert next(int(r['tick']) for r in d if int(r['wrong_pixels']))==964
    assert all(int(r['ball_count'])==98 for r in d)
    assert round(float(d[-1]['ball_mean_m']),2)==28.86
    assert round(max(float(r['ball_max_m']) for r in d),2)==60.12
    for j,key in enumerate(['Full simulation','Offscreen pressure removed']):
        xx=145*j
        title(xx,8,'(a)' if not j else '(b)',key)
        photo('pressure_1.png',xx,15,143,122,(840*j+196,361,353,301))
        scale(xx+114,130,143*816/353*25/363,'50 m')
    title(301,8,'(c)','Position error along the lane (m)')
    x=lambda t:316+149*t*120/10240
    y=lambda v:111-1.42*v
    for v in [0,20,40,60]:
        line(x(0),y(v),465,y(v),grid,.5)
        txt(310,y(v)+2.5,v,7.3,'R',muted,'r')
    for t in range(0,81,20):
        txt(x(t),122,t,7.3,'R',muted,'c')
    txt(390,134,'Time (s)',7.8,'S',ink,'c')
    line(x(8),y(62),x(8),y(0),faint,.7,[1.6,2.1])
    txt(x(8)+4,35,'8 s delay',7.9,'S',muted)
    for field,col,label in [('ball_max_m',orange,'Max.'),('ball_mean_m',blue,'Mean')]:
        pts=[(x(int(r['tick'])/120),y(float(r[field]))) for r in d]
        path(pts,col,1.15,dash=[3,1.5] if col==blue else None)
        dot(*pts[-1],1.9,col,white,.4)
        txt(471,pts[-1][1]-.6,label,7.9,'B',col)
        txt(471,pts[-1][1]+9.2,f"{float(d[-1][field]):.2f}",7.4,'S',col)

def error(x,vals,y,color,half=1.35):
    a,b=y(min(vals)),y(max(vals))
    line(x,a,x,b,color,.62)
    for yy in (a,b): line(x-half,yy,x+half,yy,color,.62)

def scaling():
    raw=rows('measurements')
    times={}
    for r in raw:
        if int(r['k'])==128:
            times.setdefault((int(r['districts']),int(r['ticks']),r['solver']),[]).append(1000*float(r['physics_s']))
    keys=['full','regional','event']
    for i,(m,n) in enumerate(zip(keys,['Indexed full','Regional PPT','Event PPT'])): keymark(35+94*i,8,m,n)
    txt(502,8,'Batched physics time (ms)',8,'B',ink,'r')
    for side in [0,1]:
        off=side*166
        title(off,26,['(a)','(b)'][side],['Fixed duration, 7,200 ticks','Fixed world, 1,024 districts'][side])
        xx=[1,4,16,64,256,1024] if not side else [1200,2400,4800,7200,10240]
        x=lambda v:off+20+131*(math.log(v,4)/5 if not side else v/10240)
        y=lambda v:137-101*v/550
        for v in [0,100,200,300,400,500]:
            line(off+20,y(v),off+153,y(v),grid if v else muted,.45)
            txt(off+16,y(v)+2.5,v,7.1,'R',muted,'r')
        for v in xx if not side else [0,2500,5000,7500,10240]:
            txt(x(v),148,str(v) if not side else ('10,240' if v==10240 else f'{v:,}'),7.15,'R',muted,'c')
            line(x(v),137,x(v),139,muted,.55)
        txt(off+86,161,['Active districts (log scale)','Elapsed ticks at 120 Hz'][side],7.8,'S',ink,'c')
        for m in keys:
            arr=[times[(1024,v,m) if side else (v,7200,m)] for v in xx]
            assert all(len(q)==3 for q in arr)
            pts=[(x(v),y(median(t))) for v,t in zip(xx,arr)]
            path(pts,COL[m],1.18,dash=[3,2] if m=='regional' else None)
            for (p,q),t in zip(pts,arr):
                error(p,t,y,COL[m]); glyph(p,q,m,2.15)
    title(335,26,'(c)','Cumulative changes at 10,240 ticks')
    for j,(m,lab) in enumerate([('full','Indexed full'),('regional','Regional PPT'),('pruned','Skip remote debris'),
                                ('frozen','Solve feeder contacts analytically'),('event','Apply street deadlines')]):
        vals=times[(1024,10240,m)]
        assert len(vals)==3
        v=median(vals)
        x=lambda z:336+z*.237
        yy=40.5+24.7*j
        col=COL[m] if m in keys else '#647E98'
        txt(336,yy,lab,7.9,'S',ink)
        txt(502,yy,f'{v:.2f} ms',7.8,'B',col,'r')
        box(336,yy+3,x(v)-336,6.6,col)
        for t in vals:
            dot(x(t),yy+6.3,1.45,white,col,.6)
    assert abs(median(times[(1024,10240,'full')])/median(times[(1024,10240,'event')])-8.51)<.01

def coverage():
    q={r['name']:r for r in data('queues')}
    order=['waterfront','reveal','cuts','scan','quarter','city']
    labels=['Waterfront','Late cut','Four districts','Southward scan','Quarter map','Whole city']
    # Each small multiple shows the union of actual camera footprints.
    positions={p['name']:p for p in data('cameras')}
    x=lambda i:65+i*79.65
    y=lambda v:188-v*42
    for k in range(5):
        val=k*.5
        line(25,y(val),503,y(val),grid if k else muted,.48)
        txt(20,y(val)+2.5,f'{val:.1f}',7.3,'R',muted,'r')
    txt(0,94,'Simulation and rendering (s)',8.3,'B')
    for j,(key,lab) in enumerate([('full','Full simulation'),('region','Fixed region'),('deadline','Planned PPT')]):
        box(194+108*j,87.6,10,6.6,tint(COL[key],.83))
        txt(208+108*j,94,lab,7.9,'S')
    for j,name in enumerate(order):
        cx=x(j); meta=positions[name]
        txt(cx,7.5,labels[j],8.3,'B',ink,'c')
        u=cx-25;v=12;s=50/2904
        photo('city.jpg',u,v,50,3400*s)
        # Fill requested area, with the original registered map showing through.
        boxes=np.unique(np.array(meta['positions']),axis=0)
        if name=='scan':
            assert np.all(boxes[:,0]==boxes[0,0]) and np.all(np.diff(boxes[:,1])<=meta['view_h'])
            span=int(boxes[-1,1]-boxes[0,1]); boxes=boxes[:1]
        for px,py in boxes:
            h=meta['view_h']+(span if name=='scan' else 0)
            a,b,w,ht=u+px*s,v+py*s,meta['view_w']*s,h*s
            import draw
            draw.C.saveState(); draw.C.setFillColor(HexColor(amber)); draw.C.setFillAlpha(.25)
            draw.C.rect(a,draw.H-b-ht,w,ht,fill=1,stroke=0); draw.C.restoreState()
            box(a,b,w,ht,None,'#FFB56F',.83)
        obs=sum(deadlines[name][0]>0)
        txt(cx,80.5,f'{obs:,} streets',7.7,'S',muted,'c')
        ts=rows('queues_'+name)
        assert q[name]['equal'] and 'deadline mismatches 0 rays' in (I/f'check_{name}.txt').read_text()
        for i,key in enumerate(['full','region','deadline']):
            xx=cx+(i-1)*15
            vals=[float(r['ms'])/1000 for r in ts if r['method']==key]
            assert len(vals)==4 and abs(median(vals)*1000-q[name]['ms'][key])<1e-6
            yy=y(median(vals))
            box(xx-6.2,yy,12.4,188-yy,tint(COL[key],.83))
            error(xx,vals,y,ink,2.15)
            for ii,z in enumerate(vals):
                dot(xx+(ii-1.5)*2.65,y(z),1.25,white,COL[key],.57)
            line(xx-6.1,yy,xx+6.1,yy,COL[key],1.2)
        ratio=q[name]['full_speedup']
        txt(cx,201,f'{ratio:.2f}×',9.2,'H',ink,'c')
    txt(251,214,'Speedup of planned PPT over full simulation',7.9,'S',ink,'c')
