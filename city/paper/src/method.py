from draw import *

def teaser():
    stress=rows('stress_ppt')
    assert int(float(stress[360]['moving']))==44298 and int(float(stress[-1]['broken']))==596813
    assert all(int(r['rgb_sse'])==0 for r in rows('stress_frames'))
    assert data('stress')['total']['damage_sse']==0
    returned=data('stress')['shots'][-1]
    assert (returned['shot'],returned['frames'],returned['rgb_sse'])==('return',360,0)
    photo('ppt_360.png',0,0,320,180)
    txt(6,173,'Third-person view',8,'B',white,'l',1.45)
    txt(314,173,'12.03 s',8,'B',white,'r',1.45)
    xx=lambda i:355+143*(i+1)/1800
    for j,(label,field,base,mx,color) in enumerate([('Broken anchors','broken',76,600,orange),('Moving fragments','moving',154,60,teal)]):
        txt(333,base-68,label,8.5,'H')
        txt(501,base-68,'Thousands',7.4,'I',muted,'r')
        yy=lambda val:base-val/mx*56
        for v in [0,mx//2,mx]:
            line(355,yy(v),498,yy(v),grid,.47)
            txt(350,yy(v)+2.35,v,7.3,'R',muted,'r')
        points=[(xx(i),yy(float(r[field])/1000)) for i,r in enumerate(stress)]
        path([(355,base),*points,(498,base)],None,fill=tint(color,.105),close=True)
        path(points,color,.64 if j else 1.15)
        line(xx(360),yy(mx)-2,xx(360),base,ink,.68,[2,1.9])
        dot(*points[360],2.35,color,white,.7)
        v=int(float(stress[360][field]))
        txt(xx(360)+5,points[360][1]+(20 if j else 10),f'{v:,}',7.45,'B',color,'l',1.9,white)
    for t in (0,15,30,45,60):
        txt(xx(t*30-1),164,t,7.25,'R',muted,'c')
    txt(427,177,'Time (s)',7.8,'S',ink,'c')

def crossing():
    hit=data('hit_ppt'); late=data('late_ppt')
    for exp in ['hit','late']:
        check=data(exp+'_scores')
        assert len(set(check['sha256'].values()))==1
    assert (hit['broken'],late['broken'])==(2572,0)
    query,bc,ab=[r['at'] for r in hit['trace']]
    assert (bc,ab)==(10.,20.6) and abs(query-361/30)<1e-8
    # True y coordinates. The two centers need not coincide at contact.
    title(0,8,'(b)','Northward position (m)')
    state=rows('crossing'); inputs=data('hit_inputs')
    x=lambda t:22+194*t/25.5
    y=lambda v:23+(25-v)*1.49
    bot=y(-53)
    for v in [-50,-25,0,25]:
        line(x(0),y(v),x(25.5),y(v),grid,.48)
        txt(17,y(v)+2.5,str(v).replace('-','−'),7.3,'R',muted,'r')
    for t in range(0,26,5):
        line(x(t),bot,x(t),bot+2.6,muted,.55)
        txt(x(t),bot+11,t,7.3,'R',muted,'c')
    line(22,bot,216,bot,muted,.55)
    txt(118,bot+22.3,'Time (s)',7.7,'S',ink,'c')
    A=[(x(float(r['time_s'])),y(float(r['y']))) for r in state[:765]]
    b0,c0=inputs['B']['y'],inputs['C']['y']
    b1=b0+bc; c1=c0+(bc-5)*3; b2=b1+(ab-bc)*3
    B=[(x(0),y(b0)),(x(bc),y(b1)),(x(ab),y(b2)),(x(25.5),y(b2))]
    D=[(x(5),y(c0)),(x(bc),y(c1)),(x(25.5),y(c1+25.5-bc))]
    for points,col in [(A,orange),(B,blue),(D,teal)]:
        path(points,tint(col,.18),5.4)
        path(points,col,1.55)
        dot(*points[0],2.35,col,white,.6)
    for u,v,lab,col in [(3,8,'A',orange),(3,b0+3,'B',blue),(5,c0,'C',teal)]:
        txt(x(u)-2 if lab!='C' else x(u)-12,y(v)-6 if lab!='C' else y(v)+2,lab,9,'H',col)
    # Highlight the earlier impact and the query that resolves it.
    for t,v1,v2 in [(bc,b1,c1),(ab,8,b2)]:
        line(x(t),y(v1),x(t),y(v2),ink,1)
        for v in [v1,v2]: dot(x(t),y(v),2.05,white,ink,1.05)
    txt(27,19,'A and B collide at 20.60 s',8,'B')
    path([(121,16.7),(x(ab)-12,16.7),(x(ab),y(8)-4)],muted,.65)
    txt(28,71,'Camera query',8,'B',violet)
    txt(28,81,'12.03 s',7.9,'S',violet)
    line(82,68.4,x(query)-3.5,68.4,violet,.65)
    dot(x(query),68.4,2.4,violet)
    line(x(query),70.8,x(query),y(b1+3*(query-bc))-3,violet,.67,[1.4,1.8])
    curve(x(query)-2,71,x(query)-18,72,x(bc)-18,91,x(bc)-3,y(b1)-2,violet,1.15,[2.8,1.8],4.6)
    path([(x(bc)+3,y(c1)+1),(107,120),(116,120)],muted,.6)
    txt(119,123,'C hits B off camera',7.8,'B')
    txt(119,132,'10.00 s',7.8,'S',muted)

    # Same launch offset as the delayed intervention. There is no A-B contact.
    late_b=[(x(6),y(b0)),(x(16),y(b1)),(x(25.5),y(b1+9.5*3))]
    path(late_b,muted,1.05,dash=[3,2])
    txt(219,110,'B after delay',7.7,'B',muted,'r',1.45,white)
    line(203,101,x(23),y(b1+7*3)+2.5,muted,.55)

def plan():
    rows0=data('cameras'); roads=np.array(data('roads')['roads'])
    x0=(roads[:,0]+3152)//2; y1=(4864-roads[:,1])//2
    x1=x0+32*(1+roads[:,2]); y0=y1-32*(2-roads[:,2])
    ids=np.arange(len(roads)); last={}
    for c in rows0:
        u,v=np.asarray(c['positions']).T[:,:,None]
        over=(u<x1)&(u+c['view_w']>x0)&(v<y1)&(v+c['view_h']>y0)
        L=(over*(4*np.arange(1,len(over)+1))[:,None]).max(axis=0)
        D=np.maximum(0,(L[None,:]-960*np.abs(ids[:,None]-ids[None,:])).max(axis=1))
        assert np.count_nonzero(L)==c['unique_roads'] and np.count_nonzero(D)==c['driver_roads']
        assert L.sum()==c['grain_ticks'] and D.sum()==c['driver_ticks']
        last[c['name']]=(L,D)
    return list(zip(x0,y0,x1-x0,y1-y0)),last
roads,deadlines=plan()

def mechanism():
    L,D=deadlines['waterfront']
    assert (sum(L>0),sum((L==0)&(D>0)),sum(D==0))==(49,518,457)
    title(0,8,'(a)','Streets in the simulation')
    title(164,8,'(b)','Camera footprint')
    title(294,8,'(c)','Time needed on each street')
    # Both optical projections are registered to the same 2 m grid.
    s=163/3400; w=2904*s; u=4; v=15
    photo('city.jpg',u,v,w,163)
    for i,(x,y,a,b) in enumerate(roads):
        if L[i]: f=amber
        elif D[i]: f=aqua
        else: f='#8695A2'
        box(u+x*s,v+y*s,a*s,b*s,f)
    rx=u+1216*s; ry=v+392*s
    box(rx,ry,363*s,425*s,None,white,.85)
    scale(24,172,500*s,'1 km')
    ix=164; iw=103; ih=iw*425/363
    for end,org in [(15,ry),(15+ih,ry+425*s)]:
        line(rx+363*s,org,u+w,org+(end-org)*(u+w-rx-363*s)/(ix-rx-363*s),white,.58)
        line(u+w,org+(end-org)*(u+w-rx-363*s)/(ix-rx-363*s),ix,end,muted,.58)
    photo('pressure_1.png',ix,15,iw,ih,(0,0,816,956))
    scale(178,15+ih-6,iw*50/363,'100 m')
    for j,(count,name,f) in enumerate([(49,'In view',amber),(518,'Indirect influence',aqua),(457,'Skipped','#8695A2')]):
        yy=146.5+j*13.4
        box(ix,yy-5.6,7,5.6,f,muted,.32)
        txt(ix+26,yy,str(count),8.1,'B',ink,'r')
        txt(ix+31,yy,name,7.75,'S')
    assert D[481]==10240 and np.array_equal(D[469:494],np.maximum(0,10240-960*np.abs(np.arange(-12,13))))
    # Exact constant-camera example for consecutive zero-based IDs.
    x=lambda i:304+(i-468)*7.5
    y=lambda t:145-1.24*t
    for t in [0,20,40,60,80]:
        line(x(468)-4,y(t),x(494)+4,y(t),grid,.45)
        txt(x(468)-8,y(t)+2.3,t,7.2,'R',muted,'r')
    for i in range(468,495):
        d=D[i]/120
        if d:
            box(x(i)-3.15,y(d),6.3,145-y(d),amber if L[i] else '#8DDED2')
            line(x(i)-3.15,y(d),x(i)+3.15,y(d),orange if L[i] else teal,1)
        else:
            box(x(i)-3.15,143.5,6.3,1.5,'#8E9BA6')
    line(x(468)-4,145,x(494)+4,145,muted,.6)
    for i in [469,473,477,481,485,489,493]:
        txt(x(i),156,i,7.4,'B' if i==481 else 'R',orange if i==481 else muted,'c')
    txt(x(481),171,'Street ID in pressure chain',7.8,'S',ink,'c')
    txt(286,24,'Time (s)',7.5,'S',muted)
    txt(x(481),29,'85.33 s',8.1,'H',orange,'c')
    txt(306,59,'8 s per link',7.9,'B',teal)
    arrow(x(480)-1,y(D[480]/120)-8,x(474),y(D[474]/120)-8,teal,1.05,5)
    txt(498,57,'Omitted',7.8,'I',muted,'r')
    txt(498,67,'history',7.8,'I',muted,'r')
