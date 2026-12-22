"""Demand-driven junction test. B and its hidden predecessor C enter as launches.
No contact, arrival state, future camera or full-solver output is an input.
"""
import argparse
import csv
import ctypes as C
from dataclasses import dataclass
import json
from math import cos, sin, sqrt
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image

from district_run import BUILD, FIELDS, camera, images, library, save, checked

N, HZ, FPS, R = 900, 120, 30, 2.5
EPS = 1e-8


@dataclass(frozen=True)
class Segment:
    time: float
    x: float
    y: float
    vx: float
    vy: float

    def at(self, now):
        return Segment(now, self.x+(now-self.time)*self.vx, self.y+(now-self.time)*self.vy,
                       self.vx, self.vy)


def commands(delay):
    # Two launch commands in the incoming lane. The faster ball is issued
    # five seconds later, 15 m behind B at that time.
    x = 28.18113883008419
    return dict(A=Segment(0.,6.,8.,1.,0.),
                B=Segment(delay,x,-38.54341649025257,0.,1.),
                C=Segment(delay+5,x,-48.54341649025257,0.,3.))


def impact(a,b,start,stop):
    """First approaching surface contact in a shared time interval."""
    t = max(start,a.time,b.time)
    if t>stop:
        return None
    p,q = a.at(t),b.at(t)
    x,y = p.x-q.x,p.y-q.y
    u,v = p.vx-q.vx,p.vy-q.vy
    vv,dp = u*u+v*v,x*u+y*v
    disc = dp*dp-vv*(x*x+y*y-4*R*R)
    if dp>=0 or disc<0:
        return None
    dt = (-dp-sqrt(disc))/vv
    if dt < -EPS or t+dt > stop+EPS:
        return None
    return min(stop,t+max(dt,0.))


def collide(a,b,t):
    p,q=a.at(t),b.at(t)
    x,y=p.x-q.x,p.y-q.y
    f=((p.vx-q.vx)*x+(p.vy-q.vy)*y)/(x*x+y*y)
    return (Segment(t,p.x,p.y,p.vx-f*x,p.vy-f*y),
            Segment(t,q.x,q.y,q.vx+f*x,q.vy+f*y))


class Junction:
    """Forward control and demand query share the same impact law.

    The approach is one-dimensional until the A/B encounter. In this fixture
    the hidden C launch can cause at most one earlier B/C impact. It then
    trails behind the aperture. The two alternatives never share state.
    """
    def __init__(self, delay, sparse):
        self.source=commands(delay)
        self.sparse=sparse
        self.a=self.source["A"]
        self.b=self.c=None
        self.turn=None
        self.trace=[]
        self.b_ticks=self.c_ticks=self.samples=self.queries=0
        self.contact_tests=0
        self.ready=False
        self.seam=-R  # first possible visible surface or shadow at y=0

    def backtrace(self,now,root):
        # At most one earlier contact is possible here. Reconstruct only
        # after a query, from the commands that have actually been issued.
        b=self.source["B"]
        self.queries+=1
        self.trace.append(dict(event="query",at=now,root=root))
        c=self.source.get("C")
        if c is not None and c.time<=now:
            t=impact(b,c,c.time,now)
            if t is not None:
                b,_=collide(b,c,t)
                self.trace.append(dict(event="BC",at=t,resolved_at=now,outgoing_vy=b.vy))
        self.b=b
        self.ready=True
        # A later launch would invalidate the segment. The fixture has no
        # further commands. Do not accept a previously unresolved impulse.
        if b.vy<=0 or (c is not None and (c.time>now or b.time<c.time)):
            raise ValueError("A single completed predecessor is required by this fixture")

    def commit(self,t,now):
        self.a,self.b=collide(self.a,self.b,t)
        self.turn=self.a
        self.trace.append(dict(event="AB",at=t,resolved_at=now,vx=self.a.vx,vy=self.a.vy))
        # The two paths after impact are certified by the static clearance
        # check and the +y road index. Reject unsupported deflections.
        if (abs(t-now)>EPS or abs(self.a.vx)>EPS or abs(self.b.vy)>EPS or
                not 3.25<=self.b.y<=8 or self.b.vx<=0):
            raise ValueError("Encounter outside the supported road fixture")

    def request(self,start,end,observe):
        # Broad phase against two query roots, with a conservative maximum
        # speed on the shared lane. No hidden launch trajectory is marched.
        src=self.source["B"]
        if end<src.time or self.turn:
            return
        xmax=self.a.at(end).x
        xmin=self.a.at(start).x
        near=xmin-2*R<=src.x<=xmax+2*R
        anchor=self.b if self.ready else src
        vmax=anchor.vy if self.ready else 3.
        upper=anchor.y+(end-anchor.time)*vmax
        body=near and upper>=self.a.y-2*R-EPS
        view=observe and upper>=self.seam
        if view and not self.ready:
            # Project the entire possible lane interval, allowing an extra
            # 20 m for a cast shadow on any site (z >= -8 m). The current
            # pose is known before the first possible contact in this shot.
            a=self.a.at(end)
            pose=view_pose(round(end*FPS)-1,a.x,a.y)
            view=lane_in_view(camera(pose),src.x,self.seam,upper)
        if not (body or view):
            return
        if not self.ready:
            self.backtrace(end,"body" if body else "aperture")
        if near:
            self.contact_tests+=1
            t=impact(self.a,self.b,start,end)
            if t is not None:
                self.commit(t,end)

    def forward(self,tick):
        # Independent 120 Hz march. Detect contacts by end-of-tick distance.
        # The two actual contacts lie on tick boundaries in these fixtures.
        now=tick/HZ
        for name in ("B","C"):
            if name not in self.source:
                continue
            seg=self.source[name]
            if now<=seg.time:
                continue
            old=getattr(self,name.lower()) or seg
            setattr(self,name.lower(),old.at(now))
            if name=="B":
                self.b_ticks+=1
            else:
                self.c_ticks+=1
        if self.turn:
            return
        self.a=self.a.at(now)
        def touching(p,q):
            dx,dy=p.x-q.x,p.y-q.y
            return (dx*dx+dy*dy<=4*R*R+EPS and dx*(p.vx-q.vx)+dy*(p.vy-q.vy)<0)
        if self.c and touching(self.b,self.c):
            self.b,self.c=collide(self.b,self.c,now)
            self.trace.append(dict(event="BC",at=now,resolved_at=now,outgoing_vy=self.b.vy))
        if self.b and touching(self.a,self.b):
            self.commit(now,now)

    def frame(self,i,observe=True):
        end=(i+1)/FPS
        if self.sparse:
            self.request(i/FPS,end,observe)
        else:
            for tick in range(4*i+1,4*i+5):
                self.forward(tick)
        # Geometry behind the southern opening cannot contribute a pixel.
        # The full run passes even hidden B to the shader for verification.
        if self.b is None or not observe or (self.sparse and not self.ready):
            return None
        if self.sparse and self.b.y+self.b.vy*(end-self.b.time)<self.seam:
            return None
        self.samples+=1
        return self.b.at(end)


def orb(x,y,horiz,vertical,enabled=True):
    # Product of the two rolling rotations, preserving phase across impact.
    h,v=horiz/(2*R),vertical/(2*R)
    return [x,y,3.11,R if enabled else 0.,
            -sin(v)*cos(h),sin(h)*cos(v),-sin(h)*sin(v),cos(v)*cos(h)]


def lane_in_view(cam,x,lo,hi):
    """Conservative frustum rejection for an incoming lane segment."""
    eye,fwd,right,up=cam.astype(float).reshape(4,3)
    ends=np.array([[x,lo,3.11],[x,hi,3.11]])-eye
    for edge in (right,-right,up,-up):
        inward=fwd+edge/np.dot(edge,edge)
        if max(ends@inward)<-20*np.linalg.norm(inward):
            return False
    return True


def view_pose(i,x,y):
    if i<360:
        return [x-6.,y-4.5,6.3,x+2.,y,3.1,83.]
    if i<690:
        return [12.,.6,8.5,25.,8.,3.,81.]
    return [x-10.,y-4.,6.5,x,y+1.,3.,80.]


def start(data):
    lib=library(BUILD/"crossing.so")
    p,s=C.c_void_p,C.c_char_p
    for name,params in (("junction_init",[s,s]),("junction_turn",[C.c_float]*4),
                        ("junction_draw",[p,p,p])):
        f=getattr(lib,name)
        f.argtypes,f.restype,f.errcheck,f._lib=params,C.c_int,checked,lib
    lib.junction_init(bytes(data),bytes(BUILD/"crossing.ptx"))
    return lib


def solve(lib,out,raw,delay,tag,pilot):
    sparse=tag=="ppt"
    sim=Junction(delay,sparse)
    poses=[] if sparse else json.loads((out/"poses.json").read_text())
    lib.reset(1,0)
    data=np.zeros(len(FIELDS))
    stream=(np.empty((720,1280,3),np.uint8) if pilot else images(raw/f"{tag}.rgb",N))
    rows=[]
    t0=perf_counter()
    for i in range(N):
        before=perf_counter()
        turned=sim.turn is not None
        b=sim.frame(i)
        now=(i+1)/FPS
        if turned:
            lib.step(data.ctypes.data)
            x,y=sim.turn.x,data[0]
        else:
            a=sim.a.at(now)
            x,y=a.x,a.y
            if sim.turn:
                lib.junction_turn(x,y,a.vx,a.vy)
        if sparse:
            poses.append(view_pose(i,x,y))
        cam=camera(poses[i])
        balls=np.array([orb(x,y,x-6,y-8),orb(b.x,b.y,b.x-sim.source["B"].x,
                       b.y-sim.source["B"].y) if b else orb(0,0,0,0,False)],np.float32)
        if b:
            # B first rolls north, then turns east. Reverse the product.
            balls[1,6]*=-1
        if not pilot or i in (0,300,365,551,578,606,617,635,680,691,777,820,899):
            rgb=stream if pilot else stream[i]
            lib.junction_draw(cam.ctypes.data,balls.ctypes.data,rgb.ctypes.data)
            if pilot and sparse:
                Image.fromarray(rgb).save(out/f"{i:03}.jpg")
        rows.append((i,now,x,y,int(data[3]),int(bool(sim.turn)),sim.b_ticks,sim.c_ticks,
                     sim.samples,(perf_counter()-before)*1000))
    elapsed=perf_counter()-t0
    if sparse:
        save(out/"poses.json",poses)
    with (out/f"{tag}.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow("frame time_s x y broken contact b_ticks c_ticks b_render_samples ms".split())
        w.writerows(rows)
    meta=dict(solver=tag,delay_s=delay,trace=sim.trace,b_ticks=sim.b_ticks,c_ticks=sim.c_ticks,
              b_render_samples=sim.samples,backtraces=sim.queries,contact_tests_sparse=sim.contact_tests,
              broken=int(data[3]),pilot=pilot,seconds=elapsed,fps=None if pilot else N/elapsed)
    save(out/f"{tag}.json",meta)
    print(meta,flush=True)
    return np.array(rows)[:,2:6]


def body_probe(delay,with_c):
    # Suppress camera queries completely. Only A can ask for B. Confirm
    # the event against the forward run, including a withdrawn C launch.
    probes=[]
    for sparse in (True,False):
        q=Junction(delay,sparse)
        if not with_c:
            del q.source["C"]
        for i in range(N):
            q.frame(i,observe=False)
        probes.append(q)
    a,b=probes
    if bool(a.turn)!=bool(b.turn) or (a.turn and abs(a.turn.time-b.turn.time)>EPS):
        raise ValueError("Incorrect body-only query")
    return dict(with_c=with_c,trace=a.trace,forward_trace=b.trace,
                b_ticks=a.b_ticks,c_ticks=a.c_ticks,render_samples=a.samples)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=Path("/dev/shm/pptstreets"))
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    root=args.out or Path("build/crossing_preview" if args.pilot else "results/crossing")
    lib=start(args.data)
    try:
        for name,delay in (("hit",0.),("late",6.)):
            out=root/name
            out.mkdir(parents=True,exist_ok=True)
            save(out/"inputs.json",{k:vars(v) for k,v in commands(delay).items()})
            save(out/"body_only.json",[body_probe(delay,c) for c in (True,False)])
            with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
                a,b=[solve(lib,out,Path(tmp),delay,tag,args.pilot) for tag in ("ppt","full")]
                np.testing.assert_allclose(a,b,rtol=0,atol=1.e-7)
                if bool(a[-1,3])!=(name=="hit") or bool(a[-1,2])!=(name=="hit"):
                    raise ValueError("Wrong encounter or destruction")
                if not args.pilot:
                    subprocess.run([sys.executable,"-Bu",str(Path(__file__).with_name("crossing_grade.py")),
                                    "--out",str(out),"--raw",tmp],check=True)
    finally:
        lib.close_world()


if __name__=="__main__":
    main()
