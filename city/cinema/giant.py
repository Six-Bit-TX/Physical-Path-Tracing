"""The 2,048 × 1,024 m MatrixCity film. Run from city/ after building giant.so."""
import ctypes as C
import argparse,csv,os,subprocess
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.interpolate import PchipInterpolator
from PIL import Image

build=Path('build/cinema')
def keys(pairs,log=False):
    x,y=np.array(pairs).T
    p=PchipInterpolator(x,np.log(y) if log else y)
    return (lambda x: np.exp(p(x))) if log else p

def smooth(t,a,b):
    u=np.clip((t-a)/(b-a),0.,1.)
    return u**3*(10+u*(6*u-15))

az=keys([(0,0),(26,0),(32,0),(50,60),(62,104),(74,159),(82,189),
         (100,253),(117,326),(126,364),(139,444),(152,525),(157,550),(169,612),(180,655)])
el=keys([(0,90),(20,90),(27,68),(35,36),(44,27),(54,18),(63,24),(73,19),
         (81,16),(91,27),(108,43),(122,27),(134,20),(143,24),(156,22),(164,39),(180,73)])
radius=keys([(0,136000),(3,131000),(10,26300),(17,5300),(23,2930),(30,2120),
             (38,1810),(49,1970),(62,1630),(74,1520),(83,1490),(95,1880),(104,2490),
             (118,1740),(129,2160),(142,1650),(155,1700),(165,2340),(180,5000)],True)
def camera(t,y,w):
    # Work in world coordinates. Inner approach tracks the active crushing front.
    a,e=np.deg2rad([az(t),el(t)])
    z=radius(t)
    angle=77.
    focus=.5*w/np.tan(np.deg2rad(angle/2))
    r=np.array([np.sin(a),np.cos(a),0.])
    right=np.array([np.cos(a),-np.sin(a),0.])
    p=np.array([-84.,y,512.61])
    initial=1.-smooth(t,0,14)
    target=p+np.array([-1536.,-1856.-y,0])*initial
    target[2]-=100.*smooth(t,19,43)
    eye=target-r*z*np.cos(e)+np.array([0,0,z*np.sin(e)])
    # Dive towards the contact patch twice, joining the orbit tangentially.
    for t0,t1,t2,t3 in [(59,71,83,96),(136,148,157,168)]:
        a0=smooth(t,t0,t1)*(1-smooth(t,t2,t3))
        if not a0:continue
        offset=float(2.*smooth(t,t0,t3)-1.)
        if t0==59:
            near=p+np.array([offset*630.,765.,-131.])
            look=p+np.array([offset*130.,310.,-355.])
        else:
            near=p+np.array([offset*650.,647.,-274.])
            look=p+np.array([offset*149.,212.,-423.])
        eye=eye*(1-a0)+near*a0
        target=target*(1-a0)+look*a0
    # Keep a high line of sight when the orbit crosses a neighboring skyline.
    eye[2]+=105.*smooth(t,45,52)*(1.-smooth(t,59,64))
    eye[2]+=120.*smooth(t,129,137)*(1.-smooth(t,139,144))
    eye[1]-=310.*smooth(t,156,162)*(1.-smooth(t,163,170))
    eye[2]+=180.*smooth(t,154,162)*(1.-smooth(t,162,169))
    fw=target-eye
    fw/=np.linalg.norm(fw)
    if abs(fw[2])<.99999999:
        right=np.array([fw[1],-fw[0],0.])
        right/=np.linalg.norm(right)
    up=np.cross(right,fw)
    return np.asarray([*eye,*fw,*right,*up,focus,smooth(t,13,19),0.],dtype='f')

def check(problem):
    if problem:raise RuntimeError(problem.decode())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--height',type=int,default=1080)
    parser.add_argument('--ss',type=int,choices=(1,2),default=2)
    parser.add_argument('--out',type=Path,default=build/'giant.mp4')
    parser.add_argument('--stills',type=float,nargs='+')
    parser.add_argument('--device-mb',type=int,help='limit device buffers when sharing the GPU')
    parser.add_argument('--start',type=float,default=0)
    parser.add_argument('--stop',type=float,default=180)
    args=parser.parse_args()
    if args.device_mb:
        os.environ['PPT_CINEMA_MB']=str(args.device_mb)
    h=args.height
    w=h*16//9
    lib=C.CDLL(str(build/'giant.so'))
    for method,sign in [(lib.start_film,[C.c_int]*3),(lib.advance_film,[C.c_int,C.c_void_p]),(lib.expose,[C.c_void_p]*2)]:
        method.argtypes=sign
        method.restype=C.c_char_p
    check(lib.start_film(w,h,args.ss))
    buf=np.empty((h,w,3),dtype='u1')
    values=np.zeros(7,dtype='f8')
    def frame(f):
        tick=round((f+1)*4/3)
        check(lib.advance_film(tick,values.ctypes.data))
        dt=((f+1)*4/3-tick)/120
        cam=camera(f/30,values[0]+dt*values[2],w)
        cam[14]=dt
        check(lib.expose(cam.ctypes.data,buf.ctypes.data))
        return [f,tick,*values,*cam]
    if args.stills:
        args.out.mkdir(exist_ok=True,parents=True)
        for t in sorted(args.stills):
            t0=monotonic()
            row=frame(round(t*30))
            print(t,round(monotonic()-t0,3),np.round(row[2:7],2),flush=True)
            Image.fromarray(buf).save(args.out/f'{t:06.2f}.jpg',quality=96,subsampling=0)
        return
    begin=round(30*args.start)
    end=round(30*args.stop)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt','rgb24','-r','30','-i','-',
         '-an','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709','-colorspace','bt709',
         '-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-crf','16','-preset','veryfast',
         '-threads','10','-pix_fmt','yuv420p','-movflags','+faststart','-metadata','title=Physical Path Tracing | MatrixCity',str(args.out)]
    start=monotonic()
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc, args.out.with_suffix('.csv').open('w') as log:
        writer=csv.writer(log)
        writer.writerow('frame tick ball_y angle speed broken moving direct sites x y z fx fy fz rx ry rz ux uy uz focal transition dt'.split())
        for f in range(begin,end):
            writer.writerow(frame(f))
            proc.stdin.write(memoryview(buf).cast('B'))
            if f%150==0:
                snaps=args.out.with_suffix('.stills')
                snaps.mkdir(exist_ok=True)
                Image.fromarray(buf).save(snaps/f'{f:05}.jpg',quality=95,subsampling=0)
            if (f+1-begin)%150==0:
                print(f+1,round(monotonic()-start,2),'s',round((f+1-begin)/(monotonic()-start),2),'fps',int(values[3]),flush=True)
                log.flush()
    if proc.returncode:raise RuntimeError('ffmpeg failed')
if __name__=='__main__':main()
