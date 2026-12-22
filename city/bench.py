"""One GPU process per solver, 300 sequential frames. See README for reproduction."""
import argparse,ctypes as C,csv,hashlib,json,os,threading,time
from pathlib import Path
import numpy as np
import psutil
from PIL import Image
from view import City,DATA,BUILD,ROOT,W,H,basis,now,torch

P=C.c_void_p
world=C.CDLL(str(BUILD/'world.so'))
world.start.argtypes=[C.c_char_p,C.c_int,C.c_double,P]
world.start.restype=P
world.lastError.restype=C.c_char_p
world.finish.argtypes=[P]
world.advance.argtypes=[P,P]
world.observe.argtypes=[P]*5
world.audit.argtypes=[P,P]
STATS=('particles ticks visited returned gpu_bytes primary secondary pavement impacts heat_J '
       'fracture_J integration_J max_energy_residual_J max_momentum_residual_Ns '
       'foundation_x_Ns foundation_y_Ns foundation_z_Ns gravity_z_Ns '
       'available_poses requested_poses revisits nonzero_spin_steps rotations spin_storage_peak '
       'graph_nodes graph_solved coupled_contacts traced_contacts deepest_path').split()
START=np.array([.61,508.43070,-450.37584,-13.032455,5.114207])
A=[494.43,-456.73,3.5,494,-445,3.3,82.]
B=[399.7,-415.6,20.,424.3,-418.17,2.5,74.]
def viewpoint(frame,b):
    if frame<90 or frame>=240:return A
    if frame>=180:return B
    forward=np.array([-.93089,.3653,0.])
    interior=np.array([-.438371,-.898794,0.])
    p=b[:3]
    scale=b[14]
    eye=p-forward*(6+1.8*scale)+interior*4.8+[0,0,2.2+scale*.6]
    target=p+forward*1.6+[0,0,.55]
    return [*eye,*target,78.]

def frustum(pose):
    eye,d,a,u,k=basis(pose)
    v=k*(H-1)/(W-1)
    n=np.array([d,d*k+a,d*k-a,d*v+u,d*v-u])
    n/=np.linalg.norm(n,axis=1)[:,None]
    return np.column_stack((n,-n@eye))

def save(path,x):
    path.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

class Peak:
    class Row(C.Structure):
        _fields_=[('pid',C.c_uint),('bytes',C.c_ulonglong),('gi',C.c_uint),('ci',C.c_uint)]
    def __init__(self):
        self.api=C.CDLL('libnvidia-ml.so.1')
        self.dev=P()
        assert self.api.nvmlInit_v2()==0
        assert self.api.nvmlDeviceGetHandleByIndex_v2(0,C.byref(self.dev))==0
        self.proc=psutil.Process()
        self.rss=self.vram=0
        self.samples=0
        self.done=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()
    def run(self):
        while True:
            entries=(self.Row*128)()
            cnt=C.c_uint(128)
            if self.api.nvmlDeviceGetComputeRunningProcesses_v3(self.dev,C.byref(cnt),entries)==0:
                for e in entries[:cnt.value]:
                    if e.pid==os.getpid():self.vram=max(self.vram,e.bytes)
            self.rss=max(self.rss,self.proc.memory_info().rss)
            self.samples+=1
            if self.done.wait(.025):break
    def finish(self):
        self.done.set();self.thread.join()
        if not self.vram:raise RuntimeError('No NVML samples')
        return dict(peak_vram_bytes=self.vram,peak_rss_bytes=self.rss,samples=self.samples)

def upload(city,m,ids,bodies):
    city.hide(m[city.broken:])
    city.move(ids,bodies[ids,:7])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('diameter',type=int,choices=(2,4,8))
    ap.add_argument('solver',choices=('ppt','full'))
    ap.add_argument('--raw-dir',type=Path,required=True)
    ap.add_argument('--output',type=Path,default=ROOT/'results')
    ap.add_argument('--slots',type=int,default=2380)
    ap.add_argument('--preload',type=float,default=200)
    ap.add_argument('--survey',type=Path,default=ROOT/'reports/survey.json')
    ap.add_argument('--timing-only',action='store_true')
    a=ap.parse_args()
    tag=a.solver
    full=tag=='full'
    d=a.output/str(a.diameter)
    d.mkdir(exist_ok=True,parents=True)
    raw=a.raw_dir
    raw.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    print(tag,a.diameter,torch.cuda.get_device_name(),flush=True)
    t0=now()
    peak=Peak()
    city=City(a.slots)
    city.preload([498,-458,3],[a.preload,a.preload,100],a.survey)
    city.reset()
    handle=world.start(os.fsencode(DATA/'particles.bin'),full,a.diameter,START.ctypes.data)
    if not handle:raise RuntimeError(world.lastError())
    pixels=torch.empty((300,H,W,3),dtype=torch.uint8,pin_memory=True)
    pixels.zero_()
    poses=json.loads((d/'poses.json').read_text()) if full else []
    initial=city.pagesLoaded
    logs=[];states=[]
    torch.cuda.synchronize()
    io0=psutil.Process().io_counters().read_bytes
    print('ready',initial,'pages',round(now()-t0,2),'s',flush=True)
    t1=last=now()
    for frame in range(300):
        ball=np.empty(16)
        n=world.advance(handle,ball.ctypes.data)
        if n<0:raise RuntimeError(world.lastError())
        if not full:poses.append(viewpoint(frame,ball))
        pose=poses[frame]
        planes=frustum(pose)
        m=np.empty((n,4),np.int32)
        bodies=np.empty((n,16),np.float64)
        ids=np.empty(n,np.int32)
        wanted=world.observe(handle,planes.ctypes.data,m.ctypes.data,bodies.ctypes.data,ids.ctypes.data)
        if wanted<0:raise RuntimeError(world.lastError())
        ids=ids[:wanted]
        t2=now()
        upload(city,m,ids,bodies)
        t3=now()
        color=city.render(pose,ball[[0,1,2,14,3,4,5,6]])
        pixels[frame].copy_(color,non_blocking=True)
        torch.cuda.synchronize()
        end=now()
        states.append((m,ids,bodies,ball))
        logs.append((frame,(end-last)*1000,(t2-last)*1000,(t3-t2)*1000,(end-t3)*1000,n,wanted,
                     *city.history[-1][1:],*ball[:3]))
        last=end
    elapsed=now()-t1
    io=psutil.Process().io_counters().read_bytes-io0
    memory=peak.finish()
    stats=np.zeros(len(STATS),np.float64)
    world.audit(handle,stats.ctypes.data)
    # Ask for a full pose reconstruction after timing, including every
    # offscreen body whose orientation the camera never requested.
    final=np.empty_like(bodies)
    empty=np.zeros((5,4))
    temp,allids=m.copy(),np.empty(n,np.int32)
    if world.observe(handle,empty.ctypes.data,temp.ctypes.data,final.ctypes.data,allids.ctypes.data)!=n:
        raise RuntimeError(world.lastError())
    world.finish(handle)
    report=dict(diameter=a.diameter,solver=tag,frames=300,width=W,height=H,dt=1/120,
        survey_sha256=hashlib.sha256(a.survey.read_bytes()).hexdigest(),
        binary_sha256=hashlib.sha256((BUILD/'world.so').read_bytes()).hexdigest(),
        ptx_sha256=city.hardware.program_sha256,
        gpu=torch.cuda.get_device_name(),gpu_slots=a.slots,preload_m=a.preload,preload_pages=initial,
        poses_source='live' if not full else 'PPT poses',setup_s=t1-t0,seconds=elapsed,
        fps=300/elapsed,p95_ms=float(np.sort([x[1] for x in logs])[284]),worst_ms=max(x[1] for x in logs),
        physics_query_s=sum(x[2] for x in logs)/1000,pose_upload_s=sum(x[3] for x in logs)/1000,
        raytrace_readback_s=sum(x[4] for x in logs)/1000,extra_pages=city.pagesLoaded-initial,
        disk_bytes=io,**memory,**dict(zip(STATS,stats)))
    save(d/(tag+'.json'),report)
    print(json.dumps(report,indent=1),flush=True)
    if not full:save(d/'poses.json',poses)
    with open(d/(tag+'.csv'),'w') as f:
        w=csv.writer(f)
        w.writerow('frame ms physics_ms upload_ms render_ms broken requested hits loads retries moved_sites resident ball_x ball_y ball_z'.split())
        w.writerows(logs)
    pixels.numpy().tofile(raw/(tag+'.rgb'))
    for i in (0,30,60,89,90,120,150,179,180,210,239,240,299):
        Image.fromarray(pixels[i].numpy()).save(d/f'{tag}_{i}.png')
    # Off-clock independent physics audit. Store what PPT committed, including
    # all proxy velocities and every requested orientation, for paired checking.
    matched=0
    if full:
        other=np.load(raw/'states.npz')
        for i,(m,ids,b,ball) in enumerate(states):
            if not (np.array_equal(other[f'm{i}'],m) and np.array_equal(other[f'b{i}'],ball)
                    and np.array_equal(other[f'p{i}'],b[:,:3]) and np.array_equal(other[f'v{i}'],b[:,7:])):
                raise RuntimeError(f'physical state mismatch at {i}')
            sel=other[f'i{i}']
            if not np.array_equal(other[f'q{i}'],b[sel,3:7]):raise RuntimeError(f'spin mismatch at {i}')
            matched+=len(sel)
        if not np.array_equal(other['final'],final):raise RuntimeError('all-particle recall failed')
        save(d/'paired.json',dict(exact_proxy_frames=300,exact_orientations=matched,final_recalled=len(final),
                                 all_fragment_frames=sum(len(s[0]) for s in states)))
    else:
        data={'final':final}
        for i,(m,ids,b,ball) in enumerate(states):
            for key,x in zip('mbpviq',(m,ball,b[:,:3],b[:,7:],ids,b[ids,3:7])):data[f'{key}{i}']=x
        np.savez(raw/'states.npz',**data)
    if a.timing_only:return
    city.reset()
    with open(raw/(tag+'_bare.rgb'),'wb') as stream:
        for i,(m,ids,b,ball) in enumerate(states):
            upload(city,m,ids,b)
            city.render(poses[i]).cpu().numpy().tofile(stream)
    if not full:
        city.reset()
        city.move([],None)
        with open(raw/'intact.rgb','wb') as stream:
            for p in poses:city.render(p,intact=True).cpu().numpy().tofile(stream)
    print('Finished',tag,flush=True)
if __name__=='__main__':main()
