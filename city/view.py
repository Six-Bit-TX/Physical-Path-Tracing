"""Load the actual paged VastVoro power diagram. No local scene substitute."""
import os,sys,json,math
from pathlib import Path
from time import perf_counter as now
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parent
VV=Path(os.environ.get("VASTVORO",Path.home()/"VastVoro"))
SOURCE=Path(os.environ.get("FULL30","data/full30"))
DATA=Path(os.environ.get("CITY_DATA",ROOT/"data"))
BUILD=ROOT/"build"
BUILD.mkdir(exist_ok=True)
sys.path[:0]=[str(VV/'matrixcity/no_lod'),str(VV/'FlashVoro')]
import paged_index as pg
from fit_mixed import fast,sky100,r,torch
from page_cache import Cache
pg.ROOT=BUILD
fast.TARGET=BUILD
W,H=1280,720
ORIGIN=np.array([512.,-205.,4.])
UNIT=12.5
BITS=16
PAGE=1<<BITS
GROUP=256

def basis(pose):
    p=np.array(pose,dtype=float)
    d=p[3:6]-p[:3]
    d/=np.linalg.norm(d)
    a=np.cross(d,[0,0,1])
    a/=np.linalg.norm(a)
    u=np.cross(a,d)
    return p[:3],d,a,u,np.tan(np.deg2rad(p[6])/2)

def camera(pose):
    eye,d,a,u,k=basis(pose)
    v=lambda b:torch.tensor(b,dtype=torch.float32)
    return r.TorchCamera(eye=v((eye-ORIGIN)/UNIT),width=W,height=H,
                         right=v(a*k),up=v(u*k*(H-1)/(W-1)))

def program(maxr,slots,n):
    # Patch local source at build time. Fail loudly if the expected API has changed.
    code=(pg.HERE/'envelope.cu').read_text()
    def replace(src,dst):
        nonlocal code
        if code.count(src)!=1: raise RuntimeError('Unsupported envelope.cu: '+src)
        code=code.replace(src,dst)
    replace('// SKY_FUNCTION',(ROOT/'ball.h').read_text()+'\n// SKY_FUNCTION')
    # sites is unused in the direct-color variant. It carries the observation
    # header (4 words + sphere) followed by the compact detached-site bitset.
    replace('    float4 s=params.spheres[k];\n#endif\n    float3 d=', '''
    const unsigned *ctrl=reinterpret_cast<const unsigned*>(params.sites);
    unsigned id=(unsigned)stableId(k);
    if(id < SOURCE_ROWS ? (ctrl[0] && ((ctrl[12+(id>>5)]>>(id&31))&1)) :
            (id < DYNAMIC_BASE || !ctrl[0] || id-DYNAMIC_BASE>=ctrl[1])) {
        optixIgnoreIntersection(); return;
    }
    float4 s=params.spheres[k];
#endif
    float3 d=''')
    replace('    int hits=0;', '''    int hits=0;
    const orb::Sphere ball=*reinterpret_cast<const orb::Sphere*>(params.sites+2);
    const float3 eye=orb::add(orb::mul(params.eye,12.5f),make_float3(512,-205,4));
    const float bt=orb::hit(ball,eye,d)/12.5f;''')
    replace('        float begin=floorP;', '''        if(floorP>bt+halo)break;
        float begin=floorP;''')
    replace('            begin=fmaxf(floorP,__uint_as_float(dist));','''            begin=fmaxf(floorP,__uint_as_float(dist));
            if(begin>bt+halo)break;''')
    replace('            lo=fmaxf(lo,-p);','''            lo=fmaxf(lo,-p);
            hi=fminf(hi,bt-p);''')
    replace('            float3 c=shade(k,a);','''            float3 c=shade(k,a);
            if(ball.cr.w>0.f) c=orb::mul(c,orb::shadow(ball,orb::add(eye,orb::mul(d,p*12.5f))));''')
    replace('    float3 sky=sky100(d);','''    float3 sky=(bt<1.e15f && logt>params.stop_logt) ?
        orb::shade(ball,eye,d,bt*12.5f) : sky100(d);''')
    target=BUILD/'dynamic.cu'
    target.write_text(code)
    flags=dict(MAX_RADIUS=f'{maxr:.10e}f',WINDOW='3.f',NEAR_CLIP='0.008f',
               DEFERRED=0,TRAIN_HITS=0,STREAM_RECORDS=0,PAGE_BITS=BITS,PAGE_SLOTS=slots,
               SOURCE_ROWS=n,DYNAMIC_BASE=((n+PAGE-1)//PAGE)*PAGE)
    return fast.program('flat',flags,target,background_source=sky100.cuda_source(.2,model=SOURCE/'sky.json'))

def inside(boxes,xyz,margin):
    out=np.ones(len(boxes),bool)
    for i in range(3):
        out&=boxes[:,i]<=(xyz[i]+margin[i]-ORIGIN[i])/UNIT
        out&=boxes[:,i+3]>=(xyz[i]-margin[i]-ORIGIN[i])/UNIT
    return out

class City:
    """The last GPU slot holds moved sites. Its GAS is rebuilt every frame.
    Intact sites still compete using their original page ID and ray interval."""
    def __init__(self,slots=2800):
        info=json.loads((DATA/'meta.json').read_text())
        meta=json.loads((SOURCE/'fit.json').read_text())
        self.n=n=meta['cells']
        assert n==info['cells'] and meta['geometry_files']['xyzr.f32']==info['xyzr_sha256']
        assert meta['origin_m']==ORIGIN.tolist() and meta['unit_m']==UNIT
        self.count=count=(n+PAGE-1)//PAGE
        self.slots=slots
        self.capacity=48
        self.cache=Cache(count,slots-1)
        self.epoch=0
        self.history=[]
        self.bounds=np.memmap(DATA/'bounds.bin',np.float32,'r',shape=((n+GROUP-1)//GROUP,6))
        self.x=pg.mapped(SOURCE/'xyzr.f32',n,'<f4',4)
        self.nd=pg.mapped(SOURCE/'nd.f16',n,'<f2',4)
        self.rgb=pg.mapped(SOURCE/'affine.f16',n,'<f2',16)
        self.program=program(info['maxr'],slots,n)
        self.check=torch.zeros(1,dtype=torch.int32,device='cuda')
        self.flags=torch.zeros(slots+count+1,dtype=torch.int32,device='cuda')
        self.table,self.keys,boxes=pg.page_table((count+1)*PAGE,slots,PAGE,GROUP,'cuda')
        boxes[:len(self.bounds)].copy_(torch.from_numpy(np.array(self.bounds)))
        boxes[len(self.bounds):]=torch.tensor([10000.]*3+[10001.]*3,device='cuda')
        self.ctrl=torch.zeros(12+(n+31)//32,device='cuda',dtype=torch.int32)
        self.scene=SimpleNamespace(spheres=torch.empty((slots*PAGE,4),device='cuda',dtype=torch.float32),
            normals_density=torch.empty((slots*PAGE,4),device='cuda',dtype=torch.float16),
            offsets=self.check,planes=self.table,local_geometry=True)
        self.allocate(self.capacity)
        self.colors=torch.empty((slots*PAGE,16),device='cuda',dtype=torch.float16)
        self.sources=[(self.x,self.scene.spheres),(self.nd,self.scene.normals_density),(self.rgb,self.colors)]
        self.hardware=pg.Hardware(self.scene,self.program,(count+1)*PAGE,BITS,slots,GROUP,boxes,self.flags,self.keys)
        self.keys[-1]=count
        self.pad=torch.tensor([10000.,10000.,10000.,1.e-5],device='cuda')
        self.scene.spheres[-PAGE:]=self.pad
        self.hardware.change([(count,slots-1)])
        self.ndyn=0
        self.staticMode=False
        self.links={}
        self.pagesLoaded=0
        fast.filter100.apply(torch.zeros((H,W,3),dtype=torch.float32,device='cuda'))
        torch.cuda.synchronize()

    def allocate(self,k):
        self.capacity=k
        self.scene.neighbors=torch.empty((k,H*W,3),dtype=torch.int32,device='cuda')
        # HardwareSphereRays uses only the pointer and shape[1].
        self.scene.sites_height=self.ctrl[:k].reshape(1,k)

    def load(self,pairs):
        if not pairs:return
        self.pagesLoaded+=len(pairs)
        for p,s,length in pg.transfer_spans(pairs,PAGE):
            start=p*PAGE
            end=min(self.n,start+length*PAGE)
            for source,dest in self.sources:
                dest[s*PAGE:s*PAGE+end-start].copy_(source[start:end],non_blocking=True)
            if end==self.n and end%PAGE:
                self.scene.spheres[s*PAGE+end-start:(s+length)*PAGE]=self.pad
        self.keys[:-1].copy_(torch.from_numpy(self.cache.pages.copy()))
        self.hardware.change(pairs)

    def preload(self,center,margin,survey=None):
        mask=inside(self.bounds,center,margin)
        pages=np.unique(np.flatnonzero(mask)//(PAGE//GROUP))
        if survey:
            seed=json.loads(Path(survey).read_text())
            pages=np.union1d(pages,seed['near']+seed['pages'])
        print("Initial region",len(pages),"pages",flush=True)
        _,pairs=self.cache.plan(pages,[],0)
        self.load(pairs)
        self.index(center,[min(x,170) for x in margin])

    def index(self,center,margin):
        # Invert original IDs by occupied metre only where contacts can start.
        # Group bounds are global. A distant impact faults in its own index.
        ids=np.flatnonzero(inside(self.bounds,center,margin))
        xyz=self.x.numpy()
        keys=[]; links=[]
        for i in range(0,len(ids),4096):
            jj=(ids[i:i+4096,None]*GROUP+np.arange(GROUP)).ravel()
            jj=jj[jj<self.n]
            p=xyz[jj,:3].astype('d')*UNIT+ORIGIN
            m=(np.abs(p-center)<=margin).all(1)
            q=np.floor(p[m]).astype(np.int64)+32768
            keys.append((q[:,0]<<32)+(q[:,1]<<16)+q[:,2])
            links.append(jj[m])
        if not keys:return
        keys=np.concatenate(keys)
        order=np.argsort(keys,kind='stable')
        self.links[len(self.links)]=(keys[order],np.concatenate(links)[order])

    def find(self,cell):
        x,y,z,n=map(int,cell)
        k=((x+32768)<<32)+((y+32768)<<16)+z+32768
        for attempt in range(2):
            for keys,rows in self.links.values():
                i=keys.searchsorted(k)
                if i+n<=len(keys) and keys[i+n-1]==k:return rows[i:i+n]
            if not attempt:self.index(np.array([x,y,z]),[24]*3)
        raise RuntimeError(f'Missing source sites for {cell}')

    def reset(self):
        self.ctrl.zero_()
        self.hidden={}
        self.broken=0
        self.cells=[]

    def hide(self,cells):
        # Tombstones prevent the old static copy from claiming power intervals.
        if not len(cells):return
        add=[self.find(c) for c in cells]
        self.cells.extend(add)
        ids=np.concatenate(add)
        word=ids>>5
        u,inv=np.unique(word,return_inverse=True)
        vals=np.zeros(len(u),np.uint32)
        np.bitwise_or.at(vals,inv,(1<<(ids&31)).astype(np.uint32))
        idx=torch.from_numpy(u+12).cuda()
        self.ctrl[idx]=self.ctrl[idx] | torch.from_numpy(vals.view(np.int32)).cuda()
        self.broken+=len(cells)

    def move(self,indices,poses):
        # Rigidly move centers, half-space normals and directional color axes.
        n=sum(len(self.cells[k]) for k in indices)
        if n>PAGE:raise OverflowError(f'{n} displaced sites need more dynamic pages')
        if n:
            counts=[len(self.cells[k]) for k in indices]
            ids=np.concatenate([self.cells[k] for k in indices])
            angles=poses[:,3:7]
            x,y,z,w=angles.T
            matrix=np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
                             [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
                             [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]]).transpose(2,0,1)
            rot=np.repeat(matrix,counts,axis=0)
            orig=self.x.numpy()[ids]
            xyz=orig[:,:3].astype('d')*UNIT+ORIGIN
            pos=np.repeat(poses[:,:3],counts,axis=0)
            orig[:,:3]=(np.einsum('nij,nj->ni',rot,xyz-np.floor(xyz)-.5)+pos-ORIGIN)/UNIT
            nd=self.nd.numpy()[ids]
            nd[:,:3]=np.einsum('nij,nj->ni',rot,nd[:,:3].astype('f'))
            col=self.rgb.numpy()[ids].reshape(-1,4,4)
            col[:,1:,:3]=np.matmul(rot,col[:,1:,:3].astype('f'))
            for dst,buf in [(self.scene.spheres,orig),(self.scene.normals_density,nd),(self.colors,col.reshape(n,16))]:
                dst[(self.slots-1)*PAGE:(self.slots-1)*PAGE+n].copy_(torch.from_numpy(buf),non_blocking=True)
        if n<self.ndyn:
            self.scene.spheres[(self.slots-1)*PAGE+n:(self.slots-1)*PAGE+self.ndyn]=self.pad
        if n or self.ndyn:
            self.hardware.change([(self.count,self.slots-1)])
        self.ndyn=n

    def render(self,pose,ball=None,intact=False):
        h=np.zeros(12,np.int32)
        h[0]=int(not intact)
        h[1]=self.ndyn
        if ball is not None:h[4:].view(np.float32)[:]=ball
        self.ctrl[:12].copy_(torch.from_numpy(h))
        cam=camera(pose)
        self.epoch+=1
        retries=0
        loads=0
        while True:
            self.flags.zero_();self.check.zero_()
            pixels=self.hardware.render(cam,self.colors,.01)
            flags=self.flags.cpu().numpy()
            requests=np.flatnonzero(flags[self.slots:]!=0)
            hits=np.flatnonzero(flags[:self.slots-1]!=0)
            _,pairs=self.cache.plan(requests,hits,self.epoch)
            needed=self.check.item()
            if not needed and not len(requests):break
            if needed:self.allocate(max(self.capacity*2,needed))
            if len(pairs)!=len(requests):raise RuntimeError('Unexpected repeat miss')
            self.load(pairs)
            loads+=len(pairs)
            retries+=1
        self.history.append((self.epoch,len(hits),loads,retries,self.ndyn,len(self.cache.resident)))
        return (fast.filter100.apply(pixels).clamp_(0,1)*255).round_().byte()
