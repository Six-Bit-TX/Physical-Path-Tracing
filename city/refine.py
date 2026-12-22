"""Optional higher-coverage start set. All probes are from the intact checkpoint."""
from view import *
from collections import Counter
import argparse

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=DATA/'survey.json')
    a=parser.parse_args()
    start=now()
    torch.set_num_threads(4)
    seed=json.loads(a.base.read_text())
    center=np.array(seed['center'])
    model=City(2380)
    model.preload(center,[200,200,100],a.base)
    model.reset()
    # Sweep both streets in both directions at regular intervals. Alternate
    # heights and lateral positions without reading the actual simulation.
    direction=np.array([-.898794,.438371,0.])
    side=np.array([.438371,.898794,0.])
    freq=Counter()
    first={}
    probes=[]
    near=set(seed['near']+seed['pages'])
    for off in [0,12,-12,24,-24,36,-36,60,-60,72,-72,84,-84]:
        for axis,right in [(direction,side),(side,direction)]:
            if off==0 and axis is side:continue
            for x in (-8,0,8):
                p=center+off*axis+x*right+[0,0,0 if x else 5]
                for v in [axis,-axis,right,-right]:
                    pose=[*p,*(p+v),112.]
                    model.render(pose,intact=True)
                    touched=model.cache.pages[model.cache.touched_slots()].tolist()
                    for k in touched:
                        if k not in near:
                            if k not in first:first[k]=len(probes)
                            freq[k]+=1
                    probes.append([*p,*v])
        print("offset",off,len(probes),"extra",len(freq),"seconds",round(now()-start,2),flush=True)
    best=sorted(freq,key=lambda k:(-freq[k],first[k],k))[:2300-len(near)]
    seed['pages'].extend(best)
    seed['refinement']=dict(probes=probes,extra=len(best),seconds=now()-start)
    (DATA/'refined.json').write_text(json.dumps(seed,indent=1))
if __name__=='__main__':main()
