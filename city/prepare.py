"""Build an optional regional start set from static panoramic probes.

The only inputs are the unmodified city and the crossing coordinates and
street axes. No projectile, camera track, simulated state or scored RGB.
"""
from view import *
from collections import Counter
import argparse

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--slots',type=int,default=2250)
    args=a.parse_args()
    torch.set_num_threads(4)
    start=now()
    city=City(args.slots)
    center=np.array([498.,-458.,3.])
    city.preload(center,[200,200,100])
    city.reset()
    axis=np.array([-.898794,.438371,0])
    side=np.array([.438371,.898794,0])
    popular=Counter()
    near=set(city.cache.resident)
    probes=[]
    # A ring of views at the crossing and along the two intersecting streets.
    # Probe in all directions with a wide lens. Each probe starts with intact geometry.
    for offset in [0,48,-48,96,-96]:
        for road,cross in [(axis,side),(side,axis)]:
            if not offset and road is side:continue
            for polarity in [-1,1]:
                p=center+road*offset+cross*(polarity*4)+[0,0,2]
                for direction in [road,-road,cross,-cross]:
                    pose=[*p,*(p+direction),104.]
                    first=city.pagesLoaded
                    city.render(pose,intact=True)
                    touched=city.cache.pages[city.cache.touched_slots()]
                    popular.update(touched.tolist())
                    probes.append(dict(eye=p.tolist(),direction=direction.tolist(),faults=city.pagesLoaded-first))
                print('survey',len(probes),'unique',len(popular),'seconds',round(now()-start,1),flush=True)
    result=dict(center=center.tolist(),probes=probes,near=sorted(near),
        pages=[p for p,count in popular.most_common() if p not in near],
        counts={str(k):v for k,v in popular.items()},seconds=now()-start)
    (DATA/'survey.json').write_text(json.dumps(result,indent=1))
    print('Survey pages',len(result['near'])+len(result['pages']))
if __name__=='__main__': main()
