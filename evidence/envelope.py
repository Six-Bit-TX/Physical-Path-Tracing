"""Graph cross-check. No input from trajectories or timed code."""
from itertools import product
from random import Random

def allpairs(n,edges):
    dist=[[0 if i==j else 10**6 for j in range(n)] for i in range(n)]
    for i,j,lag in edges: dist[i][j]=min(dist[i][j],lag)
    for k,i,j in product(range(n),repeat=3):
        dist[i][j]=min(dist[i][j],dist[i][k]+dist[k][j])
    return dist

def close(last,edges):
    # Independent work graph of all local prefixes, with equal-time groups.
    todo=[(i,t) for i,t in enumerate(last) if t]
    done=set()
    while todo:
        j,t=todo.pop()
        if t<=0 or (j,t) in done: continue
        done.add((j,t))
        todo.append((j,t-1))
        todo.extend((i,t-lag) for i,k,lag in edges if k==j)
    return done

def deadlines():
    rng=Random(1296)
    for _ in range(500):
        n=rng.randrange(1,10)
        edges=[(i,j,rng.randrange(0,6)) for i,j in product(range(n),repeat=2) if i!=j and rng.random()<.30]
        L=[rng.randrange(16) if rng.random()<.4 else 0 for i in range(n)]
        dist=allpairs(n,edges)
        D=[max(0,max(L[j]-row[j] for j in range(n))) for row in dist]
        assert close(L,edges)=={(i,t) for i in range(n) for t in range(1,D[i]+1)}
    print('500 graph closures including zero-delay cycles, self-history, empty and disconnected requests')

def schedules():
    # A finite prefix cannot certify the unknown future. Extend until the
    # tested root has exercised every possible shortest distance.
    count=0
    for n,lag in product(range(1,8),range(2,7)):
        edges=[((j+1)%n,j,lag) for j in range(n)]
        for r in range(1,10):
            # Latest allowed dispatch for each ancestor by reverse constraints.
            end=r+n
            due={(0,t):t for t in range(1,end+1)}
            for t in range(end,0,-1):
                for i in range(n):
                    if (i,t) not in due:continue
                    for pred,s in [(i,t-1),((i+1)%n,t-lag)]:
                        if s>0:
                            due[pred,s]=min(due.get((pred,s),end),due[i,t]-1)
            need=[max([0]+[s for (j,s),limit in due.items() if j==i and limit<=r]) for i in range(n)]
            assert need==[max(0,r-(lag-1)*i) for i in range(n)]
            count+=1
    print(count,'reverse-dispatch deadlines on the ring agree with the persistent profile')
    count=0
    for n in range(1,6):
        for poses in product(range(n),repeat=6):
            h=[0]*n
            for r,root in enumerate(poses,1):
                for v in range(h[root]+1,r+1):
                    before=list(h)
                    for i in range(n):
                        h[i]=max(h[i],v-(i-root)%n)
                        assert h[i]<=before[i]+1
                        if h[i]>before[i]:assert h[i]-2<=before[(i+1)%n]
                    assert h[root]==v
                assert h[root]==r
            count+=1
    print(count,'six-exposure camera paths, every virtual step reads a committed bit')
if __name__=='__main__':
    deadlines()
    schedules()
