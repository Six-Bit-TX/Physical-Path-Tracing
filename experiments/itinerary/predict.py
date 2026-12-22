"""Predict commits and dispatch gaps directly from the camera request record."""
from pathlib import Path
import csv, io
N,R,ROWS=1024,640,64
here=Path(__file__).resolve().parent
def predict():
    with (here/'route.csv').open() as f:
        route={int(x['first_epoch']):int(x['root']) for x in csv.DictReader(f)}
    # Values in earlier roots are *last requested times*, never solver state.
    old={}
    q0=w0=launch=0
    out=[]
    first=1
    for r in range(1,R+1):
        if r in route:root=route[r]
        def required(j,lag):
            return max([0]+[v-lag*((j-i)%N) for i,v in old.items()])
        first=required(root,1)+1
        old[root]=r
        w=ROWS*sum(required(j,1) for j in range(N))
        q=ROWS*sum(required(j,2) for j in range(N))
        launch+=r-first+1
        out.append(dict(epoch=r,root=root,first_virtual=first,dispatches=r-first+1,
                        W_delta=w-w0,W_total=w,W_launches=launch,Q_delta=q-q0,Q_total=q,F_total=N*ROWS*r))
        w0,q0=w,q
    return out
def validate(rows):
    # Independently propagate each requested profile one launch at a time.
    h=[0]*N
    for x in rows:
        j=x['root']
        if h[j]+1!=x['first_virtual']:raise ValueError('bad prefix')
        for v in range(h[j]+1,x['epoch']+1):
            prev=h.copy()
            for d in range(v):
                i=(j+d)%N
                if h[i]>=v-d:continue
                if prev[(i+1)%N]<v-d-2:raise ValueError('same-wave input needed')
                h[i]+=1
                if h[i]!=v-d:raise ValueError('cannot advance one local epoch')
        if sum(h)*ROWS!=x['W_total']:raise ValueError('different work')
def main():
    data=predict()
    validate(data)
    buf=io.StringIO()
    wr=csv.DictWriter(buf,list(data[0]),lineterminator='\n')
    wr.writeheader();wr.writerows(data)
    dst=here/'predicted.csv'
    if dst.exists() and buf.getvalue()!=dst.read_text():raise ValueError('changed prediction')
    if not dst.exists():dst.write_text(buf.getvalue())
    print('epoch root first launches W_delta W_total Q_delta Q_total')
    for x in data:
        if x['dispatches']!=1 or x['epoch'] in (1,R):
            print(*(x[k] for k in ['epoch','root','first_virtual','dispatches','W_delta','W_total','Q_delta','Q_total']))
    print('Total waves:', data[-1]['W_launches'])
if __name__=='__main__':main()
