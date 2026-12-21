"""From Triad, run OPENBLAS_NUM_THREADS=1 python notes/audit/check.py."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k] = '1'
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from solvers import tri
from itertools import product
import json, pickle, time
from random import Random
import numpy as np

cube=list(product(range(3),repeat=8))
def clone(model):
    return pickle.loads(pickle.dumps(model))

def replay(M):
    raw=np.arange(56,dtype=float).reshape(7,8)/60
    values=raw.tolist()
    for i,j,w in M:
        assert 0 <= i <= j < len(values) and abs(w)<=.36
        values.append([u*v for u,v in zip(values[i],values[j])])
    np.testing.assert_array_equal(tri.terms(raw,M),values)
    return sum(j >= len(raw) for i,j,w in M)

def run():
    assert replay([(0,2,.3),(1,7,.1),(7,8,-.1)])==2
    rng=Random(5913)
    tasks=[]
    for episode in range(20):
        j,k=rng.sample(range(8),2)
        cheap=[x for x in cube if x[j]==x[k]]
        init=rng.sample(cheap,16)
        a,b,c,d=rng.sample(range(8),4)
        # Noise-free thresholds on four unrelated coordinates, then random labels.
        labels={x: int(2*x[a]+x[b]-x[c]+x[d]>=3) if episode%2 else rng.randrange(2) for x in cube}
        tasks.append((j,k,{x:labels[x] for x in init},labels))
    for mode,bits in [('live','111'),('fixed','111'),('flat','111'),('sham','111'),('live','011'),('live','101'),('live','110')]:
        s=tri.Solver(mode,bits)
        sizes=[];times=[];nested=0
        for j,k,init,labels in tasks:
            orig=clone(s); old=list(s.M)
            def train(m,flip=False):
                asked=[]; ids=set(init); price=0; running=True
                def ask(x):
                    nonlocal price
                    assert running and type(x) is tuple and len(x)==8 and x not in ids
                    assert all(type(z) is int and 0<=z<3 for z in x)
                    ids.add(x); asked.append(x)
                    price+=1 if x[j]==x[k] else 3
                    assert price<=18
                    return labels[x] ^ int(flip and price>12)
                diag=m.fit(j,k,init.copy(),ask)
                running=False
                assert price==18 and all(x[j]!=x[k] for x in asked[-2:])
                return asked,json.loads(json.dumps(diag,allow_nan=False))
            t=time.process_time()
            queried,diag=train(s)
            t1=time.process_time()-t
            assert s.previous==old
            test=[x for x in cube if x[j]!=x[k] and x not in queried][:96]
            duplicate=clone(s); alt=clone(s)
            refs=s.state[3]
            assert refs.shape==(20,8)
            assert all(x[j]!=x[k] and tuple(x) not in queried for x in refs)
            small=clone(s); other=clone(s)
            # Erase the current update only; it cannot influence this prediction.
            alt.M=old
            t=time.process_time()
            ys=s.predict(test)
            assert len(ys)==96 and all(type(y) is int and y in (0,1) for y in ys)
            data=pickle.dumps(s)
            times.append((t1+time.process_time()-t)*1e3)
            assert len(data)<65536 and s.state is None and not s.previous
            sizes.append(len(data))
            assert ys==alt.predict(test)==duplicate.predict(test)
            assert s.M==duplicate.M
            assert small.predict(test[:11])==ys[:11]
            assert other.predict(test[11:])==ys[11:]
            assert pickle.dumps(other)==pickle.dumps(s)
            # Opposite answers for last two requests cannot change the audit forecast.
            q2,diag2=train(orig,True)
            assert q2==queried and diag2['checks']==[1-a for a in diag['checks']]
            for field in set(diag)-{'checks','mutation'}:
                assert diag[field]==diag2[field]
            nested=replay(s.M)
            s=pickle.loads(data)
        if mode=='fixed' or bits[2]=='0': assert not s.M
        else: assert len(s.M)==20
        if mode=='flat': assert nested==0
        print(mode,bits,'max bytes',max(sizes),'mean CPU ms',round(np.mean(times),2),'nested',nested,flush=True)
if __name__=='__main__':
    run()
