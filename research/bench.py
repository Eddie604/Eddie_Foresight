import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import sys,random,json,gzip,pickle,time,importlib,copy,resource
from time import process_time_ns as tick
from pathlib import Path
import numpy as np
from solvers.tri import Solver
from concurrent.futures import ProcessPoolExecutor
from statistics import fmean
def data(name):return json.loads(gzip.decompress(Path('out/'+name+'.gz').read_bytes()))
def save(name,obj):
    p=Path('out/'+name+'.gz')
    if p.exists():
        def clean(x):
            if isinstance(x,dict):return {k:clean(a) for k,a in x.items() if k not in ('ns','device','wall','cpu','rss','imports')}
            if isinstance(x,list):return list(map(clean,x))
            return x
        assert clean(data(name))==clean(json.loads(json.dumps(obj,allow_nan=False))),name
    else:p.write_bytes(gzip.compress(json.dumps(obj,separators=(',',':'),allow_nan=False).encode(),mtime=0))
def word(r):return tuple(r.randrange(3) for _ in range(8))
def context(fn,r):
    j,k=r.sample(range(8),2);a={}
    while len(a)<16:
        x=list(word(r));x[j]=x[k];x=tuple(x)
        if x not in a:a[x]=int(fn(x))
    return j,k,a
def test(j,k,bought,r,n=96):
    X={}
    while len(X)<n:
        x=word(r)
        if x[j]!=x[k] and x not in bought:X[x]=0
    return list(X)
def fit(o,j,k,a,fn):
    Q={};left=18;device=0;done=False
    def ask(x):
        nonlocal left,device
        assert not done and type(x)==tuple and len(x)==8 and all(isinstance(y,(int,np.integer)) and 0<=y<=2 for y in x) and x not in Q and x not in a
        x=tuple(map(int,x));left-=1 if x[j]==x[k] else 3
        assert left>=0
        h=tick();y=int(fn(x));device+=tick()-h
        assert y in (0,1)
        Q[x]=y;return y
    t=tick()
    trace=json.loads(json.dumps(o.fit(j,k,a.copy(),ask),allow_nan=False))
    done=True
    return dict(trace=trace,credits=18-left,q=list(Q.items()),ns=tick()-t-device,device=device)
def predict(o,x,X,Y):
    t=tick();p=o.predict(X.copy())
    assert len(p)==len(X) and all(type(y)==int and y in (0,1) for y in p)
    x.update(p=p,err=sum(a!=b for a,b in zip(p,Y)),size=len(pickle.dumps(o,5)))
    x['ns']+=tick()-t
def fee(x,cpu=.02,lab=.25):
    return x.get('err',0)+lab*(16+x['credits'])+cpu*x['ns']/1e6+.01*x['size']/1024
def source(r):
    typ=r.randrange(4);a,b,c=r.sample(range(8),3)
    u=[r.randrange(2) for _ in range(9)];w=[r.uniform(-1,1) for _ in range(8)]
    def fn(x):
        if typ==0:return u[x[a]*3+x[b]]
        if typ==1:return int(x[a]+x[b]>x[c]+1)
        if typ==2:return int(x[a]==x[b] or x[c]==0)
        return int(sum((v-1)*t for v,t in zip(x,w))>0)
    return fn
def train(r):
    before=tick();rand=random.Random(4733+r);o=Solver(seed=334+r);rows=[];states=[[]];K=np.zeros(8)
    for i in range(16):
        fn=source(rand);j,k,a=context(fn,rand);x=fit(o,j,k,a,fn)
        # source library: mean log-weights over structures, independent of M via base-only evidence
        t=tick()
        from solvers.tri import objects
        _,loss,_,d,_=objects(np.array(list(a)),np.array(list(a.values())),np.array(list(a)),True)
        K+=(-16*loss-.5*d)/16
        x['ns']+=tick()-t
        X=test(j,k,{u for u,_ in x['q']},rand)
        predict(o,x,X,list(map(fn,X)));rows.append(x);states.append(o.M.copy())
    h=dict(cpu=tick()-before,K=(K-K.mean()).tolist(),M=states,rows=rows)
    save('source'+str(r),h)
    print('source',r,sum(fee(x) for x in rows),states[-1],flush=True)
if __name__=='__main__':
    for r in range(3):train(r)
