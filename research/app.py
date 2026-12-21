import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import random,json,importlib,argparse
from snapshots import bank
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',choices=['probe','court','tri','rules','kernel','transplant'],default='probe')
    ap.add_argument('--pipe',action='store_true')
    ap.add_argument('--path',choices=range(3),type=int,default=0)
    ap.add_argument('--generation',choices=range(17),type=int,default=16)
    ap.add_argument('--prior',action='store_true')
    a=ap.parse_args()
    if a.model=='transplant':
        import numpy as np
        from solvers.tri import Solver
        o=Solver('freeze');o.M=bank[a.path]['M'][a.generation]
        if a.prior:o.K=np.array(bank[a.path]['K'])
    else:o=importlib.import_module('solvers.'+a.model).Solver()
    r=random.Random(727)
    def demo(x):return int(x[3]+x[2]>x[4] or x[0]>x[6])
    def sample():return tuple(r.randrange(3) for _ in range(8))
    def valid(x):return len(x)==8 and all(type(u)==int and u in (0,1,2) for u in x)
    def send(**obj):print(json.dumps(obj,ensure_ascii=False),flush=True)
    while True:
        if a.pipe:
            try:d=json.loads(input())
            except EOFError:break
            j,k=d['axes'];init={tuple(x):y for x,y in d['initial']}
        else:
            j,k=0,6;init={}
            while len(init)<16:
                x=sample()
                if x[j]==x[k]:init[x]=demo(x)
        assert 0<=j<8 and 0<=k<8 and j!=k and len(init)==16 and all(valid(x) and x[j]==x[k] and y in (0,1) for x,y in init.items())
        credits=18;q={}
        def ask(x):
            nonlocal credits
            w=tuple(map(int,x));price=1 if w[j]==w[k] else 3
            assert valid(w) and w not in init and w not in q and price<=credits
            credits-=price
            if a.pipe:
                send(ask=w,price=price);y=json.loads(input())
            else:y=demo(w)
            assert type(y)==int and y in (0,1)
            q[w]=y;return y
        trace=o.fit(j,k,init.copy(),ask)
        if a.pipe:
            send(ready=True,credits_left=credits);X=[tuple(x) for x in json.loads(input())]
        else:
            X=[]
            while len(X)<96:
                x=sample()
                if x[j]!=x[k] and x not in q and x not in X:X.append(x)
        assert X and all(valid(w) and w[j]!=w[k] and w not in q for w in X)
        p=o.predict(X)
        send(model=a.model,predictions=p,trace=trace,credits=18-credits,**({} if a.pipe else dict(demo_only=True,errors=sum(y!=demo(x) for x,y in zip(X,p)))))
        if not a.pipe:break
if __name__=='__main__':main()
