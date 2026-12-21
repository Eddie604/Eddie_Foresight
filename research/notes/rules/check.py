"""Run in Triad using OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python notes/rules/check.py"""
import pickle
import time
from itertools import product
import numpy as np
before=time.process_time()
from solvers import rules
print('import',time.process_time()-before, 'array bytes',sum(v.nbytes for v in vars(rules).values() if isinstance(v,np.ndarray)))
cube=list(product(range(3),repeat=8))
for mode in ('live','fixed'):
    rng=np.random.default_rng(173)
    for family in ('add','parity','gate','random_table'):
        s=rules.Solver(mode)
        records=[]
        for episode in range(20):
            j,k=rng.choice(8,2,replace=False)
            axes=(0,1,2) if episode<10 else (4,6,7)
            c=episode%3
            table=rng.integers(2,size=(3,3,3))
            def fn(x):
                a,b,d=[x[i] for i in axes]
                if family=='add': return int(a+b-d>=c)
                if family=='parity': return int((a==1)^(b==c)^(d==0))
                if family=='gate': return int((b==0) if a==1 else d==c)
                return int(table[a,b,d])
            ids=rng.permutation(len(cube))
            init={x:fn(x) for x in [cube[i] for i in ids if cube[i][j]==cube[i][k]][:16]}
            seen=set(init)
            cost=[]
            def ask(x):
                assert type(x) is tuple and len(x)==8 and all(type(v) is int and v in range(3) for v in x)
                assert x not in seen
                seen.add(x)
                cost.append(1 if x[j]==x[k] else 3)
                assert sum(cost)<=18
                return fn(x)
            t=time.process_time()
            report=s.fit(j,k,init,ask)
            dt=time.process_time()-t
            X=[cube[i] for i in ids if cube[i][j]!=cube[i][k] and cube[i] not in seen][:96]
            t=time.process_time()
            out=s.predict(X)
            size=len(pickle.dumps(s))
            dt+=time.process_time()-t
            assert size<65536 and all(type(v) is int and v in (0,1) for v in out) and len(out)==96
            records.append((sum(y!=fn(x) for x,y in zip(X,out)),sum(cost),dt*1000,size))
        print(mode,family,np.round(np.mean(records,axis=0),3),flush=True)
