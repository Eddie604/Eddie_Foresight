"""Independent synthetic checks. Run from project root with python -m notes.kernel.check."""
import pickle
import json
from time import process_time
import numpy as np
from solvers.kernel import Solver

def trial(mode,family):
    rng=np.random.default_rng(5419)
    model=Solver(mode)
    total=cpu=storage=credits=0
    for t in range(20):
        if mode=='cold': model=Solver()
        j,k=map(int,rng.choice(8,2,replace=False))
        cols=[0,2,5,6] if t<10 else [1,3,4,7]
        table=rng.integers(2,size=(3,3,3))
        def device(x):
            a,b,c,d=[x[i] for i in cols]
            if family=='table': return int(table[a,b,c])
            if family=='equal': return int((a+b+t)%3==c)
            if family=='easy': return int(a==t%3)
            return int(a-b+c+d>=2+t%2)
        def sample(n,cheap):
            pts={}
            while len(pts)<n:
                x=list(map(int,rng.integers(3,size=8)))
                x[k]=x[j] if cheap else (x[j]+int(rng.integers(1,3)))%3
                pts[tuple(x)]=device(x)
            return pts
        init=sample(16,True)
        data=sample(110,False)
        seen=set(init)
        cost=0
        def ask(x):
            nonlocal cost
            assert type(x)==tuple and len(x)==8 and all(type(z)==int and z in range(3) for z in x)
            assert x not in seen
            cost+=1 if x[j]==x[k] else 3
            assert cost<=18
            seen.add(x)
            return device(x)
        start=process_time()
        json.dumps(model.fit(j,k,init,ask))
        test=[x for x in data if x not in seen][:96]
        pred=model.predict(test)
        state=pickle.dumps(model)
        cpu+=process_time()-start
        assert len(state)<65536 and len(pred)==96 and all(type(v)==int and v in (0,1) for v in pred)
        assert pred==pickle.loads(state).predict(test)
        storage=max(storage,len(state))
        credits+=cost
        total+=sum(y!=data[x] for x,y in zip(test,pred))
    print(f'{family:8} {mode:5} errors {total/20:5.2f} costs {credits/20:5.2f} ms {cpu*50:5.2f} max bytes {storage}')

if __name__=='__main__':
    for fam in ('easy','table','equal','linear'):
        for arm in ('live','cold','fixed'):
            trial(arm,fam)
