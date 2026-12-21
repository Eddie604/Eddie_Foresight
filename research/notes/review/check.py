"""Run from Triad with python -B -m notes.review.check. Read-only audit."""
from bench import source, data, fee
from solvers.tri import Solver, objects
from run import make, names
from time import process_time, monotonic
from random import Random
from statistics import fmean
from pathlib import Path
import csv, json, pickle
import numpy as np

def context(r):
    j,k=r.sample(range(8),2)
    a={}
    while len(a)<16:
        x=[r.randrange(3) for _ in range(8)]
        x[j]=x[k]
        a[tuple(x)]=None
    return j,k,a
def tests(j,k,r,bought):
    a={}
    while len(a)<96:
        x=tuple(r.randrange(3) for _ in range(8))
        if x[j]!=x[k] and x not in bought:a[x]=None
    return list(a)
def price(row):
    return row['err']+.25*(16+row['credits'])+row['ns']/5e7+row['size']/102400
def table(n,key):
    with Path('out/'+n+'.csv').open() as f:return {r[key]:r for r in csv.DictReader(f)}
def replay(obj,j,k,init,row,X):
    ans=iter(row['q'])
    def ask(x):
        w,y=next(ans)
        assert tuple(w)==x
        return y
    diag=obj.fit(j,k,init.copy(),ask)
    assert next(ans,None) is None and json.loads(json.dumps(diag))==row['trace']
    assert obj.predict(X)==row['p'] and len(pickle.dumps(obj,5))==row['size']

def check_sources():
    db=[data('source'+str(r)) for r in range(3)]
    for r,base in enumerate(db):
        s=Solver(seed=334+r)
        rng=Random(4733+r)
        K=np.zeros(8)
        assert len(base['rows'])==16 and len(base['M'])==17 and not base['M'][0]
        for i,row in enumerate(base['rows']):
            fn=source(rng)
            j,k,a=context(rng)
            init={x:int(fn(x)) for x in a}
            q={tuple(u):y for u,y in row['q']}
            assert len(q)==len(row['q']) and not a.keys()&q.keys()
            assert all(fn(u)==y for u,y in q.items())
            assert sum(1 if u[j]==u[k] else 3 for u in q)==row['credits']==18
            X=tests(j,k,rng,q)
            replay(s,j,k,init,row,X)
            assert row['err']==sum(fn(x)!=p for x,p in zip(X,row['p']))
            assert json.loads(json.dumps(s.M))==base['M'][i+1]
            x=np.array(list(a))
            _,loss,_,d,_=objects(x,np.array(list(init.values())),x,True)
            K+=(-16*loss-.5*d)/16
        assert (K-K.mean()).tolist()==base['K']
    return db

def audit(db,phase,stages):
    modes=['A','B','C','D','4','8','12']
    totals=np.zeros((3,7))
    diffs=[]
    count=queries=replays=slow=maxsize=0
    for stage in stages:
        for f in range(8):
            a=data(stage+str(f))
            assert (a['stage'],a['f'],len(a['rows']),sum(x['sw'] for x in a['rows']))==(stage,f,20,1)
            domain=[]
            for i,row in enumerate(a['rows']):
                rng=Random(f'triad-{stage}-{f}-{i}')
                j,k,init=context(rng)
                assert (j,k,i)==(row['j'],row['k'],row['i'])
                assert list(init)==[tuple(x) for x,y in row['init']]
                init={tuple(x):y for x,y in row['init']}
                res=row['res']
                assert list(res)[:len(names())]==names() and len(res)==(39 if phase=='main' else 45)
                bought={}
                for arm,x in res.items():
                    count+=1
                    q={tuple(w):y for w,y in x['q']}
                    queries+=len(q)
                    assert len(q)==len(x['q']) and not q.keys()&init.keys()
                    for w,y in q.items():
                        assert len(w)==8 and all(type(z)==int and z in range(3) for z in w)
                        assert y in (0,1) and bought.setdefault(w,y)==y
                    assert sum(1 if u[j]==u[k] else 3 for u in q)==x['credits']<=18
                    assert len(x['p'])==96 and all(type(y)==int and y in (0,1) for y in x['p'])
                    assert sum(y!=z for y,z in zip(row['Y'],x['p']))==x['err']
                    assert 0<x['size']<65536 and x['ns']>0 and abs(fee(x)-price(x))<1e-10
                    maxsize=max(maxsize,x['size'])
                    slow+=int(x['ns']>5e7)
                X=tests(j,k,rng,bought)
                assert X==[tuple(x) for x in row['X']] and len(row['Y'])==96
                assert all(y in (0,1) for y in list(init.values())+row['Y'])
                for r in range(3):
                    vals=[]
                    for c,mode in enumerate(modes):
                        arm=f'P{r}{mode}'
                        v=res[arm]
                        assert v['q'][-2:]==res[f'P{r}A']['q'][-2:]
                        assert v['trace']['checks']==[y for w,y in v['q'][-2:]]
                        assert v['credits']==18
                        o=make(arm,i,db,None)
                        assert o.mode=='freeze' and o.rng.bit_generator.state==np.random.default_rng(931571+i+400*r).bit_generator.state
                        g={'A':0,'B':0,'C':16,'D':16,'4':4,'8':8,'12':12}[mode]
                        assert o.M==db[r]['M'][g] and o.M is not db[r]['M'][g]
                        assert (o.K.tolist() if o.K is not None else None)==(db[r]['K'] if mode in ('B','D') else None)
                        if i==f+5:
                            replay(o,j,k,init,v,X)
                            assert o.M==db[r]['M'][g]
                            replays+=1
                        totals[r,c]+=price(v)
                        vals.append([v['err'],price(v)])
                    domain.append(vals)
            z=np.mean(domain,axis=0)
            diffs.append([z[0]-z[2],z[1]-z[3]])
    paths=table(phase+'paths','r')
    for r,H in enumerate(db):
        train=H['cpu']/5e7+sum((16+x['credits'])/4+x['size']/102400 for x in H['rows'])
        A,B,C,D=totals[r,:4]
        for key,real in dict(zip(modes,totals[r]),train=train,net=A-C-train,netDB_shared=B-D).items():
            assert abs(real-float(paths[str(r)][key]))<1e-7
        print(phase,r,'train, net, netDB_shared',*(round(v,5) for v in (train,A-C-train,B-D)))
    print(phase,count,queries,replays,slow,maxsize)
    diff=np.array(diffs)
    effects=table(phase+'effects','effect')
    ix=np.random.default_rng(8863).integers(len(diff),size=(10000,len(diff)))
    for m,key in enumerate(['A-C','B-D']):
        eff=effects[key]
        assert int(eff['wins'])==int((diff[:,m]>0).all(1).sum())
        for col,label in enumerate(['err','fee']):
            v=diff[:,m,col]
            stats=[v.mean(),*np.quantile(v[ix].mean(1),[.025,.975]),v.min()]
            assert np.allclose(stats,[float(eff[label+s]) for s in ('','lo','hi','min')],atol=1e-10,rtol=0)
        print(key,diff[:,m].mean(0))
    print('joint wins',int((diff>0).all(axis=(1,2)).sum()))

if __name__=='__main__':
    assert __debug__
    t=process_time()
    w=monotonic()
    db=check_sources()
    audit(db,'main',['equip','discrete','process'])
    audit(db,'reserve',['unseen'])
    print('CPU s, wall s',process_time()-t,monotonic()-w)
