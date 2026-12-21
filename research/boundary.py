from analysis import *
from solvers.probe import Solver as Probe
from itertools import product
def run(f):
    start=tick();data0=data('closure'+str(f));model=Probe('fixed');rows=[]
    tag,flow=list(importlib.import_module('exams.closure').domains())[f]
    for i,(fn,_) in enumerate(flow):
        row=data0['rows'][i];j=row['j'];k=row['k'];rec=row['res']
        a={tuple(x):y for x,y in row['init']};x=fit(model,j,k,a,fn)
        assert json.loads(json.dumps(x['q']))==rec['probe.fixed']['q']
        # subtract test union and all purchases: untouched population for diagnostic census
        blocked={tuple(w) for z in rec.values() for w,b in z['q']}|set(map(tuple,row['X']))
        X=[w for w in product(range(3),repeat=8) if w[j]!=w[k] and w not in blocked]
        preds=np.hstack([model.forecast(X[l:l+256]) for l in range(0,len(X),256)])>.5
        ok=preds[0]!=preds[1];m=int(ok.sum());pred=preds[1,ok];y=np.array([fn(X[t]) for t in np.where(ok)[0]]);wins=int((pred==y).sum())
        d=m/len(X);p=wins/m if m else 0;G=96*d*(2*p-1)
        rows.append(dict(f=f,i=i,N=len(X),diff=m,newwins=wins,p=p,oracle=max(0,G),one=G*p,pair=G*(wins*(wins-1)/(m*(m-1)) if m>=2 else 0),gain=G))
    return rows,(tick()-start)/1e9
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pp:z=list(pp.map(run,range(8)))
    rows=sum([v for v,c in z],[]);write('bounds',rows)
    print('CPU',sum(c for v,c in z))
    print('better,tie,worse',*[sum(np.sign(x['gain'])==sgn for x in rows) for sgn in (1,0,-1)])
    for k in ('N','diff','oracle','one','pair','gain'):print(k,sum(x[k] for x in rows))
