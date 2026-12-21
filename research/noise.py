"""Post-hoc audit only. No test inputs enter fitting or model selection."""
from analysis import *
from solvers.court import Solver
def run(f):
    out=[];z=tick();o=Solver()
    _,flow=list(importlib.import_module('exams.unseen').domains())[f]
    for row,(fn,sw) in zip(data('unseen'+str(f))['rows'],flow):
        log=row['res']['court.live'];diag=log['trace']
        j=row['j'];k=row['k'];i=row['i']
        paid=log['q'];a={tuple(u):y for u,y in row['init']}
        check=fit(o,j,k,a,fn)
        assert check['trace']==diag
        after=o.state;obs=a.copy()
        obs.update((tuple(u),v) for u,v in paid[:-2]);before=o.compile(obs)
        shadow=test(j,k,{tuple(u) for u,y in paid}|set(map(tuple,row['X'])),random.Random(45749+f*20+i),128)
        targets=np.array(list(map(fn,shadow)))
        tests=np.array(row['Y']);X=row['X']
        for moment,state in [('before',before),('after',after)]:
            o.state=state
            p=o.forecast(X);a0=o.forecast(shadow)
            counts=((p>.5)!=tests).sum(1);gain=int(counts[0]-counts[1])
            if moment=='after':
                assert counts[0]==row['res']['court.fixed']['err']
                assert counts[1]==row['res']['court.force']['err']
            for metric in ('square','error'):
                for count in [2,8,32,128]:
                    q=a0[:,:count];y=targets[:count]
                    L=(((q-y)**2) if metric=='square' else ((q>.5)!=y)).mean(1)
                    out.append(dict(f=f,i=i,moment=moment,loss=metric,n=count,choose=int(L[1]<L[0]),gain=gain,saved=gain*int(L[1]<L[0]),ceiling=max(gain,0)))
        o.state=None
    return out,(tick()-z)/1e9
if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:raw=list(p.map(run,range(8)))
    z=sum([v for v,t in raw],[]);write('noise',z)
    print('additional labels',128*160,'cpu',sum(t for v,t in raw))
    for when in ['before','after']:
        for m in ['square','error']:
            for n in [2,8,32,128]:
                v=[x for x in z if x['moment']==when and x['loss']==m and x['n']==n]
                print(when,m,n,*[sum(x[k] for x in v) for k in ['choose','saved','ceiling']])
