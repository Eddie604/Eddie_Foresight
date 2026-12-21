from bench import *
from solvers.court import Solver
def dev():
    start=tick();rows=[];rng=random.Random(740586)
    methods=['live','random','fixed','force','sham']
    for i in range(80):
        if i%20==0:models=[Solver(m) for m in methods]
        fn=source(rng);j,k,a=context(fn,rng)
        z=[fit(o,j,k,a,fn) for o in models]
        X=test(j,k,{x for b in z for x,y in b['q']},rng);Y=list(map(fn,X))
        for m,o,v in zip(methods,models,z):predict(o,v,X,Y);v.update(method=m,i=i);rows.append(v)
    save('dev',dict(cpu=tick()-start,rows=rows))
    for m in methods:
        z=[v for v in rows if v['method']==m]
        print(m,sum(v['err'] for v in z),sum(v['trace']['take'] for v in z),fmean(v['credits'] for v in z))
if __name__=='__main__':dev()
