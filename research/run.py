from bench import *
from itertools import product
def make(name,i,db,old):
    if name.startswith('T') or name in ('flat','sham'):
        mode='live' if name.startswith('T') else name
        return old if i else Solver(mode,name[1:] if mode=='live' else '111')
    if name[0]=='P':
        r=int(name[1]);a=name[2:];g={'A':0,'B':0,'C':16,'D':16,'4':4,'8':8,'12':12}[a]
        obj=Solver('freeze',seed=931571+i+r*400)
        obj.M=copy.deepcopy(db[r]['M'][g])
        if a in ('B','D'):obj.K=np.array(db[r]['K'])
        return obj
    mod,mode=name.split('.')
    return old if i and mode!='cold' else importlib.import_module('solvers.'+mod).Solver('live' if mode=='cold' else mode)
def names():
    return ['T'+''.join(k) for k in product('01',repeat=3)]+['flat','sham']+['P'+str(r)+a for r in range(3) for a in ('A','B','C','D','4','8','12')]+[k+'.'+m for k in ['kernel','rules'] for m in ['live','fixed','cold']]+['base.major','base.match']
def conduct(arg):
    stage,f,extra=arg
    start=tick();t=time.monotonic()
    tag,flow=list(importlib.import_module('exams.'+stage).domains())[f]
    assert len(flow)==20 and sum(sw for _,sw in flow)==1
    db=[data('source'+str(r)) for r in range(3)]
    models={};rows=[]
    for i,(fn,sw) in enumerate(flow):
        rng=random.Random('triad-%s-%d-%d'%(stage,f,i))
        j,k,a=context(fn,rng);bought=set();res={}
        for name in names()+extra:
            s=tick();models[name]=make(name,i,db,models.get(name));setup=tick()-s
            x=fit(models[name],j,k,a,fn);x['ns']+=setup;res[name]=x
            bought.update(w for w,y in x['q'])
        X=test(j,k,bought,rng);Y=list(map(int,map(fn,X)))
        for name,o in models.items():predict(o,res[name],X,Y)
        rows.append(dict(i=i,j=j,k=k,sw=bool(sw),init=list(a.items()),X=X,Y=Y,res=res))
    info=dict(cpu=tick()-start,wall=time.monotonic()-t,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,stage=stage,f=f,tag=tag,rows=rows)
    save(stage+str(f),info)
    print(stage,f,[(n,round(fmean(fee(x['res'][n]) for x in rows),2)) for n in ('T000','T111','kernel.live','rules.live',*extra)],flush=True)
def main(sets,extra=[]):
    t=time.monotonic();p=tick()
    imports={}
    for n in ['kernel','rules','base']+list(dict.fromkeys(x.split('.')[0] for x in extra)):
        t0=tick();importlib.import_module('solvers.'+n);imports[n]=(tick()-t0)/1e9
    print('imports_cpu_s',imports,flush=True)
    import multiprocessing as mp
    with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
        list(pool.map(conduct,[(s,f,extra) for s in sets for f in range(8)]))
    print('elapsed',time.monotonic()-t,'parent cpu',(tick()-p)/1e9,'children',resource.getrusage(resource.RUSAGE_CHILDREN),flush=True)
if __name__=='__main__':main(['equip','discrete','process'])
