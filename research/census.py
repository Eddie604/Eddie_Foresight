from analysis import *
from itertools import product
def run(s):
    t=tick();cube=list(product(range(3),repeat=8));X=np.array(cube)
    results=[];library=[];overlap=[]
    if s=='source':
        for r in range(3):
            rng=random.Random(4733+r);db=data('source'+str(r))
            for i in range(16):
                fn=source(rng);j,k,a=context(fn,rng)
                test(j,k,{tuple(u) for u,_ in db['rows'][i]['q']},rng)
                library.append(np.packbits(np.array(list(map(fn,cube)),np.uint8)).tobytes())
        return results,library,tick()-t
    for f,(tag,flow) in enumerate(importlib.import_module('exams.'+s).domains()):
        dev=data(s+str(f))
        for i,(fn,sw) in enumerate(flow):
            q=dev['rows'][i];j=q['j'];k=q['k']
            y=np.array(list(map(fn,cube)),np.uint8)
            h=y.reshape((3,)*8)
            active=[a for a in range(8) if (np.diff(h,axis=a)!=0).any()]
            permitted=X[:,j]==X[:,k];raw=np.packbits(y).tobytes()
            short=np.packbits(y[permitted]).tobytes()
            # swapped-coordinate world agrees on all cheap actions
            dist=int((h!=h.swapaxes(j,k)).sum())
            results.append(dict(stage=s,f=f,tag=tag,i=i,sw=sw,dim=len(active),axes=''.join(map(str,active)),j=j,k=k,gap=dist,rate=dist/4374,initial=len(set(q['Y'])),risk=0.5*dist/4374*96))
            library.append((raw,short))
    return results,library,tick()-t
if __name__=='__main__':
    a=['source','equip','discrete','process','unseen']
    with ProcessPoolExecutor(5) as p:results=list(p.map(run,a))
    src=set(results[0][1]);D={};seen=set();record=[];twins=0
    for stage,(rows,lib,cpu) in zip(a[1:],results[1:]):
        for x,(v,t) in zip(rows,lib):
            x.update(src=int(v in src),repeat=int(v in seen),code=D.setdefault(v,len(D)))
            seen.add(v);record.append(x)
        print(stage,len(set(t[0] for t in lib)),sum(x['src'] for x in rows),sum(x['gap']>0 for x in rows),fmean(x['risk'] for x in rows),fmean(x['dim'] for x in rows))
    print('all',len(D),'cpu',sum(t[2] for t in results)/1e9)
    write('census',record)
