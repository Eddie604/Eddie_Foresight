from census import run
from analysis import *
from itertools import product
def check(s):
    t=tick();checked=0;seen={};rows=[]
    for f,(tag,flow) in enumerate(importlib.import_module('exams.'+s).domains()):
        db=data(s+str(f))
        for i,(fn,sw) in enumerate(flow):
            raw=np.array([fn(x) for x in product(range(3),repeat=8)],dtype=np.uint8)
            h=np.packbits(raw).tobytes()
            table=raw.reshape((3,)*8)
            row=db['rows'][i];j,k=row['j'],row['k']
            assert len(row['X'])==len(set(map(tuple,row['X'])))==96
            assert all(x[j]!=x[k] for x in row['X'])
            assert [table[tuple(x)] for x in row['X']]==row['Y']
            assert all(table[tuple(x)]==y and x[j]==x[k] for x,y in row['init'])
            for name,v in row['res'].items():
                assert v['err']==sum(x!=y for x,y in zip(v['p'],row['Y'],strict=True))
                assert all(table[tuple(x)]==y for x,y in v['q'])
                assert len(v['q'])+16+96==len(set(map(tuple,row['X']))|{tuple(x) for x,y in row['init']+v['q']})
                assert 18>=v['credits']==sum(1 if x[j]==x[k] else 3 for x,_ in v['q'])
                checked+=1
            rows.append((h,s,f,i,tag,int((table!=table.swapaxes(j,k)).sum())))
    return rows,checked,(tick()-t)/1e9
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:results=list(pool.map(check,['equip','discrete','process','unseen','closure']))
    src=run('source');S=set(src[1]);seen=set();z=[]
    for rows,n,c in results:
        for h,s,f,i,tag,gap in rows:
            z.append(dict(s=s,f=f,i=i,tag=tag,gap=gap,code=__import__('hashlib').sha256(h).hexdigest(),new=int(h not in seen),in_source=int(h in S)));seen.add(h)
    print('distinct',len(seen),'overlap',sum(x['in_source'] for x in z),'trials',sum(n for _,n,_ in results),'cpu',sum(c for _,_,c in results)+src[2]/1e9)
    write('truth',z)
    for s in ('main','reserve','closure'):
        b=[x for x in z if x['new'] and x['s'] in dict(main=['equip','discrete','process'],reserve=['unseen'],closure=['closure'])[s]]
        print(s,len(b),sum(x['gap']>0 for x in b))
        db={};a=[]
        for row in b:
            k=row['s']+str(row['f'])
            if k not in db:db[k]=data(k)
            a.append(db[k]['rows'][row['i']]['res'])
        for k in ['T111','rules.live','kernel.live','P.A','P.C','P.B','P.D']:
            print(k,round(fmean(x[m]['err'] for x in a for m in ([k] if '.' not in k or not k.startswith('P') else [k.replace('.',str(i)) for i in range(3)])),4))
