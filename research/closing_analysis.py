import analysis as a
from bench import *
from itertools import product
from final import arms
def analyze():
    a.load=lambda stage:[data('closure'+str(i)) for i in range(8)]
    a.report('closure')
    fs=a.load('')
    ix=np.random.default_rng(8863).integers(8,size=(10000,8))
    z=[];df=[]
    for m in arms:
        def metric(m,fn):return np.array([fmean(fn(x) for x in a.rows(f,m)) for f in fs])
        if not m.startswith('probe.'):continue
        for f in fs:
            for row in f['rows']:
                rec=row['res'];r=rec[m];e=rec['probe.fixed'];n=rec['probe.force'];q=r['trace'];b=len(q['audit'])
                assert r['q'][:len(e['q'])]==e['q'] and len(r['q'])==len(e['q'])+b and r['p']==(n['p'] if q['take'] else e['p'])
                assert row['res']['probe.one']['credits']==row['res']['probe.blind']['credits']
                df.append(dict(m=m,f=f['f'],i=row['i'],cost=fee(e)-fee(r),d=q['d'],take=int(q['take']),bought=b,gain=e['err']-r['err'],available=max(0,e['err']-n['err'])))
        t=[x for x in df if x['m']==m]
        print(m,'bought,used,gain,max,total net',*[sum(x[k] for x in t) for k in ['bought','take','gain','available','cost']])
        for base in ['probe.fixed','probe.blind','probe.uniform','rules.live']:
            x=metric(base,fee)-metric(m,fee);y=metric(base,lambda v:v['err'])-metric(m,lambda v:v['err'])
            r=dict(base=base,m=m,wins=int(((x>0)&(y>0)).sum()))
            for col,b in [('fee',x),('err',y)]:r.update({col+k:v for k,v in zip(['','lo','hi','min'],a.ci(b,ix))})
            z.append(r)
    a.write('selection',df);a.write('comparisons',z)
    g=0;u=tick();seen=set()
    for f,(tag,flow) in enumerate(importlib.import_module('exams.closure').domains()):
        db=fs[f]
        for (fn,sw),row in zip(flow,db['rows']):
            table=np.array([int(fn(x)) for x in product(range(3),repeat=8)],dtype=np.uint8).reshape((3,)*8)
            seen.add(np.packbits(table).tobytes())
            assert [table[tuple(x)] for x in row['X']]==row['Y']
            for x in row['res'].values():
                assert not set(map(tuple,row['X'])) & {tuple(w) for w,b in x['q']}
                assert all(table[tuple(w)]==b for w,b in x['q'])
                assert 18>=x['credits']==sum(1 if w[row['j']]==w[row['k']] else 3 for w,b in x['q'])
                g+=1
    print('third truth checks',g,len(seen),(tick()-u)/1e9)
if __name__=='__main__':analyze()
