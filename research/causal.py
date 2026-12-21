from analysis import *
from solvers.tri import objects,feature,terms
def run(s):
    start=tick();info=[];reps=[];votes=[];cpu=0
    for f,(tag,flow) in enumerate(importlib.import_module('exams.'+s).domains()):
        o=Solver();panel=data(s+str(f))
        for i,(fn,sw) in enumerate(flow):
            row=panel['rows'][i];d=row['res'];j,k=row['j'],row['k']
            truth=row['Y'];X=row['X']
            a={tuple(x):y for x,y in row['init']}
            assert [fn(tuple(x)) for x in X]==truth and all(fn(x)==y for x,y in a.items())
            for m in ('T000','T011','T101','T110','T111','rules.live','rules.fixed','kernel.live','court.live','court.random'):
                if m not in d:continue
                z=d[m];q=z['q'];splits=[]
                for idx,(x,y) in enumerate(q):
                    assert fn(tuple(x))==y
                    t=x.copy();t[j],t[k]=x[k],x[j]
                    if fn(tuple(t))!=y:splits.append(idx)
                info.append(dict(stage=s,f=f,i=i,method=m,broke=int(bool(splits)),design=int(any(u<len(q)-2 for u in splits)) if m.startswith(('T','court')) else '',times=len(splits),expensive=sum(u[j]!=u[k] for u,_ in q)))
            h=fit(o,j,k,a,fn)
            W,Y,_,ref=o.state
            assert json.loads(json.dumps(h['q']))==d['T111']['q']
            # at fixed purchased evidence, fixed scoring program, disable added coordinates
            p,l,fitval,dim,_=objects(W,Y,np.vstack([ref,X]),False)
            F=feature(p[:,:len(ref)],l,fitval,dim,len(Y))
            logits=-1.3*len(Y)*l-.50*dim
            if o.previous:logits+=3*(np.array([w for _,_,w in o.previous])@terms(F,o.previous)[len(F):])
            w=np.exp(logits-logits.max())
            alt=(w@p[:,len(ref):]>.5*w.sum()).astype(int)
            predict(o,h,X,truth)
            assert h['p']==d['T111']['p']
            z=h['trace']
            reps.append(dict(stage=s,f=f,i=i,old=z['atomic'],expanded=z['expanded'],original=h['err'],noR=int((alt!=truth).sum()),readout=int((alt!=truth).sum())-h['err'],total=d['T101']['err']-h['err']))
            if s=='unseen':
                live,old,new,sh=[d['court.'+m] for m in ('live','fixed','force','sham')]
                assert live['q']==old['q']==new['q']==sh['q']
                tr=live['trace'];adopt=tr['take']
                assert live['p']==(new if adopt else old)['p']
                before=tr['pre'];ys=tr['labels']
                loss=np.mean((np.array(before)-ys)**2,axis=1)
                votes.append(dict(f=f,i=i,sw=sw,take=int(adopt),audit=float(loss[0]-loss[1]),gain=old['err']-new['err'],saved=old['err']-live['err'],maxgain=max(0,old['err']-new['err']),rule=int(tr['rule'] is not None),bought=live['credits']))
    return info,reps,votes,(tick()-start)/1e9
if __name__=='__main__':
    sets=['equip','discrete','process','unseen']
    with ProcessPoolExecutor(4) as p:raw=list(p.map(run,sets))
    census=list(csv.DictReader(open('out/census.csv')))
    ok={(x['stage'],int(x['f']),int(x['i'])) for x in census if int(x['gap'])}
    print('cpu',sum(x[-1] for x in raw))
    for name,arr in zip(['probes','representation','votes'],zip(*raw)):
        a=sum(arr,[]);write(name,a)
        if name=='votes':
            for k in ('take','saved','maxgain','rule'):print(k,sum(x[k] for x in a))
            print('potential favorable,taken helpful,harmful,neutral',sum(x['gain']>0 for x in a),sum(x['saved']>0 for x in a),sum(x['saved']<0 for x in a),sum(x['saved']==0 and x['take'] for x in a))
            print('audit positive occasions, benefit',sum(x['audit']>0 for x in a),sum(x['gain'] for x in a if x['audit']>0))
            continue
        for stage in ('main','reserve'):
            z=[x for x in a if (stage=='reserve')==(x['stage']=='unseen')]
            if name=='probes':
                for m in sorted(set(x['method'] for x in z)):
                    v=[x for x in z if x['method']==m and (x['stage'],x['f'],x['i']) in ok]
                    print(stage,m,len(v),sum(x['broke'] for x in v),sum(x['design'] or 0 for x in v),round(fmean(x['expensive'] for x in v),3))
            else:print(stage,'improved, total, direct, harmed|improved',sum(x['expanded']<x['old'] for x in z),sum(x['total'] for x in z),sum(x['readout'] for x in z),sum(x['expanded']<x['old'] and x['readout']<0 for x in z))
