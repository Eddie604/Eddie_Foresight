from bench import *
from run import names
from collections import defaultdict
import csv
def write(n,z):
    with open('out/'+n+'.csv','w',newline='') as h:
        w=csv.DictWriter(h,list(z[0]));w.writeheader();w.writerows(z)
def load(stage):
    return [data(s+str(i)) for s in (['unseen'] if stage=='reserve' else ['equip','discrete','process']) for i in range(8)]
def methods(c):
    return [m for m in c if not m.startswith('P')]+['P'+s for s in ('A','B','C','D','4','8','12')]
def rows(f,m):
    return [x['res'][k] for x in f['rows'] for k in (['P'+str(i)+m[1:] for i in range(3)] if m.startswith('P') else [m])]
def metrics(z):
    return dict(err=fmean(y['err'] for y in z),fee=fmean(map(fee,z)),cpu=fmean(y['ns']/1e6 for y in z),credits=fmean(y['credits'] for y in z),labels=fmean(16+len(y['q']) for y in z),kb=fmean(y['size']/1024 for y in z),cheap=fmean(fee(y,.002,.025) for y in z),dear=fmean(fee(y,.2,2.5) for y in z),slow=sum(y['ns']>50e6 for y in z),big=sum(y['size']>65536 for y in z))
def ci(x,ix):
    a=np.asarray(x);return [float(v) for v in [a.mean(),*np.quantile(a[ix].mean(1),[.025,.975]),a.min()]]
def report(stage):
    a=load(stage);ms=methods(a[0]['rows'][0]['res'])
    vals={};detail=[];tot=[];pairs=[]
    for m in ms:
        z=[rows(f,m) for f in a]
        v=[metrics(r) for r in z];vals[m]=np.array([[x['err'],x['fee']] for x in v])
        detail.extend(dict(m=m,stage=f['stage'],f=f['f'],tag=f['tag'],**x) for f,x in zip(a,v))
        t=metrics(sum(z,[]));tot.append(dict(m=m,**t))
        print(m,*[round(t[q],3) for q in ['err','fee','credits','cpu','kb']],t['slow'],t['big'])
    rng=np.random.default_rng(8863);ix=rng.integers(len(a),size=(10000,len(a)))
    def compare(key,d):
        v={r+q:b for r,x in zip(['err','fee'],d.T) for q,b in zip(['','lo','hi','min'],ci(x,ix))}
        pairs.append(dict(effect=key,wins=sum((d>0).all(1)),**v))
        print(key,pairs[-1]['wins'],*[round(x,3) for x in v.values()])
        return (d>0).all(1)
    ok=compare('A-C',vals['PA']-vals['PC']) & compare('B-D',vals['PB']-vals['PD'])
    print('joint',sum(ok))
    for u,v in [('T000','T111'),('T011','T111'),('T101','T111'),('T110','T111'),('flat','T111'),('sham','T111'),('rules.live','T111'),('kernel.live','T111'),('rules.cold','rules.live'),('kernel.cold','kernel.live')]:
        compare(u+'-'+v,vals[u]-vals[v])
    for n in range(1,8):
        keys=[k for k in vals if k.startswith('T')]
        d=sum((-1)**((int(k[1:],2)&n).bit_count())*vals[k] for k in keys)/(2**(3-n.bit_count()))
        compare(''.join(j for i,j in enumerate('IRV') if (4>>i)&n),d)
    if stage=='reserve':
        for m in ms:
            if m.startswith('court.') and m!='court.live':compare(m+'-court.live',vals[m]-vals['court.live'])
        for m in ['T111','rules.live','kernel.live']:compare(m+'-court.live',vals[m]-vals['court.live'])
    for k,z in [('totals',tot),('domains',detail),('effects',pairs)]:write(stage+k,z)
    paths=[]
    for r in range(3):
        tr=data('source'+str(r));price=tr['cpu']/1e6*.02+sum(.25*(x['credits']+16)+.01*x['size']/1024 for x in tr['rows'])
        costs={k:sum(fee(row['res']['P'+str(r)+k]) for f in a for row in f['rows']) for k in ('A','4','8','12','C','B','D')}
        paths.append(dict(r=r,train=price,net=costs['A']-costs['C']-price,netDB_shared=costs['B']-costs['D'],**costs))
    write(stage+'paths',paths)
if __name__=='__main__':report(sys.argv[1])
