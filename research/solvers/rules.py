"""Finite rule induction, model averaging and cost-sensitive experiment design."""
from itertools import combinations, product
import numpy as np

def _readonly(a):
    a.flags.writeable = False
    return a

_RADIX = _readonly(3 ** np.arange(8))
_CUBE = _readonly((np.arange(6561)[:, None] // _RADIX % 3).astype(np.int8))

def _compile():
    # Generate predicates as small local tables and lift through projection.
    names, weights, masks, kinds, blocks = [], [], [], [], []
    def group(name, weight):
        names.append(name)
        weights.append(weight)
    def add(s, truth):
        t = np.asarray(truth, dtype=np.uint8).reshape(-1, 3**len(s))
        t ^= t[:, :1].copy()
        masks.extend([sum(1 << i for i in s)] * len(t))
        kinds.extend([len(names)-1] * len(t))
        p = _CUBE[:, s] @ _RADIX[:len(s)]
        blocks.append((t, p.astype(np.int16)))
    group('constant', 0.4)
    add((),[0])
    group('unary', 5)
    for i in range(8):
        add((i,), np.eye(3))
    x, y = _CUBE[:9,:2].T
    group('comparison', 7)
    for s in combinations(range(8),2):
        add(s, [x<y, y<x, x==y, x+y==2, x+y<2, x+y>2,
                abs(x-y)==1, (x-y)%3==1, (x-y)%3==2,
                (x+y)%3==0, (x+y)%3==1, (x+y)%3==2])
    group('binary table', 4)
    truth = (np.arange(1,256)[:,None] >> np.arange(9)) & 1
    for s in combinations(range(8),2):
        add(s,truth)
    for n in range(3,9):
        z = _CUBE[:3**n,:n].T
        signs = np.array([(1,)+r for r in product((-1,1), repeat=n-1)],np.int8)
        v = signs @ (z-1)
        group('mod3'+str(n), 4 if n<=5 else 1)
        truth = np.vstack([v%3 == c for c in range(3)])
        for s in combinations(range(8), n):
            add(s,truth)
        group('sum'+str(n), 5 if n<=5 else 2)
        a = v if n<=6 else v[[0,-1]]
        truth = np.vstack([a>=0,a>0,a==0,a>=2,a<=-2,abs(a)>=2])
        for s in combinations(range(8), n):
            add(s,truth)
        group('count'+str(n), 3)
        q = np.array([(z==c).sum(0) for c in range(3)])
        truth = np.vstack([q%2, q==1, q>=2, q>n//2,q==0,q[0]>q[1],q[0]>q[2],q[1]>q[2]])
        for s in combinations(range(8), n):
            add(s,truth)
        if n<=5:
            m = np.array(list(product(range(3), repeat=n)), np.int8)
            cnt = (z==m[:,:,None]).sum(1)
            group('xor'+str(n),4)
            for s in combinations(range(8),n):
                add(s,cnt%2)
            group('vote'+str(n),4)
            for s in combinations(range(8),n):
                add(s,cnt>=2)
    z = _CUBE[:27,:3].T
    group('gate',8)
    truth = []
    for i in range(3):
        a,b,c = np.roll(z,i,axis=0)
        for u in range(3):
            for v in range(3):
                for w in range(3):
                    truth.append(np.where(a==u,b==v,c==w))
            for t in [b==c,b<c,b>c,(b+c)%3==0,b+c==2]:
                truth.extend([(a==u)^t,(a==u)&t,(a!=u)&t])
    for s in combinations(range(8),3):
        add(s,truth)
    group('relations',8)
    truth = []
    z = _CUBE[:81,:4].T
    for i in (1,2,3):
        a,b,c,d=z[[0,i]+[j for j in (1,2,3) if j!=i]]
        for l in [a==b,a<b,a>b,a+b==2]:
            for r in [c==d,c<d,c>d,c+d==2]:
                truth.extend([l^r,l&r,l|r])
    for s in combinations(range(8),4):
        add(s,truth)
    kind=np.array(kinds,np.int16)
    mask=np.array(masks,np.int16)
    prior=np.log((np.array(weights)/np.bincount(kind))[kind]).astype('f')
    table=np.empty((6561,(len(kind)+7)//8),np.uint8)
    for start in range(0,6561,256):
        out=np.empty((len(kind),min(256,6561-start)),np.uint8)
        cursor=0
        for t,p in blocks:
            out[cursor:cursor+len(t)]=t[:,p[start:start+256]]
            cursor+=len(t)
        table[start:start+256]=np.packbits(out.T.copy(),axis=1,bitorder='little')
    return tuple(names), *map(_readonly,(kind,mask,prior,table))

_NAMES,_F,_M,_LOG,_TABLE=_compile()
_GROUP=_readonly(_F.astype(np.int32)*256+_M)
_GRID=_readonly((1721*np.arange(6561)+3172)%6561)

def _eval(rows,ids):
    return ((_TABLE[rows[:,None],ids>>3] >> (ids&7).astype(np.uint8)) & 1).astype('f')

def _top(scores,n):
    return np.argpartition(scores,-n)[-n:]

class Solver:
    def __init__(self,mode='live'):
        self.mode=mode
        self.hist=np.zeros((len(_NAMES),256),'f')
        self.step=0

    def fit(self,j,k,init,ask):
        rows=np.asarray(list(init))@_RADIX
        labs=np.array(list(init.values()),np.uint8)
        prior=_LOG.copy()
        if self.step:
            h=self.hist
            adjustment=np.log1p(8*h.sum(1))[:,None]+np.log1p(32*h.sum(0))[None,:]+np.log1p(18*h)
            prior+=adjustment.ravel()[_GROUP]
        err=np.unpackbits(_TABLE[rows],axis=1,count=len(_F),bitorder='little')
        err=(err^labs[:,None]).sum(0,dtype=np.int16)
        eq=_CUBE[_GRID,j]==_CUBE[_GRID,k]
        cheap=_GRID[eq][:60]
        costly=_GRID[~eq][:60]
        pool=np.r_[cheap,costly]
        costs=np.repeat([1,3],60)
        used=np.isin(pool,rows)
        credits=0
        n=len(labs)
        shortlist=None
        while True:
            if shortlist is None or n%8==0 and n>16 or credits>=18:
                losses=np.minimum(err,n-err)
                score=prior-np.float32(2.72)*losses
                score[losses==0]+=1.75
                shortlist=_top(score,2400)
                idx=_top(score[shortlist],224)
                ids=shortlist[idx]
                ranked=score[ids]
            else:
                e=err[shortlist]
                losses=np.minimum(e,n-e)
                score=prior[shortlist]-np.float32(2.72)*losses
                score[losses==0]+=1.75
                idx=_top(score,224)
                ids=shortlist[idx]
                ranked=score[idx]
            p=np.exp(ranked-ranked.max())
            p/=p.sum()
            flip=err[ids]*2>n
            if credits>=18:
                break
            pred=_eval(pool,ids)
            pred[:,flip]=1-pred[:,flip]
            mu=pred@p
            var=np.maximum(mu*(1-mu),0)
            # Estimate expected decrease in squared prediction loss over held-out region.
            ref=pred[-24:]-mu[-24:,None]
            cov=pred@(ref*p).T
            gain=np.mean(cov*cov,axis=1)/(var+.0001)
            utility=(gain+.026*var)/costs**.74
            utility[used|(costs>18-credits)]=-1
            sel=int(utility.argmax())
            if utility[sel]<.0001 or (credits>=3 and var[60:].mean()<.004):
                break
            if self.mode=='fixed':
                # Keep stopping and memory, replace query design with a fixed sequence.
                sel=int(np.flatnonzero(~used[:60])[0])
                if n%4==3 and credits<=15:
                    sel=60+int(np.flatnonzero(~used[60:])[0])
            used[sel]=True
            credits+=int(costs[sel])
            row=pool[sel]
            label=ask(tuple(_CUBE[row].tolist()))
            err+=np.unpackbits(_TABLE[row],count=len(_F),bitorder='little')^label
            n+=1

        self.ids,self.flip,self.p=ids,flip,p
        self.hist*=.74
        np.add.at(self.hist.ravel(),_GROUP[ids],p)
        self.step+=1
        winner=ids[p.argmax()]
        return dict(family=_NAMES[_F[winner]],mask=int(_M[winner]),errors=int(min(err[winner],n-err[winner])),
                    mass=float(p.max()),credits=credits)

    def predict(self,X):
        if not X:
            return []
        votes=_eval(np.asarray(X)@_RADIX,self.ids)
        votes[:,self.flip]=1-votes[:,self.flip]
        return (votes@self.p>=.5).astype(int).tolist()
