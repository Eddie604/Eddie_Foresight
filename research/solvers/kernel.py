"""Bayesian averaging over coordinate projections, with kernel smoothing."""
import numpy as np
from math import comb

def _mismatch(a,b):
    return (a[:,None,:] != b).astype(np.uint8) @ (1 << np.arange(8,dtype=np.uint8))

def _posterior(d,y,prior):
    # In a deterministic table each previously unseen cell costs one bit.
    # Reject a table when a cell has two labels.
    i,l=np.tril_indices(len(y),-1)
    same=(np.arange(256,dtype=np.uint8)[:,None] & d[i,l]) == 0
    bad=same[:,y[i]!=y[l]].any(axis=1)
    hits=np.logical_or.reduceat(same,np.arange(len(y)-1)*np.arange(1,len(y))//2,axis=1)
    w=np.ldexp(prior,hits.sum(axis=1).astype(np.int32))
    w[bad]=0
    return w/w.sum()

def _kernels(bits,w):
    # A weighted average of indicator kernels is positive semidefinite.
    r=w @ bits
    r=(r+.05)/(r.sum()+.40)
    m=bits@r
    t=((np.arange(256)[:,None]&np.arange(256))==0) @ w
    return .50*t+.30*(1-1.35*m)+.20*np.exp(-3.5*m),r

def _choose(x,y,candidates,q,count):
    # Greedy conditional variance, with extra weight near the decision surface.
    k=q[_mismatch(x,x)]
    k.flat[::len(x)+1]+=.20
    a=q[_mismatch(candidates,x)]
    mat=a@np.linalg.inv(k)
    v=1.0-(mat*a).sum(1)
    fac=1/(1+.5*(mat@y)**2)
    z=np.empty((len(a),count))
    picked=[]
    for idx in range(count):
        p=int(np.argmax(v*fac))
        picked.append(p)
        col=q[_mismatch(candidates,candidates[p:p+1])[:,0]]-mat@a[p]
        col-=z[:,:idx]@z[p,:idx]
        z[:,idx]=col/np.sqrt(v[p]+.2)
        v-=z[:,idx]**2
        v[picked]=-1
    return candidates[picked]

class Solver:
    def __init__(self,mode='live'):
        self.fixed=mode=='fixed'
        self.memory=None
        self.n=0

    def fit(self,j,k,init,ask):
        bits=((np.arange(256)[:,None] >> np.arange(8)) & 1).astype(float)
        mass=np.array([.025,.09,.17,.235,.20,.12,.08,.045,.035])
        base=(mass/np.array([comb(8,i) for i in range(9)]))[bits.sum(1).astype(int)]
        prior=base if self.memory is None else .24*base+.76*self.memory
        obs=dict(init)
        # Deterministic candidate ordering, private to this learner.
        rng=np.random.default_rng(9127+73*j+11*k+self.n)
        self.n+=1
        credits=0
        for count,cost in ((12,1),(2,3),(0,0)):
            x=np.array(list(obs),dtype=np.uint8)
            y=2.*np.array(list(obs.values()))-1
            d=_mismatch(x,x)
            w=_posterior(d,y,prior)
            q,r=_kernels(bits,w)
            if not count:
                break
            # Skip querying when a near-certain simple lookup already covers
            # the relevant support and the two coupled axes are resolved.
            if w.max()>.97 and (w@bits)[[j,k]].sum()<.015:
                break
            pool=rng.integers(0,3,(128,8),dtype=np.uint8)
            pool[:,k]=pool[:,j] if cost==1 else (pool[:,j]+rng.integers(1,3,len(pool)))%3
            pool=np.array(list(dict.fromkeys(tuple(row) for row in pool if tuple(row) not in obs)),dtype=np.uint8)
            selected=pool[:count] if self.fixed else _choose(x,y,pool,q,count)
            for row in selected:
                pt=tuple(map(int,row))
                obs[pt]=ask(pt)
                credits+=cost
        self.memory=w if self.memory is None else .30*self.memory+.70*w
        self.x,self.y,self.w,self.q=x,y,w,q
        a=q[d]
        a.flat[::len(y)+1]+=.21
        # Add a modest linear trend to the categorical kernel for ordered levels.
        f=(x.astype(float)-1)*np.sqrt(r)
        self.f=f
        self.r=r
        self.alpha=np.linalg.solve(a+.27*f@f.T,y)
        return dict(credits=credits,support=int(w.argmax()),mass=round(float(w.max()),5))

    def predict(self,X):
        if not len(X):
            return []
        test=np.asarray(X,dtype=np.uint8)
        d=_mismatch(test,self.x)
        f=(test.astype(float)-1)*np.sqrt(self.r)
        estimate=(self.q[d]+.27*f@self.f.T)@self.alpha
        # A newly occupied table cell has mean zero, a known one has its exact label.
        idx=np.argsort(-self.w,kind='stable')[:64]
        match=(idx.astype(np.uint8)[:,None,None]&d)==0
        vote=(match*self.y).sum(axis=2)/np.maximum(1,match.sum(axis=2))
        score=estimate+.95*(self.w[idx]@vote)
        return (score>=0).astype(int).tolist()
