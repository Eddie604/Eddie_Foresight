"""Predictive quotient growth, experiment design and delayed advice."""
import numpy as np
from itertools import combinations
PA=tuple(combinations(range(8),2))
def objects(X,Y,U,rich):
    n=len(Y); rows=np.vstack((X,U))
    def batch(z,c):
        ix=np.arange(len(z))[:,None]*c+z
        vals=ix[:,:n].ravel()
        size=np.bincount(vals,minlength=c*len(z))
        pos=np.bincount(vals,weights=np.tile(Y,len(z)),minlength=c*len(z))
        p=(pos+.65)/(size+1.3)
        loo=(pos[ix[:,:n]]-Y+.65)/(size[ix[:,:n]]+.3)
        loss=np.mean((loo-Y)**2,axis=1)
        return loss,p[ix[:,n:]],p.reshape(-1,c),size.reshape(-1,c),np.minimum(pos,size-pos).reshape(-1,c).sum(1)
    prior=(Y.sum()+1.)/(n+2.)
    x=rows.T
    l,p,tab,cnt,err=batch(x,3)
    pred=[np.full(len(U),prior)];loss=[np.mean(((Y.sum()-Y+1)/(n+1)-Y)**2)]
    pure=[0];dim=[0];diagnostic={'atomic':int(err.min()),'base':int(err.min())}
    def add(l,p,e,d):
        w=np.exp(-n*1.45*(l-l.min()));w/=w.sum()
        pred.append(w@p);loss.append(w@l);pure.append(1-2*float(w@e)/n);dim.append(d)
        j=np.argmin(l)
        pred.append(p[j]);loss.append(l[j]);pure.append(1-2*e[j]/n);dim.append(d)
    add(l,p,err,.25)
    a=rows[:,None,:]==X[None,:,:]
    g=a.mean(2)
    C=np.linalg.inv(g[:n]+np.eye(n)*.23)
    h=C@(Y-prior)
    pred.append(np.clip(prior+g[n:]@h,.02,.98))
    loss.append(np.mean((h/np.diag(C))**2));pure.append(0);dim.append(.5)
    if rich:
        u,v=np.array(PA).T;z=3*x[u]+x[v]
        l,p,tab,cnt,e=batch(z,9)
        add(l,p,e,.60)
        j=int(l.argmin())
        # compile a trinary coordinate map for each selected partition
        parents=np.argsort(l)[:5]
        maps=(tab[parents]>.38).astype(int)+(tab[parents]>.62)
        coords=maps[np.arange(len(maps))[:,None],z[parents]]
        # refine by an independent raw coordinate
        idx=np.array([(a,b) for a,t in enumerate(parents) for b in range(8) if b not in PA[t]])
        Z=3*coords[idx[:,0]]+x[idx[:,1]]
        L,P,T,_,E=batch(Z,9);add(L,P,E,1.)
        best=int(E.argmin());a,b=map(int,idx[best]);axes=PA[int(parents[a])]
        diagnostic.update(pair=int(e.min()),expanded=int(min(e.min(),E.min(),err.min())),
                          instruction=[list(axes),maps[a].tolist(),b,T[best].round(5).tolist()])
    pred=np.array(pred);dim=np.array(dim);loss=np.array(loss)
    return pred,loss,np.array(pure),dim,diagnostic
def feature(p,l,fit,d,n):
    mu=p.mean(0)
    return np.stack([np.clip((.25-l)*5,-1,1),fit,d,(np.abs(p-.5)*2).mean(1),
                np.abs(p-mu).mean(1)*3,np.full(len(l),n/32),np.full(len(l),1.)])
def terms(F,rules):
    out=list(F)
    for u,v,w in rules:out.append(out[u]*out[v])
    return np.array(out)
def adapt(F,p,y,M,flat=False):
    # learn executable products of old terms on predictive loss residuals
    loss=((p-y)**2).mean(1)
    t=terms(F,M)
    if len(M):
        delta=np.array([w for _,_,w in M])@t[len(F):]
    else:delta=0.
    target=np.clip(4*(.25-loss),-1,1)-delta
    target-=target.mean()
    if len(M)>=32:return
    v=t[:len(F)] if flat else t
    i,j=np.triu_indices(len(v))
    A=v[i]*v[j];A-=A.mean(1,keepdims=True)
    effect=A@target/(.75+(A*A).sum(1))
    r=int(abs(effect).argmax())
    M.append((int(i[r]),int(j[r]),float(np.clip(.75*effect[r],-.36,.36))))
class Solver:
    def __init__(self,mode='live',bits='111',seed=8551):
        self.bits=bits;self.mode=mode;self.rng=np.random.default_rng(seed)
        self.M=[];self.K=None
    def fit(self,j,k,init,ask):
        active,rich,value=[v=='1' for v in self.bits]
        r=self.rng
        W=list(init);Y=list(init.values())
        # Construct affordable paired experiments and two protected uniform audits
        seen=set(W);U=[]
        def offer(x):
            w=tuple(map(int,x))
            if w not in seen:seen.add(w);U.append(w)
        while len(U)<2:
            x=r.integers(3,size=8)
            if x[j]!=x[k]:offer(x)
        for w in W:
            for axis in (j,k):
                for delta in (1,2):
                    a=list(w);a[axis]=(a[axis]+delta)%3;offer(a)
        while len(U)<168:offer(r.integers(3,size=8))
        while min(sum(x[j]==x[k] for x in U[66:]),sum(x[j]!=x[k] for x in U[66:]))<12:offer(r.integers(3,size=8))
        ref=[]
        while len(ref)<20:
            x=tuple(map(int,r.integers(3,size=8)))
            if x[j]!=x[k] and x not in seen:ref.append(x)
        X=np.array(U);cost=np.where(X[:,j]==X[:,k],1,3)
        allowed=np.arange(2,len(U));used=[];selected=[]
        def inspect(target):
            p,l,f,d,diag=objects(np.array(W),np.array(Y),target,rich)
            F=feature(p,l,f,d,len(W));logits=-1.3*len(W)*l-.50*d
            if value and self.M:logits+=3*(np.array([w for _,_,w in self.M])@terms(F,self.M)[len(F):])
            if self.K is not None:logits+=self.K[:len(l)]
            w=np.exp(logits-logits.max());w/=w.sum()
            return p,w,diag,F
        left=12
        while left:
            valid=allowed[cost[allowed]<=left]
            if not active:
                # fixed price schedule, four uniform expensive experiments
                u=next(t for t in valid if t>=66 and cost[t]==3)
                val=0
            else:
                p,w,_,_=inspect(X[valid]);mu=w@p
                disagreement=w@((p-mu)**2)
                novel=(X[valid,None,:]!=np.array(W)[None,:,:]).mean(2).min(1)
                # paired trials can separate a hidden axis alias
                score=(disagreement+.035*novel+.04*mu*(1-mu))*(1+.55*(cost[valid]==3))/cost[valid]**.42
                ix=score.argmax();u=valid[ix];val=float(score[ix])
            used.append(int(u));selected.append(round(val,5))
            W.append(U[u]);Y.append(ask(U[u]));left-=int(cost[u]);allowed=allowed[allowed!=u]
        # model and validation proposal committed before seeing both held out labels
        p,w,diag,F=inspect(X[:2]);audit=[ask(U[0]),ask(U[1])]
        diag.update(probes=used,score=selected,weights=w.round(4).tolist(),checks=audit,prior=p.round(4).tolist())
        # do not train on either label until both predictions are committed
        W+=U[:2];Y+=audit
        self.state=(np.array(W),np.array(Y),rich,np.array(ref))
        self.previous=list(self.M)
        if value and self.mode in ('live','flat','sham'):
            adapt(F,p,np.array(audit if self.mode!='sham' else [1-a for a in audit]),self.M,self.mode=='flat')
        diag['mutation']=self.M[-1] if self.M else None
        return diag
    def predict(self,X):
        W,Y,rich,ref=self.state;self.state=None
        p,l,f,d,_=objects(W,Y,np.vstack([ref,X]),rich)
        F=feature(p[:,:len(ref)],l,f,d,len(Y));p=p[:,len(ref):];logits=-1.3*len(Y)*l-.50*d
        if self.bits[2]=='1' and self.previous:
            logits+=3*(np.array([w for _,_,w in self.previous])@terms(F,self.previous)[len(F):])
        self.previous=[]
        if self.K is not None:logits+=self.K[:len(l)]
        w=np.exp(logits-logits.max())
        return (w@p>.5*w.sum()).astype(int).tolist()
