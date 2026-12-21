"""A targeted intervention: evolve a decision about when to use a new coordinate system."""
import numpy as np
from .kernel import _mismatch,_posterior,_kernels
from math import comb
def contrasts(X,y,rate):
    # cover each observed opposite-label pair by at least one learned binary test
    H=(X[:,:,None]==np.arange(3)).reshape(len(X),24)
    u,v=np.where((y[:,None]>y[None,:]))
    separated=H[u]!=H[v]
    alive=np.ones(len(u),bool);parts=[];path=[]
    while alive.any():
        gains=separated[alive].sum(0)
        score=gains*(.4+np.repeat(rate,3))
        best=int(score.argmax())
        assert gains[best]>0
        path.append([best,int(gains[best]),int(u[np.flatnonzero(alive & separated[:,best])[0]]),int(v[np.flatnonzero(alive & separated[:,best])[0]])])
        parts.append(best)
        alive &= ~separated[:,best]
    return parts,path
def learn(log):
    # induce decision stumps on older paid audit evidence; veto on a later block
    if len(log)<6:return None
    X=np.array([z[0] for z in log]);y=np.array([z[1] for z in log])
    h=max(2,len(X)//3);T=X[:-h];g=y[:-h]
    best=0.;rule=None
    for k in range(T.shape[1]):
        a=np.unique(T[:,k])
        for t in [*list((a[:-1]+a[1:])/2),float(a[-1])+1]:
            for sign in (-1,1):
                I=(T[:,k]-t)*sign>0
                score=g[I].sum()/np.sqrt(1+I.sum())
                if I.sum()>=2 and score>best:
                    best=score;rule=[k,float(t),sign]
    if rule is None:return None
    k,t,s=rule;I=(X[-h:,k]-t)*s>0
    gain=float(y[-h:][I].sum())
    return rule+[gain]
def choose(rule,feat):
    return bool(rule and rule[3]>0 and (feat[rule[0]]-rule[1])*rule[2]>0)
class Solver:
    def __init__(self,mode='live'):
        self.mode=mode;self.log=[];self.r=np.random.default_rng(41283)
    def fit(self,j,k,init,ask):
        self.j=j;self.k=k
        self.bits=((np.arange(256)[:,None] >> np.arange(8)) & 1).astype(float)
        self.prior=(np.array([.03,.13,.17,.23,.20,.12,.08,.035,.005])/np.array([comb(8,t) for t in range(9)]))[self.bits.sum(1).astype(int)]
        obs=init.copy();pool={};r=self.r
        def draw(rare,n):
            target=len(pool)+n
            while len(pool)<target:
                x=r.integers(3,size=8)
                if not rare:x[j]=x[k]
                if (x[j]!=x[k])!=rare:continue
                a=tuple(map(int,x))
                if a not in obs:pool[a]=None
        draw(True,2);audit=list(pool)
        draw(True,48);ref=list(pool)[2:]
        draw(False,60);draw(True,60)
        for x in init:
            for a in (j,k):
                for b in (1,2):
                    w=list(x);w[a]=(w[a]+b)%3;pool[tuple(w)]=None
        candidates=np.array(list(pool)[50:]);prices=np.where(candidates[:,j]==candidates[:,k],1,3)
        can=np.arange(len(prices))
        left=12;record=[]
        while left:
            ok=can[prices[can]<=left]
            X,y,w,q,re=self.model(obs)
            A=candidates[ok].astype(np.uint8);B=np.asarray(ref,dtype=np.uint8)
            K=q[_mismatch(X,X)];R=np.linalg.inv(K+np.eye(len(X))*.16)
            H=q[_mismatch(A,X)]@R
            cv=q[_mismatch(A,B)]-H@q[_mismatch(X,B)]
            var=1.16-np.sum(H*q[_mismatch(A,X)],1)
            value=np.mean(cv**2,axis=1)/(var*prices[ok])
            t=int(value.argmax())
            if self.mode=='random':t=int(np.flatnonzero(prices[ok]==3)[0])
            elif value[t]*96<.25:break
            idx=ok[t];a=tuple(map(int,candidates[idx]));obs[a]=ask(a)
            record.append([int(prices[idx]),float(value[t]),float(re[j]+re[k])])
            left-=int(prices[idx]);can=can[can!=idx]
        self.state=self.compile(obs)
        feat=self.state[-1];path=self.state[-2]
        p=self.forecast(audit)
        rule=learn(self.log);take=choose(rule,feat)
        if self.mode=='force':take=True
        if self.mode=='fixed':take=False
        self.take=take
        targets=[ask(w) for w in audit]
        y=np.array(targets) if self.mode!='sham' else 1-np.array(targets)
        loss=np.mean((p-y)**2,axis=1)
        # use only current audit for later decisions
        self.log=(self.log+[(feat,float(loss[0]-loss[1]))])[-16:]
        obs.update(zip(audit,targets));self.state=self.compile(obs)
        return dict(take=take,rule=rule,diag=feat,path=path,after=self.state[-2],experiments=record,pre=p.tolist(),labels=targets)
    def model(self,obs):
        X=np.array(list(obs),dtype=np.uint8);y=np.asarray(list(obs.values()))
        w=_posterior(_mismatch(X,X),y,self.prior)
        q,r=_kernels(self.bits,w)
        return X,y,w,q,r
    def compile(self,obs):
        X,y,w,q,r=self.model(obs);parts,path=contrasts(X,y,r)
        d=_mismatch(X,X)
        f=[float(t) for t in [w.max(),r.max(),r[self.j]+r[self.k],len(parts),np.mean(y),self.bits[w.argmax()].sum(),1-w@w]]
        return X,y,q,parts,path,f
    def forecast(self,words):
        X,y,q,parts,_,_=self.state
        B=np.array(words,dtype=np.uint8)
        def code(Z):return (Z[:,:,None]==np.arange(3)).reshape(len(Z),24)[:,parts]
        C=code(X)
        def kernel(Z):return np.exp(-.9*(code(Z)[:,None,:]!=C[None,:,:]).sum(2))
        G=q[_mismatch(X,X)];F=q[_mismatch(B,X)]
        p=[]
        for a,b in [(G,F),(.32*G+.68*kernel(X),.32*F+.68*kernel(B))]:
            v=b@np.linalg.solve(a+.16*np.eye(len(X)),y-.5)+.5
            p.append(np.clip(v,.01,.99))
        return np.array(p)
    def predict(self,X):
        p=self.forecast(X);self.state=None;self.bits=None;self.prior=None
        return (p[int(self.take)]>.5).astype(int).tolist()
