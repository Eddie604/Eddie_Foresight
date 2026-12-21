"""Audit a disagreement, with optional learning of the value of sampling."""
from .court import Solver as Parent
from .kernel import _mismatch
import numpy as np
from math import comb
class Solver(Parent):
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
        extra=[];taken=set(obs)
        # Same random draws in every arm to keep later acquisition matched
        while len(extra)<256:
            x=tuple(map(int,r.integers(3,size=8)))
            if x[j]!=x[k] and x not in taken:extra.append(x);taken.add(x)
        old,new=self.forecast(extra)>.5
        diff=np.flatnonzero(old!=new)
        d=float(len(diff)/len(extra))
        # Exchangeable Beta prior on chance new wins among disagreements.
        # For Beta(1,2), E[p(2p-1)]=0, so use more dispersed Beta(.5,1).
        # empirical mixture is updated from earlier pairs with inverse finite-sample bias correction
        gain1=(1/15+sum(b[0] for b in self.log))/(1+len(self.log))
        # 2-label investment for calibration on broad-disagreement episodes
        need=96*d*gain1
        mode=self.mode
        take=(mode=='force')
        ids=[]
        if len(diff):
            if mode in ('live','uniform','reverse'):
                if d>=.125 and len(diff)>1 and len(self.log)<4:ids=list(diff[:2])
                elif need>.75:ids=[int(diff[0])]
            if mode in ('one','blind'):ids=[int(diff[0])]
            if mode=='pair':ids=list(diff[:2])
        if mode in ('uniform','blind'):ids=list(range(len(ids)))
        results=[]
        for idx in ids:
            x=extra[idx];b=ask(x)
            results.append(int(new[idx]==b)-int(old[idx]==b))
        if mode=='reverse':results=[-g for g in results]
        if results:take=sum(results)>0
        if len(results)==2:
            h,l=results
            self.log=(self.log+[(.5*(h*(l==1)+l*(h==1)),)])[-8:]
        self.take=take
        return dict(take=take,diag=feat,experiments=record,path=path,d=d,estimated=need,audit=results,rate=gain1)
