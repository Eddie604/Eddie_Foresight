import numpy as np
class Solver:
    def __init__(self,mode):self.mode=mode
    def fit(self,j,k,init,ask):
        self.X=np.array(list(init));self.Y=np.array(list(init.values()))
        return {}
    def predict(self,X):
        if self.mode=='major':p=[int(self.Y.mean()>.5)]*len(X)
        else:
            h=np.mean(np.array(X)[:,None,:]==self.X[None,:,:],axis=2)
            p=(np.exp(8*h)@(2*self.Y-1)>0).astype(int).tolist()
        self.X=self.Y=None;return p
