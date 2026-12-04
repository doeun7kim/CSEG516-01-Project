"""Finite belief memory with optional resolution near certainty boundaries."""
import os
import numpy as np
from scipy.special import expit
from uc_belief import BeliefPlanner
from sepsis_core import S,A


class CausalMemoryPlanner(BeliefPlanner):
    def __init__(self,world,kind='soft_chebyshev',bins=81):
        assert world.k==2
        self.world=world;self.bins=bins;self.kind=kind
        if kind=='uniform':self.grid=np.linspace(0,1,bins)
        elif kind=='chebyshev':self.grid=(1-np.cos(np.linspace(0,np.pi,bins)))/2
        elif kind=='soft_chebyshev':self.grid=1e-5+(1-2e-5)*(1-np.cos(np.linspace(0,np.pi,bins)))/2
        elif kind=='logit':self.grid=expit(np.linspace(-10.,10.,bins))
        else:raise ValueError(kind)
        assert np.all(np.diff(self.grid)>0)
        self.midpoints=(self.grid[:-1]+self.grid[1:])/2
        self.dense=np.stack([[p.toarray() for p in comp] for comp in world.kernels])
        self.edges=[]
        for action in range(A):
            total=world.kernels[0][action]+world.kernels[1][action]
            rows=np.repeat(np.arange(S),np.diff(total.indptr));cols=total.indices
            p0=self.dense[0,action,rows,cols];p1=self.dense[1,action,rows,cols]
            mix=(1-self.grid[:,None])*p0+self.grid[:,None]*p1
            post=self.update_index(action,self.grid[:,None],rows[None],cols[None])
            self.edges.append((rows,cols,mix,post))

    def quantize(self,posterior):
        if self.kind=='uniform':return np.clip(np.rint(posterior*(self.bins-1)).astype(int),0,self.bins-1)
        return np.searchsorted(self.midpoints,posterior,side='left')

    def update_index(self,action,belief,state,next_state,observational=False):
        p0=self.dense[0,action,state,next_state];p1=self.dense[1,action,state,next_state]
        if observational:
            p0=p0*self.world.behavior[0,state,action];p1=p1*self.world.behavior[1,state,action]
        denominator=(1-belief)*p0+belief*p1
        posterior=np.divide(belief*p1,denominator,out=np.broadcast_to(belief,denominator.shape).copy(),where=denominator>1e-30)
        return self.quantize(posterior)

    def initial_index(self):
        joint=self.world.prior[:,None]*self.world.initial
        post=np.divide(joint[1],joint.sum(0),out=np.full(S,self.world.prior[1]),where=joint.sum(0)>0)
        return self.quantize(post)
