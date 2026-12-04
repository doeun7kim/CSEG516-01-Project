"""Observed-history controller for a fitted two-component persistent world.

Training uses behavior likelihood; deployment filtering conditions on do(action),
so behavior propensity must be omitted from the posterior update.
"""
import os
import numpy as np
from sepsis_core import S,A,REWARD,TERMINAL

class BeliefPlanner:
    def __init__(self,world,bins=41):
        assert world.k==2
        self.world=world;self.bins=bins;self.grid=np.linspace(0,1,bins)
        self.dense=np.stack([[p.toarray() for p in comp] for comp in world.kernels])
        self.edges=[]
        for a in range(A):
            total=world.kernels[0][a]+world.kernels[1][a]
            rows=np.repeat(np.arange(S),np.diff(total.indptr));cols=total.indices
            p0=self.dense[0,a,rows,cols];p1=self.dense[1,a,rows,cols]
            mix=(1-self.grid[:,None])*p0+self.grid[:,None]*p1
            post=self.update_index(a,self.grid[:,None],rows[None,:],cols[None,:])
            self.edges.append((rows,cols,mix,post))

    def update_index(self,action,belief,state,next_state,observational=False):
        p0=self.dense[0,action,state,next_state];p1=self.dense[1,action,state,next_state]
        if observational:
            p0=p0*self.world.behavior[0,state,action];p1=p1*self.world.behavior[1,state,action]
        denom=(1-belief)*p0+belief*p1
        post=np.divide(belief*p1,denom,out=np.broadcast_to(belief,denom.shape).copy(),where=denom>1e-30)
        return np.clip(np.rint(post*(self.bins-1)).astype(int),0,self.bins-1)

    def initial_index(self):
        joint=self.world.prior[:,None]*self.world.initial
        post=np.divide(joint[1],joint.sum(0),out=np.full(S,self.world.prior[1]),where=joint.sum(0)>0)
        return np.rint(post*(self.bins-1)).astype(int)

    def plan(self,horizon=20):
        value=np.zeros((self.bins,S));policy=np.zeros((horizon,self.bins,S),dtype=np.int8)
        for t in range(horizon-1,-1,-1):
            qq=[]
            for a,(rows,cols,mix,post) in enumerate(self.edges):
                target=REWARD[cols][None,:]+value[post,cols[None,:]]
                weights=mix*target
                q=np.stack([np.bincount(rows,weights=ww,minlength=S) for ww in weights])
                qq.append(q)
            q=np.stack(qq,axis=-1);q[:,TERMINAL]=0
            policy[t]=q.argmax(-1);value=q.max(-1)
        initial=self.initial_index();joint=self.world.prior[:,None]*self.world.initial
        fitted=float((joint.sum(0)*value[initial,np.arange(S)]).sum())
        return policy,fitted

    def qmdp(self,horizon=20):
        value=np.zeros((2,S));policy=np.zeros((horizon,self.bins,S),dtype=np.int8)
        for t in range(horizon-1,-1,-1):
            q=np.stack([np.stack([p.dot(REWARD+value[u]) for p in self.world.kernels[u]],axis=-1) for u in range(2)])
            q[:,TERMINAL]=0;value=q.max(-1)
            mixed=(1-self.grid[:,None,None])*q[0]+self.grid[:,None,None]*q[1]
            policy[t]=mixed.argmax(-1)
        return policy
