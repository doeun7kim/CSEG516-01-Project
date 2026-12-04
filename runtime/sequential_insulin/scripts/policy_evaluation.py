"""Exact total and latent-subgroup metrics from one probability propagation."""
import os
import numpy as np
from sparse_planning import BatchEvaluator
from sepsis_core import S,A

class JointBatchEvaluator(BatchEvaluator):
    def __init__(self,env,planner):
        super().__init__(env,planner);self.prior=env.pu.copy()
        self.initial[:]=0.
        for u in range(2):self.initial[u,planner.initial_index()*S+np.arange(S)]=env.initial[u]

    def evaluate(self,policies,chunk_size=8):
        names=list(policies);result={};labels=['return','mortality','discharge']
        for begin in range(0,len(names),chunk_size):
            chunk=names[begin:begin+chunk_size];table=np.stack([policies[n] for n in chunk],-1)
            assert table.ndim==4 and table.shape[1:3]==(self.bins,S)
            d=np.repeat(self.initial[...,None],len(chunk),-1);total=np.zeros((2,3,len(chunk)))
            for t in range(len(table)):
                choice=table[t].reshape(self.bins*S,len(chunk));nxt=np.zeros_like(d)
                for u,matrices in enumerate(self.matrices):
                    for a,p in enumerate(matrices):nxt[u]+=p.dot(d[u]*(choice==a))
                    total[u,0]+=self.reward@nxt[u]
                    total[u,1]+=(self.reward<0)@nxt[u]
                    total[u,2]+=(self.reward>0)@nxt[u]
                nxt[:,self.terminal]=0.;d=nxt
            marginal=np.einsum('u,umk->mk',self.prior,total)
            for j,name in enumerate(chunk):
                result[name]={label:float(marginal[i,j]) for i,label in enumerate(labels)}
                for u in range(2):
                    result[name].update({f'{label}_u{u}':float(total[u,i,j]) for i,label in enumerate(labels)})
        return result
