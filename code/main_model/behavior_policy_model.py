"""Variance reduction for a persistent-UC model through a structured logger.

No true logging propensity, hidden labels, or simulator parameters are supplied.
The optional epsilon-greedy restriction is a modeling assumption, not a generic
property of confounded logs. Its shared noise rate is estimated from soft counts.
"""
import os
import copy
import numpy as np
from sparse_transition_model import GraphWorld
from sepsis_core import S,A,TERMINAL


def fitted_behavior(data,responsibility,weight):
    group=data['s']*A+data['a'];soft=responsibility[data['episode']]
    counts=np.stack([np.bincount(group,weights=soft[:,u],minlength=S*A).reshape(S,A) for u in range(2)])
    background=counts.sum(0);pb=(background+.1)/(background.sum(-1,keepdims=True)+.1*A)
    empirical=(counts+5*pb[None])/(counts.sum(-1,keepdims=True)+5)
    modal=counts.argmax(-1);matched=counts.max(-1).sum();total=counts.sum()
    epsilon=float(np.clip((1-matched/total)/(1-1/A),1e-6,1-1e-6))
    structured=np.full_like(counts,epsilon/A)
    np.put_along_axis(structured,modal[...,None],1-epsilon+epsilon/A,axis=-1)
    structured[counts.sum(-1)==0]=1/A
    return (1-weight)*empirical+weight*structured,dict(epsilon=epsilon,matched_fraction=float(matched/total),weight=weight)


class StructuredLoggerWorld(GraphWorld):
    @classmethod
    def from_graph(cls,graph,weight):
        out=cls.__new__(cls);out.__dict__=copy.deepcopy(graph.__dict__)
        if hasattr(out,'kernels'):del out.kernels
        out.logger_weight=float(weight);out.logger_trace=[]
        return out

    def refine_logger(self,data,steps=50):
        # Initialize the likelihood comparison within the restricted behavior family.
        resp,_=self.posterior(data);self.behavior,projection=fitted_behavior(data,resp,self.logger_weight)
        best=float(self.posterior(data)[1].mean())
        saved=copy.deepcopy((self.prior,self.initial,self.behavior,self.tables))
        self.logger_trace=[dict(step=-1,observed_training_ll=best,**projection)]
        base=np.bincount(data['initial_s'],minlength=S).astype(float)+.01
        base[TERMINAL]=0.;base/=base.sum()
        for step in range(steps):
            resp,_=self.posterior(data);soft=resp[data['episode']]
            self.prior=(resp.sum(0)+.1)/(len(resp)+.2)
            for u in range(2):
                init=np.bincount(data['initial_s'],weights=resp[:,u],minlength=S)+5*base
                self.initial[u]=init/init.sum()
            self.behavior,detail=fitted_behavior(data,resp,self.logger_weight)
            for j,spec in enumerate(self.specs):
                self.tables[j]=self.candidates(j,spec['parents'],spec['action_mask'],data,data,soft,soft,[spec['pool']])[2]
            score=float(self.posterior(data)[1].mean())
            self.logger_trace.append(dict(step=step,observed_training_ll=score,**detail))
            if score>best+1e-6:
                best=score;saved=copy.deepcopy((self.prior,self.initial,self.behavior,self.tables))
        self.prior,self.initial,self.behavior,self.tables=saved;self.val_mean=best
        return self
