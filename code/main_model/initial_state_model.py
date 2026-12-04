"""Sparse exponential-family initial state model, conditional on admissible states."""
import os
import copy
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from behavior_policy_model import StructuredLoggerWorld,fitted_behavior
from sepsis_core import S,TERMINAL


def projected_initial(world,data,resp):
    base=np.bincount(data['initial_s'],minlength=S).astype(float)+.01
    base[TERMINAL]=0.;base/=base.sum()
    counts=np.stack([np.bincount(data['initial_s'],weights=resp[:,u],minlength=S)+5*base for u in range(2)])
    # Reference-level categorical design removes redundant block intercepts.
    design=np.concatenate([np.eye(card)[world.codes[:,j]][:,1:] for j,card in enumerate(world.cards)],axis=1)
    valid=~TERMINAL;x=design[valid];output=np.zeros_like(counts);diagnostics=[]
    for u in range(2):
        target=counts[u,valid];target/=target.sum();sufficient=target@x
        def objective(theta):
            scores=x@theta;normalizer=logsumexp(scores);prob=np.exp(scores-normalizer)
            return normalizer-sufficient@theta,(prob@x-sufficient)
        fit=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=400,ftol=1e-13,gtol=1e-9))
        score=x@fit.x;output[u,valid]=np.exp(score-logsumexp(score))
        gradient=float(abs(objective(fit.x)[1]).max());assert gradient<2e-5,(fit.message,gradient)
        diagnostics.append(dict(converged=bool(fit.success),max_moment_error=gradient,parameters=x.shape[1]))
    return output,diagnostics


class SparseInitialWorld(StructuredLoggerWorld):
    @classmethod
    def from_graph(cls,source,logger_weight=0.):
        out=super().from_graph(source,logger_weight);out.__class__=cls;out.initial_trace=[]
        return out

    def refine_initial(self,data,steps=10):
        resp,_=self.posterior(data);self.initial,info=projected_initial(self,data,resp)
        if self.logger_weight:self.behavior,_=fitted_behavior(data,resp,self.logger_weight)
        best=float(self.posterior(data)[1].mean());saved=copy.deepcopy((self.prior,self.initial,self.behavior,self.tables))
        self.initial_trace=[dict(step=-1,observed_training_ll=best,projection=info)]
        for step in range(steps):
            resp,_=self.posterior(data);soft=resp[data['episode']]
            self.prior=(resp.sum(0)+.1)/(len(resp)+.2)
            self.initial,detail=projected_initial(self,data,resp)
            self.behavior,logger=fitted_behavior(data,resp,self.logger_weight)
            for j,spec in enumerate(self.specs):
                self.tables[j]=self.candidates(j,spec['parents'],spec['action_mask'],data,data,soft,soft,[spec['pool']])[2]
            score=float(self.posterior(data)[1].mean())
            self.initial_trace.append(dict(step=step,observed_training_ll=score,projection=detail,logger=logger))
            if score>best+1e-6:best=score;saved=copy.deepcopy((self.prior,self.initial,self.behavior,self.tables))
        self.prior,self.initial,self.behavior,self.tables=saved;self.val_mean=best
        return self
