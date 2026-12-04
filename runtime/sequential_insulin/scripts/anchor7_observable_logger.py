"""Estimate exploration from observed action marginals before latent EM.

Assumption: at most K=2 modal actions per observed state, plus a shared uniform
component. Since A>K, the shared component is identifiable in the population.
This is an explicit model restriction; no true epsilon or hidden labels enter.
"""
import os
import copy
import numpy as np
from scipy.optimize import minimize_scalar
from anchor7_initial_model import SparseInitialWorld,projected_initial
from sepsis_core import S,A,TERMINAL

def observed_epsilon(data):
    count=np.bincount(data['s']*A+data['a'],minlength=S*A).reshape(S,A)
    top=np.sort(count,axis=1)[:,-2:];tail=count.sum()-top.sum();total=top.sum(1)
    proportions=np.divide(top[:,0],total,out=np.zeros(S),where=total>0)
    def objective(epsilon):
        base=epsilon/A;remaining=1-epsilon+2*base
        low=np.maximum(base,remaining*proportions);high=remaining-low
        return -float((top[:,0]*np.log(low)+top[:,1]*np.log(high)).sum()+tail*np.log(base))
    fitted=minimize_scalar(objective,bounds=(1e-6,1-1e-6),method='bounded',options=dict(xatol=1e-11))
    assert fitted.success
    return float(fitted.x)

def fixed_behavior(data,resp,epsilon):
    soft=resp[data['episode']];group=data['s']*A+data['a']
    counts=np.stack([np.bincount(group,weights=soft[:,u],minlength=S*A).reshape(S,A) for u in range(2)])
    behavior=np.full_like(counts,epsilon/A);mode=counts.argmax(-1)
    np.put_along_axis(behavior,mode[...,None],1-epsilon+epsilon/A,axis=-1)
    behavior[counts.sum(-1)==0]=1/A
    return behavior

class ObservableLoggerWorld(SparseInitialWorld):
    def refine_observable(self,data,steps=30,initial_factor=False):
        self.observable_epsilon=observed_epsilon(data);resp,_=self.posterior(data)
        self.behavior=fixed_behavior(data,resp,self.observable_epsilon)
        if initial_factor:self.initial,_=projected_initial(self,data,resp)
        best=float(self.posterior(data)[1].mean());saved=copy.deepcopy((self.prior,self.initial,self.behavior,self.tables))
        self.observable_trace=[dict(step=-1,observed_training_ll=best)]
        base=np.bincount(data['initial_s'],minlength=S).astype(float)+.01;base[TERMINAL]=0.;base/=base.sum()
        for step in range(steps):
            resp,_=self.posterior(data);soft=resp[data['episode']]
            self.prior=(resp.sum(0)+.1)/(len(resp)+.2)
            if initial_factor:self.initial,_=projected_initial(self,data,resp)
            else:
                for u in range(2):
                    initial=np.bincount(data['initial_s'],weights=resp[:,u],minlength=S)+5*base
                    self.initial[u]=initial/initial.sum()
            self.behavior=fixed_behavior(data,resp,self.observable_epsilon)
            for j,spec in enumerate(self.specs):
                self.tables[j]=self.candidates(j,spec['parents'],spec['action_mask'],data,data,soft,soft,[spec['pool']])[2]
            score=float(self.posterior(data)[1].mean());self.observable_trace.append(dict(step=step,observed_training_ll=score))
            if score>best+1e-6:best=score;saved=copy.deepcopy((self.prior,self.initial,self.behavior,self.tables))
        self.prior,self.initial,self.behavior,self.tables=saved;self.val_mean=best
        return self
