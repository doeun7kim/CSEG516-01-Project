"""Control-weighted sparse transition selection under a fitted latent model.

Transition estimation uses observational counts; validation importance weights
target the fitted mortality policy's joint U/state/action occupancy. This does
not certify causal importance weights when the fitted latent model is wrong.
"""
import os
import numpy as np
from sparse_transition_model import GraphWorld
from policy_improvement import occupancies_with_metrics
from sepsis_core import S,A

class ControlWeightedWorld(GraphWorld):
    def candidates(self,j,parents,mask,train,val,wtrain,wval,pools):
        if 'control_weight' in val:wval=wval*val['control_weight']
        return super().candidates(j,parents,mask,train,val,wtrain,wval,pools)

def importance_weights(source,evaluator,policy,train,validation,cap=10.,floor=.1):
    occupancy,_=occupancies_with_metrics(evaluator,policy);target=np.zeros((2,S*A))
    state=np.tile(np.arange(S),evaluator.bins)
    for t,mass in enumerate(occupancy[:len(policy)]):
        code=state*A+policy[t].ravel()
        for u in range(2):target[u]+=np.bincount(code,weights=mass[u],minlength=S*A)
    resp=source.posterior(train)[0][train['episode']];code=train['s']*A+train['a']
    observed=np.stack([np.bincount(code,weights=resp[:,u],minlength=S*A) for u in range(2)])/len(train['initial_s'])
    ratio=np.divide(target,observed,out=np.full_like(target,cap),where=observed>1e-12)
    ratio=np.clip(ratio,floor,cap)
    selected=ratio[:,validation['s']*A+validation['a']].T
    assert np.isfinite(selected).all() and selected.min()>=floor and selected.max()<=cap
    return selected,dict(cap=cap,floor=floor,min_weight=float(selected.min()),max_weight=float(selected.max()),
        mean_weight=float(selected.mean()),target_occupancy=float(target.sum()),
        weighting='joint fitted latent U/state/action occupancy; behavior likelihood excluded at policy execution')
