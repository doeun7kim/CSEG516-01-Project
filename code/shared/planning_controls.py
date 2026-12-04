"""Planning ablations after improving the transition model.

Convex mixtures are explicit fitted augmented MDPs. Their non-regression
guarantee does not imply that the true confounded process is in their hull.
"""
import os
import copy
import numpy as np
from sparse_planning import SparseModels


def mixture_models(base,weights):
    out=copy.copy(base);out.m=len(weights);out.edges=[]
    out.matrices=[[sum(w*p for w,p in zip(row,ps) if w) for ps in zip(*base.matrices)] for row in weights]
    out.immediate=[[sum(w*r for w,r in zip(row,rs) if w) for rs in zip(*base.immediate)] for row in weights]
    assert np.allclose(np.asarray(weights).sum(-1),1) and np.min(weights)>=0
    return out


def optimal(base,index=0,horizon=20):
    value=np.zeros((base.m,base.bins,base.states));policy=[]
    for t in range(horizon-1,-1,-1):
        q=base.q(value);action=q[index].argmax(-1)
        value=np.take_along_axis(q,action[None,...,None],-1)[...,0]
        policy.append(action.astype(np.int8))
    return np.stack(policy[::-1])
