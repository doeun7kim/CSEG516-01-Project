"""Occupancy-aware backward policy sweeps for a fixed finite-memory controller.

Hidden U is used inside the FITTED model only; output actions depend on (t,b,s).
For each backward coordinate update, the earlier prefix remains unchanged, so
its joint occupancy is exact even though a rounded belief is not sufficient.
"""
import os
import numpy as np
from sepsis_core import A, S, REWARD, TERMINAL


def occupancies(evaluator, policy):
    d=evaluator.initial.copy(); result=[d]
    for table in policy:
        actions=table.ravel(); nxt=np.zeros_like(d)
        for u,matrices in enumerate(evaluator.matrices):
            for a,p in enumerate(matrices): nxt[u]+=p.dot(d[u]*(actions==a))
        nxt[:,evaluator.terminal]=0.;d=nxt;result.append(d)
    return np.stack(result)


def occupancies_with_metrics(evaluator,policy):
    """Reuse the forward pass for both occupancies and terminal metrics."""
    d=evaluator.initial.copy();result=[d];total=np.zeros(2)
    for table in policy:
        actions=table.ravel();nxt=np.zeros_like(d)
        for u,matrices in enumerate(evaluator.matrices):
            for a,p in enumerate(matrices):nxt[u]+=p.dot(d[u]*(actions==a))
        total+=evaluator.immediate@nxt.sum(0)
        nxt[:,evaluator.terminal]=0.;d=nxt;result.append(d)
    return np.stack(result),total


def backward_sweep(evaluator, reference, death_weight=1., joint=False):
    occupancy=occupancies(evaluator,reference)
    kernels=[[p.T.tocsr() for p in ps] for ps in evaluator.matrices]
    immediate=evaluator.immediate.T
    value=np.zeros((len(kernels),evaluator.bins*S,2))
    policy=reference.copy(); minima=[]; maxcost=[]
    for t in range(len(reference)-1,-1,-1):
        q=np.stack([np.stack([p.dot(immediate+value[u]) for p in ps],1) for u,ps in enumerate(kernels)])
        q[:,evaluator.terminal]=0.
        mu=occupancy[t]; mass=mu.sum(0)
        conditional=np.divide(mu,mass[None],out=np.zeros_like(mu),where=mass[None]>0)
        expected=np.einsum('un,unak->nak',conditional,q)
        before=expected[np.arange(len(mass)),reference[t].ravel()]
        advantage=expected-before[:,None]
        if joint:
            allowed=(advantage[...,0]>=-1e-13)&(advantage[...,1]<=1e-13)
            score=np.where(allowed,advantage[...,0],-np.inf)
        else:
            score=advantage[...,0]-(death_weight-1.)*advantage[...,1]
        score+=1e-12*(np.arange(A)==reference[t].ravel()[:,None])
        actions=score.argmax(-1)
        # Retain the reference action in zero-occupancy cells.
        actions=np.where(mass>0,actions,reference[t].ravel())
        policy[t]=actions.reshape(evaluator.bins,S)
        value=np.take_along_axis(q,actions[None,:,None,None],2)[:,:,0]
        chosen=advantage[np.arange(len(mass)),actions]
        minima.append(float((mass*chosen[:,0]).sum()))
        maxcost.append(float((mass*chosen[:,1]).sum()))
    metrics=evaluator.evaluate(dict(before=reference,after=policy))
    reward_change=metrics['after']['reward']-metrics['before']['reward']
    cost_change=metrics['after']['death']-metrics['before']['death']
    scalar_change=reward_change-(death_weight-1.)*cost_change
    if joint:
        assert reward_change>=-1e-9,reward_change
        assert cost_change<=1e-9,cost_change
    else:
        assert scalar_change>=-1e-9,scalar_change
    return policy,dict(fitted_reward_change=reward_change,fitted_death_change=cost_change,
        fitted_scalarized_change=scalar_change,changed_fraction=float((reference!=policy).mean()),
        stage_gains=minima,stage_cost_changes=maxcost,
        guarantee='Initial-distribution monotonicity in supplied persistent fitted world; not statewise or true-environment safety')
