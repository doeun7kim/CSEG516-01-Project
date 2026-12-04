"""Mortality-primary, observed-history finite-memory policy improvement.

credit=0 minimizes death probability; positive credit pays that amount for
discharge and -1 for death. This module never accepts a true environment.
"""
import os
import numpy as np
from sepsis_core import A, S, REWARD, TERMINAL
from risk_planning import with_reward
from policy_improvement import occupancies_with_metrics
from planning_controls import optimal
from policy_distillation import relative_improvement


def utility(credit):
    assert 0 <= credit <= 1
    return credit*(REWARD > 0)-(REWARD < 0).astype(float)


def qmdp(planner, credit=0., horizon=20):
    reward=utility(credit); value=np.zeros((planner.world.k,S)); output=[]
    assert planner.world.k == 2
    for _ in range(horizon):
        q=np.stack([np.stack([p.dot(reward+value[u]) for p in ps],-1)
                    for u,ps in enumerate(planner.world.kernels)])
        q[:,TERMINAL]=0.; value=q.max(-1)
        mixed=(1-planner.grid[:,None,None])*q[0]+planner.grid[:,None,None]*q[1]
        output.append(mixed.argmax(-1).astype(np.int8))
    return np.stack(output[::-1])


def sweep(evaluator, reference, credit=0.):
    """Backward coordinate ascent for credit*discharge-death in fitted world.

    Every changed coordinate has an unchanged policy prefix. The exact joint
    occupancy therefore supplies the correct latent conditional for that
    coordinate, despite quantized memory. Earlier changes use improved suffixes.
    """
    occupancy,before_metrics=occupancies_with_metrics(evaluator,reference)
    kernels=[[p.T.tocsr() for p in ps] for ps in evaluator.matrices]
    immediate=evaluator.immediate.T
    value=np.zeros((len(kernels),evaluator.bins*S,2)); policy=reference.copy()
    for t in range(len(reference)-1,-1,-1):
        q=np.stack([np.stack([p.dot(immediate+value[u]) for p in ps],1)
                    for u,ps in enumerate(kernels)])
        q[:,evaluator.terminal]=0.
        mu=occupancy[t]; mass=mu.sum(0)
        conditional=np.divide(mu,mass[None],out=np.zeros_like(mu),where=mass[None]>0)
        expected=np.einsum('un,unak->nak',conditional,q)
        score=credit*expected[...,0]-(1-credit)*expected[...,1]
        # Exact scalar ties prefer greater reward, then the existing action.
        tied=score==score.max(-1,keepdims=True)
        secondary=np.where(tied,expected[...,0],-np.inf)
        actions=secondary.argmax(-1);old=reference[t].ravel()
        old_tied=tied[np.arange(len(old)),old] & (secondary[np.arange(len(old)),old]==secondary.max(-1))
        actions=np.where(old_tied| (mass==0),old,actions)
        policy[t]=actions.reshape(evaluator.bins,S)
        value=np.take_along_axis(q,actions[None,:,None,None],2)[:,:,0]
    after_metrics=np.sum(evaluator.initial[...,None]*value,axis=(0,1))
    r=float(after_metrics[0]-before_metrics[0]);d=float(after_metrics[1]-before_metrics[1])
    gain=credit*r-(1-credit)*d
    assert gain>=-1e-10,gain
    return policy,dict(fitted_reward_change=r,fitted_death_change=d,
        fitted_objective_change=gain,credit=credit,changed_fraction=float((policy!=reference).mean()),
        guarantee='Initial-distribution monotonicity in supplied persistent fitted world only')


def library(planner,models,evaluator,credits=(.1,.03,.01,0.),sweeps=3):
    policies={};info={}
    for credit in credits:
        prefix=f'c{credit:g}';fitted=with_reward(models,utility(credit))
        ref=qmdp(planner,credit)
        initial=dict(qmdp=ref,anchor=relative_improvement(fitted,ref)[0],belief=optimal(fitted))
        for kind,policy in initial.items():
            name=f'{prefix}_{kind}';policies[name]=policy
            # Backward passes refine QMDP and belief-grid initializations.
            if kind=='anchor':continue
            current=policy
            for n in range(1,sweeps+1):
                current,detail=sweep(evaluator,current,credit)
                info[f'{name}_sweep{n}']=detail
                if n in [1,sweeps]:policies[f'{name}_sweep{n}']=current.copy()
        metrics=evaluator.evaluate({k:v for k,v in policies.items() if k.startswith(prefix+'_')})
        chosen=max(metrics,key=lambda k:(credit*metrics[k]['reward']-(1-credit)*metrics[k]['death'],metrics[k]['reward'],k))
        policies[prefix+'_selected']=policies[chosen]
        info[prefix+'_selected']=dict(chosen=chosen,fitted=metrics[chosen])
    return policies,info
