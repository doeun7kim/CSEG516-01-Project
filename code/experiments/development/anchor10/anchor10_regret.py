"""Finite-portfolio robust baseline-regret control, inspired by Petrik et al.

This is a restricted exact LP, not a reproduction of their full MDP algorithm.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import numpy as np
from scipy.optimize import linprog


def maximin_gate(gain,mass):
    weighted=gain*mass;states=weighted.shape[1]
    scale=max(float(abs(weighted).max()),1e-15);w=weighted/scale
    objective=np.zeros(states+1);objective[-1]=-1
    fit=linprog(objective,A_ub=np.column_stack([-w,np.ones(len(w))]),b_ub=np.zeros(len(w)),
        bounds=[(0,1)]*states+[(None,None)],method='highs',
        options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    assert fit.success,fit.message
    target=max(0.,float(fit.x[-1])-1e-9)
    # Resolve maximin ties using average benefit without changing its optimum
    # beyond 1e-9 in scaled LP units. This rule uses supplied worlds only.
    second=linprog(-w.mean(0),A_ub=-w,b_ub=np.full(len(w),-target),bounds=(0,1),method='highs',
        options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    gate=np.clip(second.x if second.success else fit.x[:-1],0,1)
    benefit=weighted@gate
    if benefit.min() < -1e-10:gate=np.zeros(states);benefit[:]=0
    assert benefit.min()>=-1e-10
    return gate,dict(component_gains=benefit.tolist(),min_gain=float(benefit.min()),
        mean_gain=float(benefit.mean()),maximin_solver_target=float(fit.x[-1]*scale),
        second_stage_success=bool(second.success),scaled_tie_tolerance=1e-9,
        attribution='Finite fixed-expert adaptation of robust baseline regret, Petrik et al. NeurIPS 2016; no full-MDP reproduction or true-world coverage claim')
