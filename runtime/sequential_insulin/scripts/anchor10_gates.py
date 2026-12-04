"""Finite-world policy-contrast gates, selected before true evaluation.

No finite-sample coverage is claimed for the bootstrap world set. All gates
use the same two fixed 81-node experts and one persistent episode mode bit.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import numpy as np
from scipy.optimize import linprog


def contrast_lp(gain,mass):
    # gain[m,s] = D_model_m(base|s0=s)-D_model_m(candidate|s0=s).
    assert gain.shape==mass.shape and np.max(abs(mass.sum(1)-1))<1e-10
    weighted=gain*mass;objective=weighted.mean(0)
    row_scale=np.maximum(np.max(abs(weighted),axis=1),1e-15)
    obj_scale=max(float(abs(objective).max()),1e-15)
    fit=linprog(-objective/obj_scale,A_ub=-weighted/row_scale[:,None],
        b_ub=np.zeros(len(weighted)),bounds=(0.,1.),method='highs',
        options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    gate=np.zeros(gain.shape[1]) if not fit.success else np.clip(fit.x,0.,1.)
    benefits=weighted@gate
    fallback=bool(benefits.min() < -1e-10 or objective@gate < -1e-10)
    if fallback:gate[:]=0.;benefits[:]=0.
    assert benefits.min()>=-1e-10
    return gate,dict(success=bool(fit.success),message=str(fit.message),numerical_fallback=fallback,
        component_mortality_reductions=benefits.tolist(),mean_gain=float(objective@gate),
        fractional_states=int(((gate>1e-8)&(gate<1-1e-8)).sum()),
        guarantee='Non-worsening relative to base in each supplied world, within 1e-10 probability numerical tolerance. No true-world coverage guarantee.')


def gates_from_predictions(death,mass):
    # World zero is the original fitted world; later worlds are whole-episode
    # bootstrap refits. Expert order is fixed: [belief, routed].
    assert death.ndim==3 and death.shape[1]==2
    assert mass.shape==(death.shape[0],death.shape[2])
    gain=death[:,0]-death[:,1]
    w=mass/np.maximum(mass.sum(0,keepdims=True),1e-300)
    mean=(w*gain).sum(0);sd=np.sqrt((w*(gain-mean)**2).sum(0))
    tol=1e-12
    gates={'belief':np.zeros(gain.shape[1]),'routed':np.ones(gain.shape[1]),
        'uniform_policy_mix':np.full(gain.shape[1],.5),
        'point_gate':(gain[0]>tol).astype(float),
        'ensemble_mean_gate':(mean>tol).astype(float),
        'mean_minus_sd_gate':(mean-sd>tol).astype(float)}
    for b in [2,4,8]:
        if len(gain)>=b+1:gates[f'min_gate_b{b}']=(gain[:b+1].min(0)>tol).astype(float)
    global_gains=(gain*mass).sum(1)
    gates['global_min_gate']=np.full(gain.shape[1],float(global_gains.min()>tol))
    gates['robust_contrast_lp'],info=contrast_lp(gain,mass)
    predictions={name:(mass*(death[:,0]*(1-g[None])+death[:,1]*g[None])).sum(1)
                 for name,g in gates.items()}
    base=predictions['belief']
    for name in ['robust_contrast_lp','min_gate_b8','global_min_gate']:
        if name in predictions:assert np.max(predictions[name]-base)<1e-10
    return gates,dict(lp=info,component_deaths={k:v.tolist() for k,v in predictions.items()},
                     component_gains_of_unconditional_candidate=global_gains.tolist())
