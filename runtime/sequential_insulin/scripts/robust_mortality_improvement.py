"""Joint-occupancy anchored improvement across persistent latent and nominal worlds."""
import os
import argparse,copy,time
import joblib
import numpy as np
import pandas as pd
from policy_improvement import occupancies_with_metrics
from fitted_model_evaluation import FittedLatentEvaluator
from sparse_model_cases import case
from sparse_planning import SparseModels,BatchEvaluator
from model_ensemble import sepsis_models
from uc_belief import BeliefPlanner
from sepsis_core import S,A
from experiment_utils import ROOT,write_json,stamp,digest


def nominal_evaluator(base,models):
    out=copy.copy(base);out.initial=models.initial.ravel()[None].copy()
    out.matrices=[[p.T.tocsr() for p in models.matrices[1]]]
    return out


def sweep(evaluators,reference,credit=0.,margin=0.):
    forward=[occupancies_with_metrics(ev,reference) for ev in evaluators]
    occup=[row[0] for row in forward]
    kernels=[[[p.T.tocsr() for p in ps] for ps in ev.matrices] for ev in evaluators]
    values=[np.zeros((len(ks),ev.bins*S,2)) for ks,ev in zip(kernels,evaluators)]
    policy=reference.copy()
    for t in range(len(reference)-1,-1,-1):
        expected=[];allq=[];masses=[]
        for m,ev in enumerate(evaluators):
            q=np.stack([np.stack([p.dot(ev.immediate.T+values[m][u]) for p in ps],1)
                        for u,ps in enumerate(kernels[m])])
            q[:,ev.terminal]=0.;mu=occup[m][t];mass=mu.sum(0);masses.append(mass)
            cond=np.divide(mu,mass[None],out=np.zeros_like(mu),where=mass[None]>0)
            expected.append(np.einsum('un,unak->nak',cond,q));allq.append(q)
        expected=np.stack(expected);old=reference[t].ravel()
        objective=credit*expected[...,0]-(1-credit)*expected[...,1]
        advantage=objective-objective[:,np.arange(len(old)),old,None]
        score=advantage.min(0);secondary=advantage.mean(0)
        allowed=score>=margin
        allowed[np.arange(len(old)),old]=True
        score=np.where(allowed,score,-np.inf)
        ties=score==score.max(-1,keepdims=True)
        second=np.where(ties,secondary,-np.inf);action=second.argmax(-1)
        oldties=ties[np.arange(len(old)),old] & (second[np.arange(len(old)),old]==second.max(-1))
        action=np.where(oldties|(np.stack(masses).sum(0)==0),old,action)
        policy[t]=action.reshape(evaluators[0].bins,S)
        values=[np.take_along_axis(q,action[None,:,None,None],2)[:,:,0] for q in allq]
    diagnostics=[]
    for m,ev in enumerate(evaluators):
        after=np.sum(ev.initial[...,None]*values[m],axis=(0,1));before=forward[m][1]
        r=float(after[0]-before[0]);d=float(after[1]-before[1]);gain=credit*r-(1-credit)*d
        assert gain>=-1e-10,gain
        diagnostics.append(dict(reward_change=r,death_change=d,objective_change=gain))
    return policy,dict(changed_fraction=float((policy!=reference).mean()),models=diagnostics,
        guarantee='Each supplied fitted persistent/nominal initial distribution only',credit=credit,margin=margin)


def run(index,count,lean=False):
    c=case(index,count);source=ROOT/'results/anchor7/mortality_development'/c['profile']/c['suffix']/'sparse'
    out=ROOT/'results/anchor7/mortality_robust'/c['profile']/c['suffix']
    if (out/'completed.json').exists():return
    assert (source/'completed.json').exists();out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    world=joblib.load(source/'world.joblib');world.make_kernels();planner=BeliefPlanner(world,81)
    models=SparseModels(sepsis_models(planner,c['nominal']));latent=FittedLatentEvaluator(world,planner)
    evaluators=[latent,nominal_evaluator(latent,models)]
    library=dict(np.load(source/'policies.npz'));policies={};details={}
    for credit in ([0.] if lean else [0.,.03]):
        for base in (['anchor'] if lean else ['qmdp','anchor','belief']):
            current=library[f'c{credit:g}_{base}']
            for n in range(1,4):
                current,info=sweep(evaluators,current,credit)
                name=f'c{credit:g}_{base}_robust{n}';details[name]=info
                if n in [1,3]:policies[name]=current.copy()
    np.savez_compressed(out/'policies.npz',**policies)
    write_json(out/'frozen_before_evaluation.json',stamp(source_sha256=digest(__file__),diagnostics=details,lean=lean,
        true_evaluation_done=False,policy_sha256=digest(out/'policies.npz')))
    values=BatchEvaluator(c['env'],planner).evaluate(policies)
    rows=[dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],method=k,**v) for k,v in values.items()]
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    write_json(out/'completed.json',stamp(seconds=time.monotonic()-start,rows=len(rows)))
    print('ROBUST_MORTALITY_COMPLETE',c['profile'],c['rho'],c['seed'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--count',type=int,default=3)
    p.add_argument('--lean',action='store_true');a=p.parse_args()
    run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']),a.count,a.lean)
