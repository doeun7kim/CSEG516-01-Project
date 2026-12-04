# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Stronger constrained controls on the SAME absolute observed-data budget.

CAPS switching is a finite-action fitted-critic adaptation of AAAI 2025, not its
original continuous-action IQL training implementation. The full-parent control
uses the original learned latent backbone with exactly the new policy library.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,copy,json,time
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from experiment_utils import ROOT,stamp,write_json,digest
from sparse_model_cases import case
from sparse_planning import SparseModels,BatchEvaluator
from model_ensemble import sepsis_models
from planning_controls import optimal
from policy_distillation import relative_improvement
from risk_planning import qmdp,weighted_models,death_models
from fitted_model_evaluation import FittedLatentEvaluator
from uc_belief import BeliefPlanner
from uc_blocks import fit_initialized


def absolute_mixture(metrics,budget):
    names=list(metrics);r=np.array([metrics[n]['reward'] for n in names]);d=np.array([metrics[n]['death'] for n in names])
    result=linprog(-r,A_ub=d[None],b_ub=[budget],A_eq=np.ones((1,len(names))),b_eq=[1.],
                   bounds=[(0.,1.)]*len(names),method='highs')
    if not result.success:return None,dict(feasible=False,message=result.message,budget=budget)
    weights=np.maximum(result.x,0.);weights/=weights.sum()
    assert weights@d<=budget+1e-8
    return dict(zip(names,weights)),dict(feasible=True,budget=budget,fitted_reward=float(weights@r),
        fitted_death=float(weights@d),active=[dict(name=n,weight=float(w)) for n,w in zip(names,weights) if w>1e-10])


def switching(models,policies,budgets):
    """Original CAPS selection rule: max reward among cost-feasible heads.

    Here each head is a frozen finite-action policy, with fitted model values.
    Terminal-only costs mean the remaining episode budget is constant while
    alive. gamma=1 is the continuous limit of the official discount adjustment.
    """
    costs=death_models(models);names=list(policies)
    vrs=[];vds=[]
    for name in names:
        vr,_=models.reference(policies[name],with_q=False)
        vd,_=costs.reference(policies[name],with_q=False)
        vrs.append(vr[:-1,0]);vds.append(vd[:-1,0])
    r=np.stack(vrs,-1);d=np.stack(vds,-1);acts=np.stack([policies[n] for n in names],-1)
    output={}
    for name,budget in budgets.items():
        feasible=d<budget
        chosen=np.where(feasible,r,-np.inf).argmax(-1)
        chosen=np.where(feasible.any(-1),chosen,d.argmin(-1))
        output['CAPS_'+name]=np.take_along_axis(acts,chosen[...,None],-1)[...,0].astype(np.int8)
    return output


def run(index,count,kind):
    c=case(index,count);source=ROOT/'results/anchor7/budget_probe'/c['profile']/c['suffix']/'refit'
    exactsource=ROOT/'results/anchor7/exact_budget'/c['profile']/c['suffix']/'refit'
    out=ROOT/'results/anchor7/constrained_baselines'/c['profile']/c['suffix']/kind
    if (out/'completed.json').exists():return
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    common=json.loads((exactsource/'fitted_metrics.json').read_text())['w1_anchor']['death'][0]
    budgets={f'd{eta:g}':(1-eta)*common for eta in [.02,.04,.05,.06,.08,.1]}
    if kind=='caps_graph':
        world=joblib.load(source/'world.joblib');world.make_kernels();planner=BeliefPlanner(world,81)
        models=SparseModels(sepsis_models(planner,c['nominal']))
        # Give this switching control exactly the same candidate library.
        library=dict(np.load(source/'policies.npz'))
        policies=switching(models,library,budgets);info={};mixtures={}
    else:
        world=copy.deepcopy(c['world'])
        if hasattr(world,'kernels'):del world.kernels
        # 30 EM updates using all 20k observed trajectories, matching refit usage.
        world=fit_initialized(world,c['data'],c['data'],world.posterior(c['data'])[0],max_iter=30)
        planner=BeliefPlanner(world,81);models=SparseModels(sepsis_models(planner,c['nominal']))
        policies={}
        for weight in [1.,1.1,1.25,1.5,1.75,2.,2.25,2.5,2.75,3.,5.,10.]:
            ref=qmdp(planner,weight);weighted=weighted_models(models,weight)
            policies[f'w{weight:g}_qmdp']=ref
            policies[f'w{weight:g}_anchor'],_=relative_improvement(weighted,ref)
            policies[f'w{weight:g}_belief']=optimal(weighted)
        fitted=FittedLatentEvaluator(world,planner).evaluate(policies)
        mixtures={};info={}
        for name,budget in budgets.items():
            w,detail=absolute_mixture(fitted,budget);info[name]=detail
            if w is not None:mixtures['full_parent_'+name]=w
        write_json(out/'fitted_metrics.json',fitted)
    np.savez_compressed(out/'policies.npz',**policies)
    write_json(out/'mixtures.json',mixtures)
    write_json(out/'frozen_before_evaluation.json',stamp(kind=kind,source_sha256=digest(__file__),
        common_absolute_budgets=budgets,diagnostics=info,policy_sha256=digest(out/'policies.npz'),
        limitation='CAPS fitted-critic finite-action adaptation; not native continuous DSRL reproduction',true_evaluation_done=False))
    values=BatchEvaluator(c['env'],planner).evaluate(policies)
    for name,w in mixtures.items():values[name]={metric:sum(w[p]*values[p][metric] for p in w) for metric in ['return','mortality','discharge']}
    rows=[dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],kind=kind,method=n,**v) for n,v in values.items()]
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    del world.kernels;joblib.dump(world,out/'world.joblib',compress=3)
    write_json(out/'completed.json',stamp(seconds=time.monotonic()-start,rows=len(rows)))
    print('CONSTRAINED_BASELINE_COMPLETE',c['profile'],c['rho'],c['seed'],kind,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--count',type=int,default=3)
    p.add_argument('--kind',choices=['caps_graph','full_parent'],required=True);a=p.parse_args()
    run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']),a.count,a.kind)
