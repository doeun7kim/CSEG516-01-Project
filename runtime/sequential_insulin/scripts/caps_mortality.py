# Project adaptation. Sources: README.md#baselines-and-external-code.
"""CAPS switching with a mortality-oriented policy library."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,time,joblib
import numpy as np
import pandas as pd
from experiment_utils import ROOT,write_json,stamp,digest
from sparse_model_cases import case
from sparse_planning import SparseModels,BatchEvaluator
from model_ensemble import sepsis_models
from constrained_baselines import switching
from uc_belief import BeliefPlanner

def run(index,count):
    c=case(index,count);source=ROOT/'results/anchor7/mortality_development'/c['profile']/c['suffix']/'sparse'
    out=ROOT/'results/anchor7/caps_mortality'/c['profile']/c['suffix']
    if (out/'completed.json').exists():return
    assert (source/'completed.json').exists();out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    world=joblib.load(source/'world.joblib');world.make_kernels();planner=BeliefPlanner(world,81)
    models=SparseModels(sepsis_models(planner,c['nominal']))
    policies=dict(np.load(source/'policies.npz'))
    policies={k:v for k,v in policies.items() if not k.startswith('constant_') and not k.endswith('_nominal')}
    # A zero budget invokes the published fallback: choose the lowest-cost head.
    output=switching(models,policies,dict(zero=0.))
    np.savez_compressed(out/'policies.npz',**output)
    write_json(out/'frozen_before_evaluation.json',stamp(source_sha256=digest(__file__),
        native_paper_reproduction=False,adaptation='CAPS fitted-critic finite-action switching on the same sparse-world library',
        true_evaluation_done=False,policy_sha256=digest(out/'policies.npz')))
    values=BatchEvaluator(c['env'],planner).evaluate(output)
    pd.DataFrame([dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],method=k,**v) for k,v in values.items()]).to_csv(out/'metrics.csv',index=False)
    write_json(out/'completed.json',stamp(seconds=time.monotonic()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--count',type=int,default=3);a=p.parse_args()
    run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']),a.count)
