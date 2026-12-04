# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Fit the configured CAPS control using observed records."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,json,time,joblib
import numpy as np
from scipy import sparse
from experiment_utils import ROOT,write_json,stamp,digest
from mortality_study_cases import fresh_case
from reference_study_cases import require_freeze
from uc_belief import BeliefPlanner
from model_ensemble import sepsis_models
from sparse_planning import SparseModels
from fitted_model_evaluation import FittedLatentEvaluator
from mortality_planning import library
from constrained_baselines import switching
from sepsis_core import S,A

def run(index):
    require_freeze();c=fresh_case(index);out=c['root']/'mortality_caps'
    if (out/'completed.json').exists():return
    start=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    source=c['root']/'mortality_components/refit_graph.joblib';world=joblib.load(source);world.make_kernels()
    base=c['root']/'backbone';meta=json.loads((base/'frozen.json').read_text());worlds=joblib.load(base/'worlds.joblib')
    no_uc=worlds[meta['best_no_latent']];no_uc.make_kernels()
    nominal=sparse.vstack(no_uc.kernels[0]).tocsr()[np.tile(np.arange(A),S)*S+np.repeat(np.arange(S),A)]
    del no_uc,worlds
    planner=BeliefPlanner(world,81);models=SparseModels(sepsis_models(planner,nominal))
    evaluator=FittedLatentEvaluator(world,planner);policies,_=library(planner,models,evaluator)
    caps=switching(models,policies,dict(zero=0.))['CAPS_zero']
    np.savez_compressed(out/'policies.npz',CAPS_mortality=caps,**policies)
    write_json(out/'completed.json',stamp(seconds=time.monotonic()-start,source_sha256=digest(__file__),
        world_sha256=digest(source),policy_sha256=digest(out/'policies.npz'),true_evaluation_done=False,
        designation='Prespecified original sparse refit model, same 4-credit mortality library and zero-budget CAPS rule'))
    print('CAPS_MORTALITY_CONTROL_FITTED',c['profile'],c['rho'],c['seed'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);a=p.parse_args()
    run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']))
