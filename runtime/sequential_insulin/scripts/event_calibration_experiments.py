"""Fixed observed-data event-calibration pilot with an unchanged planning budget."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse, copy, json, time, joblib
import numpy as np
import pandas as pd
from experiment_utils import ROOT, stamp, digest, write_json
from ensemble_case_data import spec
from pooling_validation import require_archive
from latent_refinement_experiments import observed
from terminal_event_model import choose_and_refit
from uc_latent import split_episodes

CONFIGS=['intercept','shared_features','latent_features']


def require_previous():
    sources=require_archive()
    checks=json.loads((ROOT/'reports/anchor14/implementation_checks.json').read_text())
    assert checks['all_passed'] and checks['core_sha256']==digest(ROOT/'scripts/terminal_event_model.py')
    sources.update({name:digest(ROOT/'scripts'/name) for name in ['terminal_event_model.py','event_calibration_experiments.py']})
    return sources


def folder(c):
    return ROOT/'results/anchor14'/c['profile']/c['suffix']


def prepare(index,count):
    sources=require_previous();c=spec(index,count);out=folder(c)/'training_base'
    if (out/'completed.json').exists():
        previous=json.loads((out/'completed.json').read_text())
        assert previous['model_sources']==sources and digest(out/'world.joblib')==previous['world_sha256'];return
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    old=ROOT/'results/anchor12'/c['profile']/c['suffix']
    meta=json.loads((old/'calibration/completed.json').read_text())
    assert digest(old/'calibration/world.joblib')==meta['world_sha256']
    data,data_hash=observed(c);assert data_hash==meta['observed_data_sha256']
    world=joblib.load(old/'calibration/world.joblib')
    train=split_episodes(data,0,16000);validation=split_episodes(data,16000,20000)
    for i in range(2):world.restricted_refine(train,10,validation,f'round_{i}')
    score=float(world.posterior(validation)[1].mean())
    control=json.loads((old/'restricted_refit/frozen_before_evaluation.json').read_text())
    assert abs(score-control['fitting']['selected_validation_ll'])<1e-10
    assert digest(old/'restricted_refit/world.joblib')==control['world_sha256']
    joblib.dump(world,out/'world.joblib',compress=3)
    write_json(out/'completed.json',stamp(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],
        model_sources=sources,observed_data_sha256=data_hash,world_sha256=digest(out/'world.joblib'),
        calibration_sha256=meta['world_sha256'],full_base_sha256=control['world_sha256'],
        validation_score=score,matched_control_validation_error=abs(score-control['fitting']['selected_validation_ll']),
        true_simulator_access=False,seconds=time.monotonic()-start))
    print('EVENT_TRAINING_BASE_COMPLETE',c,time.monotonic()-start,flush=True)


def run(index,count):
    sources=require_previous();case,variant=divmod(index,len(CONFIGS));c=spec(case,count);kind=CONFIGS[variant]
    root=folder(c);out=root/kind
    if (out/'completed.json').exists():
        previous=json.loads((out/'completed.json').read_text())
        assert previous['model_sources']==sources and digest(out/'metrics.csv')==previous['metrics_sha256'];return
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    base_meta=json.loads((root/'training_base/completed.json').read_text());assert base_meta['model_sources']==sources
    assert digest(root/'training_base/world.joblib')==base_meta['world_sha256']
    full_path=ROOT/'results/anchor12'/c['profile']/c['suffix']/'restricted_refit/world.joblib'
    assert digest(full_path)==base_meta['full_base_sha256']
    data,data_hash=observed(c);assert data_hash==base_meta['observed_data_sha256']
    training_source=joblib.load(root/'training_base/world.joblib');full_source=joblib.load(full_path)
    world,fitting=choose_and_refit(training_source,full_source,
        split_episodes(data,0,16000),split_episodes(data,16000,20000),data,kind)
    joblib.dump(world,out/'world.joblib',compress=3)
    print('EVENT_MODEL_FIT',c,kind,fitting['selected_ridge'],fitting['selected_validation_ll']-fitting['baseline_validation_ll'],time.monotonic()-start,flush=True)
    from belief_memory import CausalMemoryPlanner
    from fitted_model_evaluation import FittedLatentEvaluator
    from policy_construction import construct
    from sparse_planning import SparseModels
    from model_ensemble import sepsis_models
    from controller_routing import RoutedController
    world.make_kernels();planner=CausalMemoryPlanner(world,'uniform',81)
    phase='anchor4_confirm' if c['profile']=='main' else 'anchor4_external'
    nominal_path=ROOT/'results/three_tabular'/phase/c['suffix']/'nominal.joblib'
    nominal=joblib.load(nominal_path)['matrix'];models=SparseModels(sepsis_models(planner,nominal))
    evaluator=FittedLatentEvaluator(world,planner)
    actions={};policies={};construction={};fitted={};routing_trace={}
    for label,method in [('belief','c0_belief'),('action_sweep3','c0_belief_sweep3')]:
        actions[label],construction[label]=construct(planner,models,evaluator,method)
        policies[label]=RoutedController(planner,actions[label]);fitted[label]=policies[label].forward()
    np.savez_compressed(out/'actions.npz',**actions)
    current=policies['action_sweep3']
    for iteration in range(1,4):
        current,detail=current.improve();routing_trace[str(iteration)]=detail
        if iteration in [1,3]:
            label=f'routing_sweep{iteration}';policies[label]=current;fitted[label]=detail['after']
    hashes={}
    for name in ['routing_sweep1','routing_sweep3']:
        joblib.dump(policies[name],out/f'{name}.joblib',compress=3);hashes[name]=digest(out/f'{name}.joblib')
    write_json(out/'frozen_before_evaluation.json',stamp(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],
        config=kind,development_only=True,true_evaluation_done=False,model_sources=sources,
        fitting=fitting,construction=construction,routing_trace=routing_trace,fitted=fitted,
        world_sha256=digest(out/'world.joblib'),actions_sha256=digest(out/'actions.npz'),controller_hashes=hashes,
        observed_data_sha256=data_hash,training_base_sha256=base_meta['world_sha256'],full_base_sha256=base_meta['full_base_sha256'],
        nominal_sha256=digest(nominal_path),memory_nodes=81,primary_policy='routing_sweep3',
        event_head_parameter_count=int(world.theta.size),planning_approximation=world.planning_approximation,
        source_sha256=digest(__file__)))
    # Privileged evaluator is imported only after the complete policy freeze.
    from three_common import environment
    from sepsis_core import SepsisEnvironment
    env=environment(c['rho']) if c['profile']=='main' else SepsisEnvironment(
        ROOT/'results/anchor4/external'/c['suffix']/'environment_oxygen_glucose.npz')
    rows=[dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,method=name,
        **policy.forward(env.kernels,env.pu,env.initial)) for name,policy in policies.items()]
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    write_json(out/'completed.json',stamp(development_only=True,model_sources=sources,seconds=time.monotonic()-start,
        rows=len(rows),metrics_sha256=digest(out/'metrics.csv'),freeze_sha256=digest(out/'frozen_before_evaluation.json')))
    print('EVENT_CALIBRATION_COMPLETE',c,kind,time.monotonic()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','run'],required=True)
    p.add_argument('--index',type=int);p.add_argument('--count',type=int,default=5);a=p.parse_args()
    index=a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    (prepare if a.stage=='prepare' else run)(index,a.count)
