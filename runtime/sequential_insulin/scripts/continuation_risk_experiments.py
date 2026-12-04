"""Fixed continuation-partition comparison after the event-head archive closes."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,json,time,joblib,shutil
import numpy as np
import pandas as pd
from experiment_utils import ROOT,stamp,digest,write_json
from ensemble_case_data import spec
from event_calibration_experiments import require_previous as require_anchor14
from latent_refinement_experiments import observed
from continuation_risk_model import choose_and_refit
from uc_latent import split_episodes

CONFIGS=['risk_h10','risk_h1','random3']


def require_previous():
    sources=require_anchor14();old_sources=sources.copy();report=ROOT/'reports/anchor14'
    audit=json.loads((report/'final_integrity_audit.json').read_text());assert audit['all_passed']
    manifest_path=report/'report_manifest.json';assert digest(manifest_path)==audit['report_manifest_sha256']
    manifest=json.loads(manifest_path.read_text())
    for name,sha in manifest['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha,name
    for name,sha in manifest['reports'].items():assert digest(report/name)==sha,name
    bundle=json.loads((report/'final_bundle_audit.json').read_text());assert bundle['all_passed']
    for name,sha in bundle['artifacts'].items():assert digest(report/name)==sha,name
    checks=json.loads((ROOT/'reports/anchor15/implementation_checks.json').read_text())
    assert checks['all_passed'] and checks['core_sha256']==digest(ROOT/'scripts/continuation_risk_model.py')
    assert checks['parent_core_sha256']==digest(ROOT/'scripts/terminal_event_model.py')
    sources.update({name:digest(ROOT/'scripts'/name) for name in ['continuation_risk_model.py','continuation_risk_experiments.py','reference_policy_fallback.py']})
    return sources,old_sources


def folder(c):
    return ROOT/'results/anchor15'/c['profile']/c['suffix']


def run(index,count):
    sources,old_sources=require_previous();case,variant=divmod(index,len(CONFIGS));c=spec(case,count);kind=CONFIGS[variant]
    out=folder(c)/kind
    if (out/'completed.json').exists():
        done=json.loads((out/'completed.json').read_text())
        assert done['model_sources']==sources and digest(out/'metrics.csv')==done['metrics_sha256'];return
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    base_path=ROOT/'results/anchor14'/c['profile']/c['suffix']/'training_base'
    base_meta=json.loads((base_path/'completed.json').read_text())
    assert base_meta['model_sources']==old_sources and digest(base_path/'world.joblib')==base_meta['world_sha256']
    full_path=ROOT/'results/anchor12'/c['profile']/c['suffix']/'restricted_refit/world.joblib'
    assert digest(full_path)==base_meta['full_base_sha256']
    data,data_hash=observed(c);assert data_hash==base_meta['observed_data_sha256']
    world,fitting=choose_and_refit(joblib.load(base_path/'world.joblib'),joblib.load(full_path),
        split_episodes(data,0,16000),split_episodes(data,16000,20000),data,kind)
    joblib.dump(world,out/'world.joblib',compress=3)
    print('RISK_PARTITION_MODEL_FIT',c,kind,fitting['selected_ridge'],fitting['selected_validation_ll']-fitting['baseline_validation_ll'],time.monotonic()-start,flush=True)
    from belief_memory import CausalMemoryPlanner
    from fitted_model_evaluation import FittedLatentEvaluator
    from policy_construction import construct
    from sparse_planning import SparseModels
    from model_ensemble import sepsis_models
    from controller_routing import RoutedController
    world.make_kernels()
    phase='anchor4_confirm' if c['profile']=='main' else 'anchor4_external'
    nominal_path=ROOT/'results/three_tabular'/phase/c['suffix']/'nominal.joblib'
    identity=None;bundle=None
    if not np.any(world.theta):
        from reference_policy_fallback import baseline_bundle
        bundle=baseline_bundle(c,world);identity=bundle['info']
        actions=bundle['actions'];policies=bundle['policies'];construction=bundle['construction']
        fitted=bundle['fitted'];trace=bundle['routing_trace']
    else:
        planner=CausalMemoryPlanner(world,'uniform',81)
        nominal=joblib.load(nominal_path)['matrix'];models=SparseModels(sepsis_models(planner,nominal))
        evaluator=FittedLatentEvaluator(world,planner)
        actions={};policies={};construction={};fitted={};trace={}
        for label,method in [('belief','c0_belief'),('action_sweep3','c0_belief_sweep3')]:
            actions[label],construction[label]=construct(planner,models,evaluator,method)
            policies[label]=RoutedController(planner,actions[label]);fitted[label]=policies[label].forward()
        current=policies['action_sweep3']
        for iteration in range(1,4):
            current,detail=current.improve();trace[str(iteration)]=detail
            if iteration in [1,3]:
                label=f'routing_sweep{iteration}';policies[label]=current;fitted[label]=detail['after']
    np.savez_compressed(out/'actions.npz',**actions)
    hashes={}
    for name in ['routing_sweep1','routing_sweep3']:
        if identity is None:joblib.dump(policies[name],out/f'{name}.joblib',compress=3)
        else:shutil.copy2(bundle['reference_path']/f'{name}.joblib',out/f'{name}.joblib')
        hashes[name]=digest(out/f'{name}.joblib')
    write_json(out/'frozen_before_evaluation.json',stamp(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],
        config=kind,development_only=True,true_evaluation_done=False,model_sources=sources,fitting=fitting,
        construction=construction,routing_trace=trace,fitted=fitted,world_sha256=digest(out/'world.joblib'),
        actions_sha256=digest(out/'actions.npz'),controller_hashes=hashes,observed_data_sha256=data_hash,
        training_base_sha256=base_meta['world_sha256'],full_base_sha256=base_meta['full_base_sha256'],
        nominal_sha256=digest(nominal_path),memory_nodes=81,primary_policy='routing_sweep3',
        head_parameter_count=int(world.theta.size),planning_approximation=world.planning_approximation,
        partition_information=world.partition_information,zero_head_identity_fallback=identity,source_sha256=digest(__file__)))
    # First access to the true evaluator follows the frozen model and actor.
    from three_common import environment
    from sepsis_core import SepsisEnvironment
    env=environment(c['rho']) if c['profile']=='main' else SepsisEnvironment(
        ROOT/'results/anchor4/external'/c['suffix']/'environment_oxygen_glucose.npz')
    rows=[dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,method=name,
        **policy.forward(env.kernels,env.pu,env.initial)) for name,policy in policies.items()]
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    write_json(out/'completed.json',stamp(development_only=True,model_sources=sources,seconds=time.monotonic()-start,
        rows=len(rows),metrics_sha256=digest(out/'metrics.csv'),freeze_sha256=digest(out/'frozen_before_evaluation.json')))
    print('RISK_PARTITION_COMPLETE',c,kind,time.monotonic()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--count',type=int,default=5);a=p.parse_args()
    run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']),a.count)
