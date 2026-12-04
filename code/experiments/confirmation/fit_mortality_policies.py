"""Fit mortality main, matched controls and mechanisms without true evaluation."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,copy,json,re,time,joblib
import numpy as np
from scipy import sparse
from experiment_utils import ROOT,write_json,stamp,digest
from mortality_study_cases import fresh_case,require_freeze
from sparse_model_fitting import fit_graph,plan_graph
from sparse_planning import SparseModels
from model_ensemble import sepsis_models
from policy_construction import construct
from patient_model import WorldFactory
from belief_memory import CausalMemoryPlanner
from fitted_model_evaluation import FittedLatentEvaluator
from mortality_baselines import CostEmpirical,kl_policy,latent_kl
from mortality_planning import library
from constrained_baselines import switching
from uc_latent import split_episodes,penalized_cql_policy
from uc_blocks import fit_initialized
from uc_belief import BeliefPlanner
from sepsis_core import S,A


def save_group(folder,world,policies,bins,metadata):
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'policies.npz',**policies)
    stored=copy.copy(world)
    if hasattr(stored,'kernels'):del stored.kernels
    joblib.dump(stored,folder/'world.joblib',compress=3)
    write_json(folder/'frozen.json',stamp(bins=bins,policy_sha256=digest(folder/'policies.npz'),
        world_sha256=digest(folder/'world.joblib'),true_evaluation_done=False,**metadata))


def run(index):
    freeze=require_freeze();c=fresh_case(index);out=c['root']/'mortality_policies'
    if (out/'fit_completed.json').exists():return
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    base=c['root']/'backbone';assert (base/'fit_completed.json').exists()
    metadata=json.loads((base/'frozen.json').read_text());worlds=joblib.load(base/'worlds.joblib')
    source=worlds[metadata['best_latent']];source.make_kernels()
    no_uc=worlds[metadata['best_no_latent']];no_uc.make_kernels()
    nominal=sparse.vstack(no_uc.kernels[0]).tocsr()[np.tile(np.arange(A),S)*S+np.repeat(np.arange(S),A)]
    del worlds,no_uc
    train=split_episodes(c['data'],0,16000);validation=split_episodes(c['data'],16000,20000)
    cache=c['root']/'mortality_components'
    cache_meta=json.loads((cache/'completed.json').read_text())
    assert cache_meta['design_sha256']==digest(ROOT/'reports/anchor7/confirmation_design.json')
    for name,sha in cache_meta['files'].items():assert digest(cache/name)==sha
    original=joblib.load(cache/'original_graph.joblib')
    oldplanner,oldpolicies,_=plan_graph(original,nominal)
    save_group(out/'previous_main',original,dict(previous_main=oldpolicies['main']),41,{})
    del oldplanner,oldpolicies
    refit=joblib.load(cache/'refit_graph.joblib')
    factory=WorldFactory(original,refit,c['data'],nominal)
    world,fit_info=factory.get(freeze['world_configuration']);world.make_kernels()
    planner=CausalMemoryPlanner(world,freeze['memory_kind'],81);models=SparseModels(sepsis_models(planner,nominal))
    evaluator=FittedLatentEvaluator(world,planner)
    shared_library,shared_info=library(planner,models,evaluator,credits=(.1,.03,.01,0.),sweeps=3)
    policies={'CAPS_mortality_shared_world':switching(models,shared_library,{'zero':0.})['CAPS_zero']}
    diagnostics={}
    policy_specs={'main':freeze['main_configuration'],**freeze['graph_ablations']}
    for name,spec in policy_specs.items():
        if spec in shared_library:
            policies[name]=shared_library[spec];diagnostics[name]=shared_info.get(spec,{'reused_library_policy':spec})
        else:policies[name],diagnostics[name]=construct(planner,models,evaluator,spec)
    del shared_library,shared_info
    groups=['main','previous_main']
    configuration=freeze['mortality_baselines'][f"{c['profile']}:{c['rho']:g}"]
    save_group(out/'main',world,policies,81,dict(diagnostics=diagnostics,fit=fit_info,memory_kind=freeze['memory_kind']))
    del evaluator,models,planner
    planner=CausalMemoryPlanner(world,freeze['memory_kind'],41);models=SparseModels(sepsis_models(planner,nominal))
    evaluator=FittedLatentEvaluator(world,planner)
    policy,info=construct(planner,models,evaluator,freeze['main_configuration'])
    save_group(out/'grid41',world,dict(ablation_grid41=policy),41,dict(diagnostics=info,memory_kind=freeze['memory_kind']))
    groups.append('grid41');del evaluator,models,planner,world
    caps_folder=c['root']/'mortality_caps';caps_meta=json.loads((caps_folder/'completed.json').read_text())
    assert caps_meta['world_sha256']==digest(cache/'refit_graph.joblib')
    assert caps_meta['policy_sha256']==digest(caps_folder/'policies.npz')
    caps_library=dict(np.load(caps_folder/'policies.npz'))
    constant=int(configuration['best_constant'].split('_')[-1])
    original_policies=dict(CAPS_mortality=caps_library['CAPS_mortality'],best_constant=np.full((20,81,S),constant,dtype=np.int8))
    for name,spec in freeze['world_ablations'].items():
        if not spec and freeze['memory_kind']=='uniform' and freeze['main_configuration'] in caps_library:
            original_policies[name]=caps_library[freeze['main_configuration']];continue
        world,fit_info=factory.get(spec);world.make_kernels()
        planner=CausalMemoryPlanner(world,freeze['memory_kind'],81);models=SparseModels(sepsis_models(planner,nominal))
        evaluator=FittedLatentEvaluator(world,planner)
        pi,info=construct(planner,models,evaluator,freeze['main_configuration'])
        save_group(out/name,world,{name:pi},81,dict(diagnostics=info,fit=fit_info,memory_kind=freeze['memory_kind']))
        groups.append(name);del evaluator,models,planner,world
    save_group(out/'original_controls',refit,original_policies,81,dict(memory_kind='uniform'))
    groups.append('original_controls');del factory,original,refit,caps_library
    # Same all-data refitting as the proposed sparse model, without sparse parent selection.
    full=joblib.load(cache/'refit_full_parent.joblib');full.make_kernels()
    planner=BeliefPlanner(full,81);models=SparseModels(sepsis_models(planner,nominal))
    evaluator=FittedLatentEvaluator(full,planner)
    full_policies={};full_info={}
    for name,spec in [('mortality_full_parent',configuration['full_parent']),('ablation_full_parent_operator',freeze['main_configuration'])]:
        full_policies[name],full_info[name]=construct(planner,models,evaluator,spec)
    save_group(out/'full_parent',full,full_policies,81,dict(diagnostics=full_info))
    groups.append('full_parent')
    del evaluator,models,planner,full
    tabular={}
    for name in ['mortality_empirical_RFQI','mortality_backbone_RFQI','mortality_empirical_CQL','mortality_backbone_CQL','mortality_KL_DRO']:
        chosen=configuration[name]
        if name=='mortality_KL_DRO':
            m=re.fullmatch(r'KL_DRO_c([0-9.]+)_r([0-9.]+)',chosen)
            tabular[name]=kl_policy(nominal,float(m[1]),float(m[2]));continue
        m=re.fullmatch(r'(empirical|backbone)_(RFQI|CQL)_c([0-9.]+)_[ga]([0-9.]+)',chosen)
        assert m,chosen
        emp=CostEmpirical(c['data'],float(m[3]),nominal if m[1]=='backbone' else None)
        tabular[name]=emp.fit_policy(20,float(m[4]))[0][:,0] if m[2]=='RFQI' else penalized_cql_policy(emp,20,float(m[4]))
    np.savez_compressed(out/'tabular.npz',**tabular)
    chosen=configuration['mortality_latent_KL'];m=re.fullmatch(r'latent_KL_c([0-9.]+)_r([0-9.]+)',chosen)
    planner=BeliefPlanner(source,41)
    policy=latent_kl(source,planner,float(m[1]),float(m[2]))
    save_group(out/'latent_KL',source,dict(mortality_latent_KL=policy),41,{})
    groups.append('latent_KL')
    write_json(out/'fit_completed.json',stamp(seconds=time.monotonic()-start,source_sha256=digest(__file__),
        freeze_sha256=digest(ROOT/'reports/anchor7/final_model_freeze.json'),tabular_sha256=digest(out/'tabular.npz'),
        true_evaluation_done=False,groups=groups))
    print('MORTALITY_POLICIES_FROZEN',c['profile'],c['rho'],c['seed'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);a=p.parse_args()
    run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']))
