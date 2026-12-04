"""Matched sequential-action improvement with frozen worlds and memory routes."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,json,time,joblib
import numpy as np
import pandas as pd
from experiment_utils import ROOT,stamp,write_json,digest
from ensemble_case_data import spec,folder as prior_folder
from ensemble_inputs import validate_sources,load_experts
from occupancy_action_improvement import WorldBatch,FixedMemoryPolicy,FIELDS

CONFIGS=['routed_mean','belief_mean','routed_guarded','routed_point']


def require_previous():
    validate_sources()
    manifest=json.loads((ROOT/'reports/anchor10/report_manifest_n20.json').read_text())
    for name,sha in manifest['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha,name
    bundle=json.loads((ROOT/'reports/anchor10/final_bundle_audit.json').read_text());assert bundle['all_passed']
    for name,sha in bundle['artifacts'].items():assert digest(ROOT/'reports/anchor10'/name)==sha,name
    checks=json.loads((ROOT/'reports/anchor11/implementation_checks.json').read_text())
    assert checks['all_passed'] and checks['core_sha256']==digest(ROOT/'scripts/occupancy_action_improvement.py')
    return {name:digest(ROOT/'scripts'/name) for name in ['occupancy_action_improvement.py','action_refinement_experiments.py','controller_routing.py','belief_memory.py']}


def run(index,count):
    sources=require_previous();case_index,config_index=divmod(index,len(CONFIGS));c=spec(case_index,count);config=CONFIGS[config_index]
    out=ROOT/'results/anchor11'/c['profile']/c['suffix']/config
    if (out/'completed.json').exists():return
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    experts,expert_meta=load_experts(c);expert=0 if config.startswith('belief') else 1
    router=experts[expert];worlds=[router.planner.world];world_hashes=[expert_meta['world_sha256']]
    if config!='routed_point':
        for rep in range(8):
            path=prior_folder(c)/'bootstrap'/f'replicate_{rep}';meta=json.loads((path/'completed.json').read_text())
            assert digest(path/'world.joblib')==meta['world_sha256']
            world=joblib.load(path/'world.joblib');world.make_kernels();worlds.append(world);world_hashes.append(meta['world_sha256'])
    batch=WorldBatch.from_worlds(worlds);base=FixedMemoryPolicy(router)
    initial=base.forward(batch)
    with np.load(prior_folder(c)/'fitted_predictions.npz') as prediction:
        expected=(prediction['death'][:len(worlds),expert]*prediction['initial_mass'][:len(worlds)]).sum(1)
    endpoint_error=float(abs(initial[:,0]-expected).max());assert endpoint_error<1e-9
    print('INITIAL_ENSEMBLE_REPRODUCED',c,config,endpoint_error,time.monotonic()-start,flush=True)
    current=base;trace=[];previous_seconds=0.;start_iteration=1
    state_path=out/'training_state.json'
    if state_path.exists():
        state=json.loads(state_path.read_text())
        assert state['model_sources']==sources and state['world_hashes']==world_hashes
        assert digest(out/state['policy_file'])==state['policy_sha256']
        with np.load(out/state['policy_file']) as data:current=FixedMemoryPolicy(router,data['probabilities'])
        trace=state['trace'];start_iteration=state['iteration']+1;previous_seconds=state['checkpointed_seconds']
    for iteration in range(start_iteration,4):
        current,info=current.improve(batch,guarded=config=='routed_guarded');trace.append(info)
        filename=f'policy_sweep{iteration}.npz';np.savez_compressed(out/filename,probabilities=current.probabilities)
        write_json(state_path,stamp(iteration=iteration,policy_file=filename,policy_sha256=digest(out/filename),
            model_sources=sources,world_hashes=world_hashes,trace=trace,
            checkpointed_seconds=previous_seconds+time.monotonic()-start,true_evaluation_done=False))
        print('SEQUENTIAL_SWEEP_COMPLETE',c,config,iteration,info['mean_mortality_before'],
              info['mean_mortality_after'],time.monotonic()-start,flush=True)
    policies={'base':base}
    for iteration in [1,3]:
        with np.load(out/f'policy_sweep{iteration}.npz') as data:policies[f'sweep{iteration}']=FixedMemoryPolicy(router,data['probabilities'])
    hashes={name:digest(out/f'policy_{name}.npz') for name in ['sweep1','sweep3']}
    write_json(out/'frozen_before_evaluation.json',stamp(development_only=True,true_evaluation_done=False,
        profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=config,model_sources=sources,
        world_hashes=world_hashes,expert=expert,router_routing_hash=expert_meta['controller_hashes']['routing_sweep3'],
        router_actions_hash=expert_meta['actions_sha256'],policy_hashes=hashes,trace=trace,
        initial_ensemble_reproduction_error=endpoint_error,memory_nodes=81,worlds=len(worlds),
        source_sha256=digest(__file__),checkpointed_seconds=previous_seconds+time.monotonic()-start))
    # True simulator access follows policy/source freeze and never changes routes.
    from three_common import environment
    from sepsis_core import SepsisEnvironment
    env=(environment(c['rho']) if c['profile']=='main' else
         SepsisEnvironment(ROOT/'results/anchor4/external'/c['suffix']/'environment_oxygen_glucose.npz'))
    actual=WorldBatch([env.kernels],[env.pu],[env.initial]);rows=[]
    for name,policy in policies.items():
        values=policy.forward(actual)[0]
        rows.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=config,
                         method=name,**dict(zip(FIELDS,map(float,values)))))
    reference=pd.read_csv(ROOT/'results/anchor9/pruning'/c['profile']/c['suffix']/'metrics.csv').set_index('method')
    reference_name='belief' if expert==0 else 'routing_sweep3'
    for field in FIELDS:assert abs(rows[0][field]-float(reference.loc[reference_name,field]))<1e-9
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    write_json(out/'completed.json',stamp(development_only=True,rows=len(rows),seconds=time.monotonic()-start,
        checkpointed_seconds=previous_seconds+time.monotonic()-start,metrics_sha256=digest(out/'metrics.csv'),
        freeze_sha256=digest(out/'frozen_before_evaluation.json'),source_sha256=digest(__file__)))
    print('SEQUENTIAL_ENSEMBLE_COMPLETE',c,config,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--count',type=int,default=5);a=p.parse_args()
    run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']),a.count)
