"""Independent mortality evaluation, locked behind the prospective final freeze."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,copy,json,time,joblib
import numpy as np
import pandas as pd
from experiment_utils import ROOT,write_json,stamp,digest
from mortality_study_cases import fresh_case,require_freeze
from sparse_planning import BatchEvaluator
from policy_evaluation import JointBatchEvaluator
from uc_belief import BeliefPlanner
from belief_memory import CausalMemoryPlanner
from three_common import expanded
from mortality_neural import evaluate as evaluate_neural


def group_values(env,planner,policies):
    return JointBatchEvaluator(env,planner).evaluate(policies,chunk_size=8)


def run(index,kind):
    freeze=require_freeze();c=fresh_case(index);out=c['root']/'mortality_evaluation'
    out.mkdir(parents=True,exist_ok=True)
    if (out/f'{kind}_completed.json').exists():return
    start=time.monotonic()
    if kind!='exact':
        assert index%80<20,'Neural evaluation uses the prospectively specified paired subset'
        choice=freeze['mortality_neural'][f"{c['profile']}:{c['rho']:g}"][kind]
        evaluate_neural(c,kind,c['root']/'mortality_neural'/kind,steps=(choice['steps'],),episodes=500000)
        frame=pd.read_csv(c['root']/'mortality_neural'/kind/'metrics.csv')
        frame['method']='mortality_'+kind;frame['horizon']=20
    else:
        folder=c['root']/'mortality_policies';built=json.loads((folder/'fit_completed.json').read_text())
        assert built['freeze_sha256']==digest(ROOT/'reports/anchor7/final_model_freeze.json')
        values={20:{},60:{}}
        for group in built['groups']:
            source=folder/group;meta=json.loads((source/'frozen.json').read_text())
            assert meta['policy_sha256']==digest(source/'policies.npz')
            assert meta['world_sha256']==digest(source/'world.joblib')
            world=joblib.load(source/'world.joblib');world.make_kernels()
            planner=CausalMemoryPlanner(world,meta.get('memory_kind','uniform'),meta['bins']);policies=dict(np.load(source/'policies.npz'))
            assert not (set(policies)&set(values[20]))
            values[20].update(group_values(c['env'],planner,policies))
            extended={name:np.concatenate([pi,np.repeat(pi[:1],40,axis=0)],0) for name,pi in policies.items()}
            values[60].update(group_values(c['env'],planner,extended))
        assert built['tabular_sha256']==digest(folder/'tabular.npz')
        for name,policy in dict(np.load(folder/'tabular.npz')).items():
            for horizon,pi in [(20,policy),(60,np.concatenate([policy,np.repeat(policy[:1],40,axis=0)],0))]:
                env=copy.copy(c['env']);env.horizon=horizon
                metrics=env.evaluate(expanded(pi),'persistent')
                for u in range(2):
                    changed=copy.copy(env);changed.pu=np.eye(2)[u]
                    by_u=changed.evaluate(expanded(pi),'persistent')
                    for key in ['return','mortality','discharge']:metrics[f'{key}_u{u}']=by_u[key]
                values[horizon][name]=metrics
        rows=[dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],method=name,horizon=horizon,
                   unresolved=1-v['mortality']-v['discharge'],**v) for horizon,group in values.items() for name,v in group.items()]
        frame=pd.DataFrame(rows)
    frame.to_csv(out/f'{kind}_metrics.csv',index=False)
    write_json(out/f'{kind}_completed.json',stamp(rows=len(frame),seconds=time.monotonic()-start,
        source_sha256=digest(__file__),freeze_sha256=digest(ROOT/'reports/anchor7/final_model_freeze.json')))
    print('MORTALITY_CONFIRMATION_EVALUATED',kind,c['profile'],c['rho'],c['seed'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int)
    p.add_argument('--kind',choices=['exact','iql','rnn_fqi','causal_dqn'],required=True)
    p.add_argument('--subset',action='store_true');a=p.parse_args()
    ix=a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    if a.subset:ix=(ix//20)*80+ix%20
    run(ix,a.kind)
