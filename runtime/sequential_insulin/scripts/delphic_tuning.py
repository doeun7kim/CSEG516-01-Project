# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Match development-return access when selecting Delphic hyperparameters.

Uses the same 30 old simulator development logs used by the frozen main gate.
No 2101-2160 policy return is used to choose a hyperparameter. Because these
target logs were previously inspected for main-model claims, this is a posthoc
fairness audit, not a new prospective confirmatory comparison.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse
import json
import numpy as np
import pandas as pd
from experiment_utils import ROOT, write_json, stamp, digest, paired_summary, holm
from three_common import environment, data_for, expanded
from sepsis_core import S, A, EmpiricalModel
from uc_latent import split_episodes, penalized_cql_policy

OUT=ROOT/'reports/baseline5'
RESULT=ROOT/'results/baseline5/delphic_tuning'
GRID=[(a,l) for a in [0.,.1,1.,5.] for l in [0.,.001,.01,.1,1.,10.]]


def plan():
    write_json(OUT/'delphic_tuning_plan.json',stamp(source_sha256=digest(__file__),
        development_seeds=list(range(1201,1211)),target_seeds=list(range(2101,2161)),
        conditions=[0.,.1,.3],grid=GRID,prior_policy_selection='Observational validation FQE',
        new_policy_selection='Global equal-condition mean true simulator return on the same 30 old development logs as main gate',
        frozen_components='Existing variational worlds and empirical CQL operator; only alpha/lambda selection changes',
        caveat='This strengthens an adaptation, not the original published optimizer',
        status='Posthoc fairness analysis; target outcomes cannot select the grid configuration'))


def run(stage,index):
    manifest=json.loads((OUT/'delphic_tuning_plan.json').read_text())
    assert manifest['source_sha256']==digest(__file__)
    count=10 if stage=='development' else 60
    rho,seed=[0.,.1,.3][index//count],(1201 if stage=='development' else 2101)+index%count
    suffix=f'shock_{rho:g}/seed_{seed}'
    out=RESULT/stage/suffix;out.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():return
    src=ROOT/('results/validation3/main' if stage=='development' else 'results/anchor4/confirmation')/suffix/'delphic'
    uncertainty=np.load(src/'uncertainty.npz')['delphic']
    env=environment(rho);data=data_for(env,seed)
    empirical=EmpiricalModel(split_episodes(data,0,16000))
    grid=GRID if stage=='development' else [tuple(json.loads((OUT/'delphic_tuning_freeze.json').read_text())['selected'])]
    rows=[]
    for alpha,lam in grid:
        penalty=np.broadcast_to(lam*uncertainty,(20,S,A))
        pi=penalized_cql_policy(empirical,20,alpha,penalty)
        # Each target policy is saved before the evaluator consumes it.
        if stage!='development':
            np.savez_compressed(out/'policy.npz',policy=pi)
            write_json(out/'fit_frozen.json',stamp(alpha=alpha,lam=lam,
                policy_sha256=digest(out/'policy.npz'),source_sha256=digest(__file__),
                selection_sha256=digest(OUT/'delphic_tuning_freeze.json'),true_evaluation=False))
        rows.append(dict(log_seed=seed,condition=rho,alpha=alpha,lam=lam,
                         **env.evaluate(expanded(pi),'persistent')))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    write_json(out/'completed.json',stamp(rows=len(rows),source_sha256=digest(__file__)))
    print('COMPLETE',stage,rho,seed,flush=True)


def select():
    files=sorted((RESULT/'development').glob('shock_*/seed_*/metrics.csv'))
    assert len(files)==30
    raw=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    assert len(raw)==30*24
    table=raw.groupby(['alpha','lam'])['return'].mean().reset_index().sort_values(['return','alpha','lam'],ascending=[False,True,True])
    row=table.iloc[0]
    write_json(OUT/'delphic_tuning_freeze.json',stamp(selected=[float(row.alpha),float(row.lam)],
        development_return=float(row['return']),development_rows=len(raw),
        selection_rule='Maximize old-development mean; ties prefer lower alpha then lower lambda',
        source_sha256=digest(__file__),target_returns_used_for_selection=False))
    raw.to_csv(OUT/'delphic_tuning_development_raw.csv',index=False)
    table.to_csv(OUT/'delphic_tuning_development_grid.csv',index=False)
    print(table.to_string(index=False),flush=True)


def analyze():
    files=sorted((RESULT/'target').glob('shock_*/seed_*/metrics.csv'))
    assert len(files)==180
    raw=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    old=pd.read_csv(ROOT/'reports/anchor4/confirmation_raw.csv').pivot(index=['log_seed','condition'],columns='method',values='return').reset_index()
    x=raw.merge(old,on=['log_seed','condition'],validate='one_to_one')
    rows=[]
    for contrast in ['main_minus_tuned','tuned_minus_old_delphic']:
        x['difference']=x.adaptive_anchor-x['return'] if contrast=='main_minus_tuned' else x['return']-x.Delphic_adaptation
        for condition in ['aggregate',0.,.1,.3]:
            delta=x.groupby('log_seed').difference.mean() if condition=='aggregate' else x[x.condition==condition].set_index('log_seed').difference
            rows.append(dict(contrast=contrast,condition=condition,**paired_summary(delta.to_numpy())))
    table=pd.DataFrame(rows);table['holm8_exploratory_p']=holm(table.raw_p.to_numpy())
    table.to_csv(OUT/'delphic_tuning_comparisons.csv',index=False)
    x.to_csv(OUT/'delphic_tuning_target_raw.csv',index=False)
    write_json(OUT/'delphic_tuning_completed.json',stamp(development_cases=30,target_cases=180,
        selected=json.loads((OUT/'delphic_tuning_freeze.json').read_text())['selected'],
        same_development_return_access_as_main=True,original_optimizer_reproduced=False))
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','development','select','target','analyze']);p.add_argument('--index',type=int);args=p.parse_args()
    if args.stage=='plan':plan()
    elif args.stage=='select':select()
    elif args.stage=='analyze':analyze()
    else:run(args.stage,args.index if args.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']))
