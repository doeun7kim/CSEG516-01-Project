"""Select one global pipeline using complete historical development only."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
import numpy as np
import pandas as pd
from scipy import stats
from experiment_utils import ROOT,write_json,stamp,digest

def main():
    report=ROOT/'reports/anchor7';raw=pd.read_csv(report/'refinement_raw_n20.csv')
    configurations={
        'original':{},'logger_w1':dict(logger='structured'),
        'initial_w1':dict(logger='structured',initial_factor=True),
        'observable_initial0':dict(logger='observable'),
        'control_pool':dict(control='pool'),'control_unweighted_pool':dict(control='unweighted_pool'),
        'combo_pool_initial1':dict(control='pool',logger='structured',initial_factor=True),
        'combo_unweighted_pool_initial1':dict(control='unweighted_pool',logger='structured',initial_factor=True),
        'soft_chebyshev_81':{}}
    conditions={('main',0.),('main',.1),('main',.3),('external',.1),('external',.3)}
    for required in ['combo_pool_initial1','combo_unweighted_pool_initial1']:
        assert raw.loc[(raw.model==required)&(raw.method=='c0_belief_sweep3')].groupby(['profile','condition']).log_seed.nunique().to_dict()=={k:20 for k in conditions},required
    reference=raw[raw.candidate=='original:CAPS_zero'][['profile','condition','log_seed','mortality']].rename(columns={'mortality':'baseline'})
    rows=[];detail=[]
    for (model,method),group in raw.groupby(['model','method']):
        if model not in configurations or not method.startswith('c0_'):continue
        if group.groupby(['profile','condition']).log_seed.nunique().to_dict()!={k:20 for k in conditions}:continue
        paired=group.merge(reference,on=['profile','condition','log_seed'],validate='one_to_one');paired['difference']=paired.baseline-paired.mortality
        name=model+':'+method;effects=[];means=[]
        for (profile,rho),g in paired.groupby(['profile','condition']):
            delta=g.difference.to_numpy();delta=np.where(abs(delta)<1e-12,0.,delta)
            mean=float(delta.mean());sd=float(delta.std(ddof=1));effect=mean/sd if sd>0 else (np.inf if mean>0 else -np.inf if mean<0 else 0.)
            effects.append(effect);means.append(mean)
            critical=stats.t.ppf(1-.00625/(2*250),79)
            power=float(stats.nct.sf(critical,79,effect*np.sqrt(80))) if np.isfinite(effect) else float(effect>0)
            detail.append(dict(candidate=name,profile=profile,condition=rho,n=20,mean_difference=mean,paired_sd=sd,
                standardized_effect=effect,approximate_bonferroni_power_n80=power))
        rows.append(dict(candidate=name,model=model,method=method,worst_standardized_effect=min(effects),
            mean_difference=np.mean(means),worst_difference=min(means),all_mean_positive=all(x>1e-12 for x in means)))
    ranked=pd.DataFrame(rows).sort_values(['worst_standardized_effect','mean_difference','candidate'],ascending=[False,False,True])
    ranked.to_csv(report/'global_candidate_selection.csv',index=False);pd.DataFrame(detail).to_csv(report/'global_candidate_power.csv',index=False)
    winner=ranked.iloc[0];previous=json.loads((report/'mortality_selection.json').read_text())
    world=configurations[winner.model];memory='soft_chebyshev' if winner.model=='soft_chebyshev_81' else 'uniform'
    graph_specs={key:spec for key,spec in {
        'ablation_belief_planning':'c0_belief','ablation_qmdp':'c0_qmdp',
        'ablation_nominal_guard':'c0_anchor_robust3','ablation_one_sweep':'c0_belief_sweep1'
        }.items() if spec!=winner.method}
    world_specs={}
    if world:world_specs['ablation_original_world']={}
    if world.get('control')=='pool':world_specs['ablation_unweighted_selection']={**world,'control':'unweighted_pool'}
    elif world.get('control')=='unweighted_pool':world_specs['ablation_no_reselection']={k:v for k,v in world.items() if k!='control'}
    if world.get('logger','none')!='none':world_specs['ablation_no_logger_restriction']={**world,'logger':'none'}
    if world.get('initial_factor'):world_specs['ablation_no_initial_factor']={**world,'initial_factor':False}
    ablations=list(graph_specs)+list(world_specs)+['ablation_full_parent_operator','ablation_grid41']
    write_json(report/'prospective_selection.json',stamp(main_configuration=winner.method,world_configuration=world,memory_kind=memory,
        candidate=winner.candidate,graph_ablations=graph_specs,world_ablations=world_specs,secondary_ablations=ablations,
        mortality_baselines=previous['mortality_baselines'],mortality_neural=previous['mortality_neural'],
        primary_baselines=previous['primary_baselines']+['CAPS_mortality_shared_world'],
        matched_caps='The same fitted world, causal memory, mortality/reward candidate library and zero-cost threshold are supplied to CAPS; this isolates the control rule from representation improvements.',
        selection_rule='One global pipeline: maximize the worst standardized paired mortality improvement over the prespecified strongest CAPS control across five conditions, using complete 20-log historical development only; tie-break by macro mean improvement, then name.',
        selection_caveat='Selected development power is optimistic and is not a significance result. No new evaluation outcomes have been used.',
        selection_source_sha256=digest(__file__),source_raw_sha256=digest(report/'refinement_raw_n20.csv'),
        fresh_policy_outcomes_used=False))
    print(ranked.to_string(index=False),flush=True)
    print('PROSPECTIVE_SELECTED',winner.candidate,world,memory,flush=True)

if __name__=='__main__':main()
