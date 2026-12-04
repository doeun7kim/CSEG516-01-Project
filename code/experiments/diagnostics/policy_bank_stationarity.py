"""Convex objective-gap certificates for the unfinished anchor18 solves.

These bound optimization error for a specified frozen-posterior objective.
They do not bound causal mortality error or policy regret.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,json,joblib
import numpy as np
import pandas as pd
from experiment_utils import ROOT,stamp,digest,write_json

REPORT=ROOT/'reports/mortality_policy_bank_optimizer'
RESULT=ROOT/'results/mortality_policy_bank_optimizer'


def certificate(theta,gradient,ridge,bound):
    assert ridge>0 and bound>0 and np.max(abs(theta))<=bound+1e-12
    z=np.clip(theta-gradient/ridge,-bound,bound)
    delta=z-theta
    gap=float(-np.sum(gradient*delta)-.5*ridge*np.sum(delta**2))
    assert gap>=-1e-12
    gap=max(gap,0.)
    return dict(strong_convex_objective_gap_upper=gap,
        coefficient_l2_distance_upper=float(np.sqrt(2*gap/ridge)),
        unit_projected_gradient_inf=float(abs(theta-np.clip(theta-gradient,-bound,bound)).max()))


def checks():
    rng=np.random.default_rng(1806147);maximum=0.
    for _ in range(200):
        ridge=10**rng.uniform(-3,1);h=ridge+rng.uniform(0,8,15);center=rng.normal(size=15)
        bound=float(rng.uniform(.1,1));theta=rng.uniform(-bound,bound,15);opt=np.clip(center,-bound,bound)
        gradient=h*(theta-center);actual=float(.5*np.sum(h*((theta-center)**2-(opt-center)**2)))
        result=certificate(theta,gradient,ridge,bound)
        assert actual<=result['strong_convex_objective_gap_upper']+1e-10
        assert np.linalg.norm(theta-opt)<=result['coefficient_l2_distance_upper']+1e-10
        stationary=certificate(opt,h*(opt-center),ridge,bound)
        maximum=max(maximum,stationary['strong_convex_objective_gap_upper']);assert maximum<1e-10
    write_json(REPORT/'certificate_checks.json',stamp(all_passed=True,diagonal_quadratic_cases=200,
        maximum_optimum_gap_bound=maximum,source_sha256=digest(__file__)))


def run(index):
    from ensemble_case_data import spec
    from policy_bank_inputs import folder,base_inputs,require_previous
    from policy_bank_model import PolicyBankWorld
    from latent_refinement_experiments import observed
    from uc_latent import split_episodes
    from mortality_policy_bank_analysis import check_closed
    closed=check_closed();sources,_,base_sources=require_previous()
    check=json.loads((REPORT/'certificate_checks.json').read_text());assert check['all_passed'] and check['source_sha256']==digest(__file__)
    inventory=REPORT/'unfinished_solves.csv';frame=pd.read_csv(inventory);row=frame.iloc[index]
    c=spec(int(row['index']),5);root=folder(c);kind=row['config'];phase=row['phase']
    meta=json.loads((root/kind/'frozen_before_evaluation.json').read_text());fit=meta['fitting']
    training_path,full_path,base_meta=base_inputs(c,base_sources);data,data_hash=observed(c)
    assert data_hash==base_meta['observed_data_sha256'];context=json.loads((root/'context/completed.json').read_text())
    assert digest(root/'context/features.npz')==context['artifacts']['features.npz']
    with np.load(root/'context/features.npz') as f:features=f['training' if phase=='tuning' else 'full'].copy()
    world=PolicyBankWorld.from_fitted(joblib.load(training_path if phase=='tuning' else full_path),features,kind)
    used=split_episodes(data,0,16000) if phase=='tuning' else data;stats=world.frozen_statistics(used)
    assert stats['posterior_sha256']==fit['training_posterior_sha256' if phase=='tuning' else 'full_posterior_sha256']
    if phase=='tuning':
        item=[x for x in fit['candidates'] if x['ridge']==row.ridge][0];theta=np.asarray(item['theta'])
    else:
        item=fit['full_data_refit'];assert digest(root/kind/'world.joblib')==meta['world_sha256']
        theta=joblib.load(root/kind/'world.joblib').theta
    assert not item['optimizer_success']
    value,gradient=world.objective_gradient(theta.ravel(),stats,float(row.ridge))
    assert abs(value-item['objective_after'])<1e-10
    cert=certificate(theta,gradient.reshape(theta.shape),float(row.ridge),world.coefficient_bound)
    record=stamp(index=index,case_index=int(row['index']),profile=c['profile'],condition=c['rho'],log_seed=c['seed'],
        config=kind,phase=phase,ridge=float(row.ridge),selected=bool(row.selected),**cert,
        objective_after=value,original_iterations=item['optimizer_iterations'],model_sources=sources,
        source_sha256=digest(__file__),inventory_sha256=digest(inventory),anchor18_manifest_sha256=closed[0],
        anchor18_bundle_sha256=closed[1],no_model_change=True,no_true_environment_access=True)
    RESULT.mkdir(parents=True,exist_ok=True);write_json(RESULT/f'certificate_{index}.json',record)
    print('OPTIMIZATION_CERTIFICATE',json.dumps(record),flush=True)


def summary():
    from mortality_policy_bank_analysis import check_closed
    before=check_closed();inventory=REPORT/'unfinished_solves.csv';frame=pd.read_csv(inventory);rows=[]
    for i in range(len(frame)):
        rec=json.loads((RESULT/f'certificate_{i}.json').read_text())
        assert rec['index']==i and rec['source_sha256']==digest(__file__) and rec['inventory_sha256']==digest(inventory)
        assert rec['no_model_change'] and rec['no_true_environment_access']
        rows.append({k:v for k,v in rec.items() if not isinstance(v,dict)})
    result=pd.DataFrame(rows);result.to_csv(REPORT/'stationarity_certificates.csv',index=False)
    print(result.groupby(['config','phase','selected'])[['strong_convex_objective_gap_upper','coefficient_l2_distance_upper','unit_projected_gradient_inf']].max().to_string(),flush=True)
    print('SELECTED',result[result.selected][['case_index','config','phase','ridge','strong_convex_objective_gap_upper','coefficient_l2_distance_upper']].to_string(index=False),flush=True)
    assert check_closed()==before
    write_json(REPORT/'certificate_integrity.json',stamp(all_passed=True,source_sha256=digest(__file__),
        closed_anchor18_unchanged=True,unfinished_solves=len(result),no_model_change=True,
        anchor18_manifest_sha256=before[0],anchor18_bundle_sha256=before[1],
        artifacts={name:digest(REPORT/name) for name in ['certificate_checks.json','stationarity_certificates.csv']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checks',action='store_true');p.add_argument('--summary',action='store_true');p.add_argument('--index',type=int);a=p.parse_args()
    if a.checks:checks()
    elif a.summary:summary()
    else:run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']))
