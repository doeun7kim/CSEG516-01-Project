"""Mortality confirmation routing; locked away from prior result directories."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
from experiment_utils import ROOT,digest
from three_common import environment,data_for
from sepsis_core import SepsisEnvironment


def fresh_case(index):
    design=json.loads((ROOT/'reports/anchor7/confirmation_design.json').read_text())
    count=design['log_seeds_per_condition'];assert 0<=index<count*len(design['conditions'])
    profile,rho=design['conditions'][index//count];seed=design['seed_bases'][profile]+index%count
    suffix=f'shock_{rho:g}/seed_{seed}';root=ROOT/'results/anchor7/confirmation'/profile/suffix
    root.mkdir(parents=True,exist_ok=True)
    env=environment(rho) if profile=='main' else SepsisEnvironment(
        ROOT/'results/anchor4/external'/f'shock_{rho:g}/seed_2401/environment_oxygen_glucose.npz')
    return dict(profile=profile,rho=rho,seed=seed,suffix=suffix,root=root,env=env,data=data_for(env,seed),design=design)


def require_freeze():
    path=ROOT/'reports/anchor7/final_model_freeze.json'
    assert path.exists(),'Final mortality model/baselines/analysis must be frozen before new policy evaluation'
    freeze=json.loads(path.read_text())
    assert freeze['design_sha256']==digest(ROOT/'reports/anchor7/confirmation_design.json')
    for name,sha in freeze['source_hashes'].items():assert digest(ROOT/'scripts'/name)==sha,name
    from reference_study_cases import require_freeze as previous
    previous()
    return freeze
