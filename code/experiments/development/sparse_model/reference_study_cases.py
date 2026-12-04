"""Fresh confirmation routing. Evaluation remains separately locked."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import json
import numpy as np
from experiment_utils import ROOT
from three_common import environment,data_for
from sepsis_core import SepsisEnvironment,FEATURES,REWARD


def fresh_case(index):
    design=json.loads((ROOT/'reports/anchor6/confirmation_design.json').read_text())
    n=design['log_seeds_per_condition'];profile,rho=design['conditions'][index//n]
    seed=design['seed_bases'][profile]+index%n
    suffix=f'shock_{rho:g}/seed_{seed}';root=ROOT/'results/anchor6/confirmation'/profile/suffix
    root.mkdir(parents=True,exist_ok=True)
    if profile=='main':env=environment(rho)
    else:
        # Identical pre-existing external mechanism, now on fresh logged seeds.
        path=ROOT/'results/anchor4/external'/f'shock_{rho:g}/seed_2401/environment_oxygen_glucose.npz'
        env=SepsisEnvironment(path)
    return dict(profile=profile,rho=rho,seed=seed,suffix=suffix,root=root,env=env,data=data_for(env,seed),design=design)


def require_freeze():
    path=ROOT/'reports/anchor6/final_model_freeze.json'
    assert path.exists(),'Freeze final model and analysis before any fresh policy-return evaluation'
    from experiment_utils import digest
    freeze=json.loads(path.read_text())
    for name,sha in freeze['source_hashes'].items():assert digest(ROOT/'scripts'/name)==sha,name
    return freeze
