"""Frozen inputs for separated terminal and continuation risk calibration."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
import numpy as np
from experiment_utils import ROOT,digest
from policy_bank_inputs import require_previous as require_anchor18,base_inputs
from mortality_policy_bank_analysis import check_closed
from weighted_calibration_model import array_digest

MODEL_FILES=['separated_risk_model.py','separated_risk_inputs.py','anchor19_develop.py']


def require_previous():
    old,_,base_sources=require_anchor18();closed=check_closed()
    for name,script in [('mortality_policy_bank_analysis','mortality_policy_bank_analysis.py'),
        ('mortality_policy_bank_optimizer','policy_bank_replan.py')]:
        path=ROOT/'reports'/name;meta=json.loads((path/'final_integrity.json').read_text())
        assert meta['all_passed'] and meta['closed_anchor18_unchanged']
        assert meta['anchor18_manifest_sha256']==closed[0] and meta['anchor18_bundle_sha256']==closed[1]
        assert meta['source_sha256']==digest(ROOT/'scripts'/script)
        for file,sha in meta['artifacts'].items():assert digest(path/file)==sha,file
    checks=json.loads((ROOT/'reports/anchor19/implementation_checks.json').read_text());assert checks['all_passed']
    assert checks['core_sha256']==digest(ROOT/'scripts/separated_risk_model.py') and checks['source_sha256']==digest(ROOT/'scripts/anchor19_checks.py')
    extra=['mortality_policy_bank_analysis.py','policy_bank_optimizer_inventory.py','policy_bank_stationarity.py','policy_bank_continue.py','policy_bank_replan.py']
    sources=old.copy();sources.update({name:digest(ROOT/'scripts'/name) for name in extra+MODEL_FILES})
    return sources,old,base_sources


def folder(c):return ROOT/'results/anchor19'/c['profile']/c['suffix']


def load_context(c):
    path=ROOT/'results/anchor17'/c['profile']/c['suffix']/'context'
    meta=json.loads((path/'completed.json').read_text())
    assert not meta['true_simulator_access'] and meta['base_structure_and_checkpoint_selected_using_same_validation']
    assert digest(path/'features.npz')==meta['features_file_sha256']
    with np.load(path/'features.npz') as saved:features={phase:saved[phase].copy() for phase in ['training','full']}
    for phase in features:
        assert array_digest(features[phase])==meta['details'][phase]['feature_sha256']
        assert digest(ROOT/meta['reference_paths'][phase])==meta['details'][phase]['actor_sha256']
    return features,meta,digest(path/'completed.json')
