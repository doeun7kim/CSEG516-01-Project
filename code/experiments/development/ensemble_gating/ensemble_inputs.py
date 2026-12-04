"""Integrity and fixed-expert loading; no true simulator dependency."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json,joblib
import numpy as np
from experiment_utils import ROOT,digest
from controller_routing import RoutedController
from mortality_study_cases import require_freeze


def validate_sources():
    require_freeze()
    old=json.loads((ROOT/'reports/anchor9/report_manifest.json').read_text())
    for name,sha in old['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha,name
    checks=json.loads((ROOT/'reports/anchor10/implementation_checks.json').read_text())
    assert checks['all_passed']
    for name,sha in checks['models'].items():assert digest(ROOT/'scripts'/name)==sha,name
    names=['ensemble_case_data.py','anchor10_evaluate.py','ensemble_gates.py','ensemble_inputs.py',
           'transition_parent_pruning.py','controller_routing.py','belief_memory.py']
    return {name:digest(ROOT/'scripts'/name) for name in names}


def load_experts(c):
    root=ROOT/'results/anchor9/pruning'/c['profile']/c['suffix']
    meta=json.loads((root/'frozen_before_evaluation.json').read_text())
    assert digest(root/'world.joblib')==meta['world_sha256']
    assert digest(root/'actions.npz')==meta['actions_sha256']
    assert digest(root/'routing_sweep3.joblib')==meta['controller_hashes']['routing_sweep3']
    routed=joblib.load(root/'routing_sweep3.joblib')
    with np.load(root/'actions.npz') as data:
        belief=RoutedController(routed.planner,data['belief'])
    return [belief,routed],meta
