"""Integrity and fixed-expert loading; no true simulator dependency."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json,joblib
import numpy as np
from v3_common import ROOT,digest
from anchor8_routing import RoutedController
from anchor7_fresh_common import require_freeze


def validate_sources():
    require_freeze()
    old=json.loads((ROOT/'reports/anchor9/report_manifest.json').read_text())
    for name,sha in old['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha,name
    checks=json.loads((ROOT/'reports/anchor10/implementation_checks.json').read_text())
    assert checks['all_passed']
    for name,sha in checks['models'].items():assert digest(ROOT/'scripts'/name)==sha,name
    names=['anchor10_common.py','anchor10_evaluate.py','anchor10_gates.py','anchor10_io.py',
           'anchor9_pruning.py','anchor8_routing.py','anchor7_memory.py']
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
