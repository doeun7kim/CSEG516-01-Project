"""Exact reference-policy fallback when an observed-validation head is zero."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json,joblib
import numpy as np
from experiment_utils import ROOT,digest
from controller_routing import RoutedController


def baseline_bundle(c,world):
    assert np.max(abs(world.theta))==0
    path=ROOT/'results/anchor12'/c['profile']/c['suffix']/'restricted_refit'
    meta=json.loads((path/'frozen_before_evaluation.json').read_text())
    assert digest(path/'actions.npz')==meta['actions_sha256']
    for name,sha in meta['controller_hashes'].items():assert digest(path/f'{name}.joblib')==sha
    third=joblib.load(path/'routing_sweep3.joblib');planner=third.planner
    for name in ['prior','initial','behavior']:
        assert np.array_equal(getattr(world,name),getattr(planner.world,name))
    world.make_kernels()
    kernel_error=max(float(np.max(abs(world.kernels[u][a].toarray()-planner.dense[u,a]))) for u in range(2) for a in range(8))
    assert kernel_error<1e-12,('A zero head must represent the same fitted base kernel',kernel_error)
    with np.load(path/'actions.npz') as cache:actions={name:cache[name].copy() for name in cache.files}
    policies={name:RoutedController(planner,actions[name]) for name in ['belief','action_sweep3']}
    first=joblib.load(path/'routing_sweep1.joblib');first.planner=planner
    policies.update(routing_sweep1=first,routing_sweep3=third)
    fitted={name:policy.forward(world.kernels,world.prior,world.initial) for name,policy in policies.items()}
    info=dict(reference_path=str(path.relative_to(ROOT)),reference_freeze_sha256=digest(path/'frozen_before_evaluation.json'),
        reference_actions_sha256=meta['actions_sha256'],reference_controller_hashes=meta['controller_hashes'],
        maximum_base_kernel_roundoff=kernel_error,identity_helper_sha256=digest(__file__),
        selection_rule='Return the unchanged reference policy whenever observed validation selects zero head; applies to every such case',
        reference_true_metrics_not_read_for_policy_selection=True)
    return dict(actions=actions,policies=policies,fitted=fitted,construction=meta['construction'],
        routing_trace=meta['routing_trace'],reference_path=path,info=info)
