"""Matched restricted-family refinement on historical observed logs only."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse, json, time, joblib
import numpy as np
import pandas as pd
from experiment_utils import ROOT, stamp, digest, write_json
from ensemble_case_data import spec, folder as old_folder, OBSERVED_KEYS
from action_refinement_experiments import require_previous as require_anchor10
from restricted_latent_refinement import prepare_calibration, fit_variant
from uc_latent import split_episodes

CONFIGS = ['restricted_refit', 'late_drop', 'late_local', 'late_pool']


def require_previous():
    require_anchor10()
    audit = json.loads((ROOT/'reports/anchor11/final_integrity_audit.json').read_text())
    assert audit['all_passed']
    manifest_path = ROOT/'reports/anchor11/report_manifest_n5.json'
    assert digest(manifest_path) == audit['report_manifest_sha256']
    manifest = json.loads(manifest_path.read_text())
    for name, sha in manifest['model_sources'].items():
        assert digest(ROOT/'scripts'/name) == sha, name
    for name, sha in manifest['reports'].items():
        assert digest(ROOT/'reports/anchor11'/name) == sha, name
    checks = json.loads((ROOT/'reports/anchor12/implementation_checks.json').read_text())
    assert checks['all_passed'] and checks['core_sha256'] == digest(ROOT/'scripts/restricted_latent_refinement.py')
    return {name: digest(ROOT/'scripts'/name) for name in [
        'restricted_latent_refinement.py', 'latent_refinement_experiments.py', 'transition_parent_pruning.py', 'latent_parameter_sharing.py',
        'initial_state_model.py', 'behavior_policy_model.py', 'controller_routing.py', 'belief_memory.py']}


def observed(c):
    path = old_folder(c)
    meta = json.loads((path/'observed_data.json').read_text())
    assert digest(path/'observed.npz') == meta['data_sha256']
    with np.load(path/'observed.npz') as cache:
        data = {key: cache[key] for key in cache.files}
    assert set(data) == OBSERVED_KEYS and len(data['initial_s']) == 20000
    return data, meta['data_sha256']


def prepare(index, count):
    sources = require_previous(); c = spec(index, count)
    out = ROOT/'results/anchor12'/c['profile']/c['suffix']/'calibration'
    if (out/'completed.json').exists():
        old = json.loads((out/'completed.json').read_text()); assert old['model_sources'] == sources
        assert digest(out/'world.joblib') == old['world_sha256']
        return
    out.mkdir(parents=True, exist_ok=True); start = time.monotonic()
    data, data_hash = observed(c)
    source_path = ROOT/'results/anchor6/graph_development'/c['profile']/c['suffix']/'graph_em.joblib'
    source = joblib.load(source_path)
    world, fit = prepare_calibration(source, split_episodes(data, 0, 16000), split_episodes(data, 16000, 20000))
    joblib.dump(world, out/'world.joblib', compress=3)
    write_json(out/'completed.json', stamp(profile=c['profile'], condition=c['rho'], log_seed=c['seed'],
        seconds=time.monotonic()-start, model_sources=sources, observed_data_sha256=data_hash,
        initialization_sha256=digest(source_path), world_sha256=digest(out/'world.joblib'), fitting=fit,
        true_simulator_access=False, development_only=True))
    print('RESTRICTED_CALIBRATION_COMPLETE', c, time.monotonic()-start, flush=True)


def run(index, count):
    sources = require_previous(); case_index, variant = divmod(index, len(CONFIGS))
    c = spec(case_index, count); kind = CONFIGS[variant]
    root = ROOT/'results/anchor12'/c['profile']/c['suffix']; out = root/kind
    if (out/'completed.json').exists():
        previous = json.loads((out/'completed.json').read_text())
        assert previous['model_sources'] == sources
        assert digest(out/'metrics.csv') == previous['metrics_sha256']
        return
    out.mkdir(parents=True, exist_ok=True); start = time.monotonic()
    calibration_meta = json.loads((root/'calibration/completed.json').read_text())
    assert calibration_meta['model_sources'] == sources
    assert digest(root/'calibration/world.joblib') == calibration_meta['world_sha256']
    data, data_hash = observed(c); assert data_hash == calibration_meta['observed_data_sha256']
    calibration = joblib.load(root/'calibration/world.joblib')
    world, fitting = fit_variant(calibration, split_episodes(data, 0, 16000),
        split_episodes(data, 16000, 20000), data, kind)
    joblib.dump(world, out/'world.joblib', compress=3)
    print('RESTRICTED_MODEL_FIT', c, kind, fitting['selected_validation_ll'], time.monotonic()-start, flush=True)
    from belief_memory import CausalMemoryPlanner
    from fitted_model_evaluation import FittedLatentEvaluator
    from policy_construction import construct
    from sparse_planning import SparseModels
    from model_ensemble import sepsis_models
    from controller_routing import RoutedController
    world.make_kernels(); planner = CausalMemoryPlanner(world, 'uniform', 81)
    phase = 'anchor4_confirm' if c['profile'] == 'main' else 'anchor4_external'
    nominal_path = ROOT/'results/three_tabular'/phase/c['suffix']/'nominal.joblib'
    nominal = joblib.load(nominal_path)['matrix']
    models = SparseModels(sepsis_models(planner, nominal))
    evaluator = FittedLatentEvaluator(world, planner)
    actions = {}; policies = {}; construction = {}; fitted = {}; routing_trace = {}
    for label, method in [('belief', 'c0_belief'), ('action_sweep3', 'c0_belief_sweep3')]:
        actions[label], construction[label] = construct(planner, models, evaluator, method)
        policies[label] = RoutedController(planner, actions[label]); fitted[label] = policies[label].forward()
    np.savez_compressed(out/'actions.npz', **actions)
    current = policies['action_sweep3']
    for iteration in range(1, 4):
        current, detail = current.improve(); routing_trace[str(iteration)] = detail
        if iteration in [1, 3]:
            label = f'routing_sweep{iteration}'; policies[label] = current; fitted[label] = detail['after']
    controller_hashes = {}
    for name in ['routing_sweep1', 'routing_sweep3']:
        joblib.dump(policies[name], out/f'{name}.joblib', compress=3)
        controller_hashes[name] = digest(out/f'{name}.joblib')
    write_json(out/'frozen_before_evaluation.json', stamp(profile=c['profile'], condition=c['rho'], log_seed=c['seed'],
        kind=kind, development_only=True, true_evaluation_done=False, model_sources=sources,
        fitting=fitting, construction=construction, routing_trace=routing_trace, fitted=fitted,
        world_sha256=digest(out/'world.joblib'), actions_sha256=digest(out/'actions.npz'),
        controller_hashes=controller_hashes, observed_data_sha256=data_hash,
        calibration_world_sha256=calibration_meta['world_sha256'], nominal_sha256=digest(nominal_path),
        source_sha256=digest(__file__), memory_nodes=81, primary_policy='routing_sweep3'))
    # Evaluator-only simulator access occurs after the model and policy freeze.
    from three_common import environment
    from sepsis_core import SepsisEnvironment
    env = (environment(c['rho']) if c['profile'] == 'main' else
        SepsisEnvironment(ROOT/'results/anchor4/external'/c['suffix']/'environment_oxygen_glucose.npz'))
    rows = [dict(profile=c['profile'], condition=c['rho'], log_seed=c['seed'], config=kind, method=name,
        **policy.forward(env.kernels, env.pu, env.initial)) for name, policy in policies.items()]
    pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
    write_json(out/'completed.json', stamp(development_only=True, model_sources=sources,
        seconds=time.monotonic()-start, rows=len(rows), metrics_sha256=digest(out/'metrics.csv'),
        freeze_sha256=digest(out/'frozen_before_evaluation.json')))
    print('RESTRICTED_REFINEMENT_COMPLETE', c, kind, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--stage', choices=['prepare', 'run'], required=True)
    p.add_argument('--index', type=int); p.add_argument('--count', type=int, default=5); a = p.parse_args()
    index = a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    (prepare if a.stage == 'prepare' else run)(index, a.count)
