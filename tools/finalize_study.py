"""Assemble and independently verify the single reported comparison family."""
import os
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/final'
BASE = ROOT / 'experiments/reliability'
CONTROL = ROOT / 'experiments/mechanisms'
KEYS = ['profile', 'condition', 'log_seed', 'method', 'horizon']
METRICS = ['mortality', 'discharge', 'unresolved', 'return']
NEW = ['single_type', 'response_only', 'reactive', 'historical_filter', 'matched_16k']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


def freeze():
    OUT.mkdir(exist_ok=True)
    d = json.loads((BASE / 'design.json').read_text())
    c = json.loads((CONTROL / 'design.json').read_text())
    design = {k: d[k] for k in [
        'conditions', 'dataset_seeds_per_condition', 'learning_repetitions',
        'learning_seed_rule', 'data_seed_rule', 'episodes', 'training_episodes',
        'validation_episodes', 'primary_baselines', 'ablations']}
    design.update(horizon=20, alpha=0.00625, comparison_count=260,
                  primary_comparisons=175, component_comparisons=65,
                  fitting_size_comparisons=20, comparisons=c['comparisons'],
                  analysis_unit='Mean of three learning seeds within each dataset.',
                  inference='One Holm family over all 260 paired mortality contrasts.',
                  intervals='Pointwise 95% Student-t and Bonferroni simultaneous intervals.',
                  input_design_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                       [BASE/'design.json', CONTROL/'design.json']})
    path = OUT / 'design.json'
    if path.exists():
        assert json.loads(path.read_text()) == design
    else:
        write_json('design.json', design)
    print('Fixed analysis: 175 algorithm, 65 component, and 20 fitting-size contrasts.')


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        values[order] * (len(values) - np.arange(len(values)))))
    return adjusted


def analyze():
    design = json.loads((OUT / 'design.json').read_text())
    for name, sha in design['input_design_sha256'].items():
        assert digest(ROOT / name) == sha
    assert (CONTROL / 'analysis_complete.json').exists()
    a = pd.read_csv(BASE / 'mortality_confirmation_raw.csv')
    b = pd.read_csv(CONTROL / 'dataset_outcomes.csv')
    for method in ['main', 'mortality_iql', 'mortality_rnn_fqi', 'mortality_causal_dqn']:
        x = a[(a.method == method) & (a.horizon == 20)].set_index(KEYS)[METRICS].sort_index()
        y = b[b.method == method].set_index(KEYS)[METRICS].sort_index()
        assert x.index.equals(y.index)
        np.testing.assert_allclose(x, y, atol=1e-9, rtol=0)
    added = b[b.method.isin(NEW)].copy()
    added['learning_repetitions'] = 3
    raw = pd.concat([a, added], ignore_index=True)
    assert not raw.duplicated(KEYS).any()
    raw.to_csv(OUT / 'mortality_confirmation_raw.csv', index=False)
    summary = raw.groupby(['profile', 'condition', 'method', 'horizon']).agg(
        n=('mortality', 'size'), mortality=('mortality', 'mean'),
        mortality_sd=('mortality', 'std'), reward=('return', 'mean'),
        discharge=('discharge', 'mean'), unresolved=('unresolved', 'mean')).reset_index()
    summary.to_csv(OUT / 'mortality_confirmation_summary.csv', index=False)
    old = pd.read_csv(BASE / 'mortality_confirmation_tests.csv')
    old['reference'] = 'main'
    old['comparator'] = old.baseline
    controls = pd.read_csv(CONTROL / 'paired_tests.csv')
    controls['baseline'] = np.where(controls.category == 'fitting_budget',
                                    'fit16k:' + controls.comparator, controls.comparator)
    controls['paired_sd'] = controls.paired_se * np.sqrt(controls.n)
    controls['positive_logs'] = controls.positive_datasets
    controls['negative_logs'] = controls.negative_datasets
    controls['tied_logs'] = controls.n - controls.positive_logs - controls.negative_logs
    indexed = raw[raw.horizon == 20].set_index(['profile', 'condition', 'method']).sort_index()
    controls['main_mortality'] = [indexed.loc[(r.profile, r.condition, r.reference)].mortality.mean()
                                   for r in controls.itertuples()]
    controls['baseline_mortality'] = [indexed.loc[(r.profile, r.condition, r.comparator)].mortality.mean()
                                       for r in controls.itertuples()]
    tests = pd.concat([old, controls], ignore_index=True)
    assert len(tests) == design['comparison_count']
    for name in ['t', 'signflip', 'wilcoxon']:
        tests[name + '_holm_p'] = holm(tests[name + '_p'])
    critical = stats.t.ppf(1 - design['alpha'] / (2 * len(tests)), tests.n - 1)
    tests['simultaneous_ci_low'] = tests.mean_difference - critical * tests.paired_se
    tests['simultaneous_ci_high'] = tests.mean_difference + critical * tests.paired_se
    tests['superior'] = (tests.mean_difference > 1e-12) & (tests.t_holm_p < design['alpha'])
    tests['inferior'] = (tests.mean_difference < -1e-12) & (tests.t_holm_p < design['alpha'])
    tests['all_sensitivity_tests_positive'] = tests.superior & (
        tests.signflip_holm_p < design['alpha']) & (tests.wilcoxon_holm_p < design['alpha'])
    tests['reference_advantage'] = tests.superior
    tests['reference_disadvantage'] = tests.inferior
    tests.to_csv(OUT / 'mortality_confirmation_tests.csv', index=False)
    tests[tests.category.isin(['mechanism', 'fitting_budget'])].to_csv(
        OUT / 'mechanism_tests.csv', index=False)
    intervals = pd.read_csv(BASE / 'metric_intervals.csv')
    extra = pd.read_csv(CONTROL / 'metric_intervals.csv')
    extra = extra[extra.method.isin(NEW)].copy()
    extra['horizon'] = 20
    pd.concat([intervals, extra], ignore_index=True).to_csv(OUT / 'metric_intervals.csv', index=False)
    closest = []
    for profile, rho in design['conditions']:
        group = tests[(tests.profile == profile) & (tests.condition == rho) & (tests.category == 'primary')]
        r = group.loc[group.baseline_mortality.idxmin()]
        closest.append(dict(profile=profile, condition=rho, baseline=r.baseline,
                            death_reduction_pp=100*r.mean_difference,
                            simultaneous_low_pp=100*r.simultaneous_ci_low,
                            simultaneous_high_pp=100*r.simultaneous_ci_high,
                            superior=bool(r.superior)))
    pd.DataFrame(closest).to_csv(OUT / 'mortality_closest_comparisons.csv', index=False)
    for name in ['behavior_intervals.csv', 'oracle_gap.csv', 'comparator_equivalence.csv']:
        shutil.copyfile(CONTROL / name, OUT / name)
    shutil.copyfile(BASE / 'final_model_freeze.json', OUT / 'final_model_freeze.json')
    p = tests[tests.category == 'primary']
    manifest = dict(independent_datasets_per_condition=20, learning_repetitions=3,
                    main_fit_configurations=300, primary_tests=175, multiplicity_family=260,
                    primary_passes=int(p.superior.sum()), primary_inferior=int(p.inferior.sum()),
                    primary_sensitivity_passes=int(p.all_sensitivity_tests_positive.sum()),
                    ablation_passes=int(tests[tests.category == 'ablation'].superior.sum()),
                    alpha=design['alpha'], analysis_unit=design['analysis_unit'],
                    input_sha256={str(path.relative_to(ROOT)): digest(path) for path in
                                  [BASE/'mortality_confirmation_raw.csv',
                                   BASE/'mortality_confirmation_tests.csv',
                                   CONTROL/'dataset_outcomes.csv', CONTROL/'paired_tests.csv']})
    write_json('mortality_confirmation_manifest.json', manifest)
    print(tests.groupby('category')[['superior', 'inferior']].sum().to_string())


def check():
    design = json.loads((OUT / 'design.json').read_text())
    raw = pd.read_csv(OUT / 'mortality_confirmation_raw.csv')
    tests = pd.read_csv(OUT / 'mortality_confirmation_tests.csv')
    assert len(tests) == 260
    assert not raw.duplicated(KEYS).any()
    grouped = raw[raw.horizon == 20].set_index(['profile', 'condition', 'method', 'log_seed']).sort_index()
    pvalues = []
    for r in tests.itertuples():
        x = grouped.loc[(r.profile, r.condition, r.reference)].mortality.sort_index()
        y = grouped.loc[(r.profile, r.condition, r.comparator)].mortality.sort_index()
        assert x.index.equals(y.index) and len(x) == 20
        delta = (y-x).to_numpy()
        delta[abs(delta) < 1e-12] = 0
        se = stats.sem(delta)
        mean = delta.mean()
        np.testing.assert_allclose(mean, r.mean_difference, atol=1e-12)
        for coverage, lo, hi in [(.975, r.ci95_low, r.ci95_high),
                                (1-design['alpha']/520, r.simultaneous_ci_low, r.simultaneous_ci_high)]:
            half = stats.t.ppf(coverage, 19) * se
            np.testing.assert_allclose([mean-half, mean+half], [lo, hi], atol=1e-12)
        pvalues.append(float(stats.ttest_1samp(delta, 0).pvalue) if se else (0. if mean else 1.))
    decisions = np.zeros(260, dtype=bool)
    for rank, index in enumerate(np.argsort(pvalues)):
        if pvalues[index] >= design['alpha'] / (260-rank):
            break
        decisions[index] = True
    assert np.array_equal(decisions & (tests.mean_difference > 1e-12), tests.superior)
    assert np.array_equal(decisions & (tests.mean_difference < -1e-12), tests.inferior)
    np.testing.assert_allclose(holm(pvalues), tests.t_holm_p, atol=1e-12)
    np.testing.assert_allclose(raw['return'], raw.discharge-raw.mortality, atol=1e-9)
    np.testing.assert_allclose(raw.unresolved, 1-raw.discharge-raw.mortality, atol=1e-9)
    manifest = json.loads((OUT / 'mortality_confirmation_manifest.json').read_text())
    for name, sha in manifest['input_sha256'].items():
        assert digest(ROOT / name) == sha
    write_json('analysis_complete.json', dict(manifest, paired_intervals_verified=260,
               independent_holm_stepdown_verified=True, single_comparison_family=True))
    print('Verified all 260 paired contrasts and the single Holm family.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['freeze', 'analyze', 'check'])
    globals()[parser.parse_args().stage]()
