# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Latest-baseline audit and exploratory repairs, executed only through Slurm.

The anchor4 algorithm and its prospective results remain frozen. This study
reuses its logs: all added comparisons and repairs are explicitly exploratory.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from experiment_utils import ROOT, write_json, stamp, digest, paired_summary, holm
from sepsis_core import S, A, C, REWARD, TERMINAL, EmpiricalModel

OUT = ROOT / 'reports/baseline5'
RESULT = ROOT / 'results/baseline5'


def causal_bellman(data, history=False, total_return_floor=False, horizon=20):
    """Finite-horizon Eq.(5)-(8) of Li et al., NeurIPS 2025.

    Exactly solves the fitted finite-state operator, not the published CNN/DQN
    implementation. A fixed initial-glucose context is an observed-history
    adaptation, not a sufficient statistic for persistent hidden confounding.
    The strengthened floor uses the known single-terminal-reward structure.
    No theorem for the persistent-U benchmark is asserted.
    """
    model = EmpiricalModel(data, history=history, pooling=20. if history else 0.)
    value = np.zeros((model.nc, S))
    policy = np.zeros((horizon, C, S, A))
    qtables = np.zeros((horizon, model.nc, S, A))
    for t in range(horizon - 1, -1, -1):
        target = REWARD[model.P.indices] + value.ravel()[model.next_index]
        factual = np.bincount(model.rows, weights=model.P.data * target,
                              minlength=model.nrows).reshape(model.nc, S, A)
        floor = -1. if total_return_floor else -1. + float(value.min())
        factual = np.where(model.known.reshape(model.nc, S, A), factual, floor)
        q = model.pb * factual + (1. - model.pb) * floor
        q[:, TERMINAL] = 0.
        action = (q + 1e-12 * np.log(model.pb)).argmax(-1)
        value = np.take_along_axis(q, action[..., None], -1)[..., 0]
        policy[t] = np.broadcast_to(np.eye(A)[action], (C, S, A))
        qtables[t] = q
    return policy, qtables


def checks():
    rng = np.random.default_rng(919)
    errors = []
    for _ in range(100):
        p = rng.dirichlet(np.ones(4), size=3)
        transition = rng.dirichlet(np.ones(3), size=(3, 4))
        target = rng.normal(size=(3, 4, 3))
        floor = float(target.min() - 1.)
        vector = p * (transition * target).sum(-1) + (1-p) * floor
        direct = np.zeros_like(vector)
        for s in range(3):
            for requested in range(4):
                for logged in range(4):
                    for nxt in range(3):
                        y = target[s, logged, nxt] if requested == logged else floor
                        direct[s, requested] += p[s, logged] * transition[s, logged, nxt] * y
        errors.append(float(np.max(abs(vector-direct))))
    assert max(errors) < 1e-12
    values = np.array([[.1, .3], [.2, .25]])  # model x candidate
    offsets = np.array([1.4, -.7])[:, None]
    relative = values[:, 1] - values[:, 0]
    assert np.allclose(relative, (values+offsets)[:, 1]-(values+offsets)[:, 0])
    assert not np.isclose(abs(values[0, 0]-values[1, 0]),
                          abs((values+offsets)[0, 0]-(values+offsets)[1, 0]))
    write_json(OUT / 'implementation_checks.json', stamp(
        max_equation_error=max(errors), trials=100,
        relative_policy_value_offset_invariance=True,
        absolute_gate_not_offset_invariant=True,
        caveat='Offset invariance alone does not identify the correct policy ranking.'))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    checks()
    write_json(OUT / 'exploratory_plan.json', stamp(
        status='Post-confirmation audit; not a new confirmatory SOTA claim',
        source_sha256=digest(__file__), existing_log_seeds=list(range(2101, 2161)),
        conditions=[0., .1, .3], episodes=20000, exploration=.4,
        comparator_names=['CausalBellman_state', 'CausalBellman_state_terminal',
                          'CausalBellman_history', 'CausalBellman_history_terminal'],
        adaptation='Li et al. 2025 causal Bellman operator, exact finite-state planning; not original neural Atari reproduction',
        context='Initial observed glucose; 20 pseudo-count pooling fixed before outcomes',
        inference='Descriptive paired intervals; Holm16 exploratory p-values, no new alpha spending or prospective claim',
        improvement='Fixed consensus/nominal/mean relative rules plus grouped cross-validation of ridge regret prediction',
        caveats=['Original theorem uses per-step exogenous U; our benchmark U persists for the entire episode',
                 'Current observations and short history need not be Markov',
                 'Known terminal semantics are equally available to all project models',
                 'No PFN and no limited-overlap sweep']))
    print('AUDIT_PLAN_FROZEN', flush=True)


def run(index):
    from three_common import environment, data_for
    plan = json.loads((OUT / 'exploratory_plan.json').read_text())
    assert plan['source_sha256'] == digest(__file__)
    rho, seed = [0., .1, .3][index // 60], 2101 + index % 60
    folder = RESULT / f'shock_{rho:g}/seed_{seed}'
    if (folder / 'completed.json').exists():
        return
    start = time.time()
    env = environment(rho)
    data = data_for(env, seed)
    policies = {}
    for history in [False, True]:
        for tight in [False, True]:
            name = 'CausalBellman_' + ('history' if history else 'state') + ('_terminal' if tight else '')
            policies[name], unused = causal_bellman(data, history, tight)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / 'policies.npz', **policies)
    write_json(folder / 'fit_frozen.json', stamp(source_sha256=digest(__file__),
        policy_sha256=digest(folder/'policies.npz'), episodes=len(data['initial_s']),
        true_evaluation=False))
    rows = [dict(log_seed=seed, condition=rho, method=name,
                 **env.evaluate(pi, 'persistent')) for name, pi in policies.items()]
    pd.DataFrame(rows).to_csv(folder / 'metrics.csv', index=False)
    write_json(folder / 'completed.json', stamp(seconds=time.time()-start,
        source_sha256=digest(__file__), metrics_sha256=digest(folder/'metrics.csv')))
    print('COMPLETED', rho, seed, flush=True)


def feature_frame(profile):
    rows = []
    for path in sorted((ROOT/'results/anchor4'/profile).glob('shock_*/seed_*/agent/frozen.json')):
        meta = json.loads(path.read_text())
        old = meta['original_diagnostics']
        before = np.array([old['fitted_latent_after'], old['fitted_nominal_after']])
        after = np.array(meta['rnn_diagnostics']['fitted_after'])
        delta = after - before
        rows.append(dict(log_seed=meta['log_seed'], condition=meta['condition'],
            absolute_gap=meta['features'][0], fit_gain=meta['features'][1],
            relative_latent=delta[0], relative_nominal=delta[1],
            relative_gap=abs(delta[0]-delta[1]), relative_mean=delta.mean(),
            relative_min=delta.min(), selected_rnn=meta['selected_rnn']))
    raw = pd.read_csv(ROOT/f'reports/anchor4/{profile}_raw.csv')
    wide = raw.pivot(index=['log_seed','condition'], columns='method', values='return')
    data = pd.DataFrame(rows).set_index(['log_seed','condition']).join(wide).reset_index()
    data['true_branch_gain'] = data.rnn_reference_anchor-data.original_anchor
    return data


def improve():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler, PolynomialFeatures
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    d = feature_frame('confirmation')
    external = feature_frame('external')
    rules = {
        'fixed_consensus': lambda x: x.relative_min.to_numpy() > 0,
        'fixed_nominal': lambda x: x.relative_nominal.to_numpy() > 0,
        'fixed_mean': lambda x: x.relative_mean.to_numpy() > 0,
    }
    rows = []
    for profile, x in [('development', d), ('external_reused', external)]:
        for name, rule in rules.items():
            choice = rule(x)
            value = np.where(choice, x.rnn_reference_anchor, x.original_anchor)
            for condition in ['aggregate', 0., .1, .3]:
                mask = np.ones(len(x), bool) if condition == 'aggregate' else x.condition.to_numpy()==condition
                if not mask.any(): continue
                rows.append(dict(profile=profile, method=name, condition=condition,
                    delta_vs_frozen=float(np.mean(value[mask]-x.adaptive_anchor.to_numpy()[mask])),
                    switches=int(choice[mask].sum()), cases=int(mask.sum())))
    # Predict the return difference, not a classification label: a small wrong
    # switch and a large wrong switch should have different development costs.
    configurations = {
        'relative_ridge': ['relative_latent','relative_nominal','fit_gain'],
        'absolute_ridge_control': ['absolute_gap','fit_gain'],
    }
    selection = []
    for name, columns in configurations.items():
        predictions = np.zeros(len(d))
        folds = GroupKFold(6)
        for fold, (train, test) in enumerate(folds.split(d, groups=d.log_seed)):
            model = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=10.))
            model.fit(d.iloc[train][columns], d.iloc[train].true_branch_gain)
            predictions[test] = model.predict(d.iloc[test][columns])
        model = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=10.))
        model.fit(d[columns], d.true_branch_gain)
        for profile, x, pred in [('grouped_cv',d,predictions), ('external_reused',external,model.predict(external[columns]))]:
            choice = pred > 0.
            value = np.where(choice, x.rnn_reference_anchor, x.original_anchor)
            for condition in ['aggregate', 0., .1, .3]:
                mask = np.ones(len(x), bool) if condition=='aggregate' else x.condition.to_numpy()==condition
                if not mask.any(): continue
                rows.append(dict(profile=profile,method=name,condition=condition,
                    delta_vs_frozen=float(np.mean(value[mask]-x.adaptive_anchor.to_numpy()[mask])),
                    switches=int(choice[mask].sum()), cases=int(mask.sum())))
            copy = x[['log_seed','condition','true_branch_gain']].copy()
            copy['method']=name;copy['profile']=profile;copy['predicted_gain']=pred
            copy['selected_rnn']=choice;copy['selected_return']=value
            copy['frozen_return']=x.adaptive_anchor.to_numpy()
            selection.append(copy)
    d.to_csv(OUT/'relative_features_development.csv',index=False)
    external.to_csv(OUT/'relative_features_external.csv',index=False)
    pd.concat(selection).to_csv(OUT/'repair_cases.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'repair_summary.csv',index=False)
    write_json(OUT/'repair_status.json',stamp(
        status='Exploratory repairs only; frozen main model not changed',
        split='Six folds grouped by log seed; all three conditions in the same fold',
        selection_labels='Old simulator policy returns; not an identified observed-data causal value',
        interpretation='Cross-validation folds share training data; no iid paired p-values claimed for these predictions',
        fresh_confirmation_required=True))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


def analyze():
    paths = sorted(RESULT.glob('shock_*/seed_*/metrics.csv'))
    assert len(paths)==180, len(paths)
    raw = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    assert len(raw)==720 and not raw.duplicated(['log_seed','condition','method']).any()
    main = pd.read_csv(ROOT/'reports/anchor4/confirmation_raw.csv')
    main = main[main.method=='adaptive_anchor'][['log_seed','condition','return']].rename(columns={'return':'main_return'})
    raw = raw.merge(main,on=['log_seed','condition'],validate='many_to_one')
    raw['difference']=raw.main_return-raw['return']
    rows = []
    for method,g in raw.groupby('method'):
        for condition in ['aggregate',0.,.1,.3]:
            delta = g.groupby('log_seed').difference.mean() if condition=='aggregate' else g[g.condition==condition].set_index('log_seed').difference
            rows.append(dict(method=method,condition=condition,**paired_summary(delta.to_numpy())))
    table = pd.DataFrame(rows)
    table['holm16_exploratory_p']=holm(table.raw_p.to_numpy())
    table.to_csv(OUT/'additional_comparisons.csv',index=False)
    raw.to_csv(OUT/'additional_raw.csv',index=False)
    write_json(OUT/'completion.json',stamp(cases=180,added_comparator_variants=4,
        latest_distinct_papers_implemented=1,
        claim='Posthoc comparison with the 2025 causal Bellman operator; not latest-paper SOTA reproduction',
        source_sha256=digest(__file__)))
    print(table.to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run','improve','analyze'])
    p.add_argument('--index',type=int);args=p.parse_args()
    if args.stage=='prepare': prepare()
    elif args.stage=='run': run(args.index if args.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']))
    elif args.stage=='improve': improve()
    else: analyze()
