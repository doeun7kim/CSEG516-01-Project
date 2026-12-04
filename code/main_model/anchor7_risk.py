"""Reward/death-aware planning on observed-data fitted models.

All assertions in this module concern supplied fitted planning MDPs only.
No simulator, latent labels, or true policy returns enter this module.
"""
import os
import copy
import numpy as np
from sepsis_core import S, A, REWARD, TERMINAL
from scipy.optimize import linprog


def with_reward(models, reward):
    out = copy.copy(models)
    out.reward = np.asarray(reward, dtype=float)
    rr = np.tile(out.reward, out.bins)
    out.immediate = [[p.dot(rr) for p in ps] for ps in out.matrices]
    return out


def death_models(models):
    return with_reward(models, (REWARD < 0).astype(float))


def weighted_models(models, death_weight):
    assert death_weight >= 0
    return with_reward(models, (REWARD > 0).astype(float) - death_weight * (REWARD < 0))


def qmdp(planner, death_weight=1., horizon=20):
    reward = (REWARD > 0).astype(float) - death_weight * (REWARD < 0)
    value = np.zeros((2, S))
    policy = np.zeros((horizon, planner.bins, S), dtype=np.int8)
    for t in range(horizon - 1, -1, -1):
        q = np.stack([np.stack([p.dot(reward + value[u]) for p in planner.world.kernels[u]], -1) for u in range(2)])
        q[:, TERMINAL] = 0
        value = q.max(-1)
        mixed = (1 - planner.grid[:, None, None]) * q[0] + planner.grid[:, None, None] * q[1]
        policy[t] = mixed.argmax(-1)
    return policy


def joint_improvement(models, reference, objective='reward', coordinated=False,
                      active=(0, 1), cost_weight=1.):
    """Preserve reference reward and death cost in EVERY active fitted MDP.

    Local action restrictions are sufficient but not necessary for a global
    constrained optimum. In particular, they may return the reference unchanged.
    """
    costs = death_models(models)
    vr, qr = models.reference(reference, with_q=not coordinated)
    vd, qd = costs.reference(reference, with_q=not coordinated)
    chosen = np.zeros_like(reference)
    reward_suffix = np.zeros_like(vr[0]); death_suffix = np.zeros_like(vd[0])
    for t in range(len(reference) - 1, -1, -1):
        r = models.q(reward_suffix) if coordinated else qr[t]
        d = costs.q(death_suffix) if coordinated else qd[t]
        ar = r - vr[t, ..., None]
        ad = d - vd[t, ..., None]
        allowed = (ar[list(active)].min(0) >= -1e-12) & (ad[list(active)].max(0) <= 1e-12)
        assert np.take_along_axis(allowed, reference[t, ..., None], -1).all()
        if objective == 'reward':
            score = ar[list(active)].min(0)
        elif objective == 'death':
            score = -ad[list(active)].max(0)
        elif objective == 'combined':
            score = (ar - cost_weight * ad)[list(active)].min(0)
        else:
            raise ValueError(objective)
        score = np.where(allowed, score, -np.inf)
        score += 1e-10 * (np.arange(A) == reference[t, ..., None])
        chosen[t] = score.argmax(-1)
        if coordinated:
            reward_suffix = np.take_along_axis(r, chosen[t][None, ..., None], -1)[..., 0]
            death_suffix = np.take_along_axis(d, chosen[t][None, ..., None], -1)[..., 0]
    after_r, _ = models.reference(chosen, with_q=False)
    after_d, _ = costs.reference(chosen, with_q=False)
    min_r = float((after_r[:, active] - vr[:, active]).min())
    max_d = float((after_d[:, active] - vd[:, active]).max())
    assert min_r >= -1e-9, min_r
    assert max_d <= 1e-9, max_d
    info = dict(changed_fraction=float((chosen != reference).mean()),
                minimum_fitted_reward_difference=min_r, maximum_fitted_death_difference=max_d,
                fitted_reward_change=models.initial_values(after_r - vr).tolist(),
                fitted_death_change=costs.initial_values(after_d - vd).tolist(),
                guarantee='Supplied fitted planning MDPs only; no true-world confidence certificate',
                coordinated=coordinated, objective=objective, active=list(active))
    return chosen, info


def fitted_metrics(models, policies, chunk_size=8):
    """Forward evaluation in fitted augmented MDPs, not the true simulator."""
    names = list(policies); result = {}
    transitions = [[p.T.tocsr() for p in ps] for ps in models.matrices]
    immediate = np.stack([np.tile(REWARD, models.bins),
                          np.tile(REWARD < 0, models.bins)], 0)
    terminal = np.tile(TERMINAL, models.bins)
    for begin in range(0, len(names), chunk_size):
        chunk = names[begin:begin+chunk_size]
        table = np.stack([policies[name] for name in chunk], -1)
        d = np.broadcast_to(models.initial.ravel()[None, :, None],
                            (models.m, models.bins*S, len(chunk))).copy()
        total = np.zeros((models.m, 2, len(chunk)))
        for t in range(len(table)):
            choices = table[t].reshape(models.bins*S, len(chunk))
            nxt = np.zeros_like(d)
            for m, matrices in enumerate(transitions):
                for a, p in enumerate(matrices):
                    nxt[m] += p.dot(d[m]*(choices == a))
                total[m] += immediate @ nxt[m]
            nxt[:, terminal] = 0.; d = nxt
        for j, name in enumerate(chunk):
            result[name] = dict(reward=total[:, 0, j], death=total[:, 1, j])
    return result


def risk_budget_mixture(metrics, reference_name, reduction, active=(0, 1)):
    """Globally optimal episodic mixture in a FINITE fitted policy library.

    Maximize worst-model reward improvement subject to relative death-budget
    constraints in each active model. Reward improvement may be negative.
    Randomly select one policy once per episode, not at every action.
    """
    names = list(metrics)
    r = np.stack([metrics[name]['reward'] for name in names])[:, active]
    d = np.stack([metrics[name]['death'] for name in names])[:, active]
    r0 = np.asarray(metrics[reference_name]['reward'])[list(active)]
    d0 = np.asarray(metrics[reference_name]['death'])[list(active)]
    budget = (1.-reduction)*d0
    # Variables are library probabilities and an epigraph lower reward gain.
    inequalities = np.r_[np.c_[-(r-r0).T, np.ones(len(active))],
                         np.c_[d.T, np.zeros(len(active))]]
    rhs = np.r_[np.zeros(len(active)), budget]
    objective = np.r_[np.zeros(len(names)), -1.]
    solution = linprog(objective, A_ub=inequalities, b_ub=rhs,
                       A_eq=np.r_[np.ones(len(names)), 0.][None], b_eq=[1.],
                       bounds=[(0., 1.)]*len(names)+[(None, None)], method='highs')
    if not solution.success:
        return None, dict(feasible=False, message=solution.message, reduction=reduction, active=list(active))
    w = np.maximum(solution.x[:-1], 0.); w /= w.sum()
    # Retain all mixture components with positive LP weights.
    assert np.max(w@d-budget) < 1e-8
    assert np.min(w@r-r0-solution.x[-1]) > -1e-8
    return dict(zip(names, w)), dict(feasible=True, active=list(active), reduction=reduction,
        reference=reference_name, fitted_death_budget=budget.tolist(),
        fitted_death=(w@d).tolist(), fitted_reward=(w@r).tolist(),
        fitted_reward_gain=(w@r-r0).tolist(), robust_fitted_gain=float(solution.x[-1]),
        active_policies=[dict(name=n, weight=float(x)) for n,x in zip(names,w) if x>1e-10],
        guarantee='Exact finite-library optimum and cost constraints in supplied planning models only')
