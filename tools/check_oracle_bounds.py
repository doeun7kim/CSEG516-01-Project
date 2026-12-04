"""Recompute known-model bounds for the observed-history mortality optimum."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

from reproduce import ROOT, PREPARED_DATA, environment
from sepsis_core import S, A, REWARD, TERMINAL
from uc_belief import BeliefPlanner
from model_ensemble import sepsis_models
from sparse_planning import SparseModels
from fitted_model_evaluation import FittedLatentEvaluator
from policy_construction import construct
from policy_evaluation import JointBatchEvaluator

CONDITIONS = [('main', 0.), ('main', .1), ('main', .3),
              ('external', .1), ('external', .3)]
GRIDS = (81, 161, 321, 641)


def mortality_lower_bound(world, bins, horizon=20):
    """Interpolate mortality values from below using concavity in binary belief."""
    grid = np.linspace(0., 1., bins)
    value = np.zeros((bins, S))
    edges = []
    for action in range(A):
        support = world.kernels[0][action] + world.kernels[1][action]
        rows = np.repeat(np.arange(S), np.diff(support.indptr))
        cols = support.indices
        p0 = np.asarray(world.kernels[0][action][rows, cols]).ravel()
        p1 = np.asarray(world.kernels[1][action][rows, cols]).ravel()
        mixture = (1-grid[:, None])*p0 + grid[:, None]*p1
        posterior = np.divide(grid[:, None]*p1, mixture,
                              out=np.broadcast_to(grid[:, None], mixture.shape).copy(),
                              where=mixture > 0)
        position = np.clip(posterior*(bins-1), 0, bins-1)
        low = np.floor(position).astype(int)
        high = np.minimum(low+1, bins-1)
        edges.append((rows, cols, mixture, low, high, position-low))
    death = (REWARD < 0).astype(float)
    maximum_curvature = -np.inf
    for _ in range(horizon):
        best = np.full_like(value, np.inf)
        for rows, cols, mixture, low, high, weight in edges:
            continuation = ((1-weight)*value[low, cols[None]]
                            + weight*value[high, cols[None]])
            target = mixture*(death[cols][None] + continuation)
            action_value = np.stack([np.bincount(rows, weights=row, minlength=S)
                                     for row in target])
            action_value[:, TERMINAL] = 0.
            np.minimum(best, action_value, out=best)
        value = best
        maximum_curvature = max(maximum_curvature, float(np.diff(value, n=2, axis=0).max()))
    assert maximum_curvature <= 1e-10
    joint = world.prior[:, None]*world.initial
    mass = joint.sum(0)
    belief = np.divide(joint[1], mass, out=np.full(S, .5), where=mass > 0)
    position = np.clip(belief*(bins-1), 0, bins-1)
    low = np.floor(position).astype(int)
    high = np.minimum(low+1, bins-1)
    weight = position-low
    bound = np.sum(mass*((1-weight)*value[low, np.arange(S)]
                        + weight*value[high, np.arange(S)]))
    return float(bound)


def mortality_upper_bound(env, world):
    """Evaluate a feasible policy that observes state and rounded belief only."""
    planner = BeliefPlanner(world, 161)
    nominal = sum(env.pu[u]*sparse.vstack(world.kernels[u]) for u in range(2)).tocsr()
    nominal = nominal[np.tile(np.arange(A), S)*S + np.repeat(np.arange(S), A)]
    models = SparseModels(sepsis_models(planner, nominal))
    evaluator = FittedLatentEvaluator(world, planner)
    policy, _ = construct(planner, models, evaluator, 'c0_belief_sweep3')
    return JointBatchEvaluator(env, planner).evaluate({'oracle': policy})['oracle']['mortality']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, choices=range(5))
    parser.add_argument('--data', type=Path, default=PREPARED_DATA)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error('Prepare the benchmark first with python tools/reproduce.py prepare.')
    indices = range(5) if args.index is None else [args.index]
    results = []
    for index in indices:
        profile, rho = CONDITIONS[index]
        env = environment(args.data, profile, rho)
        world = SimpleNamespace(k=2, kernels=env.kernels, prior=env.pu, initial=env.initial)
        expected = json.loads((ROOT/'experiments/mechanisms/oracle_reference'/f'{profile}_{rho:g}.json').read_text())
        bounds = {}
        for bins in GRIDS:
            bounds[bins] = mortality_lower_bound(world, bins)
            np.testing.assert_allclose(bounds[bins], expected['lower_bounds'][str(bins)], rtol=0, atol=1e-10)
            print(json.dumps(dict(profile=profile, rho=rho, bins=bins, lower=bounds[bins])), flush=True)
        assert all(bounds[b] >= bounds[a]-1e-10 for a, b in zip(GRIDS[:-1], GRIDS[1:]))
        upper = mortality_upper_bound(env, world)
        np.testing.assert_allclose(upper, expected['achieved_upper_bound'], rtol=0, atol=1e-10)
        assert bounds[641] <= upper+1e-10
        result = dict(profile=profile, rho=rho, horizon=20, lower_bounds=bounds,
                      achieved_upper_bound=upper, numerical_gap=upper-bounds[641],
                      matches_saved_bounds=True, absolute_tolerance=1e-10)
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
