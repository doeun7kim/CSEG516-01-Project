"""Matched estimation and memory controls for the selected mortality policy."""
import os
if not os.environ.get('SLURM_JOB_ID'):
    raise SystemExit('Execute through Slurm.')

import copy
import itertools
import numpy as np
from scipy import sparse
from uc_latent import LatentWorld
from uc_blocks import BlockWorld, fit_initialized
from sparse_transition_model import GraphWorld
from behavior_policy_model import StructuredLoggerWorld
from initial_state_model import SparseInitialWorld
from belief_memory import CausalMemoryPlanner
from fitted_model_evaluation import FittedLatentEvaluator
from model_ensemble import sepsis_models
from sparse_planning import SparseModels
from policy_construction import construct
from sepsis_core import S, A


class ResponseOnlyPosterior:
    """Omit the historical action-selection likelihood throughout fitting."""
    def posterior(self, data):
        behavior = self.behavior
        self.behavior = np.ones_like(behavior)
        try:
            return super().posterior(data)
        finally:
            self.behavior = behavior


class SingleTypePosterior:
    """Represent one estimated type in a two-slot computational interface."""
    def posterior(self, data):
        prior = self.prior
        self.prior = np.array([1., 0.])
        try:
            with np.errstate(divide='ignore'):
                return super().posterior(data)
        finally:
            self.prior = prior


class ResponseLatent(ResponseOnlyPosterior, LatentWorld):
    pass


class ResponseBlock(ResponseOnlyPosterior, BlockWorld):
    pass


class ResponseGraph(ResponseOnlyPosterior, GraphWorld):
    pass


class ResponseLogger(ResponseOnlyPosterior, StructuredLoggerWorld):
    pass


class ResponseInitial(ResponseOnlyPosterior, SparseInitialWorld):
    pass


class SingleLatent(SingleTypePosterior, LatentWorld):
    pass


class SingleBlock(SingleTypePosterior, BlockWorld):
    pass


class SingleGraph(SingleTypePosterior, GraphWorld):
    pass


class SingleLogger(SingleTypePosterior, StructuredLoggerWorld):
    pass


class SingleInitial(SingleTypePosterior, SparseInitialWorld):
    pass


class ReactivePlanner(CausalMemoryPlanner):
    """A controller with one memory value, using time and current state."""
    def __init__(self, world):
        super().__init__(world, 'uniform', 1)
        self.grid = np.array([float(world.prior[1])])
        self.edges = []
        for action in range(A):
            total = world.kernels[0][action] + world.kernels[1][action]
            rows = np.repeat(np.arange(S), np.diff(total.indptr))
            cols = total.indices
            probability = sum(world.prior[u] * self.dense[u, action, rows, cols] for u in range(2))
            self.edges.append((rows, cols, probability[None], np.zeros((1, len(cols)), dtype=int)))

    def quantize(self, posterior):
        return np.zeros(np.shape(posterior), dtype=int)


class HistoricalFilterPlanner(CausalMemoryPlanner):
    """Negative control: condition on logger propensity after chosen actions."""
    def update_index(self, action, belief, state, next_state, observational=False):
        return super().update_index(action, belief, state, next_state, observational=True)


def source_fit(train, validation, seed, starts, fixed_cache, omit_actions=False):
    random = []
    for pair in [None] + list(itertools.combinations(range(4), 2)):
        if omit_actions:
            world = ResponseLatent(2, 'factor', 5., seed*101) if pair is None else ResponseBlock(pair, 2, 5., seed*101)
        else:
            world = LatentWorld(2, 'factor', 5., seed*101) if pair is None else BlockWorld(pair, 2, 5., seed*101)
        world.fit(train, validation, 50)
        del world.kernels
        random.append(world)
    selected = max(random, key=lambda w: w.val_mean)
    pair = getattr(selected, 'pair', None)
    cache_key = (omit_actions, pair)
    if cache_key not in fixed_cache:
        fixed = []
        for _, responsibility in starts:
            if omit_actions:
                world = ResponseLatent(2, 'factor', 5., seed) if pair is None else ResponseBlock(pair, 2, 5., seed)
            else:
                world = LatentWorld(2, 'factor', 5., seed) if pair is None else BlockWorld(pair, 2, 5., seed)
            fit_initialized(world, train, validation, responsibility)
            del world.kernels
            fixed.append(world)
        fixed_cache[cache_key] = max(fixed, key=lambda w: w.val_mean)
    return copy.deepcopy(max(random + [fixed_cache[cache_key]], key=lambda w: w.val_mean))


def single_type_source(train, validation, seed):
    worlds = []
    for pair in [None] + list(itertools.combinations(range(4), 2)):
        world = LatentWorld(1, 'factor', 5., seed*101) if pair is None else BlockWorld(pair, 1, 5., seed*101)
        world.fit(train, validation, 50)
        del world.kernels
        worlds.append(world)
    world = max(worlds, key=lambda w: w.val_mean)
    world.__class__ = SingleBlock if isinstance(world, BlockWorld) else SingleLatent
    world.k = 2
    world.prior = np.array([1., 0.])
    world.initial = np.repeat(world.initial, 2, axis=0)
    world.behavior = np.repeat(world.behavior, 2, axis=0)
    world.tables = [np.repeat(table, 2, axis=0) for table in world.tables]
    return world


def refine_sparse(source, train, validation, all_data, kind='full'):
    graph_class, logger_class, initial_class = {
        'full': (GraphWorld, StructuredLoggerWorld, SparseInitialWorld),
        'response': (ResponseGraph, ResponseLogger, ResponseInitial),
        'single': (SingleGraph, SingleLogger, SingleInitial),
    }[kind]
    graph = graph_class(source).select(source, train, validation, extra=True)
    graph.refine(train, validation, steps=15)
    fitted = copy.deepcopy(graph)
    fitted.val_mean = float(fitted.posterior(all_data)[1].mean())
    fitted.refine(all_data, all_data, steps=30)
    fitted = logger_class.from_graph(fitted, 1.).refine_logger(all_data, 50)
    fitted = initial_class.from_graph(fitted, 1.).refine_initial(all_data, 10)
    if kind == 'single':
        fitted.prior = np.array([1., 0.])
    return fitted, graph


def finalize_graph(graph, data):
    world = StructuredLoggerWorld.from_graph(graph, 1.).refine_logger(data, 50)
    return SparseInitialWorld.from_graph(world, 1.).refine_initial(data, 10)


def policy(world, reactive=False):
    world.make_kernels()
    planner = ReactivePlanner(world) if reactive else CausalMemoryPlanner(world, 'uniform', 81)
    nominal = sum(world.prior[u]*sparse.vstack(world.kernels[u]) for u in range(2)).tocsr()
    nominal = nominal[np.tile(np.arange(A), S)*S + np.repeat(np.arange(S), A)]
    models = SparseModels(sepsis_models(planner, nominal))
    fitted = FittedLatentEvaluator(world, planner)
    table, diagnostics = construct(planner, models, fitted, 'c0_belief_sweep3')
    return planner, table, diagnostics
