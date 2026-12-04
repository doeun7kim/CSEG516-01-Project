"""Sparse-parent Anchored Policy Improvement: observed-data learner only."""
import os
import copy
from anchor6_graph import GraphWorld
from uc_belief import BeliefPlanner
from anchor4_core import sepsis_models
from anchor6_core import SparseModels
from anchor6_distillation import relative_improvement


def fit_graph(source,train,validation):
    graph=GraphWorld(source).select(source,train,validation,extra=True)
    initial=copy.deepcopy(graph)
    graph.refine(train,validation,steps=15)
    return graph,initial


def plan_graph(graph,nominal):
    graph.make_kernels();planner=BeliefPlanner(graph,41)
    reference=planner.qmdp();models=SparseModels(sepsis_models(planner,nominal))
    policy,diagnostics=relative_improvement(models,reference,kappa=1.,margin=0.)
    return planner,dict(main=policy,graph_QMDP_ablation=reference),diagnostics
