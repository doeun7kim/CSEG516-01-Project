"""Observed-data model variants used by the mortality controller.

No true kernels, latent labels or policy evaluation metrics are accepted here.
Configurations must be chosen on historical development before confirmation.
"""
import os
import copy
from uc_latent import split_episodes
from uc_belief import BeliefPlanner
from model_ensemble import sepsis_models
from sparse_planning import SparseModels
from fitted_model_evaluation import FittedLatentEvaluator
from policy_construction import construct
from control_weighted_transition_model import ControlWeightedWorld,importance_weights
from behavior_policy_model import StructuredLoggerWorld
from initial_state_model import SparseInitialWorld
from observable_behavior_model import ObservableLoggerWorld


def fit_control(original,data,nominal,kind):
    source=copy.deepcopy(original);source.make_kernels();planner=BeliefPlanner(source,81)
    evaluator=FittedLatentEvaluator(source,planner);models=SparseModels(sepsis_models(planner,nominal))
    policy,_=construct(planner,models,evaluator,'c0_belief_sweep3')
    train=split_episodes(data,0,16000);validation=split_episodes(data,16000,20000)
    weights,diagnostics=importance_weights(source,evaluator,policy,train,validation,
        cap=1. if kind=='unweighted_pool' else 10.,floor=1. if kind=='unweighted_pool' else .1)
    validation['control_weight']=weights;world=ControlWeightedWorld(source)
    if kind=='structure':world.select(source,train,validation,extra=True)
    else:
        assert kind in ['pool','unweighted_pool']
        wtr=source.posterior(train)[0][train['episode']];wval=source.posterior(validation)[0][validation['episode']]
        for j,spec in enumerate(source.specs):
            _,selected,table=world.candidates(j,spec['parents'],spec['action_mask'],train,validation,wtr,wval,[.1,.5,2.,5.,20.,100.])
            world.specs.append(selected);world.tables.append(table)
        world.val_mean=float(world.posterior(validation)[1].mean())
    world.refine(train,validation,steps=15)
    world.val_mean=float(world.posterior(data)[1].mean());world.refine(data,data,steps=30)
    return world,diagnostics


def fit_world(original,refit,data,nominal,configuration):
    return WorldFactory(original,refit,data,nominal).get(configuration)


class WorldFactory:
    """Reuse identical observed-data fits across the predeclared ablations."""
    def __init__(self,original,refit,data,nominal):
        assert not hasattr(original,'transition') and not hasattr(refit,'transition')
        self.original=original;self.refit=refit;self.data=data;self.nominal=nominal
        self.cache={};self.control_info={}

    def _get(self,control,logger,initial):
        key=(control,logger,initial)
        if key in self.cache:return self.cache[key]
        if logger=='none' and not initial:
            if control=='none':world=copy.deepcopy(self.refit)
            else:world,self.control_info[control]=fit_control(self.original,self.data,self.nominal,control)
        elif logger=='structured' and not initial:
            world=StructuredLoggerWorld.from_graph(self._get(control,'none',False),1.).refine_logger(self.data,50)
        elif logger=='structured':
            world=SparseInitialWorld.from_graph(self._get(control,'structured',False),1.).refine_initial(self.data,10)
        elif logger=='observable':
            world=ObservableLoggerWorld.from_graph(self._get(control,'none',False),1.).refine_observable(self.data,30,initial)
        else:
            assert logger=='none' and initial
            world=SparseInitialWorld.from_graph(self._get(control,'none',False),0.).refine_initial(self.data,10)
        if hasattr(world,'kernels'):del world.kernels
        self.cache[key]=world
        return world

    def get(self,configuration):
        control=configuration.get('control','none');logger=configuration.get('logger','none')
        initial=bool(configuration.get('initial_factor',False));world=self._get(control,logger,initial)
        info=dict(configuration=configuration)
        if control in self.control_info:info['control']=self.control_info[control]
        return copy.deepcopy(world),info
