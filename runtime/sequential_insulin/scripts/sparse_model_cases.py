"""Routing of old development cases and observed-data fitted components."""
import os
import json,joblib
import numpy as np
from experiment_utils import ROOT
from sepsis_core import SepsisEnvironment
from three_common import environment,data_for
from uc_belief import BeliefPlanner
from model_ensemble import sepsis_models
from sparse_planning import SparseModels


def case(index,count=5):
    if index<3*count:
        profile='main';rho=[0.,.1,.3][index//count];seed=2101+index%count
        phase='anchor4_confirm';original='confirmation'
    else:
        index-=3*count;profile='external';rho=[.1,.3][index//count];seed=2401+index%count
        phase='anchor4_external';original='external'
    suffix=f'shock_{rho:g}/seed_{seed}'
    root=ROOT/'results/anchor4'/original/suffix
    env=environment(rho) if profile=='main' else SepsisEnvironment(root/'environment_oxygen_glucose.npz')
    folder=ROOT/'results/uc_adaptive_blocks'/phase/suffix
    meta=json.loads((folder/'frozen.json').read_text())
    worlds=joblib.load(folder/'worlds.joblib');world=worlds[meta['best_latent']];world.make_kernels()
    planner=BeliefPlanner(world,41)
    nominal=joblib.load(ROOT/'results/three_tabular'/phase/suffix/'nominal.joblib')['matrix']
    models=SparseModels(sepsis_models(planner,nominal))
    legacy=dict(np.load(root/'agent/policies.npz'))
    qmdp=np.load(folder/'policies.npz')['qmdp']
    fit_gain=meta['fits'][meta['best_latent']]['val_ll']-meta['fits'][7]['val_ll']
    return dict(profile=profile,rho=rho,seed=seed,phase=phase,suffix=suffix,root=root,
                env=env,data=data_for(env,seed),meta=meta,world=world,planner=planner,
                nominal=nominal,models=models,legacy=legacy,qmdp=qmdp,fit_gain=fit_gain)


def teacher_path(c,steps=2000):
    phase=c['phase'] if steps==2000 else c['phase']+'_rnn6000'
    return ROOT/'results/three_recurrent'/phase/c['suffix']/'RNN_tau0.7_beta30_actions1'/f'step_{steps}.pt'


def selected_reference(c,compressed):
    return compressed if c['fit_gain']>2.0375041011330026 else c['qmdp']
