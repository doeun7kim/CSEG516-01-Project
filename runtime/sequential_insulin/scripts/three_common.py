"""Shared observed data and evaluation utilities for independent approaches."""
import os
from pathlib import Path
import numpy as np
from sepsis_core import SepsisEnvironment,FEATURES,S,A,C,REWARD
ROOT=Path(__file__).resolve().parents[1]

def environment(shock=0.,cache=None):
    source=ROOT/'data/processed/sepsis_source.npz'
    if shock:
        target=Path(cache or ROOT/'results/three_cache')/f'environment_{shock:g}.npz';target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            raw=dict(np.load(source));tx=raw['tx_mat'];f=FEATURES.copy();f[:,0]=(f[:,0]+1)%3;f[:,1]=(f[:,1]+1)%3
            mapping=np.ravel_multi_index(f.T,(3,3,2,5,2,2,2));new=(1-shock)*tx;new[:,:,:,mapping]+=shock*tx
            raw['tx_mat']=new;raw['r_mat']=np.broadcast_to(REWARD,new.shape);np.savez_compressed(target,**raw)
        source=target
    return SepsisEnvironment(source)

def data_for(env,seed,n=20000,mode='persistent',strength=1.):
    return env.generate(n,seed*1000+int(mode=='persistent'),mode,strength)

def expanded(pi):return np.broadcast_to(pi[:,None],(len(pi),C,S,A))

def bootstrap_episodes(data,rng):
    n=len(data['initial_s']);chosen=rng.integers(0,n,n);order=np.argsort(data['episode'],kind='stable')
    sizes=np.bincount(data['episode'],minlength=n);ptr=np.r_[0,np.cumsum(sizes)]
    ix=np.concatenate([order[ptr[e]:ptr[e+1]] for e in chosen])
    out={k:v[ix] for k,v in data.items() if not k.startswith('initial_')}
    out['episode']=np.repeat(np.arange(n),sizes[chosen]);out['initial_s']=data['initial_s'][chosen];out['initial_ctx']=data['initial_ctx'][chosen]
    return out
