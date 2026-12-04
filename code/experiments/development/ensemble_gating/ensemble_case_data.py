"""Historical cases and episode-bootstrap utilities, with observed-only caches."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import numpy as np
from experiment_utils import ROOT
from uc_latent import split_episodes
from three_common import bootstrap_episodes

OBSERVED_KEYS={'s','ctx','a','ns','r','done','episode','t','initial_s','initial_ctx'}


def spec(index,count):
    cases=[('main',0.),('main',.1),('main',.3),('external',.1),('external',.3)]
    profile,rho=cases[index//count];seed=(2101 if profile=='main' else 2401)+index%count
    return dict(profile=profile,rho=rho,seed=seed,suffix=f'shock_{rho:g}/seed_{seed}')


def folder(c):return ROOT/'results/anchor10'/c['profile']/c['suffix']


def resample_partitions(data,seed):
    assert set(data)==OBSERVED_KEYS
    assert len(data['initial_s'])==20000
    rng=np.random.default_rng(seed)
    left=bootstrap_episodes(split_episodes(data,0,16000),rng)
    right=bootstrap_episodes(split_episodes(data,16000,20000),rng)
    right['episode']+=16000
    result={key:np.concatenate([left[key],right[key]]) for key in data}
    assert result['episode'].min()==0 and result['episode'].max()==19999
    return result


def replication_seed(c,replicate):return 831211+1009*c['seed']+104729*replicate
