"""Prospective nuisance/policy fitting only; no evaluation or selection on new outcomes."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse
from anchor7_fresh_common import fresh_case
from anchor7_mortality_neural import train as train_mortality
from anchor6_fresh_neural import train as train_original


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int)
    p.add_argument('--kind',choices=['iql','rnn_fqi','causal_dqn'],required=True)
    p.add_argument('--objective',choices=['mortality','original'],required=True);a=p.parse_args()
    ix=a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    # Array has 100 tasks, routed to a prospectively fixed paired subset of 400.
    c=fresh_case((ix//20)*80+ix%20)
    if a.objective=='mortality':train_mortality(c,a.kind,c['root']/'mortality_neural'/a.kind)
    else:train_original(a.kind,c)
