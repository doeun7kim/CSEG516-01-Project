"""Load the frozen research controllers using observed state IDs only."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import json
from pathlib import Path
import numpy as np
import torch
import joblib
from sepsis_core import A,S,REWARD
from three_recurrent import HistoryIQL,STATE_FEATURES
from uc_belief import BeliefPlanner

class ThreeApproachPolicy:
    """Finite-horizon sepsis research controller, not a clinical dosage model."""
    def __init__(self,bundle,method='anchored'):
        bundle=Path(bundle);self.manifest=json.loads((bundle/'manifest.json').read_text());self.method=method
        self.is_rnn=method=='rnn_iql';self.planner=None;self.net=None
        if self.is_rnn:
            torch.set_num_threads(2);ck=torch.load(bundle/'rnn.pt',map_location='cpu',weights_only=True)
            self.net=HistoryIQL(recurrent=ck['recurrent']);self.net.load_state_dict(ck['model'],strict=True);self.net.eval()
            self.actions=ck['actions']
        else:
            if method not in self.manifest['policy_keys']:raise ValueError(f'Unknown method: {method}')
            with np.load(bundle/'policies.npz') as z:self.table=z[method].copy()
            if method not in ['causal_actor','kl_dro']:
                world=joblib.load(bundle/'world.joblib');world.make_kernels();self.planner=BeliefPlanner(world,41)
        self.state=None

    def reset(self,state):
        if not 0<=int(state)<S:raise ValueError('Expected a sepsis observed state ID in [0,720).')
        self.state=int(state);self.time=0;self.hidden=None;self.previous=np.zeros((1,A+1),np.float32);self.cached=None
        if self.planner is not None:self.belief=int(self.planner.initial_index()[self.state])

    def action(self,state):
        if self.state is None:raise RuntimeError('Call reset first.')
        if int(state)!=self.state:raise ValueError('Call observe after an executed transition.')
        if self.time>=20:raise RuntimeError('The controller horizon is 20.')
        if self.cached is not None:return self.cached
        if self.is_rnn:
            x=np.concatenate([STATE_FEATURES[[self.state]],self.previous,np.array([[self.time/20]],np.float32)],-1)
            with torch.no_grad():_,_,_,logits,self.hidden=self.net(torch.from_numpy(x[:,None]),self.hidden)
            action=int(logits[0,0].argmax())
        elif self.planner is None:action=int(self.table[self.time,self.state].argmax())
        else:action=int(self.table[self.time,self.belief,self.state])
        self.cached=action;return action

    def observe(self,state,action,next_state):
        if self.state is None or int(state)!=self.state:raise ValueError('State does not match the last observation.')
        if not 0<=int(action)<A or not 0<=int(next_state)<S:raise ValueError('Invalid action or state ID.')
        # Consume the current observation once even if another controller chose
        # the executed action. The history always records the executed action.
        if self.is_rnn and self.cached is None:self.action(state)
        if self.planner is not None:
            self.belief=int(self.planner.update_index(int(action),self.planner.grid[self.belief],self.state,int(next_state)))
        self.previous.fill(0)
        if self.is_rnn and self.actions:self.previous[0,int(action)]=1.
        self.previous[0,-1]=REWARD[int(next_state)]
        self.time+=1;self.state=int(next_state);self.cached=None
