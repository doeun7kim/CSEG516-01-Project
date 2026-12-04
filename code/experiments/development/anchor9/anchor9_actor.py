"""Exportable observed-input actor for an optimized binary-latent controller.

No world object, logger, true latent label, dataset, or simulator is required.
Learned component transition probabilities are parameters of the memory update.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import numpy as np


class ObservedMemoryActor:
    def __init__(self,controller):
        assert controller.basis is not None,'Requires an optimized routing controller'
        self.actions=controller.actions.copy();self.initial_nodes=controller.initial_nodes.copy()
        self.basis=controller.basis.copy();self.transition=controller.planner.dense.copy()
        self.breaks=np.stack([e[0] for e in controller.envelopes])
        self.ids=np.stack([e[1] for e in controller.envelopes])
        self.sizes=np.stack([e[2] for e in controller.envelopes])
        self.validate()

    def validate(self):
        h,b,s=self.actions.shape
        assert self.basis.shape==(h,b,s)
        assert self.transition.shape[0]==2 and self.transition.shape[2:]==(s,s)
        assert self.initial_nodes.shape==(s,) and self.initial_nodes.min()>=0 and self.initial_nodes.max()<b
        assert self.breaks.shape==self.ids.shape==(h+1,s,b)
        assert self.sizes.shape==(h+1,s) and self.sizes.min()>=1 and self.sizes.max()<=b
        assert self.actions.min()>=0 and self.actions.max()<self.transition.shape[1]

    def time_index(self,time):
        assert time>=0
        # Same receding H20 extension as existing evaluation after step 20.
        return int(time) if time<len(self.actions) else 0

    def initial_memory(self,observed_state):
        return int(self.initial_nodes[observed_state])

    def act(self,time,memory,observed_state):
        return int(self.actions[self.time_index(time),memory,observed_state])

    def update_memory(self,time,memory,observed_state,action,next_observed_state):
        t=self.time_index(time);p=float(self.basis[t,memory,observed_state])
        p0,p1=self.transition[:,action,observed_state,next_observed_state]
        denominator=(1-p)*p0+p*p1
        posterior=p*p1/denominator if denominator>1e-30 else p
        size=int(self.sizes[t+1,next_observed_state])
        split=self.breaks[t+1,next_observed_state,:size]
        position=max(0,int(np.searchsorted(split,posterior,side='right'))-1)
        return int(self.ids[t+1,next_observed_state,position])

    def save(self,path):
        np.savez_compressed(path,**{k:getattr(self,k) for k in [
            'actions','initial_nodes','basis','transition','breaks','ids','sizes']},schema_version=np.array(1))

    @classmethod
    def load(cls,path):
        result=cls.__new__(cls)
        with np.load(path,allow_pickle=False) as data:
            assert int(data['schema_version'])==1
            for name in ['actions','initial_nodes','basis','transition','breaks','ids','sizes']:
                setattr(result,name,data[name].copy())
        result.validate();return result
