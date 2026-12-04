"""Occupancy-weighted action improvement on a fixed observed-memory graph.

An application of multi-model coordinate dynamic programming (Su & Petrik,
UAI 2023), with optional supplied-world stage-contrast constraints. Models and
their latent components persist throughout a trajectory. No true-world safety
or global policy optimum is claimed.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import numpy as np
from numba import njit
from scipy.optimize import linprog

FIELDS=['mortality','discharge','unresolved','return']


@njit(cache=True)
def forward_action(occupancy,policy,indptr,cols,probabilities,links,terminal,reward):
    nodes,states,components=occupancy.shape
    output=np.zeros_like(occupancy);death=np.zeros(components);discharge=np.zeros(components)
    for m in range(nodes):
        for s in range(states):
            action_probability=policy[m,s]
            if action_probability==0 or terminal[s]:continue
            occupied=False
            for k in range(components):
                if occupancy[m,s,k]!=0:occupied=True;break
            if not occupied:continue
            for edge in range(indptr[s],indptr[s+1]):
                dest=cols[edge];next_memory=links[m,edge]
                for k in range(components):
                    mass=occupancy[m,s,k]*action_probability*probabilities[edge,k]
                    if terminal[dest]:
                        if reward[dest]<0:death[k]+=mass
                        elif reward[dest]>0:discharge[k]+=mass
                    else:output[next_memory,dest,k]+=mass
    return output,death,discharge


@njit(cache=True)
def backward_action(successor,indptr,cols,probabilities,links,terminal,reward):
    nodes,states,components=successor.shape;out=np.zeros_like(successor)
    for m in range(nodes):
        for s in range(states):
            if terminal[s]:continue
            for edge in range(indptr[s],indptr[s+1]):
                dest=cols[edge];next_memory=links[m,edge]
                for k in range(components):
                    value=(1. if reward[dest]<0 else 0.) if terminal[dest] else successor[next_memory,dest,k]
                    out[m,s,k]+=probabilities[edge,k]*value
    return out


class WorldBatch:
    def __init__(self,kernels,priors,initials,weights=None):
        self.worlds=len(kernels);self.latents=2;self.components=2*self.worlds
        assert self.worlds>0 and all(len(k)==2 for k in kernels)
        self.states=kernels[0][0][0].shape[0];self.actions=len(kernels[0][0])
        self.weights=np.full(self.worlds,1/self.worlds) if weights is None else np.asarray(weights,float)
        assert self.weights.shape==(self.worlds,) and self.weights.min()>0 and abs(self.weights.sum()-1)<1e-12
        self.component_weights=np.repeat(self.weights,2)
        self.initial_joint=np.concatenate([np.asarray(p)[:,None]*np.asarray(i) for p,i in zip(priors,initials)]).T
        assert np.max(abs(self.initial_joint.sum(0).reshape(self.worlds,2).sum(1)-1))<1e-10
        self.edges=[]
        for a in range(self.actions):
            total=kernels[0][0][a].copy()
            for w in range(self.worlds):
                for u in range(2):
                    if w!=0 or u!=0:total=total+kernels[w][u][a]
            total=total.tocsr();total.sort_indices()
            rows=np.repeat(np.arange(self.states),np.diff(total.indptr));cols=total.indices.copy()
            probabilities=np.ascontiguousarray(np.stack([
                np.asarray(kernels[w][u][a][rows,cols]).ravel() for w in range(self.worlds) for u in range(2)],axis=-1))
            self.edges.append((total.indptr.copy(),rows,cols,probabilities))

    @classmethod
    def from_worlds(cls,worlds):
        return cls([w.kernels for w in worlds],[w.prior for w in worlds],[w.initial for w in worlds])


def guarded_stage(gain,weights):
    """One proposed action per (memory,state); exact LP over its mixture rate."""
    shape=gain.shape[:-1];w=gain.reshape(-1,len(weights)).T
    active=np.max(abs(w),axis=0)>1e-18
    alpha=np.zeros(w.shape[1]);objective=weights@w
    if not active.any():return alpha.reshape(shape),dict(active_coordinates=0,min_component_gain=0.,mean_gain=0.)
    matrix=w[:,active];target=objective[active]
    scale=np.maximum(np.max(abs(matrix),axis=1),1e-15);oscale=max(float(abs(target).max()),1e-15)
    fit=linprog(-target/oscale,A_ub=-matrix/scale[:,None],b_ub=np.zeros(len(weights)),
                bounds=(0,1),method='highs',options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    if fit.success:alpha[active]=np.clip(fit.x,0,1)
    benefit=w@alpha
    fallback=bool(benefit.min() < -1e-10 or objective@alpha < -1e-10)
    if fallback:alpha[:]=0;benefit[:]=0
    return alpha.reshape(shape),dict(active_coordinates=int(active.sum()),success=bool(fit.success),
        numerical_fallback=fallback,min_component_gain=float(benefit.min()),mean_gain=float(objective@alpha),
        fractional_coordinates=int(((alpha>1e-8)&(alpha<1-1e-8)).sum()))


class FixedMemoryPolicy:
    def __init__(self,router,probabilities=None):
        self.router=router;self.horizon=router.horizon;self.nodes=router.nodes;self.states=router.states
        self.n_actions=router.n_actions
        self.probabilities=(np.eye(self.n_actions)[router.actions] if probabilities is None else np.asarray(probabilities).copy())
        self.validate()

    def validate(self):
        assert self.probabilities.shape==(self.horizon,self.nodes,self.states,self.n_actions)
        assert np.isfinite(self.probabilities).all() and self.probabilities.min()>=0
        assert np.max(abs(self.probabilities.sum(-1)-1))<1e-10

    def initial_occupancy(self,batch):
        assert batch.states==self.states and batch.actions==self.n_actions
        assert batch.initial_joint[self.router.terminal].sum()<1e-12
        d=np.zeros((self.nodes,self.states,batch.components))
        d[self.router.initial_nodes,np.arange(self.states)]=batch.initial_joint
        return d

    def forward(self,batch,occupancy=False):
        d=self.initial_occupancy(batch);visits=[];death=np.zeros(batch.components);discharge=death.copy()
        for t in range(self.horizon):
            if occupancy:visits.append(d.copy())
            next_occupancy=np.zeros_like(d)
            for a,(indptr,rows,cols,p) in enumerate(batch.edges):
                links=self.router.routes(t,a,rows,cols)
                delta,dead,discharged=forward_action(d,self.probabilities[t,:,:,a],indptr,cols,p,links,
                                                    self.router.terminal,self.router.reward)
                next_occupancy+=delta;death+=dead;discharge+=discharged
            d=next_occupancy
        death=death.reshape(batch.worlds,2).sum(1);discharge=discharge.reshape(batch.worlds,2).sum(1)
        unresolved=d.sum((0,1)).reshape(batch.worlds,2).sum(1)
        assert np.max(abs(death+discharge+unresolved-1))<1e-9
        values=np.stack([death,discharge,unresolved,discharge-death],axis=-1)
        return (np.stack(visits),values) if occupancy else values

    def improve(self,batch,guarded=False):
        occupancy,before=self.forward(batch,occupancy=True)
        new=FixedMemoryPolicy(self.router,self.probabilities)
        value=np.zeros_like(occupancy[0]);stage=[]
        for t in range(self.horizon-1,-1,-1):
            q=np.empty((self.nodes,self.states,self.n_actions,batch.components))
            for a,(indptr,rows,cols,p) in enumerate(batch.edges):
                links=self.router.routes(t,a,rows,cols)
                q[:,:,a]=backward_action(value,indptr,cols,p,links,self.router.terminal,self.router.reward)
            old_value=np.sum(self.probabilities[t,...,None]*q,axis=2)
            scores=np.sum(occupancy[t,:, :,None,:]*q*batch.component_weights,axis=-1)
            action=scores.argmin(-1)
            candidate=np.take_along_axis(q,action[...,None,None],axis=2)[:,:,0]
            component_gain=(occupancy[t]*(old_value-candidate)).reshape(self.nodes,self.states,batch.worlds,2).sum(-1)
            mean_gain=np.sum(component_gain*batch.weights,axis=-1)
            # Ties and numerically negligible proposed changes keep the policy.
            proposed=mean_gain>1e-15
            component_gain=np.where(proposed[...,None],component_gain,0.)
            if guarded:alpha,solver=guarded_stage(component_gain,batch.weights)
            else:alpha=proposed.astype(float);solver={}
            new.probabilities[t]=self.probabilities[t]*(1-alpha[...,None])
            np.put_along_axis(new.probabilities[t],action[...,None],
                np.take_along_axis(new.probabilities[t],action[...,None],-1)+alpha[...,None],axis=-1)
            value=np.sum(new.probabilities[t,...,None]*q,axis=2)
            gains=np.sum(occupancy[t]*(old_value-value),axis=(0,1)).reshape(batch.worlds,2).sum(1)
            if guarded:assert gains.min()>=-1e-10,(t,gains)
            assert batch.weights@gains>=-1e-10
            stage.append(dict(time=t,component_gains=gains.tolist(),mean_gain=float(batch.weights@gains),
                              changed_coordinates=int((alpha>0).sum()),solver=solver))
        new.validate();after=new.forward(batch)
        backward=(batch.initial_joint*value[self.router.initial_nodes,np.arange(self.states)]).sum(0).reshape(batch.worlds,2).sum(1)
        forward_error=float(abs(backward-after[:,0]).max());assert forward_error<1e-9
        total_gain=np.sum([np.asarray(s['component_gains']) for s in stage],axis=0)
        telescope_error=float(abs(before[:,0]-after[:,0]-total_gain).max());assert telescope_error<1e-9
        assert batch.weights@after[:,0]<=batch.weights@before[:,0]+1e-10
        if guarded:assert np.max(after[:,0]-before[:,0])<1e-9
        return new,dict(guarded=guarded,before=before.tolist(),after=after.tolist(),stage=stage,
            mean_mortality_before=float(batch.weights@before[:,0]),mean_mortality_after=float(batch.weights@after[:,0]),
            forward_backward_error=forward_error,telescoping_error=telescope_error,
            guarantee='Mean supplied-world mortality' if not guarded else 'Each supplied-world mortality',
            true_world_coverage_guarantee=False,memory_nodes=self.nodes,routing_and_initial_nodes_fixed=True)
