"""Occupancy-conditioned finite-state controller action AND routing improvement.

Established FSC policy improvement, adapted to the fitted persistent-UC world.
The memory has the same number of nodes as the original quantized filter.
The actor observes only (time, memory, observed state, next observed state).
Monotonicity is for fitted initial mortality; true-world safety is not implied.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import copy
import numpy as np
from numba import njit
from sepsis_core import REWARD, TERMINAL
from point_based_policy_graph import hulls, best_nodes, edge_sum


@njit(cache=True)
def propagate(d, actions, rows, cols, probs, links, action, terminal, reward):
    output=np.zeros_like(d);death=0.;discharge=0.
    for memory in range(d.shape[0]):
        for edge in range(len(rows)):
            state=rows[edge]
            if actions[memory,state]!=action:continue
            mass=d[memory,state]*probs[edge];dest=cols[edge]
            if terminal[dest]:
                if reward[dest]<0:death+=mass
                elif reward[dest]>0:discharge+=mass
            else:output[links[memory,edge],dest]+=mass
    return output,death,discharge


class RoutedController:
    def __init__(self,planner,actions,reward=REWARD,terminal=TERMINAL):
        assert planner.world.k==2
        self.planner=planner;self.actions=actions.copy()
        self.horizon,self.nodes,self.states=actions.shape
        self.n_actions=len(planner.world.kernels[0])
        self.reward=np.asarray(reward).copy();self.terminal=np.asarray(terminal).copy()
        self.initial_nodes=planner.initial_index().copy()
        self.basis=None;self.alphas=None;self.envelopes=None

    def routes(self,t,action,rows,cols):
        if self.basis is None:
            return self.planner.update_index(action,self.planner.grid[:,None],rows[None],cols[None])
        p0=self.planner.dense[0,action,rows,cols];p1=self.planner.dense[1,action,rows,cols]
        belief=self.basis[t][:,rows];den=(1-belief)*p0+belief*p1
        posterior=np.divide(belief*p1,den,out=belief.copy(),where=den>1e-30)
        return best_nodes(posterior,cols,*self.envelopes[t+1])

    def forward(self,kernels=None,prior=None,initial=None,occupancy=False,horizon=None):
        """An explicit alternative model is evaluation-only; no policy mutation."""
        if kernels is None:
            world=self.planner.world;kernels=world.kernels;prior=world.prior;initial=world.initial
        assert len(kernels)==2
        duration=self.horizon if horizon is None else horizon
        d=np.zeros((2,self.nodes,self.states));visits=[];death=0.;discharge=0.
        for u in range(2):d[u,self.initial_nodes,np.arange(self.states)]=prior[u]*initial[u]
        edge_sets=[]
        for action in range(self.n_actions):
            total=(kernels[0][action]+kernels[1][action]).tocsr()
            rows=np.repeat(np.arange(self.states),np.diff(total.indptr));cols=total.indices
            probs=[np.asarray(kernels[u][action][rows,cols]).ravel() for u in range(2)]
            edge_sets.append((rows,cols,probs))
        for step in range(duration):
            t=step if step<self.horizon else 0
            if occupancy:visits.append(d.copy())
            nxt=np.zeros_like(d)
            for action,(rows,cols,probs) in enumerate(edge_sets):
                links=self.routes(t,action,rows,cols)
                for u in range(2):
                    part,dead,discharged=propagate(d[u],self.actions[t],rows,cols,probs[u],links,
                        action,self.terminal,self.reward)
                    nxt[u]+=part;death+=dead;discharge+=discharged
            d=nxt
        values=dict(mortality=float(death),discharge=float(discharge),
            unresolved=float(d.sum()),**{'return':float(discharge-death)})
        assert abs(death+discharge+d.sum()-1)<1e-9,values
        return (np.stack(visits),values) if occupancy else values

    def improve(self):
        occupancy,before=self.forward(occupancy=True)
        new=copy.copy(self);new.actions=self.actions.copy();new.initial_nodes=self.initial_nodes.copy()
        mass=occupancy.sum(1)
        new.basis=np.divide(occupancy[:,1],mass,
            out=np.broadcast_to(self.planner.grid[None,:,None],mass.shape).copy(),where=mass>0)
        new.alphas=np.zeros((self.horizon+1,self.nodes,self.states,2))
        new.envelopes=[None]*(self.horizon+1);new.envelopes[-1]=hulls(new.alphas[-1])
        cost=-(self.reward<0).astype(float);stage_gains=[]
        for t in range(self.horizon-1,-1,-1):
            qs=[];old_qs=[]
            for action,(rows,cols,_,_) in enumerate(self.planner.edges):
                p0=self.planner.dense[0,action,rows,cols];p1=self.planner.dense[1,action,rows,cols]
                qs.append(edge_sum(rows,cols,p0,p1,new.routes(t,action,rows,cols),
                    new.alphas[t+1],cost,self.nodes,self.states))
                old_qs.append(edge_sum(rows,cols,p0,p1,self.routes(t,action,rows,cols),
                    new.alphas[t+1],cost,self.nodes,self.states))
            q=np.stack(qs,2);q[:,self.terminal]=0.
            old_q=np.stack(old_qs,2);old_q[:,self.terminal]=0.
            belief=new.basis[t]
            scores=(1-belief[...,None])*q[...,0]+belief[...,None]*q[...,1]
            action=scores.argmax(-1);old=self.actions[t]
            # Exact action ties preserve the existing action. Unvisited nodes
            # can be reached by an earlier routing update; retain their action.
            old_score=np.take_along_axis(scores,old[...,None],-1)[...,0]
            action=np.where((mass[t]==0)|(old_score==scores.max(-1)),old,action)
            new.actions[t]=action
            new.alphas[t]=np.take_along_axis(q,action[...,None,None],2)[:,:,0]
            previous=np.take_along_axis(old_q,old[...,None,None],2)[:,:,0]
            gain=float(np.sum(occupancy[t].transpose(1,2,0)*(new.alphas[t]-previous)))
            assert gain>=-1e-10,(t,gain)
            stage_gains.append(dict(time=t,weighted_fitted_gain=gain))
            new.envelopes[t]=hulls(new.alphas[t])
        world=self.planner.world;joint=world.prior[:,None]*world.initial
        belief=np.divide(joint[1],joint.sum(0),out=np.full(self.states,.5),where=joint.sum(0)>0)
        new.initial_nodes=best_nodes(belief[None],np.arange(self.states),*new.envelopes[0])[0]
        alpha_death=-float(np.sum(joint.T*new.alphas[0,new.initial_nodes,np.arange(self.states)]))
        after=new.forward()
        assert abs(alpha_death-after['mortality'])<1e-10,(alpha_death,after)
        assert after['mortality']<=before['mortality']+1e-10,(before,after)
        return new,dict(before=before,after=after,stage_gains=stage_gains,
            forward_alpha_error=abs(alpha_death-after['mortality']),
            memory_nodes=self.nodes,action_changed_fraction=float((new.actions!=self.actions).mean()),
            guarantee='Fitted initial-distribution mortality only; same node budget; no global optimality or true-world guarantee')
