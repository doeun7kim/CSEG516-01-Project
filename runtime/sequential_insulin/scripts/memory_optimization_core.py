"""Fixed-node action/routing improvement for persistent fitted model mixtures.

The model identity and its latent type both persist throughout an episode.
Only the weighted mortality in the supplied models is guaranteed to improve.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import copy,hashlib,joblib
import numpy as np
from numba import njit
from occupancy_action_improvement import FixedMemoryPolicy,backward_action


def batch_digest(batch):
    h=hashlib.sha256()
    for array in [batch.weights,batch.initial_joint]+[x for edge in batch.edges for x in edge]:
        a=np.ascontiguousarray(array);h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
    return h.hexdigest()


@njit(cache=True)
def pareto_nodes(values):
    """Exact componentwise pruning; duplicate vectors keep their first node."""
    nodes,states,components=values.shape
    ids=np.zeros((states,nodes),dtype=np.int64);sizes=np.zeros(states,dtype=np.int64)
    for s in range(states):
        for i in range(nodes):
            dominated=False
            for j in range(nodes):
                if i==j:continue
                no_larger=True;strict=False
                for k in range(components):
                    if values[j,s,k]>values[i,s,k]:no_larger=False;break
                    if values[j,s,k]<values[i,s,k]:strict=True
                if no_larger and (strict or j<i):dominated=True;break
            if not dominated:ids[s,sizes[s]]=i;sizes[s]+=1
        assert sizes[s]>0
    return ids,sizes


@njit(cache=True)
def route_choices(basis,active,rows,cols,likelihood,next_values,ids,sizes,old,terminal):
    """Choose a successor node by unnormalized interventional Bayes weights."""
    result=old.copy();components=basis.shape[-1]
    for e in range(len(rows)):
        s=rows[e];ns=cols[e]
        if terminal[ns]:continue
        for m in range(len(basis)):
            if not active[m,s]:continue
            chosen=old[m,e];best=0.
            for k in range(components):best+=basis[m,s,k]*likelihood[e,k]*next_values[chosen,ns,k]
            for j in range(sizes[ns]):
                node=ids[ns,j];score=0.
                for k in range(components):score+=basis[m,s,k]*likelihood[e,k]*next_values[node,ns,k]
                if score<best-1e-15:chosen=node;best=score
            result[m,e]=chosen
    return result


@njit(cache=True)
def initial_choices(joint,values,ids,sizes,old):
    result=old.copy()
    for s in range(len(old)):
        chosen=old[s];best=0.
        for k in range(joint.shape[1]):best+=joint[s,k]*values[chosen,s,k]
        for j in range(sizes[s]):
            node=ids[s,j];score=0.
            for k in range(joint.shape[1]):score+=joint[s,k]*values[node,s,k]
            if score<best-1e-15:chosen=node;best=score
        result[s]=chosen
    return result


class PersistentModelRouter:
    def __init__(self,router,batch):
        self.parent=router;self.actions=router.actions.copy();self.initial_nodes=router.initial_nodes.copy()
        self.horizon,self.nodes,self.states=self.actions.shape;self.n_actions=router.n_actions
        self.reward=router.reward.copy();self.terminal=router.terminal.copy()
        assert self.states==batch.states and self.n_actions==batch.actions
        self.dense=np.zeros((batch.components,self.n_actions,self.states,self.states))
        for a,(_,rows,cols,p) in enumerate(batch.edges):self.dense[:,a,rows,cols]=p.T
        assert abs(self.dense.sum(-1)-1).max()<1e-10
        self.fitting_signature=batch_digest(batch)
        self.basis=None;self.active=None;self.values=None;self.frontiers=None

    def routes(self,t,action,rows,cols):
        old=self.parent.routes(t,action,rows,cols)
        if self.basis is None:return old
        ids,sizes=self.frontiers[t+1]
        likelihood=np.ascontiguousarray(self.dense[:,action,rows,cols].T)
        return route_choices(self.basis[t],self.active[t],rows,cols,likelihood,
            self.values[t+1],ids,sizes,old,self.terminal)

    def forward(self,batch,occupancy=False):return FixedMemoryPolicy(self).forward(batch,occupancy=occupancy)

    def improve(self,batch):
        assert batch_digest(batch)==self.fitting_signature
        occupancy,before=self.forward(batch,occupancy=True)
        new=copy.copy(self);new.parent=self;new.actions=self.actions.copy();new.initial_nodes=self.initial_nodes.copy()
        weighted=occupancy*batch.component_weights;mass=weighted.sum(-1)
        new.active=mass>0
        new.basis=np.divide(weighted,mass[...,None],out=np.zeros_like(weighted),where=mass[...,None]>0)
        new.values=np.zeros((self.horizon+1,self.nodes,self.states,batch.components))
        new.frontiers=[None]*(self.horizon+1);new.frontiers[-1]=pareto_nodes(new.values[-1]);stages=[]
        for t in range(self.horizon-1,-1,-1):
            q=np.empty((self.nodes,self.states,self.n_actions,batch.components));old_q=np.empty_like(q)
            route_changes=0;active_routes=0
            for a,(indptr,rows,cols,p) in enumerate(batch.edges):
                links=new.routes(t,a,rows,cols);old_links=self.routes(t,a,rows,cols)
                q[:,:,a]=backward_action(new.values[t+1],indptr,cols,p,links,self.terminal,self.reward)
                old_q[:,:,a]=backward_action(new.values[t+1],indptr,cols,p,old_links,self.terminal,self.reward)
                reachable=new.active[t][:,rows]&(~self.terminal[cols])[None]
                route_changes+=int(((links!=old_links)&reachable).sum());active_routes+=int(reachable.sum())
            scores=np.sum(weighted[t,:, :,None,:]*q,axis=-1)
            old_action=self.actions[t];chosen=scores.argmin(-1)
            old_score=np.take_along_axis(scores,old_action[...,None],-1)[...,0]
            best_score=np.take_along_axis(scores,chosen[...,None],-1)[...,0]
            chosen=np.where((~new.active[t])|(old_score-best_score<=1e-15),old_action,chosen)
            new.actions[t]=chosen
            new.values[t]=np.take_along_axis(q,chosen[...,None,None],2)[:,:,0]
            previous=np.take_along_axis(old_q,old_action[...,None,None],2)[:,:,0]
            gain=np.sum(occupancy[t]*(previous-new.values[t]),axis=(0,1)).reshape(batch.worlds,2).sum(1)
            assert batch.weights@gain>=-1e-10,(t,gain)
            new.frontiers[t]=pareto_nodes(new.values[t])
            stages.append(dict(time=t,component_gains=gain.tolist(),weighted_gain=float(batch.weights@gain),
                action_changes=int((chosen!=old_action).sum()),routing_changes=route_changes,active_routing_queries=active_routes,
                maximum_frontier_nodes=int(new.frontiers[t][1].max()),mean_frontier_nodes=float(new.frontiers[t][1].mean())))
        joint=batch.initial_joint*batch.component_weights
        new.initial_nodes=initial_choices(joint,new.values[0],*new.frontiers[0],self.initial_nodes)
        s=np.arange(self.states)
        initial_gain=np.sum(batch.initial_joint*(new.values[0,self.initial_nodes,s]-new.values[0,new.initial_nodes,s]),axis=0).reshape(batch.worlds,2).sum(1)
        assert batch.weights@initial_gain>=-1e-10
        after=new.forward(batch)
        predicted=np.sum(batch.initial_joint*new.values[0,new.initial_nodes,s],axis=0).reshape(batch.worlds,2).sum(1)
        forward_error=float(abs(predicted-after[:,0]).max());assert forward_error<1e-9
        total=sum((np.array(x['component_gains']) for x in stages),np.zeros(batch.worlds))+initial_gain
        telescope_error=float(abs(before[:,0]-after[:,0]-total).max());assert telescope_error<1e-9
        assert batch.weights@after[:,0]<=batch.weights@before[:,0]+1e-9
        return new,dict(before=before.tolist(),after=after.tolist(),stage=stages,initial_gain=initial_gain.tolist(),
            initial_node_changes=int((new.initial_nodes!=self.initial_nodes).sum()),
            weighted_mortality_before=float(batch.weights@before[:,0]),weighted_mortality_after=float(batch.weights@after[:,0]),
            forward_backward_error=forward_error,telescoping_error=telescope_error,memory_nodes=self.nodes,
            supplied_models=batch.worlds,persistent_components=batch.components,logging_action_likelihood_used_in_routing=False,
            guarantee='Weighted mortality in supplied persistent models; no individual-model or true-environment safety guarantee',
            no_global_optimum_claim=True)


class ObservedModelMemoryActor:
    """Exported actor: observed inputs, fitted arrays, no optimizer or simulator."""
    @classmethod
    def from_controller(cls,router):
        if not isinstance(router,PersistentModelRouter):
            from observed_memory_actor import ObservedMemoryActor
            return ObservedMemoryActor(router)
        if router.basis is None:
            assert np.array_equal(router.actions,router.parent.actions) and np.array_equal(router.initial_nodes,router.parent.initial_nodes)
            return cls.from_controller(router.parent)
        result=cls();result.actions=router.actions.copy();result.initial_nodes=router.initial_nodes.copy()
        result.basis=router.basis.copy();result.active=router.active.copy();result.values=router.values.copy()
        result.frontiers=[(ids.copy(),sizes.copy()) for ids,sizes in router.frontiers]
        result.likelihoods=router.dense.copy();result.terminal=router.terminal.copy();result.parent=cls.from_controller(router.parent)
        return result

    def act(self,t,memory,state):return int(self.actions[t,memory,state])

    def initial_memory(self,state):return int(self.initial_nodes[state])

    def update_memory(self,t,memory,state,action,next_state):
        old=self.parent.update_memory(t,memory,state,action,next_state)
        if self.terminal[next_state] or not self.active[t,memory,state]:return old
        weights=self.basis[t,memory,state]*self.likelihoods[:,action,state,next_state]
        chosen=old;best=0.
        for k in range(len(weights)):best+=weights[k]*self.values[t+1,chosen,next_state,k]
        ids,sizes=self.frontiers[t+1]
        for j in range(sizes[next_state]):
            node=int(ids[next_state,j]);score=0.
            for k in range(len(weights)):score+=weights[k]*self.values[t+1,node,next_state,k]
            if score<best-1e-15:chosen=node;best=score
        return int(chosen)

    def save(self,path):joblib.dump(self,path,compress=3)

    @staticmethod
    def load(path):return joblib.load(path)
