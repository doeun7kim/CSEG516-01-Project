"""Sparse planning/evaluation with the same finite augmented-state semantics."""
import os
import numpy as np
from scipy import sparse
from model_ensemble import ModelSet
from sepsis_core import S,A,REWARD,TERMINAL


def augmented_matrix(rows,cols,probability,posterior,bins,states):
    rr=(np.arange(bins)[:,None]*states+rows[None]).ravel()
    cc=(posterior*states+cols[None]).ravel()
    data=np.broadcast_to(probability,(bins,len(cols))).ravel()
    matrix=sparse.csr_matrix((data,(rr,cc)),shape=(bins*states,bins*states))
    matrix.sum_duplicates();matrix.eliminate_zeros()
    return matrix


class SparseModels(ModelSet):
    def __init__(self,original):
        super().__init__(original.edges,original.bins,original.states,original.reward,
                         original.terminal,original.initial,original.discount)
        self.matrices=[];self.immediate=[]
        rr=np.tile(self.reward,self.bins)
        for edges in self.edges:
            matrices=[augmented_matrix(*edge,self.bins,self.states) for edge in edges]
            self.matrices.append(matrices)
            self.immediate.append([p.dot(rr) for p in matrices])

    def q(self,value):
        q=np.stack([np.stack([r+self.discount*p.dot(value[m].ravel()) for p,r in zip(ps,rs)],-1)
                    for m,(ps,rs) in enumerate(zip(self.matrices,self.immediate))])
        q=q.reshape(self.m,self.bins,self.states,self.actions)
        q[:,:,self.terminal]=0.
        return q


class BatchEvaluator:
    """True evaluator only. Never supplied to policy fitting or selection."""
    def __init__(self,env,planner):
        self.bins=planner.bins;self.initial=np.zeros((2,self.bins*S))
        for u in range(2):self.initial[u,planner.initial_index()*S+np.arange(S)]=env.pu[u]*env.initial[u]
        self.matrices=[]
        for kernels in env.kernels:
            group=[]
            for a,p in enumerate(kernels):
                rows=np.repeat(np.arange(S),np.diff(p.indptr));cols=p.indices
                post=planner.update_index(a,planner.grid[:,None],rows[None],cols[None])
                group.append(augmented_matrix(rows,cols,p.data,post,self.bins,S).T.tocsr())
            self.matrices.append(group)
        self.reward=np.tile(REWARD,self.bins)
        self.terminal=np.tile(TERMINAL,self.bins)

    def evaluate(self,policies,chunk_size=16):
        names=list(policies);result={}
        for begin in range(0,len(names),chunk_size):
            chunk=names[begin:begin+chunk_size]
            table=np.stack([policies[n] for n in chunk],-1)
            assert table.ndim==4 and table.shape[1:3]==(self.bins,S)
            d=np.repeat(self.initial[...,None],len(chunk),-1)
            total=np.zeros((3,len(chunk)))
            for t in range(len(table)):
                choices=table[t].reshape(self.bins*S,len(chunk))
                nxt=np.zeros_like(d)
                for u,matrices in enumerate(self.matrices):
                    for a,p in enumerate(matrices):nxt[u]+=p.dot(d[u]*(choices==a))
                pop=nxt.sum(0)
                total[0]+=self.reward@pop
                total[1]+=(self.reward<0)@pop
                total[2]+=(self.reward>0)@pop
                nxt[:,self.terminal]=0.;d=nxt
            for j,name in enumerate(chunk):
                result[name]={k:float(total[i,j]) for i,k in enumerate(['return','mortality','discharge'])}
        return result


def validate():
    import json,time,joblib
    from experiment_utils import ROOT,write_json,stamp
    from uc_belief import BeliefPlanner
    from model_ensemble import sepsis_models
    from three_common import environment
    from run_uc_belief import evaluate
    folder=ROOT/'results/uc_adaptive_blocks/anchor4_confirm/shock_0.3/seed_2101'
    meta=json.loads((folder/'frozen.json').read_text());world=joblib.load(folder/'worlds.joblib')[meta['best_latent']]
    world.make_kernels();planner=BeliefPlanner(world,41)
    nominal=joblib.load(ROOT/'results/three_tabular/anchor4_confirm/shock_0.3/seed_2101/nominal.joblib')['matrix']
    old=sepsis_models(planner,nominal);new=SparseModels(old)
    reference=np.load(folder/'policies.npz')['qmdp'];value=np.random.default_rng(901).normal(size=(2,41,S))
    err=float(abs(old.q(value)-new.q(value)).max());assert err<1e-12,err
    p0,_=old.one_step(reference);p1,_=new.one_step(reference)
    assert np.array_equal(p0,p1)
    policies=dict(np.load(ROOT/'results/anchor4/confirmation/shock_0.3/seed_2101/agent/policies.npz'))
    env=environment(.3);t=time.time();batch=BatchEvaluator(env,planner).evaluate(policies);fast=time.time()-t
    t=time.time();slow={n:evaluate(env,planner,p) for n,p in policies.items()};elapsed=time.time()-t
    error=max(abs(batch[n][k]-slow[n][k]) for n in policies for k in batch[n]);assert error<1e-12,error
    write_json(ROOT/'reports/anchor6/sparse_checks.json',stamp(q_max_error=err,evaluation_max_error=error,
        same_anchored_policy=True,policies=len(policies),batch_seconds=fast,original_seconds=elapsed))
    print('SPARSE_CHECKS',err,error,fast,elapsed,flush=True)


if __name__=='__main__':validate()
