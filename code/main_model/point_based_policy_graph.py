"""Anchor-preserving point-based policy graphs for a learned persistent-UC world.

Point-based alpha-vector backups are established POMDP methodology, not claimed
as a new general algorithm. Anchor suffixes are retained as explicit alternatives.
All learning inputs are fitted parameters. True kernels enter only evaluate().
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import numpy as np
from numba import njit
from sepsis_core import S,A,REWARD,TERMINAL


@njit(cache=True)
def hulls(alpha):
    n,states,_=alpha.shape
    breaks=np.full((states,n),np.inf);ids=np.zeros((states,n),np.int64);sizes=np.zeros(states,np.int64)
    for s in range(states):
        slopes=alpha[:,s,1]-alpha[:,s,0];order=np.argsort(slopes);top=0
        for j in order:
            reject=False
            if top and slopes[ids[s,top-1]]==slopes[j]:
                old=ids[s,top-1]
                if alpha[old,s,0]>alpha[j,s,0] or (alpha[old,s,0]==alpha[j,s,0] and old<j):reject=True
                else:top-=1
            if reject:continue
            start=-np.inf
            while top:
                old=ids[s,top-1]
                start=(alpha[old,s,0]-alpha[j,s,0])/(slopes[j]-slopes[old])
                if start>breaks[s,top-1]:break
                top-=1
            if top==0:start=-np.inf
            ids[s,top]=j;breaks[s,top]=start;top+=1
        sizes[s]=top
    return breaks,ids,sizes


@njit(cache=True)
def best_nodes(beliefs,states,breaks,ids,sizes):
    output=np.zeros(beliefs.shape,np.int16)
    for b in range(beliefs.shape[0]):
        for e in range(beliefs.shape[1]):
            s=states[e];p=beliefs[b,e];lo=0;hi=sizes[s]
            while lo+1<hi:
                mid=(lo+hi)//2
                if breaks[s,mid]<=p:lo=mid
                else:hi=mid
            output[b,e]=ids[s,lo]
    return output


@njit(cache=True)
def edge_sum(rows,cols,p0,p1,links,alpha,cost,bins,states):
    q=np.zeros((bins,states,2))
    for b in range(bins):
        for e in range(len(rows)):
            r=rows[e];c=cols[e];n=links[b,e]
            q[b,r,0]+=p0[e]*(cost[c]+alpha[n,c,0])
            q[b,r,1]+=p1[e]*(cost[c]+alpha[n,c,1])
    return q


@njit(cache=True)
def scatter(d,action,rows,cols,probs,links,a,terminal):
    output=np.zeros_like(d);death=0.;discharge=0.
    for b in range(d.shape[0]):
        for e in range(len(rows)):
            r=rows[e]
            if action[b,r]!=a:continue
            mass=d[b,r]*probs[e];c=cols[e]
            if terminal[c]:
                if REWARD[c]<0:death+=mass
                else:discharge+=mass
            else:output[links[b,e],c]+=mass
    return output,death,discharge


class AnchoredPolicyGraph:
    def __init__(self,planner,anchor,evaluator,retain_anchor=True):
        self.planner=planner;self.bins=planner.bins;self.horizon=len(anchor);self.retain_anchor=retain_anchor
        self.nodes=self.bins*(2 if retain_anchor else 1)
        self.actions=np.zeros((self.horizon,self.nodes,S),np.int8)
        self.alphas=np.zeros((self.horizon+1,self.nodes,S,2))
        self.anchor=anchor;self.anchor_alpha=np.zeros((self.horizon+1,self.bins,S,2))
        matrices=[[p.T.tocsr() for p in ps] for ps in evaluator.matrices]
        for t in range(self.horizon-1,-1,-1):
            for u in range(2):
                next_value=-(REWARD<0).astype(float)[None]+self.anchor_alpha[t+1,:,:,u]
                q=np.stack([p.dot(next_value.ravel()).reshape(self.bins,S) for p in matrices[u]],-1)
                q[:,TERMINAL]=0.
                self.anchor_alpha[t,:,:,u]=np.take_along_axis(q,anchor[t,...,None],-1)[...,0]
        cost=-(REWARD<0).astype(float)
        self.fitted_gains=[]
        for t in range(self.horizon-1,-1,-1):
            if retain_anchor:
                self.alphas[t,self.bins:]=self.anchor_alpha[t];self.actions[t,self.bins:]=anchor[t]
            envelope=hulls(self.alphas[t+1]);qs=[]
            for a,(rows,cols,_,_) in enumerate(planner.edges):
                links=self.new_links(a,rows,cols,envelope)
                p0=planner.dense[0,a,rows,cols];p1=planner.dense[1,a,rows,cols]
                qs.append(edge_sum(rows,cols,p0,p1,links,self.alphas[t+1],cost,self.bins,S))
            q=np.stack(qs,2);q[:,TERMINAL]=0.
            scores=(1-planner.grid[:,None,None])*q[...,0]+planner.grid[:,None,None]*q[...,1]
            action=scores.argmax(-1);self.actions[t,:self.bins]=action
            self.alphas[t,:self.bins]=np.take_along_axis(q,action[...,None,None],2)[:,:,0]
        joint=planner.world.prior[:,None]*planner.world.initial
        p=np.divide(joint[1],joint.sum(0),out=np.full(S,.5),where=joint.sum(0)>0)
        self.initial_nodes=best_nodes(p[None],np.arange(S),*hulls(self.alphas[0]))[0]
        self.fitted_mortality=-float(np.sum(joint.T*self.alphas[0,self.initial_nodes,np.arange(S)]))
        anchor_value=-float(np.sum(joint.T*self.anchor_alpha[0,planner.initial_index(),np.arange(S)]))
        self.anchor_fitted_mortality=anchor_value
        if retain_anchor:assert self.fitted_mortality<=anchor_value+1e-10

    def new_links(self,a,rows,cols,envelope):
        planner=self.planner;p0=planner.dense[0,a,rows,cols];p1=planner.dense[1,a,rows,cols]
        grid=planner.grid[:,None];den=(1-grid)*p0+grid*p1
        post=np.divide(grid*p1,den,out=np.broadcast_to(grid,den.shape).copy(),where=den>1e-30)
        return best_nodes(post,cols,*envelope)

    def links(self,t,a,rows,cols,envelope=None):
        if envelope is None:envelope=hulls(self.alphas[t+1])
        new=self.new_links(a,rows,cols,envelope)
        if not self.retain_anchor:return new
        old=self.planner.update_index(a,self.planner.grid[:,None],rows[None],cols[None])+self.bins
        return np.concatenate([new,old],axis=0)

    def evaluate(self,kernels,prior,initial,horizon=None):
        # Evaluation-only caller may supply true kernels; never changes policies.
        horizon=self.horizon if horizon is None else horizon
        d=np.zeros((len(kernels),self.nodes,S));death=0.;discharge=0.
        for u in range(len(kernels)):d[u,self.initial_nodes,np.arange(S)]=prior[u]*initial[u]
        for step in range(horizon):
            t=step if step<self.horizon else 0;envelope=hulls(self.alphas[t+1]);nxt=np.zeros_like(d)
            for a in range(A):
                total=sum(ps[a] for ps in kernels).tocsr();rows=np.repeat(np.arange(S),np.diff(total.indptr));cols=total.indices
                links=self.links(t,a,rows,cols,envelope)
                for u,ps in enumerate(kernels):
                    prob=np.asarray(ps[a][rows,cols]).ravel()
                    part,dead,discharged=scatter(d[u],self.actions[t],rows,cols,prob,links,a,TERMINAL)
                    nxt[u]+=part;death+=dead;discharge+=discharged
            d=nxt
        return dict(mortality=float(death),discharge=float(discharge),**{'return':float(discharge-death)})
