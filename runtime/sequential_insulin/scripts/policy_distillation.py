"""Confidence/critic-aware compression of a history-dependent teacher policy.

Teacher agreement is selected using observed held-out histories. No evaluation
kernel, hidden label, or true policy return enters this module.
"""
import os
import numpy as np
import torch
from scipy.special import softmax
from sepsis_core import S,A
from reference_policy_fitting import dense_logs
from three_recurrent import STATE_FEATURES


def teacher_records(teacher,planner,data):
    d=dense_logs(data);n=len(d['s']);belief=planner.initial_index()[d['s'][:,0]]
    hidden=None;previous=np.zeros((n,A+1),np.float32);out=[]
    teacher.eval();torch.set_num_threads(2)
    for t in range(20):
        x=np.concatenate([STATE_FEATURES[d['s'][:,t]],previous,np.full((n,1),t/20,np.float32)],-1)
        with torch.no_grad():q1,q2,unused,logits,hidden=teacher(torch.from_numpy(x[:,None]),hidden)
        logits=logits[:,0].numpy();prob=softmax(logits,axis=-1)
        q=torch.minimum(q1[:,0],q2[:,0]).numpy()
        mask=d['mask'][:,t];episode=np.flatnonzero(mask)
        out.append(dict(t=t,episode=episode,cell=belief[mask]*S+d['s'][mask,t],
                        probability=prob[mask],q=q[mask],action=logits[mask].argmax(-1)))
        actual=d['a'][:,t]
        belief=planner.update_index(actual,planner.grid[belief],d['s'][:,t],d['ns'][:,t])
        previous.fill(0);previous[np.arange(n),actual]=1.;previous[:,-1]=d['r'][:,t]
    return out


def aggregate(records,bins,kind='probability',train_only=False):
    counts=np.zeros((20,bins,S,A));mass=np.zeros((20,bins,S,1))
    for r in records:
        keep=r['episode']<16000 if train_only else np.ones(len(r['episode']),bool)
        cell=r['cell'][keep];prob=r['probability'][keep];q=r['q'][keep]
        if kind=='vote':score=np.eye(A)[r['action'][keep]]
        elif kind=='probability':score=prob
        elif kind=='critic':
            # BC-regularized critic scores avoid a raw argmax over unsupported
            # IQL critic actions. This is a policy-compression heuristic.
            score=softmax(q/.1+np.log(np.maximum(prob,1e-8)),axis=-1)
        elif kind=='confidence':
            ordered=np.sort(prob,axis=-1)
            score=np.eye(A)[r['action'][keep]]*(ordered[:,-1]-ordered[:,-2])[:,None]
        else:raise ValueError(kind)
        for a in range(A):counts[r['t'],:,:,a]=np.bincount(cell,weights=score[:,a],minlength=bins*S).reshape(bins,S)
        mass[r['t'],:,:,0]=np.bincount(cell,weights=score.sum(-1),minlength=bins*S).reshape(bins,S)
    return counts,mass


def probabilities(counts,mass,weight,state_weight=2.):
    # A second, time-pooled conditional shares information across scarce late
    # episode cells while preserving the belief/state representation.
    state=counts.sum(1,keepdims=True);state=state/np.maximum(state.sum(-1,keepdims=True),1e-12)
    history=counts.sum(0,keepdims=True);history=history/np.maximum(history.sum(-1,keepdims=True),1e-12)
    posterior=counts+state_weight*state+weight*history
    den=posterior.sum(-1,keepdims=True)
    return np.divide(posterior,den,out=np.full_like(posterior,1/A),where=den>0),den


def compress(records,planner,fallback,kind='probability',select_pool=True):
    weights=[0.,1.,2.,8.,32.] if select_pool else [0.]
    counts,mass=aggregate(records,planner.bins,kind,True)
    losses=[]
    for weight in weights:
        prob,unused=probabilities(counts,mass,weight)
        total=0.;n=0
        for r in records:
            keep=r['episode']>=16000
            predicted=prob[r['t']].reshape(-1,A)[r['cell'][keep]]
            total-=float((r['probability'][keep]*np.log(np.maximum(predicted,1e-8))).sum())
            n+=int(keep.sum())
        losses.append(total/max(n,1))
    best=int(np.argmin(losses));weight=weights[best]
    counts,mass=aggregate(records,planner.bins,kind,False)
    prob,den=probabilities(counts,mass,weight)
    policy=prob.argmax(-1).astype(np.int8)
    policy=np.where(den[...,0]>0,policy,fallback).astype(np.int8)
    return policy,dict(kind=kind,selected_time_pool=weight,validation_cross_entropy=losses,
                       grid=weights,teacher_training_episodes=16000,distillation_episodes=20000)


def relative_improvement(models,reference,kappa=1.,margin=0.):
    values,q=models.reference(reference)
    advantage=q-values[:-1,...,None]
    score=advantage.mean(1)-kappa*advantage.std(1)
    is_reference=np.arange(models.actions)==reference[...,None]
    score-=margin*(~is_reference)
    policy=(score+1e-9*is_reference).argmax(-1).astype(np.int8)
    info=dict(kappa=kappa,margin=margin,changed_fraction=float((policy!=reference).mean()),
              guarantee='Both fitted models' if kappa>=1 else 'Empirical relaxation; not both-model safe')
    if kappa>=1:
        after,_=models.reference(policy,with_q=False)
        assert (after-values).min()>-1e-9
        info['fitted_gain']=models.initial_values(after-values).tolist()
    return policy,info
