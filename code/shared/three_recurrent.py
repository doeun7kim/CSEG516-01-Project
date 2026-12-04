"""Observed-history implicit Q-learning, independent of latent dynamics fitting."""
import os
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sepsis_core import FEATURES,S,A,REWARD,TERMINAL,categorical

STATE_FEATURES=np.concatenate([np.eye(card)[FEATURES[:,j]] for j,card in enumerate((3,3,2,5,2,2,2))],axis=1).astype(np.float32)

def sequences(data,actions=True,horizon=20):
    n=len(data['initial_s']);state=np.zeros((n,horizon+1),dtype=np.int64);previous=np.zeros((n,horizon+1,A+1),dtype=np.float32)
    state[:,0]=data['initial_s'];ep,tt=data['episode'],data['t'];state[ep,tt]=data['s'];state[ep,tt+1]=data['ns']
    if actions:previous[ep,tt+1,data['a']]=1
    previous[ep,tt+1,-1]=data['r']
    time=np.broadcast_to(np.arange(horizon+1,dtype=np.float32)[None,:,None]/horizon,(n,horizon+1,1))
    x=np.concatenate([STATE_FEATURES[state],previous,time],-1)
    aa=np.zeros((n,horizon),dtype=np.int64);rr=np.zeros((n,horizon),dtype=np.float32);mask=np.zeros((n,horizon),dtype=np.float32);cont=np.zeros_like(mask)
    aa[ep,tt]=data['a'];rr[ep,tt]=data['r'];mask[ep,tt]=1;cont[ep,tt]=(~data['done'])&(tt<horizon-1)
    return tuple(torch.from_numpy(v) for v in [x,aa,rr,mask,cont])

class HistoryIQL(nn.Module):
    def __init__(self,hidden=64,recurrent=True):
        super().__init__();self.hidden=hidden;self.recurrent=recurrent
        self.encoder=nn.GRU(29,hidden,batch_first=True) if recurrent else nn.Sequential(nn.Linear(29,hidden),nn.ReLU(),nn.Linear(hidden,hidden),nn.ReLU())
        self.q1=nn.Sequential(nn.Linear(hidden,64),nn.ReLU(),nn.Linear(64,A))
        self.q2=nn.Sequential(nn.Linear(hidden,64),nn.ReLU(),nn.Linear(64,A))
        self.value=nn.Sequential(nn.Linear(hidden,64),nn.ReLU(),nn.Linear(64,1))
        self.actor=nn.Sequential(nn.Linear(hidden,64),nn.ReLU(),nn.Linear(64,A))
    def forward(self,x,hidden=None):
        if self.recurrent:z,h=self.encoder(x,hidden)
        else:z,h=self.encoder(x),None
        return self.q1(z),self.q2(z),self.value(z).squeeze(-1),self.actor(z),h

def losses(model,target,batch,expectile=.7,beta=30.):
    x,action,reward,mask,cont=batch
    q1,q2,v,logit,_=model(x)
    with torch.no_grad():
        tq1,tq2,tv,_,_=target(x);qt=torch.minimum(tq1,tq2)[:,:-1].gather(-1,action[...,None]).squeeze(-1)
        backup=reward+cont*tv[:,1:].clamp(-1,1)
        advantage=qt-v[:,:-1].detach();weight=torch.exp(beta*advantage).clamp(max=100.)
    pred1=q1[:,:-1].gather(-1,action[...,None]).squeeze(-1);pred2=q2[:,:-1].gather(-1,action[...,None]).squeeze(-1)
    norm=mask.sum();qloss=(((pred1-backup)**2+(pred2-backup)**2)*mask).sum()/norm
    diff=qt-v[:,:-1];vloss=(torch.where(diff>0,expectile,1-expectile)*diff.square()*mask).sum()/norm
    ce=F.cross_entropy(logit[:,:-1].reshape(-1,A),action.reshape(-1),reduction='none').reshape_as(mask)
    aloss=(weight*ce*mask).sum()/(weight*mask).sum().clamp_min(1)
    return qloss+vloss+aloss,{'q':qloss,'v':vloss,'actor':aloss}

def train_iql(train,val,seed,steps=6000,expectile=.7,beta=30.,actions=True,recurrent=True,checkpoint=None):
    torch.manual_seed(seed);torch.set_num_threads(2);rng=np.random.default_rng(seed)
    tr=sequences(train,actions);va=sequences(val,actions);model=HistoryIQL(recurrent=recurrent);target=copy.deepcopy(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);trace=[]
    for step in range(1,steps+1):
        ix=rng.integers(0,len(tr[0]),128);batch=tuple(t[ix] for t in tr)
        loss,parts=losses(model,target,batch,expectile,beta);optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),10);optimizer.step()
        with torch.no_grad():
            for online,ema in zip(model.parameters(),target.parameters()):ema.mul_(.995).add_(online,alpha=.005)
        if step==1 or step%500==0:
            with torch.no_grad():_,vl=losses(model,target,tuple(t[:1024] for t in va),expectile,beta)
            entry={'step':step,'train':{k:float(v.detach()) for k,v in parts.items()},'validation':{k:float(v) for k,v in vl.items()}};trace.append(entry);print(entry,flush=True)
        if checkpoint is not None and (step%2000==0 or step==steps):
            torch.save({'model':model.state_dict(),'target':target.state_dict(),'step':step,'expectile':expectile,'beta':beta,'actions':actions,'recurrent':recurrent,'trace':trace},checkpoint/f'step_{step}.pt')
    return model,trace

def monte_carlo(env,model,n=100000,seed=19073,actor=True,actions=True):
    """Common random numbers by episode/time; never updates the trained model."""
    torch.set_num_threads(2);model.eval();rng=np.random.default_rng(seed);u=rng.choice(2,n,p=env.pu)
    state=categorical(env.initial[u],rng.random(n));active=np.ones(n,dtype=bool);ret=np.zeros(n);hidden=None;previous=np.zeros((n,A+1),dtype=np.float32)
    for t in range(env.horizon):
        # Consume a full n-vector even for terminated episodes for paired CRN.
        uniform=rng.random(n)
        x=np.concatenate([STATE_FEATURES[state],previous,np.full((n,1),t/env.horizon,dtype=np.float32)],-1)
        with torch.no_grad():q1,q2,_,logits,hidden=model(torch.from_numpy(x[:,None]),hidden)
        choice=logits[:,0].argmax(-1).numpy() if actor else torch.minimum(q1[:,0],q2[:,0]).argmax(-1).numpy()
        ix=np.flatnonzero(active);ss=state[ix];aa=choice[ix]
        kk=(uniform[ix,None]>env.cdf[u[ix],aa,ss]).sum(1);ns=env.dest[u[ix],aa,ss,kk]
        reward=REWARD[ns];ret[ix]+=reward;state[ix]=ns;previous[:]=0
        if actions:previous[ix,aa]=1
        previous[ix,-1]=reward;active[ix[TERMINAL[ns]]]=False
        if not active.any():break
    return ret,{'return':float(ret.mean()),'mc_se':float(ret.std(ddof=1)/np.sqrt(n)),'mortality':float((ret<0).mean()),'discharge':float((ret>0).mean()),'eval_episodes':n}
