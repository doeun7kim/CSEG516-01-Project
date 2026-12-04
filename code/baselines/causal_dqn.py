# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Causal-DQN Algorithm 1 in the finite-action logged-history benchmark.

Not an Atari reproduction. Persistent latent histories differ from the paper's
Markov causal model, so its identification guarantee is not claimed here.
The known single-terminal reward permits the valid return floor -1, without
access to hidden U, logging propensities conditional on U, or simulator kernels.
"""
import os
import argparse,copy,time
import numpy as np,pandas as pd,torch
from torch import nn
from three_recurrent import sequences,monte_carlo
from sparse_model_cases import case
from sparse_planning import BatchEvaluator
from uc_latent import split_episodes
from sepsis_core import A
from experiment_utils import ROOT,write_json,stamp,digest


class CausalQ(nn.Module):
    def __init__(self,recurrent=True):
        super().__init__();self.recurrent=recurrent
        self.encoder=nn.GRU(29,64,batch_first=True) if recurrent else nn.Sequential(nn.Linear(20,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,A))
    def forward(self,x,hidden=None):
        if self.recurrent:z,h=self.encoder(x,hidden)
        else:z,h=self.encoder(torch.cat([x[...,:19],x[...,-1:]],-1)),None
        q=self.head(z)
        return q,q,q.max(-1).values,q,h


def loss(model,target,batch,mode):
    x,action,reward,mask,cont=batch;q=model(x)[0][:,:-1]
    with torch.no_grad():
        nextq=target(x)[0][:,1:]
        choice=model(x)[0][:,1:].argmax(-1,keepdim=True)
        nxt=nextq.gather(-1,choice)[...,0]
        if mode!='paper_minibatch':nxt=nxt.clamp(-1,1)
        factual=reward+cont*nxt
        if mode=='paper_minibatch':
            # The minibatch minimum approximates the global next-state minimum.
            lower=-1.+nxt.min(0).values
            lower=lower.clamp(min=-20);lower[-1]=-1.
            targets=lower[None,:,None].expand_as(q).clone()
        else:targets=torch.full_like(q,-1.)
        targets.scatter_(-1,action[...,None],factual[...,None])
    if mode=='fqi':err=(q.gather(-1,action[...,None])[...,0]-factual).square()
    else:err=(q-targets).square().sum(-1)
    return (err*mask).sum()/mask.sum()


def run():
    assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--count',type=int,default=1);p.add_argument('--steps',type=int,default=6000);args=p.parse_args()
    ix=args.index if args.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    modes=[('terminal',True),('terminal',False),('fqi',True),('paper_minibatch',True)]
    mode,recurrent=modes[ix//(5*args.count)];c=case(ix%(5*args.count),args.count)
    name=('RNN_' if recurrent else 'MLP_')+('FQI' if mode=='fqi' else 'CausalDQN_'+mode)
    out=ROOT/'results/anchor6/neural_baselines'/c['profile']/c['suffix']/name
    if (out/'completed.json').exists():return
    out.mkdir(parents=True,exist_ok=True);start=time.time();torch.set_num_threads(2)
    seed=c['seed']+772;torch.manual_seed(seed);rng=np.random.default_rng(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tr=tuple(t.to(device) for t in sequences(split_episodes(c['data'],0,16000)))
    va=tuple(t.to(device) for t in sequences(split_episodes(c['data'],16000,20000)))
    model=CausalQ(recurrent).to(device);target=copy.deepcopy(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);trace=[];snapshots={}
    for step in range(1,args.steps+1):
        indices=rng.integers(0,16000,128);batch=tuple(t[indices] for t in tr)
        err=loss(model,target,batch,mode);optimizer.zero_grad();err.backward();nn.utils.clip_grad_norm_(model.parameters(),10.);optimizer.step()
        with torch.no_grad():
            for online,ema in zip(model.parameters(),target.parameters()):ema.mul_(.995).add_(online,alpha=.005)
        if step==1 or step%500==0:
            with torch.no_grad():vl=float(loss(model,target,tuple(t[:1024] for t in va),mode))
            record=dict(step=step,train=float(err.detach()),validation=vl,seconds=time.time()-start);trace.append(record);print(record,flush=True)
        if step in [2000,6000] or step==args.steps:
            snapshot={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(dict(model=snapshot,recurrent=recurrent,mode=mode,step=step),out/f'step_{step}.pt');snapshots[step]=snapshot
    training_seconds=time.time()-start
    write_json(out/'frozen.json',stamp(method=name,mode=mode,recurrent=recurrent,train_episodes=16000,
        validation_episodes=4000,updates=args.steps,batch_episodes=128,device=device,
        train_seconds=training_seconds,source_sha256=digest(__file__),evaluation_performed=False,
        original_source='https://arxiv.org/abs/2510.21110',trace=trace,
        adaptation='Algorithm 1 all-action squared loss; state/time MLP or observed-history GRU; reward-floor and minibatch-minimum variants'))
    model=model.cpu();rows=[]
    for step,snapshot in snapshots.items():
        model.load_state_dict(snapshot);returns=[]
        for block in range(5):
            ret,unused=monte_carlo(c['env'],model,n=10000,seed=871091+block,actor=True)
            returns.append(ret)
        ret=np.concatenate(returns)
        rows.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],method=name+f'_{step}',
            **{'return':ret.mean(),'mortality':(ret<0).mean(),'discharge':(ret>0).mean(),'mc_se':ret.std(ddof=1)/np.sqrt(len(ret)),'eval_episodes':len(ret)}))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    write_json(out/'completed.json',stamp(seconds=time.time()-start,training_seconds=training_seconds))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=='__main__':run()
