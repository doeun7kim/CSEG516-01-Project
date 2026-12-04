"""Matched neural baselines on fresh logs; no policy-return evaluation."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import argparse,time,copy
import numpy as np,torch
from torch import nn
from v3_common import ROOT,write_json,stamp,digest
from anchor6_fresh_common import fresh_case,require_freeze
from uc_latent import split_episodes
from three_recurrent import HistoryIQL,sequences,losses
from anchor6_causal_dqn import CausalQ,loss as causal_loss


def train(kind,c):
    if kind=='iql':mode='iql';recurrent=True;steps=6000;seed=c['seed'];name='RNN_IQL'
    else:
        freeze=require_freeze();config=freeze['condition_neural_baselines'][f"{c['profile']}:{c['rho']:g}"][kind]
        mode=config['mode'];recurrent=config['recurrent'];steps=config['steps'];seed=c['seed']+772;name=kind
    out=c['root']/'neural'/name
    if (out/'fit_completed.json').exists():return
    out.mkdir(parents=True,exist_ok=True);start=time.time();torch.set_num_threads(2)
    torch.manual_seed(seed);rng=np.random.default_rng(seed);device='cuda' if torch.cuda.is_available() else 'cpu'
    tr=tuple(t.to(device) for t in sequences(split_episodes(c['data'],0,16000)))
    va=tuple(t.to(device) for t in sequences(split_episodes(c['data'],16000,20000)))
    model=(HistoryIQL() if kind=='iql' else CausalQ(recurrent)).to(device);target=copy.deepcopy(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);trace=[]
    for step in range(1,steps+1):
        ix=rng.integers(0,16000,128);batch=tuple(t[ix] for t in tr)
        err=losses(model,target,batch,.7,30.)[0] if kind=='iql' else causal_loss(model,target,batch,mode)
        optimizer.zero_grad();err.backward();nn.utils.clip_grad_norm_(model.parameters(),10.);optimizer.step()
        with torch.no_grad():
            for online,ema in zip(model.parameters(),target.parameters()):ema.mul_(.995).add_(online,alpha=.005)
        if step==1 or step%500==0:
            with torch.no_grad():
                batch=tuple(t[:1024] for t in va)
                vl=losses(model,target,batch,.7,30.)[0] if kind=='iql' else causal_loss(model,target,batch,mode)
            record=dict(step=step,train=float(err.detach()),validation=float(vl),seconds=time.time()-start);trace.append(record);print(record,flush=True)
        if step in [2000,6000] or step==steps:
            snapshot={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            torch.save(dict(model=snapshot,kind=kind,mode=mode,recurrent=recurrent,step=step),out/f'step_{step}.pt')
    write_json(out/'fit_completed.json',stamp(kind=kind,mode=mode,recurrent=recurrent,steps=steps,seconds=time.time()-start,
        device=device,source_sha256=digest(__file__),evaluation_removed=True,trace=trace,
        note='IQL equations, architecture, optimizer, minibatch rule and seed preserved; GPU arithmetic replaces CPU for both IQL snapshots.'))
    print('FRESH_NEURAL_FIT_ONLY',c['profile'],c['rho'],c['seed'],kind,time.time()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['iql','causal_dqn','rnn_fqi'],required=True);p.add_argument('--index',type=int);args=p.parse_args()
    c=fresh_case(args.index if args.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']))
    train(args.kind,c)
