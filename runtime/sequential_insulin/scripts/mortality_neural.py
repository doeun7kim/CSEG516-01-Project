# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Matched neural mortality training. True reward is retained for evaluation."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,copy,json,time
import numpy as np
import pandas as pd
import torch
from torch import nn
from experiment_utils import ROOT,write_json,stamp,digest
from sparse_model_cases import case
from uc_latent import split_episodes
from three_recurrent import HistoryIQL,sequences,losses,monte_carlo
from causal_dqn import CausalQ,loss as causal_loss


def train(c,kind,out,steps=6000,config=None):
    if (out/'fit_completed.json').exists():return
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    if config is None:
        if kind=='iql':config=dict(mode='iql',recurrent=True)
        elif kind=='rnn_fqi':config=dict(mode='fqi',recurrent=True)
        else:
            old=json.loads((ROOT/'reports/anchor6/development_selection.json').read_text())
            config=old['condition_neural_baselines'][f"{c['profile']}:{c['rho']:g}"]['causal_dqn']
    mode=config['mode'];recurrent=config['recurrent']
    seed=c['seed']+(0 if kind=='iql' else 772)
    torch.set_num_threads(2);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    data=dict(c['data']);data['r']=np.minimum(c['data']['r'],0.)
    # Termination and episode boundaries are preserved, including discharged patients.
    tr=tuple(t.to(device) for t in sequences(split_episodes(data,0,16000)))
    va=tuple(t.to(device) for t in sequences(split_episodes(data,16000,20000)))
    model=(HistoryIQL() if kind=='iql' else CausalQ(recurrent)).to(device);target=copy.deepcopy(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4);trace=[]
    for step in range(1,steps+1):
        ix=rng.integers(0,16000,128);batch=tuple(t[ix] for t in tr)
        err=losses(model,target,batch,.7,30.)[0] if kind=='iql' else causal_loss(model,target,batch,mode)
        optimizer.zero_grad();err.backward();nn.utils.clip_grad_norm_(model.parameters(),10.);optimizer.step()
        with torch.no_grad():
            for online,ema in zip(model.parameters(),target.parameters()):ema.mul_(.995).add_(online,alpha=.005)
        if step==1 or step%1000==0:
            with torch.no_grad():
                batch=tuple(t[:1024] for t in va)
                val=losses(model,target,batch,.7,30.)[0] if kind=='iql' else causal_loss(model,target,batch,mode)
            record=dict(step=step,train=float(err.detach()),validation=float(val),seconds=time.monotonic()-start)
            trace.append(record);print(record,flush=True)
        if step in [2000,6000] or step==steps:
            snapshot={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(dict(model=snapshot,kind=kind,mode=mode,recurrent=recurrent,step=step),out/f'step_{step}.pt')
    write_json(out/'fit_completed.json',stamp(kind=kind,config=config,steps=steps,device=device,
        source_sha256=digest(__file__),true_evaluation_done=False,trace=trace,seconds=time.monotonic()-start,
        reward='-1 on observed death, 0 otherwise; original terminal flag unchanged'))


def evaluate(c,kind,out,steps=(2000,6000),episodes=200000):
    if (out/'completed.json').exists():return
    rows=[]
    for step in steps:
        ckpt=torch.load(out/f'step_{step}.pt',weights_only=True,map_location='cpu')
        model=HistoryIQL() if kind=='iql' else CausalQ(ckpt['recurrent']);model.load_state_dict(ckpt['model'])
        values=[]
        for block in range(episodes//20000):
            ret,_=monte_carlo(c['env'],model,n=20000,seed=97000000+100*c['seed']+block)
            values.append(ret.astype(np.int8))
        ret=np.concatenate(values);np.savez_compressed(out/f'outcomes_{step}.npz',returns=ret)
        rows.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],method=f'{kind}_death_{step}',
            **{'return':float(ret.mean()),'mortality':float((ret<0).mean()),'discharge':float((ret>0).mean()),
               'unresolved':float((ret==0).mean()),'eval_episodes':len(ret)}))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    write_json(out/'completed.json',stamp(rows=len(rows)))
    print('MORTALITY_NEURAL_COMPLETE',c['profile'],c['rho'],c['seed'],kind,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--count',type=int,default=3)
    p.add_argument('--kind',choices=['iql','rnn_fqi','causal_dqn'],required=True);a=p.parse_args()
    c=case(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']),a.count)
    out=ROOT/'results/anchor7/mortality_neural'/c['profile']/c['suffix']/a.kind
    train(c,a.kind,out);evaluate(c,a.kind,out)
