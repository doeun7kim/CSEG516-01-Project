# Project adapter for third_party/repositories/sequential_insulin/off-policy; upstream EM is external code.
"""Run the pinned Kausik repository's EM; attach the shared policy planner.

This reproduces the public latent-model fitting subroutine, not the whole
published OPE/clustering pipeline or its policy-gradient experiment.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import sys, argparse, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sepsis_core import SepsisEnvironment,EmpiricalModel,S,A,C
from uc_latent import LatentWorld,split_episodes,optimize_mean_worlds
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/off-policy/mcmix'))
import emalg
p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--phase',default='development');p.add_argument('--episodes',type=int,default=20000);p.add_argument('--mode',default='persistent');p.add_argument('--strength',type=float,default=1.)
args=p.parse_args();seed=args.seed if args.seed is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
OUT=ROOT/'results/uc_official_em'/args.phase/f'{args.mode}_uc{args.strength:g}_n{args.episodes}'/f'seed_{seed:03d}';OUT.mkdir(parents=True,exist_ok=True)
if (OUT/'metrics.csv').exists():raise RuntimeError('Completed run exists')
env=SepsisEnvironment(ROOT/'data/processed/sepsis_source.npz');data=env.generate(args.episodes,seed*1000+int(args.mode=='persistent'),args.mode,args.strength)
cut=int(.8*args.episodes);tr=split_episodes(data,0,cut);va=split_episodes(data,cut,args.episodes)
def pad(d):
    n=len(d['initial_s']);states=np.zeros((n,20),dtype=int);actions=np.zeros_like(states);ns=np.zeros_like(states)
    states[d['episode'],d['t']]=d['s'];actions[d['episode'],d['t']]=d['a'];ns[d['episode'],d['t']]=d['ns']
    lengths=np.bincount(d['episode'],minlength=n)
    for i,l in enumerate(lengths):
        states[i,l:]=ns[i,l-1];ns[i,l:]=ns[i,l-1]
    return states,actions,ns
ss,aa,nn=pad(tr)
worlds=[];info=[];start=time.time()
for restart in range(3):
    np.random.seed(seed*31+restart)
    resp=np.random.dirichlet([.5,.5],cut).T
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        model=emalg.getModelEstim(resp,ss,aa,nn,2,S,A,hard=False)
        resp,model,ll=emalg.em(resp,model,ss,aa,nn,np.zeros(cut),2,S,A,np.array([.5,.5]),max_iter=50,min_iter=10,reg=1,verbose=False,hard=False)
        behavior=emalg.getPolicyEstim(ss,aa,2,S,A,resp,hard=False)
        initial=emalg.getStartWeights(ss,resp,2,S,hard=False)
    assert np.isfinite(model).all() and np.isfinite(resp).all()
    w=LatentWorld(2,'empirical',seed=seed)
    w.prior=resp.mean(1);w.initial=initial;w.behavior=behavior
    w.tables=[sparse.csr_matrix(model[u].reshape(S*A,S)) for u in range(2)]
    w.make_kernels();val=w.posterior(va)[1].mean()
    worlds.append(w);info.append({'restart':restart,'val_ll':float(val),'prior':w.prior.tolist()})
    print(info[-1],flush=True)
best=int(np.argmax([x['val_ll'] for x in info]));bc=EmpiricalModel(data).bc(20)[:,0]
policies={}
for i,w in enumerate(worlds):policies[f'official_EM_restart{i}']=optimize_mean_worlds([w],bc,3)[0]
policies['official_EM_selected']=policies[f'official_EM_restart{best}']
np.savez_compressed(OUT/'policies.npz',**policies)
(OUT/'fit.json').write_text(json.dumps({'fits':info,'selected':best,'slurm_job_id':os.environ['SLURM_JOB_ID'],'source_commit':'ed813bf0dd2e6504677cf0056ffd3acbf62f9000','padding':'After termination repeat terminal state with action 0; zero continuation value.'},indent=2))
rows=[]
for name,pi in policies.items():
    rows.append({'seed':seed,'method':name,'mode':args.mode,'strength':args.strength,'episodes':args.episodes,'slurm_job_id':os.environ['SLURM_JOB_ID'],**env.evaluate(np.broadcast_to(pi[:,None],(20,C,S,A)),args.mode)})
pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
print(pd.DataFrame(rows)[['method','return']].to_string(index=False),flush=True);print('SECONDS',time.time()-start,flush=True)
