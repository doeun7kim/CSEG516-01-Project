# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Independent Delphic variational-world / tabular-CQL specialization.

Uses the paper's encoder/decoder widths, 200 quantiles, latent dimensionality /
prior-variance diversity, episode bootstraps, and Appendix-C prior-Q alternative.
The finite-horizon CQL planner is solved tabularly, not d3rlpy. This is an
auditable adaptation, not an official-code or published-number reproduction.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import argparse, json, copy, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sepsis_core import SepsisEnvironment, EmpiricalModel, S,A,C,FEATURES
from uc_latent import split_episodes, penalized_cql_policy

def mlp(inp, widths, out):
    layers=[]
    for width in widths:layers.extend([nn.Linear(inp,width),nn.ReLU()]);inp=width
    layers.append(nn.Linear(inp,out));return nn.Sequential(*layers)

class VariationalWorld(nn.Module):
    def __init__(self, dim, variance, d=19, horizon=20):
        super().__init__();self.dim=dim;self.variance=variance
        self.encoder=mlp(horizon*(d+A+2),(128,64,32),2*dim)
        self.behavior=mlp(d+dim,(32,64,128),A)
        self.qnet=mlp(d+A+dim,(32,64,128),200)
        self.register_buffer('tau',(torch.arange(200)+.5)/200)
    def latent(self, trajectory, noise=True):
        mu,lv=self.encoder(trajectory).chunk(2,-1);lv=lv.clamp(-8,4)
        eps=torch.randn_like(mu) if noise else torch.zeros_like(mu)
        z=(mu+(lv*.5).exp()*eps)*self.variance**.5
        kl=.5*(mu.square()+lv.exp()-1-lv).sum(-1).mean()
        return z,kl
    def loss(self, trajectory, state, action, target, noise=True):
        z,kl=self.latent(trajectory,noise)
        logits=self.behavior(torch.cat([state,z],-1))
        quantiles=self.qnet(torch.cat([state,F.one_hot(action,A).float(),z],-1))
        error=target[:,None]-quantiles
        qr=torch.maximum(self.tau*error,(self.tau-1)*error).mean()
        ce=F.cross_entropy(logits,action)
        return qr+.1*ce+.01*kl,qr,ce,kl
    def mean_q(self, state, action, z):
        x=torch.cat([state,F.one_hot(action,A).float(),z],-1)
        x=self.qnet[:-1](x);last=self.qnet[-1]
        # Exactly the average of the 200 linear quantile heads.
        return F.linear(x,last.weight.mean(0,keepdim=True),last.bias.mean().reshape(1)).squeeze(-1).clamp(-1,1)

def encoded_data(data,features,h=20):
    n=len(data['initial_s']);d=features.shape[1]
    enc=np.zeros((n,h,d+A+2),dtype=np.float32)
    e,t=data['episode'],data['t'];enc[e,t,:d]=features[data['s']]
    enc[e,t,d+data['a']]=1;enc[e,t,d+A]=data['r'];enc[e,t,-1]=1
    idx=np.zeros((n,h),dtype=np.int64);idx[e,t]=np.arange(len(e))
    ret=np.zeros((n,h),dtype=np.float32);ret[e,t]=data['r'];ret=np.cumsum(ret[:,::-1],axis=1)[:,::-1].copy()
    return {'enc':torch.from_numpy(enc.reshape(n,-1)),'index':idx,'length':np.bincount(e,minlength=n),
            'state':torch.from_numpy(features[data['s']]),'action':torch.from_numpy(data['a'].astype(np.int64)),
            'return':torch.from_numpy(ret[e,t])}

def batch(d,ep,rng,deterministic=False):
    tt=(rng.random(len(ep))*d['length'][ep]).astype(int)
    ind=d['index'][ep,tt]
    return d['enc'][ep],d['state'][ind],d['action'][ind],d['return'][ind]

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--phase',default='development');p.add_argument('--episodes',type=int,default=20000);p.add_argument('--mode',default='persistent');p.add_argument('--strength',type=float,default=1.);p.add_argument('--worlds',type=int,default=10);p.add_argument('--bootstraps',type=int,default=5);p.add_argument('--epochs',type=int,default=50);p.add_argument('--prior-samples',type=int,default=32)
    args=p.parse_args();seed=args.seed if args.seed is not None else int(os.environ['SLURM_ARRAY_TASK_ID']);torch.set_num_threads(2)
    root=Path(__file__).resolve().parents[1];out=root/'results/uc_delphic_variational'/args.phase/f'{args.mode}_uc{args.strength:g}_n{args.episodes}'/f'seed_{seed:03d}';out.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.csv').exists():raise RuntimeError('Run exists')
    env=SepsisEnvironment(root/'data/processed/sepsis_source.npz');data=env.generate(args.episodes,seed*1000+int(args.mode=='persistent'),args.mode,args.strength)
    cut=int(.8*args.episodes);train=split_episodes(data,0,cut);val=split_episodes(data,cut,args.episodes)
    feat=np.concatenate([np.eye(card)[FEATURES[:,j]] for j,card in enumerate((3,3,2,5,2,2,2))],1).astype(np.float32)
    tr=encoded_data(train,feat);va=encoded_data(val,feat);predictions=[];logs=[];started=time.time()
    for wi in range(args.worlds):
        dim=[1,2,4,8,16][wi%5];variance=[1.,.1,.01][(wi//5+wi)%3];boots=[]
        for bi in range(args.bootstraps):
            initseed=seed*10000+wi*100+bi;torch.manual_seed(initseed);rng=np.random.default_rng(initseed)
            model=VariationalWorld(dim,variance);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
            episodes=rng.integers(0,cut,cut);best=float('inf');stale=0;beststate=None;trace=[]
            for epoch in range(args.epochs):
                model.train();rng.shuffle(episodes);total=0.
                for start in range(0,cut,256):
                    ep=episodes[start:start+256]
                    loss,*_=model.loss(*batch(tr,ep,rng));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step();total+=float(loss.detach())*len(ep)
                model.eval();vrng=np.random.default_rng(9173);score=0.
                with torch.no_grad():
                    for start in range(0,len(val['initial_s']),512):
                        ep=np.arange(start,min(start+512,len(val['initial_s'])))
                        loss,qr,ce,kl=model.loss(*batch(va,ep,vrng),noise=False);score+=float(loss)*len(ep)
                score/=len(val['initial_s']);trace.append([epoch,total/cut,score,float(qr),float(ce),float(kl)])
                if score<best-1e-5:best=score;stale=0;beststate=copy.deepcopy(model.state_dict())
                else:stale+=1
                if stale>=6 and epoch>=10:break
            model.load_state_dict(beststate);model.eval()
            torch.save({'model':beststate,'dim':dim,'variance':variance,'args':vars(args),'seed':initseed},out/f'world_{wi}_bootstrap_{bi}.pt')
            # Prior integration uses fixed common Gaussian samples for every state/action.
            prng=np.random.default_rng(initseed+1);z=torch.from_numpy(prng.normal(size=(args.prior_samples,dim)).astype(np.float32)*variance**.5)
            pred=[]
            with torch.no_grad():
                all_s=np.repeat(np.arange(S),A);all_a=np.tile(np.arange(A),S)
                for start in range(0,S*A,256):
                    ss=all_s[start:start+256];aa=all_a[start:start+256];b=len(ss);m=args.prior_samples
                    fs=torch.from_numpy(feat[ss]).repeat_interleave(m,0);ac=torch.from_numpy(aa).repeat_interleave(m)
                    pred.append(model.mean_q(fs,ac,z.repeat(b,1)).reshape(b,m).mean(1).numpy())
            boots.append(np.concatenate(pred).reshape(S,A))
            logs.append({'world':wi,'bootstrap':bi,'dim':dim,'prior_variance':variance,'best_val':best,'epochs':len(trace),'trace':trace})
            (out/'training.json').write_text(json.dumps(logs,indent=2))
            print('WORLD',wi,'BOOT',bi,'EPOCHS',len(trace),'VAL',best,'SEC',round(time.time()-started),flush=True)
        predictions.append(np.stack(boots))
    predictions=np.stack(predictions);world_mean=predictions.mean(1);uncertainty=world_mean.var(0)
    empirical=EmpiricalModel(data);validation=EmpiricalModel(val);bc=empirical.pb[0]
    centered=world_mean-(world_mean*bc).sum(-1,keepdims=True);relative_uncertainty=centered.var(0)
    np.savez_compressed(out/'uncertainty.npz',predictions=predictions,delphic=uncertainty,centered=relative_uncertainty,epistemic=predictions.var(1).mean(0))
    policies={};scores={}
    for alpha in [0.,.1,1.]:
        for lam in [.001,.01,.1,1.,10.]:
            for centered in [False,True]:
                name=('centered_VAE' if centered else 'Delphic_VAE')+f'_A{alpha:g}_L{lam:g}'
                pen=relative_uncertainty if centered else uncertainty
                pi=penalized_cql_policy(empirical,env.horizon,alpha,np.broadcast_to(lam*pen,(env.horizon,S,A)))
                policies[name]=pi
                vv=validation.fit_value(np.broadcast_to(pi[:,None],(env.horizon,C,S,A)),env.horizon)
                scores[name]=float(vv[0,val['initial_s']].mean())
    for prefix in ['Delphic_VAE','centered_VAE']:
        key=max([k for k in scores if k.startswith(prefix)],key=scores.get);policies[prefix+'_validation_selected']=policies[key]
    np.savez_compressed(out/'policies.npz',**policies)
    (out/'selection.json').write_text(json.dumps({'fqe_scores':scores,'selected':{p:max([k for k in scores if k.startswith(p)],key=scores.get) for p in ['Delphic_VAE','centered_VAE']},'slurm_job_id':os.environ['SLURM_JOB_ID']},indent=2))
    # Evaluation starts only after training and policy selection are finished.
    rows=[]
    for name,pi in policies.items():
        rows.append({'seed':seed,'method':name,'mode':args.mode,'strength':args.strength,'episodes':args.episodes,'slurm_job_id':os.environ['SLURM_JOB_ID'],**env.evaluate(np.broadcast_to(pi[:,None],(env.horizon,C,S,A)),args.mode)})
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    (out/'run.json').write_text(json.dumps({'args':vars(args),'seed':seed,'slurm_job_id':os.environ['SLURM_JOB_ID'],'elapsed_seconds':time.time()-started},indent=2))
    print(pd.DataFrame(rows)[['method','return']].to_string(index=False),flush=True)
if __name__=='__main__':main()
