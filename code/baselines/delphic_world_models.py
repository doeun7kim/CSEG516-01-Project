# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Delphic Appendix-C specialization, vectorized across independent worlds.

The original neural variational objective and 200-quantile heads are retained.
Bootstraps resample episodes. Prior variance is sampled per latent coordinate.
Tabular finite-horizon CQL replaces the paper's d3rlpy optimizer; this is an
explicit independent adaptation, not a reproduction of published numbers.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import argparse,time,copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from experiment_utils import ROOT,STUDY,write_json,stamp,digest
from run_delphic_variational import VariationalWorld,encoded_data
from three_common import environment,expanded
from three_recurrent import STATE_FEATURES
from sepsis_core import S,A,C,EmpiricalModel
from uc_latent import split_episodes,penalized_cql_policy

class ParallelMLP(nn.Module):
    def __init__(self,networks,widths,maps=None):
        super().__init__();self.weights=nn.ParameterList();self.biases=nn.ParameterList()
        for j,(a,b) in enumerate(zip(widths[:-1],widths[1:])):
            w=torch.zeros(len(networks),a,b);bias=torch.zeros(len(networks),1,b)
            for k,net in enumerate(networks):
                layer=net[2*j];ii=np.arange(layer.in_features);oo=np.arange(layer.out_features)
                if maps is not None:ii,oo=maps(k,j,ii,oo)
                w[k][torch.as_tensor(ii)[:,None],torch.as_tensor(oo)[None]]=layer.weight.detach().T
                bias[k,0,oo]=layer.bias.detach()
            self.weights.append(nn.Parameter(w));self.biases.append(nn.Parameter(bias))
    def forward(self,x,mean_last=False):
        for j,(w,b) in enumerate(zip(self.weights,self.biases)):
            if mean_last and j==len(self.weights)-1:w=w.mean(-1,keepdim=True);b=b.mean(-1,keepdim=True)
            x=torch.bmm(x,w)+b
            if j<len(self.weights)-1:x=F.relu(x)
        return x

class ParallelWorlds(nn.Module):
    def __init__(self,seed,worlds=10,boots=5):
        super().__init__();self.k=worlds*boots;self.dims=[];nets=[];variances=[]
        for wi in range(worlds):
            dim=[1,2,4,8,16][wi%5]
            variance=np.random.default_rng(seed*100+wi).choice([1.,.1,.01],dim)
            for bi in range(boots):
                torch.manual_seed(seed*10000+wi*100+bi);nets.append(VariationalWorld(dim,1.))
                self.dims.append(dim);variances.append(np.r_[variance,np.ones(16-dim)])
        def encmap(k,j,ii,oo):
            return ii,np.r_[np.arange(self.dims[k]),16+np.arange(self.dims[k])] if j==3 else oo
        self.encoder=ParallelMLP([m.encoder for m in nets],[580,128,64,32,32],encmap)
        self.behavior=ParallelMLP([m.behavior for m in nets],[35,32,64,128,8])
        self.qnet=ParallelMLP([m.qnet for m in nets],[43,32,64,128,200])
        self.register_buffer('variance',torch.tensor(np.stack(variances),dtype=torch.float32)[:,None])
        self.register_buffer('mask',torch.tensor(np.arange(16)[None]<np.array(self.dims)[:,None],dtype=torch.float32)[:,None])
        self.register_buffer('tau',(torch.arange(200)+.5)/200)
        self.reference=nets
    def loss(self,tr,state,action,target,noise=True):
        mu,lv=self.encoder(tr).chunk(2,-1);lv=lv.clamp(-8,4)
        z=(mu+(.5*lv).exp()*(torch.randn_like(mu) if noise else 0))*self.variance.sqrt()*self.mask
        kl=(.5*(mu.square()+lv.exp()-1-lv)*self.mask).sum(-1).mean(-1)
        logits=self.behavior(torch.cat([state,z],-1))
        q=self.qnet(torch.cat([state,F.one_hot(action,A).float(),z],-1))
        error=target[...,None]-q
        qr=torch.maximum(self.tau*error,(self.tau-1)*error).mean((-1,-2))
        ce=F.cross_entropy(logits.transpose(1,2),action,reduction='none').mean(-1)
        return qr+.1*ce+.01*kl,qr,ce,kl
    def mean_q(self,state,action,z):
        return self.qnet(torch.cat([state,F.one_hot(action,A).float(),z],-1),mean_last=True).squeeze(-1).clamp(-1,1)

def check_vectorization():
    model=ParallelWorlds(997,worlds=5,boots=1)
    # Match independent unit-prior networks before testing vectorization.
    model.variance.fill_(1.)
    tr=torch.randn(5,7,580);s=torch.randn(5,7,19);a=torch.randint(8,(5,7));y=torch.randn(5,7)
    got=model.loss(tr,s,a,y,False)[0]
    expected=torch.stack([m.loss(tr[k],s[k],a[k],y[k],False)[0] for k,m in enumerate(model.reference)])
    error=float((got-expected).abs().max());assert error<2e-6,(got,expected)
    got.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    return error

def gpu_data(data,device):
    d=encoded_data(data,STATE_FEATURES)
    return {k:torch.as_tensor(v,device=device) for k,v in d.items()}

def batch(d,ep,generator,deterministic=False):
    length=d['length'][ep];tt=(torch.rand(ep.shape,device=ep.device,generator=generator)*length).long()
    ind=d['index'][ep,tt]
    return d['enc'][ep],d['state'][ind],d['action'][ind],d['return'][ind]

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--shock',type=float,default=0.);p.add_argument('--profile',default='main');p.add_argument('--epochs',type=int,default=50);p.add_argument('--check-only',action='store_true');args=p.parse_args()
    torch.set_num_threads(2);error=check_vectorization()
    if args.check_only:print('vectorized objective and finite gradients verified',error);return
    seed=args.seed if args.seed is not None else 1200+int(os.environ['SLURM_ARRAY_TASK_ID'])
    out=STUDY/args.profile/f'shock_{args.shock:g}'/f'seed_{seed}'/'delphic';out.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():raise RuntimeError('Existing model')
    started=time.time();device='cuda' if torch.cuda.is_available() else 'cpu';env=environment(args.shock,out)
    data=env.generate(20000,seed*1000+1,'persistent',1.);trdata=split_episodes(data,0,16000);vadata=split_episodes(data,16000,20000)
    tr=gpu_data(trdata,device);va=gpu_data(vadata,device);model=ParallelWorlds(seed).to(device);del model.reference
    torch.manual_seed(seed);gen=torch.Generator(device=device).manual_seed(seed*103+7)
    opt=torch.optim.Adam(model.parameters(),lr=.001);k=model.k
    episodes=torch.randint(16000,(k,16000),generator=gen,device=device)
    best=torch.full((k,),float('inf'),device=device);stale=torch.zeros(k,device=device,dtype=torch.long);done=torch.zeros(k,device=device,dtype=torch.bool)
    beststate=copy.deepcopy(model.state_dict());trace=[]
    for epoch in range(args.epochs):
        model.train();order=torch.rand((k,16000),generator=gen,device=device).argsort(-1);episodes=episodes.gather(1,order)
        for begin in range(0,16000,256):
            loss,*_=model.loss(*batch(tr,episodes[:,begin:begin+256],gen));opt.zero_grad();(loss*(~done)).sum().backward()
            # Independent clipping preserves the per-network optimizer update.
            norm=torch.zeros(k,device=device)
            for param in model.parameters():norm+=param.grad.flatten(1).square().sum(1)
            factor=(10/norm.sqrt().clamp_min(1e-12)).clamp(max=1)
            for param in model.parameters():param.grad*=factor.reshape(k,*([1]*(param.ndim-1)))
            opt.step()
        model.eval();score=torch.zeros(k,device=device);vgen=torch.Generator(device=device).manual_seed(9173)
        with torch.no_grad():
            for begin in range(0,4000,256):
                ep=torch.arange(begin,min(begin+256,4000),device=device).expand(k,-1)
                loss,*_=model.loss(*batch(va,ep,vgen),noise=False);score+=loss*ep.shape[1]/4000
            improved=(score<best-1e-5)&(~done);best[improved]=score[improved];stale[improved]=0;stale[~improved]+=1
            for name,value in model.state_dict().items():
                if value.ndim and value.shape[0]==k:beststate[name][improved]=value[improved]
            done|=(stale>=6)&(epoch>=10)
        trace.append(dict(epoch=epoch,validation=score.cpu().tolist(),done=int(done.sum()),seconds=time.time()-started))
        print(epoch,float(score.mean()),int(done.sum()),round(time.time()-started,1),flush=True)
        if bool(done.all()):break
    model.load_state_dict(beststate);model.eval();torch.save(dict(state={n:v.cpu() for n,v in beststate.items()},seed=seed,args=vars(args)),out/'worlds.pt')
    model.to(device);pred=[];gen.manual_seed(seed*107+11)
    zz=torch.randn((k,32,16),device=device,generator=gen)*model.variance.sqrt()*model.mask
    with torch.no_grad():
        for begin in range(0,S*A,128):
            index=np.arange(begin,min(begin+128,S*A));ss=index//A;aa=index%A;b=len(index)
            state=torch.tensor(STATE_FEATURES[ss],device=device).repeat_interleave(32,0)[None].expand(k,-1,-1)
            action=torch.tensor(aa,device=device).repeat_interleave(32)[None].expand(k,-1)
            pred.append(model.mean_q(state,action,zz.repeat(1,b,1)).reshape(k,b,32).mean(-1).cpu().numpy())
    predictions=np.concatenate(pred,1).reshape(10,5,S,A);world_mean=predictions.mean(1);uncertainty=world_mean.var(0)
    empirical=EmpiricalModel(trdata);validation=EmpiricalModel(vadata);bc=empirical.pb[0]
    centered=world_mean-(world_mean*bc).sum(-1,keepdims=True);relative=centered.var(0)
    np.savez_compressed(out/'uncertainty.npz',predictions=predictions,delphic=uncertainty,centered=relative,epistemic=predictions.var(1).mean(0))
    policies={};scores={}
    for alpha in [0.,.1,1.]:
        for lam in [.001,.01,.1,1.,10.]:
            for name,pen in [('Delphic',uncertainty),('Delphic_centered',relative)]:
                key=f'{name}_A{alpha:g}_L{lam:g}';pi=penalized_cql_policy(empirical,20,alpha,np.broadcast_to(lam*pen,(20,S,A)));policies[key]=pi
                vv=validation.fit_value(expanded(pi),20);scores[key]=float(vv[0,vadata['initial_s']].mean())
    selected={name:max([key for key in scores if key.startswith(name+'_A')],key=scores.get) for name in ['Delphic','Delphic_centered']}
    np.savez_compressed(out/'policies.npz',**{name:policies[key] for name,key in selected.items()})
    write_json(out/'frozen.json',stamp(selected=selected,observed_validation_scores=scores,trace=trace,vectorization_max_error=error,source_sha256=digest(__file__),adaptation='Appendix-C prior-integrated uncertainty with tabular finite-horizon CQL; per-coordinate prior variance and disjoint policy training/validation'))
    metrics={name:env.evaluate(expanded(policies[key]),'persistent')['return'] for name,key in selected.items()}
    write_json(out/'completed.json',stamp(seed=seed,shock=args.shock,metrics=metrics,seconds=time.time()-started,device=device))
    print(metrics,flush=True)

if __name__=='__main__':main()
