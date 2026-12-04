# Project adapter for third_party/repositories/sequential_insulin/off-policy; upstream EM is external code.
"""Audited public EM with normalized soft-mixture update and shared planners.

This is the published repository's global-confounder model-fitting component,
with documented numerical corrections; it is not its complete clustering/OPE
pipeline. All starts and model selection use observed train/validation logs.
"""
import os
assert os.environ.get('SLURM_JOB_ID'),'Use Slurm'
import sys,argparse,time,types,warnings
import numpy as np
import joblib
from scipy import sparse
from experiment_utils import ROOT,STUDY,REPORT,write_json,stamp,digest
from three_common import environment,expanded
from sepsis_core import S,A,EmpiricalModel
from uc_latent import LatentWorld,split_episodes,optimize_mean_worlds
from uc_belief import BeliefPlanner
from run_uc_belief import evaluate
from uc_blocks import observed_summary_initializations

def corrected_em():
    folder=ROOT/'vendor/off-policy/mcmix';sys.path.insert(0,str(folder));path=folder/'emalg.py';source=path.read_text()
    old='expect = np.exp(expectprobs - np.max(expectprobs))'
    assert old in source
    source=source.replace(old,'expect = np.exp(expectprobs - np.max(expectprobs, axis=0, keepdims=True))')
    old='prior = np.bincount(expect.argmax(0))/len(expect) #fix to soft prior'
    assert old in source
    source=source.replace(old,'prior = np.maximum(expect.mean(axis=1), 1e-12); prior /= prior.sum()')
    # Dynamically compiled audit copies cannot be re-imported by Numba's disk
    # cache on another Slurm process. Disable only cache persistence, not JIT.
    source=source.replace('cache=True','cache=False').replace('cache = True','cache = False')
    module=types.ModuleType('validation3_emalg');module.__file__=str(path)
    exec(compile(source,str(path),'exec'),module.__dict__)
    return module,source

def padded(d,h=20):
    n=len(d['initial_s']);ss=np.zeros((n,h),int);aa=np.zeros_like(ss);ns=np.zeros_like(ss)
    ep,tt=d['episode'],d['t'];ss[ep,tt]=d['s'];aa[ep,tt]=d['a'];ns[ep,tt]=d['ns'];length=np.bincount(ep,minlength=n)
    for i,l in enumerate(length):ss[i,l:]=ns[i,l-1];ns[i,l:]=ns[i,l-1]
    return ss,aa,ns

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--shock',type=float,default=0.);p.add_argument('--profile',default='main');args=p.parse_args();seed=args.seed if args.seed is not None else 1200+int(os.environ['SLURM_ARRAY_TASK_ID'])
    out=STUDY/args.profile/f'shock_{args.shock:g}'/f'seed_{seed}'/'kausik';out.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():raise RuntimeError('Existing model')
    start=time.time();em,source=corrected_em();(out/'emalg_corrected.py').write_text(source)
    env=environment(args.shock,out);data=env.generate(20000,seed*1000+1,'persistent',1.);tr=split_episodes(data,0,16000);va=split_episodes(data,16000,20000);ss,aa,ns=padded(tr)
    starts=[]
    for j in range(3):starts.append((f'random{j}',np.random.default_rng(seed*31+j).dirichlet([.5,.5],16000).T))
    for label,resp in observed_summary_initializations(tr):
        starts.append((label,resp.T if resp.shape[0]==16000 else resp))
    # Evaluate all observation-summary initializations by validation likelihood.
    worlds=[];info=[]
    for j,(label,resp) in enumerate(starts):
        np.random.seed(seed*31+j)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            model=em.getModelEstim(resp,ss,aa,ns,2,S,A,hard=False)
            resp,model,ll=em.em(resp,model,ss,aa,ns,np.zeros(len(ss)),2,S,A,np.array([.5,.5]),max_iter=50,min_iter=10,reg=1,verbose=False,hard=False)
            behavior=em.getPolicyEstim(ss,aa,2,S,A,resp,hard=False);initial=em.getStartWeights(ss,resp,2,S,hard=False)
        if not (np.isfinite(model).all() and np.isfinite(resp).all()):raise FloatingPointError(label)
        world=LatentWorld(2,'empirical',seed=seed);world.prior=resp.mean(1);world.initial=initial;world.behavior=behavior
        world.tables=[sparse.csr_matrix(model[u].reshape(S*A,S)) for u in range(2)];world.make_kernels();score=float(world.posterior(va)[1].mean())
        worlds.append(world);info.append(dict(start=label,val_ll=score,prior=world.prior.tolist()));print(info[-1],flush=True)
    best=int(np.argmax([x['val_ll'] for x in info]));world=worlds[best];planner=BeliefPlanner(world,41);qmdp=planner.qmdp();bc=EmpiricalModel(tr).bc(20)[:,0];static=optimize_mean_worlds([world],bc,3)[0]
    np.savez_compressed(out/'policies.npz',qmdp=qmdp,static=static)
    joblib.dump(world,out/'world.joblib',compress=3)
    write_json(out/'frozen.json',stamp(fits=info,selected=best,selection='Observed validation likelihood',planner='QMDP; static-policy control also retained',original_hash=digest(ROOT/'vendor/off-policy/mcmix/emalg.py')))
    metrics={'Kausik_EM':evaluate(env,planner,qmdp)['return'],'Kausik_EM_static':env.evaluate(expanded(static),'persistent')['return']}
    write_json(out/'completed.json',stamp(metrics=metrics,seconds=time.time()-start,seed=seed,shock=args.shock));print(metrics,flush=True)

if __name__=='__main__':main()
