import os
import argparse,json,time,copy
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sepsis_core import SepsisEnvironment,S,A,REWARD,TERMINAL,categorical
from uc_belief import BeliefPlanner

def evaluate(env,planner,policy,observational=False):
    b=planner.bins;idx=planner.initial_index();d=np.zeros((2,b,S))
    for u in range(2):d[u,idx,np.arange(S)]=env.pu[u]*env.initial[u]
    reward=death=discharge=0.
    transitions=[]
    for u in range(2):
        aa=[]
        for a in range(A):
            mat=env.kernels[u][a];rows=np.repeat(np.arange(S),np.diff(mat.indptr));cols=mat.indices
            post=planner.update_index(a,planner.grid[:,None],rows[None,:],cols[None,:],observational)
            aa.append((rows,cols,mat.data,post*S+cols[None,:]))
        transitions.append(aa)
    for t in range(len(policy)):
        nxt=np.zeros_like(d)
        for u in range(2):
            for a,(rows,cols,prob,dest) in enumerate(transitions[u]):
                mass=d[u][:,rows]*(policy[t][:,rows]==a)*prob[None,:]
                reward+=float((mass*REWARD[cols][None,:]).sum())
                death+=float((mass*(REWARD[cols]<0)[None,:]).sum())
                discharge+=float((mass*(REWARD[cols]>0)[None,:]).sum())
                nxt[u]+=np.bincount(dest.ravel(),weights=mass.ravel(),minlength=b*S).reshape(b,S)
        nxt[:,:,TERMINAL]=0;d=nxt
    return {'return':reward,'mortality':death,'discharge':discharge}

def mc_evaluate(env,planner,policy,n=50000):
    rng=np.random.default_rng(7701);latent=rng.choice(2,n,p=env.pu)
    state=categorical(env.initial[latent],rng.random(n));belief=planner.initial_index()[state]
    active=np.ones(n,dtype=bool);total=np.zeros(n)
    for t in range(len(policy)):
        ix=np.flatnonzero(active);s=state[ix];bb=belief[ix];u=latent[ix];action=policy[t,bb,s]
        kk=(rng.random(len(ix))[:,None]>env.cdf[u,action,s]).sum(1);ns=env.dest[u,action,s,kk]
        belief[ix]=planner.update_index(action,planner.grid[bb],s,ns)
        total[ix]+=REWARD[ns];state[ix]=ns;active[ix[TERMINAL[ns]]]=False
    return {'mean':float(total.mean()),'se':float(total.std(ddof=1)/np.sqrt(n)),'n':n}

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--source-phase',default='development_v2');p.add_argument('--phase',default='development');p.add_argument('--bins',type=int,default=41);p.add_argument('--mc',action='store_true')
    args=p.parse_args();seed=args.seed if args.seed is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    root=Path(__file__).resolve().parents[1];base=root/'results/uc_followup'/args.source_phase/'persistent_uc1_n20000'/f'seed_{seed:03d}'
    out=root/'results/uc_belief'/args.phase/f'bins_{args.bins}'/f'seed_{seed:03d}';out.mkdir(parents=True,exist_ok=True)
    worlds=joblib.load(base/'worlds.joblib');eligible=[i for i,w in enumerate(worlds) if w.k==2]
    best=max(eligible,key=lambda i:worlds[i].val_mean);world=worlds[best];world.make_kernels()
    planner=BeliefPlanner(world,args.bins);policy,fitted=planner.plan();qmdp=planner.qmdp()
    np.savez_compressed(out/'policies.npz',belief_policy=policy,qmdp=qmdp,grid=planner.grid)
    (out/'frozen.json').write_text(json.dumps({'world':best,'fitted_value':fitted,'bins':args.bins,'slurm_job_id':os.environ['SLURM_JOB_ID']},indent=2))
    env=SepsisEnvironment(root/'data/processed/sepsis_source.npz')
    common={'seed':seed,'mode':'persistent','strength':1.,'episodes':20000,'bins':args.bins,'slurm_job_id':os.environ['SLURM_JOB_ID']}
    rows=[]
    for name,pi,obs in [('interventional_belief',policy,False),('wrong_logger_filter',policy,True),('QMDP_belief',qmdp,False)]:
        rows.append({**common,'method':name,**evaluate(env,planner,pi,obs)})
    if args.mc:
        mc=mc_evaluate(env,planner,policy);exact=rows[0]['return'];mc['exact']=exact;mc['z']=(mc['mean']-exact)/mc['se'];assert abs(mc['z'])<5
        (out/'monte_carlo_validation.json').write_text(json.dumps(mc,indent=2))
    # Counterfactual action does not reveal U: compare the Bayes formula directly.
    p0=np.array([.2,.8]);p1=np.array([.6,.4]);prior=.3
    correct=prior*p1/((1-prior)*p0+prior*p1)
    wrong=prior*.8*p1/((1-prior)*.2*p0+prior*.8*p1)
    assert np.max(abs(correct-wrong))>.1
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);print(pd.DataFrame(rows).to_string(index=False),flush=True)
if __name__=='__main__':main()
