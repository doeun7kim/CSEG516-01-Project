# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Mortality-tuned tabular offline baselines; original reward constants unchanged."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,time
import numpy as np
import pandas as pd
from scipy import sparse
from sepsis_core import S,A,TERMINAL,EmpiricalModel
from uc_latent import penalized_cql_policy
from three_tabular import kl_lower
from three_common import expanded
from sparse_model_cases import case
from mortality_planning import utility
from experiment_utils import ROOT,write_json,stamp,digest


class CostEmpirical(EmpiricalModel):
    def __init__(self,data,credit=0.,matrix=None):
        super().__init__(data);self.cost_reward=utility(credit)
        if matrix is not None:
            self.P=matrix;self.rows=np.repeat(np.arange(S*A),np.diff(matrix.indptr))
            self.next_index=matrix.indices;self.known=np.asarray(matrix.sum(1)).ravel()>.999

    def backup(self,value,gamma=1.):
        y=self.cost_reward[self.P.indices]+value.ravel()[self.next_index]
        mean=np.bincount(self.rows,weights=self.P.data*y,minlength=self.nrows)
        if gamma>1:
            order=np.lexsort((y,self.rows));rr,p,yy=self.rows[order],self.P.data[order],y[order]
            cum=np.cumsum(p);offset=np.r_[0.,cum][self.P.indptr[:-1]]
            before=cum-p-offset[rr];tau=1/(gamma+1)
            mass=np.minimum(p,np.maximum(tau-before,0.))
            tail=np.bincount(rr,weights=mass*yy,minlength=self.nrows)/tau
            alpha=self.pb.ravel()+(1-self.pb.ravel())/gamma
            mean=alpha*mean+(1-alpha)*tail
        mean[~self.known]=-1.;q=mean.reshape(self.nc,S,A);q[:,TERMINAL]=0.
        return q


def kl_policy(matrix,credit,radius,horizon=20):
    value=np.zeros(S);out=[]
    for _ in range(horizon):
        q=kl_lower(matrix,utility(credit)+value,radius).reshape(S,A);q[TERMINAL]=0.
        action=q.argmax(-1);value=q[np.arange(S),action];out.append(np.eye(A)[action])
    return np.stack(out[::-1])


def latent_kl(world,planner,credit,radius,horizon=20):
    value=np.zeros((2,S));out=[]
    matrices=[sparse.vstack(k)[np.tile(np.arange(A),S)*S+np.repeat(np.arange(S),A)].tocsr() for k in world.kernels]
    for _ in range(horizon):
        q=np.stack([kl_lower(p,utility(credit)+value[u],radius).reshape(S,A) for u,p in enumerate(matrices)])
        q[:,TERMINAL]=0.;value=q.max(-1)
        mixed=(1-planner.grid[:,None,None])*q[0]+planner.grid[:,None,None]*q[1]
        out.append(mixed.argmax(-1).astype(np.int8))
    return np.stack(out[::-1])


def build(data,nominal):
    output={}
    for credit in [1.,.1,.03,.01,0.]:
        for kind,matrix in [('empirical',None),('backbone',nominal)]:
            emp=CostEmpirical(data,credit,matrix)
            for gamma in [1.,2.,4.]:
                output[f'{kind}_RFQI_c{credit:g}_g{gamma:g}']=emp.fit_policy(20,gamma)[0][:,0]
            for alpha in [.1,1.,10.]:
                output[f'{kind}_CQL_c{credit:g}_a{alpha:g}']=penalized_cql_policy(emp,20,alpha)
        for radius in [0.,.003,.01,.03]:
            output[f'KL_DRO_c{credit:g}_r{radius:g}']=kl_policy(nominal,credit,radius)
    output['BC']=EmpiricalModel(data).bc(20)[:,0]
    return output


def run(index,count):
    c=case(index,count);out=ROOT/'results/anchor7/mortality_baselines'/c['profile']/c['suffix']
    if (out/'completed.json').exists():return
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    policies=build(c['data'],c['nominal'])
    latents={f'latent_KL_c{credit:g}_r{radius:g}':latent_kl(c['world'],c['planner'],credit,radius)
             for credit in [1.,.1,.03,.01,0.] for radius in [0.,.003,.01,.03]}
    np.savez_compressed(out/'tabular.npz',**policies);np.savez_compressed(out/'latent.npz',**latents)
    write_json(out/'frozen_before_evaluation.json',stamp(source_sha256=digest(__file__),
        true_evaluation_done=False,tabular_sha256=digest(out/'tabular.npz'),latent_sha256=digest(out/'latent.npz')))
    from sparse_planning import BatchEvaluator
    values=BatchEvaluator(c['env'],c['planner']).evaluate(latents)
    for name,policy in policies.items():values[name]=c['env'].evaluate(expanded(policy),'persistent')
    rows=[dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],method=k,**v) for k,v in values.items()]
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    write_json(out/'completed.json',stamp(rows=len(rows),seconds=time.monotonic()-start))
    print('MORTALITY_BASELINES_COMPLETE',c['profile'],c['rho'],c['seed'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--count',type=int,default=3);a=p.parse_args()
    run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']),a.count)
