# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Delphic uncertainty with shared factored dynamics."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd,joblib
from scipy import sparse
from sepsis_core import SepsisEnvironment,EmpiricalModel,S,A,C
from uc_latent import penalized_cql_policy
p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--phase',default='confirmation');args=p.parse_args()
seed=args.seed if args.seed is not None else int(os.environ['SLURM_ARRAY_TASK_ID']);ROOT=Path(__file__).resolve().parents[1]
key=f'persistent_uc1_n20000/seed_{seed:03d}';base=ROOT/'results/uc_followup'/args.phase/key
source=ROOT/'results/uc_delphic_variational'/args.phase/key
out=ROOT/'results/uc_shared_variational'/args.phase/key;out.mkdir(parents=True,exist_ok=True)
world=joblib.load(base/'worlds.joblib')[1];world.make_kernels();env=SepsisEnvironment(ROOT/'data/processed/sepsis_source.npz');data=env.generate(20000,seed*1000+1,'persistent',1.)
m=EmpiricalModel(data);blocks=[]
for a in range(A):
    coo=world.kernels[0][a].tocoo();blocks.append((coo.data,coo.row*A+a,coo.col))
m.P=sparse.coo_matrix((np.concatenate([b[0] for b in blocks]),(np.concatenate([b[1] for b in blocks]),np.concatenate([b[2] for b in blocks]))),shape=(S*A,S)).tocsr()
m.rows=np.repeat(np.arange(S*A),np.diff(m.P.indptr));m.next_index=m.P.indices;m.known=np.ones(S*A,dtype=bool)
uncertainty=np.load(source/'uncertainty.npz')['delphic'];policies={}
for alpha in [0.,.1,1.]:
    for lam in [.001,.01,.1,1.,10.]:
        name=f'factor_Delphic_VAE_A{alpha:g}_L{lam:g}'
        policies[name]=np.broadcast_to(penalized_cql_policy(m,20,alpha,np.broadcast_to(lam*uncertainty,(20,S,A)))[:,None],(20,C,S,A)).copy()
np.savez_compressed(out/'policies.npz',**policies)
rows=[{'seed':seed,'method':name,'mode':'persistent','strength':1.,'episodes':20000,'slurm_job_id':os.environ['SLURM_JOB_ID'],**env.evaluate(pi,'persistent')} for name,pi in policies.items()]
pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);print(pd.DataFrame(rows)[['method','return']].to_string(index=False))
