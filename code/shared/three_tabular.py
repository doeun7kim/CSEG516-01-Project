"""Independent causal actor and KL-robust dynamics algorithms."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import itertools
import numpy as np
from scipy import sparse
from scipy.special import softmax
from sepsis_core import S,A,REWARD,TERMINAL,EmpiricalModel
from uc_latent import LatentWorld
from uc_blocks import BlockWorld
from three_common import bootstrap_episodes

def empirical_p(data):
    group=data['s']*A+data['a'];counts=sparse.coo_matrix((np.ones(len(group)),(group,data['ns'])),shape=(S*A,S)).tocsr()
    n=np.asarray(counts.sum(1)).ravel();matrix=sparse.diags(1/np.maximum(n,1))@counts
    missing=np.flatnonzero(n==0);matrix=matrix+sparse.coo_matrix((np.ones(len(missing)),(missing,missing//A)),shape=matrix.shape)
    return matrix.tocsr(),n

def causal_actor(data,seed,temperature=.03,calibrated=False,boots=5,horizon=20):
    """Finite-action CFQL-inspired actor with exact Bayes discriminator.

    Independent episode-bootstrap critics are observational policy-evaluation
    critics. Their minimum is not a causal confidence bound. `calibrated`
    substitutes the actual fitted action mass and valid total-return floor.
    """
    rng=np.random.default_rng(seed);matrices=[empirical_p(bootstrap_episodes(data,rng))[0] for _ in range(boots)]
    b=EmpiricalModel(data).pb[0];value=np.zeros((boots,S));policy=np.zeros((horizon,S,A));scores=np.zeros_like(policy)
    for t in range(horizon-1,-1,-1):
        q=np.stack([p.dot(REWARD+v).reshape(S,A) for p,v in zip(matrices,value)])
        q[:,TERMINAL]=0;average=q.mean(0);floor=q.min(0);pi=b.copy()
        for _ in range(40):
            discriminator=b/(b+pi)
            score=b*average+(1-b)*(-1.) if calibrated else discriminator*average+(1-discriminator)*floor
            target=softmax(np.log(b)+score/temperature,axis=-1)
            pi=.5*pi+.5*target
        policy[t]=pi;scores[t]=score
        value=np.broadcast_to((score*pi).sum(-1),(boots,S)).copy() if calibrated else (q*pi[None]).sum(-1)
        value[:,TERMINAL]=0
    return policy,scores,{'temperature':temperature,'calibrated':calibrated,'boots':boots,'min_behavior':float(b.min())}

def select_nominal(train,val,seed):
    worlds=[];details=[]
    for pair in [None]+list(itertools.combinations(range(4),2)):
        w=LatentWorld(1,'factor',5.,seed) if pair is None else BlockWorld(pair,1,5.,seed)
        w.fit(train,val,30);worlds.append(w);details.append({'pair':pair,'val_ll':w.val_mean})
    best=int(np.argmax([w.val_mean for w in worlds]));w=worlds[best]
    matrix=sparse.vstack(w.kernels[0]).tocsr()
    # Reorder action-major stacking to state-major, action-minor rows.
    matrix=matrix[np.tile(np.arange(A),S)*S+np.repeat(np.arange(S),A)]
    return matrix,w,{'chosen':best,'models':details}

def kl_lower(matrix,y,radius,temperatures=None):
    """Dual lower bound on min_{q: KL(q||p)<=r} E_q[y].

    A finite dual grid is conservative, not an exact minimizer. Stable shifting
    and the global minimum bound avoid cancellation and out-of-range returns.
    """
    radius=np.broadcast_to(radius,(matrix.shape[0],));mean=matrix.dot(y)
    if np.max(radius)==0:return mean
    temperatures=np.geomspace(.002,20.,40) if temperatures is None else temperatures
    lower=np.full(matrix.shape[0],float(y.min()));shift=float(y.min())
    for tau in temperatures:
        z=matrix.dot(np.exp(-(y-shift)/tau))
        candidate=shift-tau*np.log(np.maximum(z,1e-300))-tau*radius
        lower=np.maximum(lower,candidate)
    lower=np.minimum(lower,mean)
    lower[radius==0]=mean[radius==0]
    return lower

def robust_plan(matrix,radius=.01,horizon=20,counts=None,count_penalty=0.):
    value=np.zeros(S);pi=np.zeros((horizon,S,A));qs=np.zeros_like(pi)
    radii=np.full(S*A,radius)
    if counts is not None:radii+=count_penalty/np.maximum(counts,1)
    for t in range(horizon-1,-1,-1):
        q=kl_lower(matrix,REWARD+value,radii).reshape(S,A);q[TERMINAL]=0
        aa=q.argmax(-1);value=q[np.arange(S),aa];pi[t]=np.eye(A)[aa];qs[t]=q
    return pi,qs

def robust_latent_qmdp(world,planner,radius=.01,horizon=20):
    value=np.zeros((2,S));policy=np.zeros((horizon,planner.bins,S),dtype=np.int8);scores=np.zeros((horizon,planner.bins,S,A))
    matrices=[sparse.vstack(k)[np.tile(np.arange(A),S)*S+np.repeat(np.arange(S),A)].tocsr() for k in world.kernels]
    for t in range(horizon-1,-1,-1):
        q=np.stack([kl_lower(p,REWARD+value[u],radius).reshape(S,A) for u,p in enumerate(matrices)])
        q[:,TERMINAL]=0;value=q.max(-1)
        mixed=(1-planner.grid[:,None,None])*q[0]+planner.grid[:,None,None]*q[1]
        policy[t]=mixed.argmax(-1);scores[t]=mixed
    return policy,scores
