"""Reference-anchored policy improvement across fitted belief MDPs."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import numpy as np
from sepsis_core import S,A,REWARD,TERMINAL

def reference_q(planner,reference,nominal=None):
    edges=planner.edges
    if nominal is not None:
        edges=[]
        for action in range(A):
            matrix=nominal[np.arange(S)*A+action].tocsr();rows=np.repeat(np.arange(S),np.diff(matrix.indptr));cols=matrix.indices
            posterior=planner.update_index(action,planner.grid[:,None],rows[None,:],cols[None,:])
            edges.append((rows,cols,np.broadcast_to(matrix.data,(planner.bins,len(cols))),posterior))
    value=np.zeros((planner.bins,S));qq=np.zeros((len(reference),planner.bins,S,A))
    for t in range(len(reference)-1,-1,-1):
        for a,(rows,cols,mix,posterior) in enumerate(edges):
            weights=mix*(REWARD[cols][None]+value[posterior,cols[None]])
            qq[t,:,:,a]=np.stack([np.bincount(rows,weights=row,minlength=S) for row in weights])
        qq[t,:,TERMINAL]=0
        value=np.take_along_axis(qq[t],reference[t,...,None],axis=-1)[...,0]
    joint=planner.world.prior[:,None]*planner.world.initial
    initial_value=float((joint.sum(0)*value[planner.initial_index(),np.arange(S)]).sum())
    return qq,initial_value

def anchored_improvement(planner,reference,nominal,margin=0.):
    q_latent,v_latent=reference_q(planner,reference)
    q_nominal,v_nominal=reference_q(planner,reference,nominal)
    advantages=[]
    for q in [q_latent,q_nominal]:
        baseline=np.take_along_axis(q,reference[...,None],axis=-1)
        advantages.append(q-baseline)
    worst=np.minimum(*advantages);candidate=worst.argmax(-1)
    gain=np.take_along_axis(worst,candidate[...,None],axis=-1)[...,0]
    result=np.where(gain>margin+1e-9,candidate,reference).astype(np.int8)
    certified=np.take_along_axis(worst,result[...,None],axis=-1)[...,0]
    assert certified.min()>=-1e-10
    _,after_latent=reference_q(planner,result)
    _,after_nominal=reference_q(planner,result,nominal)
    assert after_latent>=v_latent-1e-9 and after_nominal>=v_nominal-1e-9
    return result,{'margin':margin,'changed_fraction':float((result!=reference).mean()),'fitted_latent_before':v_latent,'fitted_latent_after':after_latent,'fitted_nominal_before':v_nominal,'fitted_nominal_after':after_nominal,'min_fitted_advantage':float(certified.min()),'note':'Only fitted augmented-state models are certified; no causal coverage claim.'}
