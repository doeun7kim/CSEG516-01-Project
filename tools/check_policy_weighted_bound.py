"""Numerical checks of the finite-memory, policy-weighted simulation bound."""
import os
import json
from pathlib import Path
import numpy as np

rng=np.random.default_rng(37013)
maximum_violation=-np.inf
for trial in range(500):
    transition=rng.dirichlet(np.ones(4),size=(2,2,4))
    perturbation=rng.dirichlet(np.ones(4),size=(2,2,4))
    fitted=.94*transition+.06*perturbation
    initial=rng.dirichlet(np.ones(4)).reshape(2,2)
    initial_fitted=.94*initial+.06*rng.dirichlet(np.ones(4)).reshape(2,2)
    action=rng.integers(2,size=(5,3,2))
    update=rng.integers(3,size=(3,2,2,4))
    memory0=rng.integers(3,size=2)
    def evaluate(kernel,start,weighted=False):
        mass=np.zeros((2,3,2));mass[:,memory0,np.arange(2)]=start
        death=0.;error=0.
        for t in range(5):
            following=np.zeros_like(mass)
            for u in range(2):
                for m in range(3):
                    for s in range(2):
                        a=action[t,m,s];prob=kernel[u,a,s]
                        death+=mass[u,m,s]*prob[2]
                        if weighted:error+=mass[u,m,s]*.5*abs(transition[u,a,s]-fitted[u,a,s]).sum()
                        for ns in range(2):
                            following[u,update[m,s,a,ns],ns]+=mass[u,m,s]*prob[ns]
            mass=following
        return death,error
    true,error=evaluate(transition,initial,True)
    predicted,_=evaluate(fitted,initial_fitted)
    initial_error=.5*abs(initial-initial_fitted).sum()
    bound=min(1.,initial_error+error)
    violation=abs(true-predicted)-bound
    assert violation<=1e-12,(trial,true,predicted,bound)
    maximum_violation=max(maximum_violation,violation)
result=dict(instances=500,persistent_types=2,memory_values=3,horizon=5,
            maximum_error_minus_bound=float(maximum_violation),all_checks_passed=True)
output=Path(__file__).resolve().parents[1]/'experiments/mechanisms/policy_weighted_bound_checks.json'
output.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
