"""Check equality of fitted parameters and retained action tables."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,joblib,numpy as np
from experiment_utils import ROOT,write_json,stamp,digest
from sparse_model_cases import case
from patient_model import fit_world
from uc_belief import BeliefPlanner
from model_ensemble import sepsis_models
from sparse_planning import SparseModels
from fitted_model_evaluation import FittedLatentEvaluator
from policy_construction import construct

def run(index):
    variants=[('initial',dict(logger='structured',initial_factor=True)),
              ('control',dict(control='pool')),
              ('combined',dict(control='pool',logger='structured',initial_factor=True))]
    name,config=variants[index//3];c=case([0,9,12][index%3],3)
    original=joblib.load(ROOT/'results/anchor6/graph_development'/c['profile']/c['suffix']/'graph_em.joblib')
    refit=joblib.load(ROOT/'results/anchor7/budget_probe'/c['profile']/c['suffix']/'refit/world.joblib')
    fitted,info=fit_world(original,refit,c['data'],c['nominal'],config)
    if name=='initial':folder=ROOT/'results/anchor7/initial_development'/c['profile']/c['suffix']/'w1'
    elif name=='control':folder=ROOT/'results/anchor7/control_development'/c['profile']/c['suffix']/'pool'
    else:folder=ROOT/'results/anchor7/control_combination'/c['profile']/c['suffix']/'pool_initial1'
    stored=joblib.load(folder/'world.joblib');errors=[]
    for field in ['prior','initial','behavior']:errors.append(float(abs(getattr(fitted,field)-getattr(stored,field)).max()))
    for a,b in zip(fitted.tables,stored.tables):errors.append(float(abs(a-b).max()))
    assert max(errors)<1e-12,(name,max(errors))
    fitted.make_kernels();planner=BeliefPlanner(fitted,81);models=SparseModels(sepsis_models(planner,c['nominal']))
    policy,_=construct(planner,models,FittedLatentEvaluator(fitted,planner),'c0_belief_sweep3')
    expected=np.load(folder/'policies.npz')['c0_belief_sweep3'];assert np.array_equal(policy,expected)
    out=ROOT/'reports/anchor7/model_checks';out.mkdir(parents=True,exist_ok=True)
    write_json(out/f'{index}.json',stamp(all_checks_passed=True,model=name,profile=c['profile'],condition=c['rho'],
        maximum_parameter_error=max(errors),action_mismatches=int((policy!=expected).sum()),
        source_sha256=digest(__file__),model_source_sha256=digest(ROOT/'scripts/patient_model.py')))
    print('MODEL_REPRODUCTION_PASSED',index,max(errors),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);a=p.parse_args()
    run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']))
