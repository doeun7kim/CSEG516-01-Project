"""Precompute shared observed-data fits; no policy selection or true evaluation."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,copy,json,time,joblib
from experiment_utils import ROOT,write_json,stamp,digest
from mortality_study_cases import fresh_case
from reference_study_cases import require_freeze
from sparse_model_fitting import fit_graph
from uc_latent import split_episodes
from uc_blocks import fit_initialized

def run(index):
    require_freeze();c=fresh_case(index);out=c['root']/'mortality_components'
    if (out/'completed.json').exists():return
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    source=c['root']/'backbone';meta=json.loads((source/'frozen.json').read_text())
    worlds=joblib.load(source/'worlds.joblib');world=worlds[meta['best_latent']];del worlds
    train=split_episodes(c['data'],0,16000);validation=split_episodes(c['data'],16000,20000)
    graph,_=fit_graph(world,train,validation);joblib.dump(graph,out/'original_graph.joblib',compress=3)
    refit=copy.deepcopy(graph);refit.val_mean=float(refit.posterior(c['data'])[1].mean())
    refit.refine(c['data'],c['data'],steps=30);joblib.dump(refit,out/'refit_graph.joblib',compress=3)
    if hasattr(world,'kernels'):del world.kernels
    full=fit_initialized(world,c['data'],c['data'],world.posterior(c['data'])[0],max_iter=30)
    if hasattr(full,'kernels'):del full.kernels
    joblib.dump(full,out/'refit_full_parent.joblib',compress=3)
    write_json(out/'completed.json',stamp(seconds=time.monotonic()-start,
        source_sha256=digest(__file__),design_sha256=digest(ROOT/'reports/anchor7/confirmation_design.json'),
        files={p.name:digest(p) for p in out.glob('*.joblib')},true_evaluation_done=False))
    print('MORTALITY_COMPONENTS_FITTED',c['profile'],c['rho'],c['seed'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);a=p.parse_args()
    run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']))
