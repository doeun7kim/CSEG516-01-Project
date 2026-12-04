"""Frozen mortality-first action/memory experiment and provenance."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json,joblib
from experiment_utils import ROOT,digest
from separated_risk_posterior_diagnostic import check_closed

CONFIGS=['joint_routing_refit','fixed_routing_refit','joint_routing_pool','fixed_routing_pool',
         'single_refit','single_pool','joint_guarded_refit']
MODEL_FILES=['memory_optimization_core.py','memory_optimization_inputs.py','anchor20_develop.py','anchor20_checks.py','anchor20_freeze.py']
REPORT=ROOT/'reports/anchor20'


def previous():
    closed=check_closed();path=ROOT/'reports/mortality_separated_risk_analysis'
    meta=json.loads((path/'final_integrity.json').read_text());assert meta['all_passed'] and meta['closed_anchor19_unchanged']
    assert meta['source_sha256']==digest(ROOT/'scripts/separated_risk_posterior_diagnostic.py')
    assert (meta['anchor19_manifest_sha256'],meta['anchor19_bundle_sha256'])==closed
    for name,sha in meta['artifacts'].items():assert digest(path/name)==sha
    return dict(anchor19_manifest=closed[0],anchor19_bundle=closed[1],posterior_audit=digest(path/'final_integrity.json'))


def sources():
    return {name:digest(ROOT/'scripts'/name) for name in MODEL_FILES+['occupancy_action_improvement.py','controller_routing.py','observed_memory_actor.py']}


def require_frozen():
    design=json.loads((REPORT/'development_design.json').read_text())
    assert design['model_sources']==sources() and design['previous_archives']==previous()
    check=json.loads((REPORT/'implementation_checks.json').read_text());assert check['all_passed']
    assert check['source_sha256']==digest(ROOT/'scripts/anchor20_checks.py') and check['core_sha256']==digest(ROOT/'scripts/memory_optimization_core.py')
    assert digest(REPORT/'implementation_checks.json')==design['checks_sha256']
    assert design['configs']==CONFIGS
    return design


def folder(c):return ROOT/'results/anchor20'/c['profile']/c['suffix']


def inputs(c):
    from latent_refinement_experiments import observed
    data,data_sha=observed(c);del data
    models=[];routers=[];metadata=[]
    for kind in ['restricted_refit','late_pool']:
        path=ROOT/'results/anchor12'/c['profile']/c['suffix']/kind
        meta=json.loads((path/'frozen_before_evaluation.json').read_text())
        assert meta['observed_data_sha256']==data_sha
        for name,sha in meta['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha
        assert digest(path/'world.joblib')==meta['world_sha256']
        assert digest(path/'routing_sweep3.joblib')==meta['controller_hashes']['routing_sweep3']
        world=joblib.load(path/'world.joblib');world.make_kernels();models.append(world)
        routers.append(joblib.load(path/'routing_sweep3.joblib'))
        metadata.append(dict(kind=kind,path=str(path.relative_to(ROOT)),world_sha256=meta['world_sha256'],
            router_sha256=meta['controller_hashes']['routing_sweep3'],metadata_sha256=digest(path/'frozen_before_evaluation.json')))
    return models,routers,dict(observed_data_sha256=data_sha,models=metadata)
