"""Archive and input integrity for the fixed frozen-calibration development round."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
from experiment_utils import ROOT,digest
from continuation_risk_experiments import require_previous as require_anchor15

MODEL_FILES=['weighted_calibration_model.py','anchor16_policy.py','weighted_calibration_inputs.py','anchor16_context.py','anchor16_develop.py']


def require_previous():
    old,base_sources=require_anchor15();report=ROOT/'reports/anchor15'
    audit=json.loads((report/'final_integrity_audit.json').read_text());assert audit['all_passed']
    assert digest(report/'report_manifest.json')==audit['report_manifest_sha256']
    manifest=json.loads((report/'report_manifest.json').read_text())
    for name,sha in manifest['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha,name
    for name,sha in manifest['reports'].items():assert digest(report/name)==sha,name
    bundle=json.loads((report/'final_bundle_audit.json').read_text());assert bundle['all_passed']
    for name,sha in bundle['artifacts'].items():assert digest(report/name)==sha,name
    checks=json.loads((ROOT/'reports/anchor16/implementation_checks.json').read_text());assert checks['all_passed']
    for field,name in [('core_sha256','weighted_calibration_model.py'),('policy_sha256','anchor16_policy.py'),('source_sha256','anchor16_checks.py')]:
        assert checks[field]==digest(ROOT/'scripts'/name),name
    sources=old.copy();sources.update({name:digest(ROOT/'scripts'/name) for name in MODEL_FILES})
    return sources,old,base_sources


def folder(c):return ROOT/'results/anchor16'/c['profile']/c['suffix']


def base_inputs(c,base_sources):
    root=ROOT/'results/anchor14'/c['profile']/c['suffix']/'training_base'
    meta=json.loads((root/'completed.json').read_text())
    assert meta['model_sources']==base_sources and digest(root/'world.joblib')==meta['world_sha256']
    full=ROOT/'results/anchor12'/c['profile']/c['suffix']/'restricted_refit/world.joblib'
    assert digest(full)==meta['full_base_sha256']
    return root/'world.joblib',full,meta
