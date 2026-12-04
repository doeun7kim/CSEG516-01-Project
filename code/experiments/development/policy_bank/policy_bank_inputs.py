"""Provenance for a three-policy mortality feature bank."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
from experiment_utils import ROOT,digest
from policy_cost_inputs import require_previous as require_anchor17,base_inputs

MODEL_FILES=['policy_bank_model.py','anchor18_feature.py','policy_bank_inputs.py','anchor18_context.py','anchor18_develop.py']


def require_previous():
    old,_,base_sources=require_anchor17();report=ROOT/'reports/anchor17'
    audit=json.loads((report/'final_integrity_audit.json').read_text());assert audit['all_passed']
    assert digest(report/'report_manifest.json')==audit['report_manifest_sha256']
    manifest=json.loads((report/'report_manifest.json').read_text())
    for name,sha in manifest['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha,name
    for name,sha in manifest['reports'].items():assert digest(report/name)==sha,name
    bundle=json.loads((report/'final_bundle_audit.json').read_text());assert bundle['all_passed']
    for name,sha in bundle['artifacts'].items():assert digest(report/name)==sha,name
    followup=ROOT/'reports/mortality_policy_feature_analysis'
    meta=json.loads((followup/'final_integrity.json').read_text());assert meta['all_passed'] and meta['closed_anchor17_unchanged']
    assert meta['source_sha256']==digest(ROOT/'scripts/mortality_policy_feature_analysis.py')
    for name,sha in meta['artifacts'].items():assert digest(followup/name)==sha,name
    checks=json.loads((ROOT/'reports/anchor18/implementation_checks.json').read_text());assert checks['all_passed']
    for field,name in [('core_sha256','policy_bank_model.py'),('feature_sha256','anchor18_feature.py'),('source_sha256','anchor18_checks.py')]:
        assert checks[field]==digest(ROOT/'scripts'/name)
    sources=old.copy();sources.update({name:digest(ROOT/'scripts'/name) for name in MODEL_FILES})
    return sources,old,base_sources


def folder(c):return ROOT/'results/anchor18'/c['profile']/c['suffix']
