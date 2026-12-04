"""Closed-archive provenance for policy-cost calibration development."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
from experiment_utils import ROOT,digest
from weighted_calibration_inputs import require_previous as require_anchor16,base_inputs

MODEL_FILES=['policy_cost_model.py','anchor17_policy_feature.py','policy_cost_inputs.py','anchor17_context.py','anchor17_develop.py']


def require_previous():
    old,_,base_sources=require_anchor16();report=ROOT/'reports/anchor16'
    audit=json.loads((report/'final_integrity_audit.json').read_text());assert audit['all_passed']
    assert digest(report/'report_manifest.json')==audit['report_manifest_sha256']
    manifest=json.loads((report/'report_manifest.json').read_text())
    for name,sha in manifest['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha,name
    for name,sha in manifest['reports'].items():assert digest(report/name)==sha,name
    bundle=json.loads((report/'final_bundle_audit.json').read_text());assert bundle['all_passed']
    for name,sha in bundle['artifacts'].items():assert digest(report/name)==sha,name
    followup=ROOT/'reports/mortality_calibration_analysis'
    followup_meta=json.loads((followup/'final_integrity.json').read_text());assert followup_meta['all_passed']
    for name,sha in followup_meta['artifacts'].items():assert digest(followup/name)==sha,name
    checks=json.loads((ROOT/'reports/anchor17/implementation_checks.json').read_text());assert checks['all_passed']
    for field,name in [('core_sha256','policy_cost_model.py'),('feature_sha256','anchor17_policy_feature.py'),('source_sha256','anchor17_checks.py')]:
        assert checks[field]==digest(ROOT/'scripts'/name)
    sources=old.copy();sources.update({name:digest(ROOT/'scripts'/name) for name in MODEL_FILES})
    return sources,old,base_sources


def folder(c):return ROOT/'results/anchor17'/c['profile']/c['suffix']
