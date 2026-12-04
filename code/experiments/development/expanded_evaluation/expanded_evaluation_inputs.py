"""Unchanged ANCHOR20 policies on a fixed expansion of historical logs."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
from memory_optimization_inputs import CONFIGS,require_frozen as require_anchor20
from ensemble_case_data import spec
from experiment_utils import ROOT,digest

REPORT=ROOT/'reports/anchor21'
EXTENSION_FILES=['expanded_evaluation_inputs.py','anchor21_expand.py','anchor21_freeze.py']


def require_archive():
    old=require_anchor20();path=ROOT/'reports/anchor20'
    bundle=json.loads((path/'final_bundle_audit.json').read_text());assert bundle['all_passed'] and not bundle['goal_completed']
    assert bundle['source_sha256']==digest(ROOT/'scripts/anchor20_decision.py')
    for name,sha in bundle['artifacts'].items():assert digest(path/name)==sha
    manifest=json.loads((path/'report_manifest.json').read_text())
    assert manifest['model_sources']==old['model_sources']
    assert manifest['summary_source_sha256']==digest(ROOT/'scripts/memory_optimization_results.py')
    for name,sha in manifest['reports'].items():assert digest(path/name)==sha
    audit=json.loads((path/'final_integrity.json').read_text());assert audit['all_passed']
    assert audit['source_sha256']==digest(ROOT/'scripts/memory_optimization_audit.py')
    for name,key in [('mortality_model_memory_analysis','diagnostic_audit_sha256'),('mortality_native_planning_review','native_review_audit_sha256')]:
        report=ROOT/'reports'/name;assert digest(report/'final_integrity.json')==bundle[key]
        check=json.loads((report/'final_integrity.json').read_text())
        for file,sha in check['artifacts'].items():assert digest(report/file)==sha
    path13=ROOT/'reports/anchor13';a13=json.loads((path13/'final_integrity_audit.json').read_text());assert a13['all_passed']
    assert digest(path13/'report_manifest.json')==a13['manifest_sha256']
    assert a13['source_sha256']==digest(ROOT/'scripts/anchor13_summary.py')
    return old,dict(anchor20_bundle=digest(path/'final_bundle_audit.json'),anchor13_manifest=digest(path13/'report_manifest.json'))


def extension_sources():return {name:digest(ROOT/'scripts'/name) for name in EXTENSION_FILES}


def require_frozen():
    old,archives=require_archive();design=json.loads((REPORT/'development_design.json').read_text())
    assert design['model_sources']==old['model_sources'] and design['previous_archives']==archives
    assert design['extension_sources']==extension_sources() and design['configs']==CONFIGS
    return design


def result_folder(c):return ROOT/'results/anchor21'/c['profile']/c['suffix']


def case_spec(index,legacy_count):
    assert legacy_count==5 and 0<=index<100
    return spec(index,20)


def expanded_index(index):
    assert 0<=index<525
    extra,variant=divmod(index,len(CONFIGS));condition,offset=divmod(extra,15)
    return 7*(20*condition+5+offset)+variant


def existing_folder(c):
    reused=c['seed'] <= (2105 if c['profile']=='main' else 2405)
    root='anchor20' if reused else 'anchor21'
    return ROOT/'results'/root/c['profile']/c['suffix'],reused
