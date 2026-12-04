"""Follow up the secondary pool-refinement signal without changing its model.

Both selected variants and all seeds are fixed before the additional historical
development runs. This does not promote a post-hoc winner to confirmation.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse, json
from experiment_utils import ROOT, digest
from latent_refinement_experiments import prepare, run, CONFIGS, require_previous

VARIANTS=['restricted_refit','late_pool']


def require_archive():
    sources=require_previous()
    audit=json.loads((ROOT/'reports/anchor12/final_integrity_audit.json').read_text());assert audit['all_passed']
    manifest_path=ROOT/'reports/anchor12/report_manifest_n5.json'
    assert digest(manifest_path)==audit['report_manifest_sha256']
    manifest=json.loads(manifest_path.read_text())
    for name,sha in manifest['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha,name
    for name,sha in manifest['reports'].items():assert digest(ROOT/'reports/anchor12'/name)==sha,name
    bundle=json.loads((ROOT/'reports/anchor12/final_bundle_audit.json').read_text());assert bundle['all_passed']
    for name,sha in bundle['artifacts'].items():assert digest(ROOT/'reports/anchor12'/name)==sha,name
    return sources


def main(stage,index,count):
    require_archive()
    if stage=='prepare':prepare(index,count)
    else:
        case_index,variant=divmod(index,2)
        model_index=CONFIGS.index(VARIANTS[variant])
        assert CONFIGS[model_index]==VARIANTS[variant]
        run(4*case_index+model_index,count)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','run'],required=True)
    p.add_argument('--index',type=int);p.add_argument('--count',type=int,default=20);a=p.parse_args()
    main(a.stage,a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']),a.count)
