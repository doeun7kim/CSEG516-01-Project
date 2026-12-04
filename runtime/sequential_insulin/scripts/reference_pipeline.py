"""Run reference fitting and evaluation with experiment-specific case routing."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,runpy,sys
from experiment_utils import ROOT
from mortality_study_cases import fresh_case,require_freeze
import reference_study_cases as previous


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['backbone','build','neural','evaluate'],required=True)
    p.add_argument('--index',type=int);p.add_argument('--kind');p.add_argument('--subset',action='store_true');a=p.parse_args()
    if a.stage=='evaluate':require_freeze()
    else:previous.require_freeze()
    previous.fresh_case=fresh_case
    source={'backbone':'old','build':'build','neural':'neural','evaluate':'evaluate'}[a.stage]
    path=ROOT/'scripts'/{'old': 'reference_backbone_fitting.py', 'build': 'reference_policy_build.py', 'neural': 'reference_neural_fitting.py', 'evaluate': 'reference_policy_evaluation.py'}[source];sys.argv=[str(path)]
    index=a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    if a.subset:index=(index//20)*80+index%20
    sys.argv+=['--index',str(index)]
    if a.kind is not None:sys.argv+=['--kind',a.kind]
    runpy.run_path(str(path),run_name='__main__')
