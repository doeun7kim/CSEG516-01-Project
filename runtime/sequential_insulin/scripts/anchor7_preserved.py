"""Run immutable previous-round implementations on independently routed logs.

Only the case router changes. The previous learner/evaluator implementations and
their original selected configurations remain byte-for-byte frozen. A separate
round-3 freeze is required before evaluation. Preserved observed-data fitting may
be completed earlier because all its settings were frozen in the previous round.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,runpy,sys
from v3_common import ROOT
from anchor7_fresh_common import fresh_case,require_freeze
import anchor6_fresh_common as previous


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['backbone','build','neural','evaluate'],required=True)
    p.add_argument('--index',type=int);p.add_argument('--kind');p.add_argument('--subset',action='store_true');a=p.parse_args()
    if a.stage=='evaluate':require_freeze()
    else:previous.require_freeze()
    previous.fresh_case=fresh_case
    source={'backbone':'old','build':'build','neural':'neural','evaluate':'evaluate'}[a.stage]
    path=ROOT/'scripts'/f'anchor6_fresh_{source}.py';sys.argv=[str(path)]
    index=a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID'])
    if a.subset:index=(index//20)*80+index%20
    sys.argv+=['--index',str(index)]
    if a.kind is not None:sys.argv+=['--kind',a.kind]
    runpy.run_path(str(path),run_name='__main__')
