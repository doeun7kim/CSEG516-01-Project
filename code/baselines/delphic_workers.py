# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Batch Delphic fitting for indexed datasets on Slurm GPUs."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import concurrent.futures
import subprocess
import sys
from experiment_utils import ROOT, write_json, stamp
from reference_study_cases import require_freeze

require_freeze()
assert os.environ.get('SLURMD_NODENAME') == 'compact'

def worker(gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    completed = []
    for index in range(340 + gpu, 400, 3):
        path = ROOT / f'logs/anchor6-compact-delphic-{index}.out'
        with path.open('a') as log:
            subprocess.run([sys.executable, str(ROOT / 'scripts/anchor6_fresh_papers.py'),
                            '--kind', 'delphic', '--index', str(index)],
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        completed.append(index)
        print('UNCHANGED_FIT_COMPLETE', gpu, index, flush=True)
    return completed

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    completed = [i for items in pool.map(worker, range(3)) for i in items]
assert sorted(completed) == list(range(340,400))
write_json(ROOT / 'reports/anchor6/dispatch/compact_delphic_fits_completed.json',
           stamp(indices=sorted(completed), gpu_physical_ids=[0,1,2], kind='delphic',
                 frozen_experiment_unchanged=True, policy_returns_inspected=False))
