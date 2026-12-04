# Project adaptation. Sources: README.md#baselines-and-external-code.
"""Fit-only validity audit for the 400 completed Delphic adaptations."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import json
import numpy as np
from experiment_utils import ROOT,write_json,stamp
from reference_study_cases import require_freeze

require_freeze()
files=list((ROOT/'results/anchor6/confirmation').glob('*/shock_*/seed_*/delphic/frozen.json'))
assert len(files)==400,len(files)
maximum_vectorization_error=0.
for path in files:
    assert (path.parent/'fit_completed.json').exists()
    record=json.loads(path.read_text())
    for row in record['trace']:
        assert np.isfinite(row['validation']).all(),str(path)
    assert np.isfinite(list(record['observed_validation_scores'].values())).all(),str(path)
    maximum_vectorization_error=max(maximum_vectorization_error,record['vectorization_max_error'])
    with np.load(path.parent/'uncertainty.npz') as tables:
        for name in tables.files:
            assert np.isfinite(tables[name]).all(),(str(path),name)
            if name!='predictions':assert tables[name].min()>=-1e-12,(str(path),name)
write_json(ROOT/'reports/anchor6/delphic_integrity.json',stamp(
    all_checks_passed=True,fits=len(files),validation_losses_finite=True,
    uncertainty_tables_finite_and_nonnegative=True,
    maximum_vectorization_error=maximum_vectorization_error,
    policy_returns_inspected=False,model_unchanged=True))
print('DELPHIC_FIT_INTEGRITY_PASSED',len(files),maximum_vectorization_error,flush=True)
