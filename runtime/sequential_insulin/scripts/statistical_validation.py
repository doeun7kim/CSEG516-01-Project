"""Check paired statistics, multiplicity adjustment, and exact ties."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import py_compile
import numpy as np
from scipy import stats
from mortality_statistics import holm,tests
from experiment_utils import ROOT,write_json,stamp,digest

for path in (ROOT/'scripts'/name for name in ('mortality_statistics.py', 'caps_fitting.py', 'caps_mortality.py', 'component_fitting.py', 'constrained_baselines.py', 'control_weighted_transition_model.py', 'policy_improvement.py', 'policy_evaluation.py', 'model_selection.py', 'study_configuration.py', 'fit_mortality_policies.py', 'mortality_study_cases.py', 'evaluate_mortality_policies.py', 'initial_state_model.py', 'fitted_model_evaluation.py', 'behavior_policy_model.py', 'belief_memory.py', 'patient_model.py', 'model_validation.py', 'mortality_planning.py', 'mortality_baselines.py', 'mortality_neural.py', 'robust_mortality_improvement.py', 'neural_policy_fitting.py', 'observable_behavior_model.py', 'paper_baseline_fitting.py', 'policy_construction.py', 'point_based_policy_graph.py', 'reference_pipeline.py', 'risk_planning.py', 'statistical_validation.py')):py_compile.compile(str(path),doraise=True)
assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06])
p=np.array([.4,.0003,.03,.001,.9]);permutation=np.array([4,2,0,3,1])
assert np.allclose(holm(p)[permutation],holm(p[permutation]))
rng=np.random.default_rng(80871);a=rng.normal(size=40);b=a+rng.normal(.7,.6,40)
result=tests(b-a,.00625,205,np.random.default_rng(9))
expected=float(stats.ttest_rel(b,a).pvalue)
assert abs(result['t_p']-expected)<1e-12
assert result['simultaneous_ci_low']<result['ci95_low']
assert result['simultaneous_ci_high']>result['ci95_high']
zero=tests(np.zeros(20),.00625,205,np.random.default_rng(10))
assert zero['t_p']==zero['signflip_p']==zero['wilcoxon_p']==1.
assert zero['mean_difference']==0 and zero['tied_logs']==20
negative=tests(a-b,.00625,205,np.random.default_rng(11))
assert negative['mean_difference']<0 and abs(negative['t_p']-result['t_p'])<1e-12
write_json(ROOT/'reports/anchor7/statistical_checks.json',stamp(all_checks_passed=True,
    independent_paired_t_error=abs(result['t_p']-expected),holm_known_example=True,
    holm_permutation_invariant=True,exact_ties_not_superiority=True,negative_effect_not_superiority=True,
    all_anchor7_scripts_compile=True,analysis_sha256=digest(ROOT/'scripts/mortality_statistics.py')))
print('STATISTICAL_CHECKS_PASSED',result['t_p'],zero['t_p'],flush=True)
