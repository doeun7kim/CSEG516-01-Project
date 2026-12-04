"""Freeze the selected mortality study before any new policy outcomes exist."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import ast,json
from pathlib import Path
from experiment_utils import ROOT,write_json,stamp,digest
from reference_study_cases import require_freeze as previous_freeze


def local_dependencies(entries):
    pending=list(entries);seen=set();folder=ROOT/'scripts'
    while pending:
        name=pending.pop()
        if name in seen:continue
        path=folder/name
        assert path.exists(),path
        tree=ast.parse(path.read_text(),filename=str(path));compile(tree,str(path),'exec')
        seen.add(name)
        for node in ast.walk(tree):
            modules=[]
            if isinstance(node,ast.Import):modules=[n.name for n in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module:modules=[node.module]
            for module in modules:
                local=module.split('.')[0]+'.py'
                if (folder/local).is_file() and local not in seen:pending.append(local)
    return {name:digest(folder/name) for name in sorted(seen)}


def main():
    report=ROOT/'reports/anchor7';path=report/'final_model_freeze.json'
    assert not path.exists(),'Never overwrite a final freeze'
    previous_freeze();design=json.loads((report/'confirmation_design.json').read_text())
    selection=json.loads((report/'prospective_selection.json').read_text())
    assert not selection['fresh_policy_outcomes_used']
    assert selection['selection_source_sha256']==digest(ROOT/'scripts/model_selection.py')
    assert selection['source_raw_sha256']==digest(report/'refinement_raw_n20.csv')
    root=ROOT/'results/anchor7/confirmation'
    assert not list(root.glob('**/*metrics.csv')),'New policy outcomes must remain unopened'
    checks=['implementation_checks.json','mortality_implementation_checks.json',
            'policy_construction_checks.json','preserved_routing_checks.json',
            'statistical_checks.json','logger_implementation_checks.json',
            'memory_implementation_checks.json','policy_graph_implementation_checks.json',
            'observable_logger_checks.json','control_weighting_checks.json','exact_evaluation_checks.json']
    checks += [f'model_checks/{i}.json' for i in range(9)]
    for name in checks:
        check=json.loads((report/name).read_text());assert check['all_checks_passed'],name
        if name.startswith('model_checks/'):
            assert check['model_source_sha256']==digest(ROOT/'scripts/patient_model.py')
    assert json.loads((report/'statistical_checks.json').read_text())['analysis_sha256']==digest(ROOT/'scripts/mortality_statistics.py')
    assert json.loads((report/'exact_evaluation_checks.json').read_text())['evaluator_sha256']==digest(ROOT/'scripts/policy_evaluation.py')
    readiness={};missing=[]
    for profile,rho in design['conditions']:
        for offset in range(80):
            seed=design['seed_bases'][profile]+offset;folder=root/profile/f'shock_{rho:g}/seed_{seed}'
            required=['backbone/fit_completed.json','mortality_components/completed.json']
            if offset<20:
                required += ['policies/fit_completed.json','kausik/fit_completed.json','delphic/fit_completed.json']
                required += [f'neural/{kind}/fit_completed.json' for kind in ['RNN_IQL','rnn_fqi','causal_dqn']]
                required += [f'mortality_neural/{kind}/fit_completed.json' for kind in ['iql','rnn_fqi','causal_dqn']]
            for relative in required:
                if not (folder/relative).exists():missing.append(str(folder/relative))
                else:readiness[relative]=readiness.get(relative,0)+1
    assert not missing,missing
    entries=['study_configuration.py','model_selection.py','fit_mortality_policies.py',
             'evaluate_mortality_policies.py','mortality_statistics.py','reference_pipeline.py',
             'caps_fitting.py','component_fitting.py','neural_policy_fitting.py','paper_baseline_fitting.py',
             'reference_backbone_fitting.py','reference_policy_build.py','reference_neural_fitting.py','reference_policy_evaluation.py',
             'kausik_em.py','delphic_world_models.py']
    hashes=local_dependencies(entries)
    freeze={**selection,**stamp(),
        'model_name':'Structured Latent Mortality Policy Improvement (SL-MPI)',
        'round':3,'primary_outcome':design['primary_outcome'],'alpha':design['alpha'],
        'design_sha256':digest(report/'confirmation_design.json'),
        'selection_sha256':digest(report/'prospective_selection.json'),
        'previous_freeze_sha256':digest(ROOT/'reports/anchor6/final_model_freeze.json'),
        'source_hashes':hashes,'check_hashes':{n:digest(report/n) for n in checks},
        'fit_readiness':readiness,'fresh_outcomes_at_freeze':0,
        'sample_extension_allowed':False,
        'claim_scope':'Mortality at the fixed 20-step horizon in five prespecified variants of the public Sepsis simulator; reward, discharge, unresolved and H60 are reported. No universal or real-clinical-effect claim.',
        'scientific_status':'Confirmatory mortality comparison after exploratory development; all failures remain reported.',
        'assumptions':['Episode-persistent binary latent state and the specified sparse transition model class.',
                       'A shared epsilon-greedy logger family with latent-specific modal action; epsilon is estimated, not supplied.',
                       'Sparse log-linear initial-state distribution conditional on nonterminal states.',
                       'Deployment uses observed history and the learned causal filter, without behavior likelihood or true latent labels.']}
    write_json(path,freeze)
    print('MORTALITY_STUDY_FROZEN',freeze['candidate'],'primary',len(freeze['primary_baselines']),
          'ablations',len(freeze['secondary_ablations']),'sources',len(hashes),'sha256',digest(path),flush=True)


if __name__=='__main__':main()
