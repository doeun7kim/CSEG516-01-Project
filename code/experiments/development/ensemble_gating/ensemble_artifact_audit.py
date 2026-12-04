"""Final artifact, source, policy and report integrity audit after all jobs."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
from html.parser import HTMLParser
import numpy as np
import pandas as pd
from experiment_utils import ROOT,stamp,write_json,digest
from ensemble_case_data import spec,folder
from ensemble_inputs import validate_sources
from ensemble_gates import gates_from_predictions
from ensemble_regret import maximin_gate


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ['href','src'] and v and not (v.startswith(('http:','https:','#','mailto:'))):self.links.append(v)


def main():
    sources=validate_sources();out=ROOT/'reports/anchor10'
    manifest=json.loads((out/'report_manifest.json').read_text());count=manifest['count'];checked=0
    for name,sha in manifest['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha,name
    for name,sha in manifest['reports'].items():assert digest(out/name)==sha,name
    for name in ['implementation_checks.json','theory_checks.json','actor_checks.json']:
        check=json.loads((out/name).read_text());assert check['all_passed']
    independent_error=0.;maximin_error=0.;finite_nonworsening_violation=0.
    raw=pd.read_csv(out/f'raw_n{count}.csv')
    for index in range(count*5):
        c=spec(index,count);root=folder(c)
        with np.load(root/'fitted_predictions.npz') as data:
            death=data['death'];mass=data['initial_mass']
        gates,info=gates_from_predictions(death,mass)
        with np.load(root/'gates.npz') as saved:
            assert set(saved)==set(gates)
            for name,g in gates.items():independent_error=max(independent_error,float(abs(saved[name]-g).max()))
        regret,rinfo=maximin_gate(death[:,0]-death[:,1],mass)
        with np.load(root/'maximin_control/gate.npz') as saved:maximin_error=max(maximin_error,float(abs(regret-saved['maximin_regret']).max()))
        for name in ['robust_contrast_lp','min_gate_b8','global_min_gate']:
            finite_nonworsening_violation=max(finite_nonworsening_violation,
                max(np.asarray(info['component_deaths'][name])-np.asarray(info['component_deaths']['belief'])))
        for sub in ['', 'capacity162','maximin_control']:
            here=root/sub;meta=json.loads((here/'frozen_before_evaluation.json').read_text())
            assert meta['true_evaluation_done'] is False and meta['model_sources']==sources
            runner={'':'anchor10_develop.py','capacity162':'anchor10_capacity.py','maximin_control':'anchor10_regret_develop.py'}[sub]
            assert meta['source_sha256']==digest(ROOT/'scripts'/runner)
            if sub=='capacity162':
                assert digest(here/'actions.npz')==meta['actions_sha256']
                for name,sha in meta['policy_hashes'].items():assert digest(here/f'{name}.joblib')==sha
                expected=ROOT/'results/anchor9/pruning'/c['profile']/c['suffix']/'world.joblib'
                assert digest(expected)==meta['world_sha256']
            if sub=='maximin_control':
                assert digest(here/'gate.npz')==meta['gate_sha256']
                assert digest(ROOT/'scripts/ensemble_regret.py')==meta['model_sha256']
            data=pd.read_csv(here/'metrics.csv')
            assert np.max(abs(data.mortality+data.discharge+data.unresolved-1))<1e-9
            assert np.max(abs(data['return']-data.discharge+data.mortality))<1e-9
            for row in data.to_dict('records'):
                match=raw[(raw.profile==row['profile'])&(raw.condition==row['condition'])&(raw.log_seed==row['log_seed'])&(raw.method==row['method'])]
                assert len(match)==1
                for name in ['mortality','discharge','unresolved','return']:assert abs(float(match.iloc[0][name])-row[name])<1e-10
            checked+=1
        cache=json.loads((root/'observed_data.json').read_text());assert digest(root/'observed.npz')==cache['data_sha256']
        for rep in range(8):
            here=root/'bootstrap'/f'replicate_{rep}';meta=json.loads((here/'completed.json').read_text())
            assert meta['source_sha256']==digest(ROOT/'scripts/anchor10_bootstrap.py') and meta['model_sources']==sources
            assert meta['observed_data_sha256']==cache['data_sha256'] and meta['no_true_evaluation']
            for name,sha in [('world.joblib',meta['world_sha256']),('predictions.npz',meta['prediction_sha256'])]:assert digest(here/name)==sha
            checked+=1
    links=0
    for name in ['RESULTS_KO.html','THEORY_KO.html']:
        parser=Links();parser.feed((out/name).read_text())
        for link in parser.links:assert (out/link.split('#')[0]).exists(),(name,link)
        links+=len(parser.links)
    assert independent_error<1e-12 and maximin_error<1e-12 and finite_nonworsening_violation<1e-10
    result=stamp(all_passed=True,metadata_records=checked,local_report_links=links,
        recomputed_gate_max_error=independent_error,recomputed_maximin_max_error=maximin_error,
        largest_finite_world_mortality_increase=finite_nonworsening_violation,
        report_manifest_sha256=digest(out/'report_manifest.json'),source_sha256=digest(__file__),
        same_source_version_as_report=True,observed_only_data_cache_verified=True,
        new_p_values_or_confirmation_claims=False)
    write_json(out/'final_integrity_audit.json',result);print(result,flush=True)


if __name__=='__main__':main()
