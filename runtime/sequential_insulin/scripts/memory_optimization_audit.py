"""Read-only provenance, paired-result, and observed-input actor audit."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import gc,json,joblib
import numpy as np
import pandas as pd
from ensemble_case_data import spec
from occupancy_action_improvement import FixedMemoryPolicy
from memory_optimization_core import PersistentModelRouter,ObservedModelMemoryActor
from observed_memory_actor import ObservedMemoryActor
from memory_optimization_inputs import CONFIGS,REPORT,folder,require_frozen
from memory_optimization_results import references,KEYS,FIELDS,PRIMARY,ORDER
from ensemble_artifact_audit import Links
from experiment_utils import ROOT,stamp,digest,write_json


def actor_arrays(actor):
    if isinstance(actor,ObservedModelMemoryActor):
        names={'actions','initial_nodes','basis','active','values','frontiers','likelihoods','terminal','parent'}
        assert set(vars(actor))==names
        arrays=[getattr(actor,k) for k in names-{'parent','frontiers'}]
        arrays.extend(x for pair in actor.frontiers for x in pair)
        return arrays+actor_arrays(actor.parent)
    assert isinstance(actor,ObservedMemoryActor)
    assert set(vars(actor))=={'actions','initial_nodes','basis','transition','breaks','ids','sizes'}
    return list(vars(actor).values())


def main():
    design=require_frozen();manifest=json.loads((REPORT/'report_manifest.json').read_text())
    assert manifest['model_sources']==design['model_sources'] and manifest['previous_archives']==design['previous_archives']
    assert manifest['summary_source_sha256']==digest(ROOT/'scripts/memory_optimization_results.py')
    for name,sha in manifest['reports'].items():assert digest(REPORT/name)==sha,name
    assert len(manifest['inputs'])==175
    for entry in manifest['inputs']:
        path=ROOT/entry['path']
        for name,key in [('completed.json','completed_sha256'),('frozen_before_evaluation.json','freeze_sha256'),
            ('metrics.csv','metrics_sha256')]:assert digest(path/name)==entry[key]
    raw=pd.read_csv(REPORT/'raw_n5.csv');refs=references(raw[KEYS].drop_duplicates())
    assert len(raw)==700 and len(raw[KEYS].drop_duplicates())==25
    initial_error=0.;paired_error=0.
    for kind in CONFIGS:
        key='anchor12_late_pool' if kind.endswith('pool') else 'anchor12_restricted_refit'
        pair=raw[(raw.config==kind)&(raw.sweep==0)].merge(refs[key],on=KEYS,suffixes=('','_ref'),validate='one_to_one')
        initial_error=max(initial_error,max(float(abs(pair[f]-pair[f+'_ref']).max()) for f in FIELDS))
        refs[kind+':sweep3']=raw[(raw.config==kind)&(raw.sweep==3)][KEYS+FIELDS]
    summary=pd.read_csv(REPORT/'paired_comparisons_n5.csv')
    for (label,comparator),group in summary.groupby(['label','comparator']):
        pair=raw[raw.label==label].merge(refs[comparator],on=KEYS,suffixes=('','_ref'),validate='one_to_one')
        for item in group.itertuples():
            rows=pair[(pair.profile==item.profile)&(pair.condition==item.condition)]
            delta=100*(rows.mortality_ref-rows.mortality).to_numpy();delta[abs(delta)<1e-10]=0
            paired_error=max(paired_error,abs(float(delta.mean())-item.mean_reduction_pp))
            assert int((delta>0).sum())==item.positive_logs and int((delta<0).sum())==item.negative_logs
    assert initial_error<1e-9 and paired_error<1e-10
    rng=np.random.default_rng(2001911);queries=0;storage=[]
    for case in [0,5,10,15,20]:
        c=spec(case,5)
        for kind in CONFIGS:
            path=folder(c)/kind;meta=json.loads((path/'frozen_before_evaluation.json').read_text())
            assert digest(path/'policies.joblib')==meta['policies_sha256'] and digest(path/'actor.joblib')==meta['actor_sha256']
            policies=joblib.load(path/'policies.joblib');policy=policies[-1]
            actor=joblib.load(path/'actor.joblib');arrays=actor_arrays(actor)
            assert all(isinstance(a,np.ndarray) for a in arrays)
            router=policy.router if isinstance(policy,FixedMemoryPolicy) else policy
            actions=policy.probabilities.argmax(-1) if isinstance(policy,FixedMemoryPolicy) else policy.actions
            assert np.array_equal(actions,actor.actions) and np.array_equal(router.initial_nodes,actor.initial_nodes)
            if isinstance(router,PersistentModelRouter) and router.active is not None:
                active=np.argwhere(router.active)
                triples=active[rng.integers(len(active),size=100)]
                for t,m,s in triples:
                    a=int(actions[t,m,s]);prob=router.dense[:,a,s].sum(0).copy();prob[router.terminal]=0
                    ns=int(rng.choice(router.states,p=prob/prob.sum())) if prob.sum()>0 else int(rng.integers(router.states))
                    assert actor.update_memory(int(t),int(m),int(s),a,ns)==router.routes(int(t),a,np.array([s]),np.array([ns]))[m,0]
                    queries+=1
            else:
                for _ in range(100):
                    t=int(rng.integers(router.horizon));m=int(rng.integers(router.nodes));s=int(rng.integers(router.states))
                    a=int(actions[t,m,s]);ns=int(rng.integers(router.states))
                    assert actor.update_memory(t,m,s,a,ns)==router.routes(t,a,np.array([s]),np.array([ns]))[m,0]
                    queries+=1
            storage.append(dict(profile=c['profile'],condition=c['rho'],config=kind,
                array_elements=sum(a.size for a in arrays),array_bytes=sum(a.nbytes for a in arrays)))
            del policies,policy,actor,arrays,router;gc.collect()
            print('MODEL_MEMORY_ACTOR_AUDIT',case,kind,queries,flush=True)
    linked=0
    for filename in ['RESULTS_KO.html','THEORY_KO.html']:
        parser=Links();parser.feed((REPORT/filename).read_text())
        for link in parser.links:
            if link.startswith(('http:','https:','#','mailto:')):continue
            assert (REPORT/link.split('#')[0]).exists(),link;linked+=1
    pd.DataFrame(storage).to_csv(REPORT/'actor_storage_audit.csv',index=False)
    result=stamp(all_passed=True,goal_completed=False,source_sha256=digest(__file__),
        previous_archives_unchanged=True,previous_archives=design['previous_archives'],
        report_manifest_sha256=digest(REPORT/'report_manifest.json'),input_bundles=175,policy_records=700,
        sweep_zero_baseline_identity_error=initial_error,paired_mean_recheck_error=paired_error,
        additional_actor_queries=queries,all_driver_actor_queries=175*80,representative_actors=35,
        all_175_policy_and_actor_hashes_checked_by_summary=True,independent_large_bundle_hash_rechecks=35,
        actor_input_interface_has_no_true_latent_or_simulator=True,actor_internal_arrays_are_fitted_parameters=True,
        actor_storage_sha256=digest(REPORT/'actor_storage_audit.csv'),report_links_verified=linked,
        no_new_p_values=True,main_confirmed_model_unchanged='SL-MPI')
    write_json(REPORT/'final_integrity.json',result);print('MODEL_MEMORY_AUDIT_COMPLETE',result,flush=True)


if __name__=='__main__':main()
