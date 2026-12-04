"""Fixed-sample paired mortality analysis; no optional continuation by p-value."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
import numpy as np
import pandas as pd
from scipy import stats
from experiment_utils import ROOT,write_json,stamp,digest
from mortality_study_cases import require_freeze


def holm(p):
    p=np.asarray(p);order=np.argsort(p);out=np.empty(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out


def tests(d,alpha,family_size,rng):
    d=np.asarray(d,dtype=float);d=np.where(abs(d)<1e-12,0.,d)
    n=len(d);mean=float(d.mean());sd=float(d.std(ddof=1));se=sd/np.sqrt(n)
    if se>0:
        statistic=mean/se;p=float(2*stats.t.sf(abs(statistic),n-1))
    else:statistic=np.inf if mean else 0.;p=0. if mean else 1.
    crit95=stats.t.ppf(.975,n-1);crit_family=stats.t.ppf(1-alpha/(2*family_size),n-1)
    boot=np.mean(d[rng.integers(0,n,(20000,n))],axis=1)
    extremes=0;draws=100000
    for _ in range(draws//5000):
        signs=rng.integers(0,2,(5000,n))*2-1
        extremes+=int(np.sum(abs(signs@d/n)>=abs(mean)-1e-15))
    sign_p=(extremes+1)/(draws+1)
    wilcox=float(stats.wilcoxon(d,zero_method='pratt',alternative='two-sided',method='auto').pvalue) if np.any(d) else 1.
    return dict(n=n,mean_difference=mean,paired_sd=sd,paired_se=se,t_p=p,
        ci95_low=mean-crit95*se,ci95_high=mean+crit95*se,
        simultaneous_ci_low=mean-crit_family*se,simultaneous_ci_high=mean+crit_family*se,
        bootstrap_ci95_low=float(np.quantile(boot,.025)),bootstrap_ci95_high=float(np.quantile(boot,.975)),
        signflip_p=sign_p,wilcoxon_p=wilcox,positive_logs=int((d>0).sum()),negative_logs=int((d<0).sum()),
        tied_logs=int((d==0).sum()),standardized_paired_effect=mean/sd if sd>0 else None)


def main():
    freeze=require_freeze();design=json.loads((ROOT/'reports/anchor7/confirmation_design.json').read_text())
    out=ROOT/'reports/anchor7';root=ROOT/'results/anchor7/confirmation';parts=[]
    legacy=set(json.loads((ROOT/'reports/anchor6/final_model_freeze.json').read_text())['primary_baselines'])
    for profile,rho in design['conditions']:
        for offset in range(80):
            seed=design['seed_bases'][profile]+offset;folder=root/profile/f'shock_{rho:g}/seed_{seed}'
            path=folder/'mortality_evaluation/exact_metrics.csv'
            assert (path.parent/'exact_completed.json').exists(),path
            df=pd.read_csv(path);df['origin']='new_exact';parts.append(df)
            if offset>=20:continue
            for kind in ['iql','rnn_fqi','causal_dqn']:
                path=folder/'mortality_evaluation'/f'{kind}_metrics.csv'
                assert (path.parent/f'{kind}_completed.json').exists(),path
                df=pd.read_csv(path);df['origin']='new_neural';parts.append(df)
            for kind in ['exact','iql2000','iql6000','rnn_fqi','causal_dqn','kausik','delphic']:
                path=folder/'evaluation'/f'{kind}_metrics.csv'
                assert (path.parent/f'{kind}_completed.json').exists(),path
                df=pd.read_csv(path)
                if kind=='exact':
                    oldmain=float(df.loc[df.method=='main','mortality'].iloc[0])
                    newer=pd.read_csv(folder/'mortality_evaluation/exact_metrics.csv')
                    before=float(newer.loc[(newer.method=='previous_main')&(newer.horizon==20),'mortality'].iloc[0])
                    assert abs(oldmain-before)<1e-10,(profile,rho,seed,oldmain,before)
                df=df[df.method.isin(legacy)].copy();df['horizon']=20;df['origin']='preserved';parts.append(df)
    data=pd.concat(parts,ignore_index=True);data['unresolved']=1-data.mortality-data.discharge
    assert not data.duplicated(['profile','condition','log_seed','method','horizon']).any()
    assert np.max(abs(data['return']-(data.discharge-data.mortality)))<1e-8
    assert data.unresolved.min()>-1e-9
    data.to_csv(out/'mortality_confirmation_raw.csv',index=False)
    summary=data.groupby(['profile','condition','method','horizon']).agg(n=('log_seed','nunique'),
        mortality=('mortality','mean'),mortality_sd=('mortality','std'),reward=('return','mean'),
        discharge=('discharge','mean'),unresolved=('unresolved','mean')).reset_index()
    summary.to_csv(out/'mortality_confirmation_summary.csv',index=False)
    family=freeze['primary_baselines']+freeze['secondary_ablations'];family_size=len(family)*5
    assert len(set(family))==len(family)
    rng=np.random.default_rng(170011);rows=[];outcomes=[]
    for profile,rho in design['conditions']:
        g=data[(data.profile==profile)&(data.condition==rho)&(data.horizon==20)]
        ours=g[g.method=='main'].set_index('log_seed');assert len(ours)==80
        for name in family:
            baseline=g[g.method==name].set_index('log_seed')
            expected=20 if name in legacy or name in ['mortality_iql','mortality_rnn_fqi','mortality_causal_dqn'] else 80
            assert len(baseline)==expected,(profile,rho,name,len(baseline),expected)
            a=ours.loc[baseline.index];delta=baseline.mortality-a.mortality
            row=dict(profile=profile,condition=rho,baseline=name,
                category='primary' if name in freeze['primary_baselines'] else 'ablation',
                main_mortality=float(a.mortality.mean()),baseline_mortality=float(baseline.mortality.mean()),
                **tests(delta,design['alpha'],family_size,rng))
            rows.append(row)
            for metric in ['return','discharge','unresolved']:
                diff=a[metric]-baseline[metric];se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
                crit=stats.t.ppf(.975,len(diff)-1)
                outcomes.append(dict(profile=profile,condition=rho,baseline=name,metric=metric,n=len(diff),
                    main=float(a[metric].mean()),baseline_mean=float(baseline[metric].mean()),
                    difference=float(diff.mean()),ci95_low=float(diff.mean()-crit*se),ci95_high=float(diff.mean()+crit*se),
                    qualification='Secondary descriptive pointwise interval, not an additional superiority claim'))
    results=pd.DataFrame(rows)
    for name in ['t','signflip','wilcoxon']:results[name+'_holm_p']=holm(results[name+'_p'])
    results['superior']=(results.mean_difference>1e-12)&(results.t_holm_p<design['alpha'])
    results['all_sensitivity_tests_positive']=results.superior&(results.signflip_holm_p<design['alpha'])&(results.wilcoxon_holm_p<design['alpha'])
    results.to_csv(out/'mortality_confirmation_tests.csv',index=False)
    pd.DataFrame(outcomes).to_csv(out/'mortality_confirmation_tradeoffs.csv',index=False)
    primary=results[results.category=='primary'];ablations=results[results.category=='ablation']
    manifest=stamp(source_sha256=digest(__file__),freeze_sha256=digest(ROOT/'reports/anchor7/final_model_freeze.json'),
        independent_logs=400,primary_tests=len(primary),multiplicity_family=family_size,
        primary_passes=int(primary.superior.sum()),primary_sensitivity_passes=int(primary.all_sensitivity_tests_positive.sum()),
        ablation_passes=int(ablations.superior.sum()),all_primary_passed=bool(primary.superior.all()),
        alpha=design['alpha'],raw_rows=len(data),sample_extension=False,
        interpretation='Positive difference means lower main mortality. Formal family jointly contains primary comparisons and mechanism ablations.',
        caveats=['Sign-flip tests assume sign symmetry; Wilcoxon targets a rank/location null, not unrestricted equality of means.',
                 'Exact table evaluation has no rollout sampling error; neural baselines have 500000 rollout episodes per fitted log.',
                 'Five fixed variants of one public simulator are not a population of independent clinical datasets.'])
    write_json(out/'mortality_confirmation_manifest.json',manifest)
    print(json.dumps(manifest,indent=2),flush=True)
    print(primary.loc[~primary.superior].to_string(index=False),flush=True)


if __name__=='__main__':main()
