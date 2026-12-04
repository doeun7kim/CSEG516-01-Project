"""All prespecified controls and checkpoints; descriptive development only."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from experiment_utils import ROOT,stamp,digest,write_json
from ensemble_case_data import spec
from policy_bank_results import references as previous_references
from separated_risk_inputs import require_previous,folder,load_context
from separated_risk_model import CONFIGS

KEYS=['profile','condition','log_seed'];FIELDS=['mortality','return','discharge','unresolved']
PRIMARY='separated:routing_sweep3'
ORDER=[('main',0.),('main',.1),('main',.3),('external',.1),('external',.3)]


def references(keep):
    refs=previous_references(keep);old=pd.read_csv(ROOT/'reports/anchor18/raw_n5.csv')
    for kind in ['policy_bank','repeated_cost','shuffled_bank']:
        refs['anchor18_'+kind]=old[(old.config==kind)&(old.method=='routing_sweep3')][KEYS+FIELDS].merge(keep,on=KEYS,validate='one_to_one')
    continued=pd.read_csv(ROOT/'reports/mortality_policy_bank_optimizer/raw_after_continuation.csv')
    for kind in ['policy_bank','shuffled_bank']:
        refs['anchor18_'+kind+'_converged']=continued[(continued.config==kind)&(continued.method=='routing_sweep3')][KEYS+FIELDS].merge(keep,on=KEYS,validate='one_to_one')
    assert len(refs)==31
    for name,frame in refs.items():assert len(frame)==25 and not frame.duplicated(KEYS).any(),name
    return refs


def main():
    sources,_,_=require_previous();out=ROOT/'reports/anchor19'
    checks=json.loads((out/'diagnostic_checks.json').read_text());assert checks['all_passed']
    assert checks['source_sha256']==digest(ROOT/'scripts/anchor19_diagnostic_checks.py')
    assert checks['diagnostic_sha256']==digest(ROOT/'scripts/anchor19_diagnostic.py')
    parts=[];fits=[];runtimes=[];diagnostics={name:[] for name in ['policy_residual','stage_residuals','policy_contrast','moment_diagnostic','event_conditional_KL']}
    for index in range(25):
        c=spec(index,5);root=folder(c);features,context,context_sha=load_context(c);del features
        for kind in CONFIGS:
            path=root/kind;done=json.loads((path/'completed.json').read_text());meta=json.loads((path/'frozen_before_evaluation.json').read_text())
            assert done['model_sources']==meta['model_sources']==sources and meta['context_sha256']==context_sha
            for name,sha in [('metrics.csv',done['metrics_sha256']),('frozen_before_evaluation.json',done['freeze_sha256']),
                ('world.joblib',meta['world_sha256']),('actions.npz',meta['actions_sha256'])]:assert digest(path/name)==sha
            for name,sha in meta['controller_hashes'].items():assert digest(path/f'{name}.joblib')==sha
            frame=pd.read_csv(path/'metrics.csv');assert len(frame)==4
            assert set(frame.method)=={'belief','action_sweep3','routing_sweep1','routing_sweep3'}
            assert abs(frame.mortality+frame.discharge+frame.unresolved-1).max()<1e-9
            assert abs(frame['return']-frame.discharge+frame.mortality).max()<1e-9
            frame['label']=frame.config+':'+frame.method;parts.append(frame)
            f=meta['fitting'];refit=f['full_data_refit'];steps=f['candidates']+([] if refit is None else [refit])
            assert all(x['objective_after']<=x['objective_before']+1e-10 for x in steps)
            gap=max(x['optimization_certificate']['strong_convex_objective_gap_upper'] for x in steps);assert gap<=1e-8
            fits.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,
                selected_ridge=f['selected_ridge'],zero_head_selected=f['zero_head_selected'],
                validation_gain=f['selected_validation_ll']-f['baseline_validation_ll'],
                full_observed_ll_change=f['full_training_ll']-f['baseline_full_training_ll'],
                full_frozen_gain=0. if refit is None else refit['frozen_training_gain'],
                zero_coefficients=meta['zero_head_identity_fallback'] is not None,
                maximum_coefficient=0. if refit is None else refit['maximum_coefficient'],
                maximum_channel_tilt=0. if refit is None else refit['maximum_channel_tilt'],
                stored_parameters=meta['head_parameter_count'],active_parameters=meta['active_parameter_count'],
                optimizer_unfinished=sum(not x['optimizer_success'] for x in steps),optimizer_solves=len(steps),
                maximum_objective_gap_bound=gap,fitted_mortality=meta['fitted']['routing_sweep3']['mortality'],
                actual_mortality=float(frame[frame.method=='routing_sweep3'].mortality.iloc[0]),
                numerical_H20_bound_pp=100*meta['planning_approximation']['H20_fixed_policy_mortality_error_bound']))
            runtimes.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,seconds=done['seconds'],job_id=done['slurm_job_id']))
        droot=root/'diagnostic';dm=json.loads((droot/'completed.json').read_text())
        assert dm['model_sources']==sources and dm['not_used_for_training_or_selection']
        assert dm['source_sha256']==digest(ROOT/'scripts/anchor19_diagnostic.py') and dm['context_sha256']==context_sha
        for name,sha in dm['artifacts'].items():assert digest(droot/name)==sha
        for name,dest in diagnostics.items():dest.append(pd.read_csv(droot/f'{name}.csv'))
    raw=pd.concat(parts,ignore_index=True);assert len(raw)==400 and not raw.duplicated(KEYS+['config','method']).any()
    refs=references(raw[KEYS].drop_duplicates());historical=list(refs)
    for kind in CONFIGS:refs[kind+':routing_sweep3']=raw[(raw.config==kind)&(raw.method=='routing_sweep3')][KEYS+FIELDS]
    comparisons=[];means=[];paired=[]
    for label,group in raw.groupby('label'):
        for name,ref in refs.items():
            if name==label:continue
            pair=group.merge(ref,on=KEYS,suffixes=('','_reference'),validate='one_to_one');assert len(pair)==25
            for (profile,rho),sub in pair.groupby(['profile','condition']):
                d=100*(sub.mortality_reference-sub.mortality).to_numpy();d[abs(d)<1e-10]=0
                comparisons.append(dict(profile=profile,condition=rho,label=label,comparator=name,n=len(d),
                    mean_reduction_pp=float(d.mean()),median_reduction_pp=float(np.median(d)),paired_sd_pp=float(d.std(ddof=1)),
                    positive_logs=int((d>0).sum()),negative_logs=int((d<0).sum()),tied_logs=int((d==0).sum()),
                    mean_reward_change=float((sub['return']-sub['return_reference']).mean()),
                    mean_discharge_change_pp=100*float((sub.discharge-sub.discharge_reference).mean()),
                    mean_unresolved_change_pp=100*float((sub.unresolved-sub.unresolved_reference).mean())))
            if label==PRIMARY:
                one=pair[KEYS].copy();one['comparator']=name;one['mortality_reduction_pp']=100*(pair.mortality_reference-pair.mortality);paired.append(one)
        for (profile,rho),sub in group.groupby(['profile','condition']):means.append(dict(profile=profile,condition=rho,label=label,n=len(sub),**{f:float(sub[f].mean()) for f in FIELDS}))
    for name in historical:
        for (profile,rho),sub in refs[name].groupby(['profile','condition']):means.append(dict(profile=profile,condition=rho,label=name,n=len(sub),**{f:float(sub[f].mean()) for f in FIELDS}))
    comparison=pd.DataFrame(comparisons);means=pd.DataFrame(means);fit=pd.DataFrame(fits)
    diag={name:pd.concat(values,ignore_index=True) for name,values in diagnostics.items()}
    expected={'policy_residual':200,'stage_residuals':4000,'policy_contrast':100,'moment_diagnostic':200,'event_conditional_KL':200}
    for name,n in expected.items():assert len(diag[name])==n
    chains=diag['event_conditional_KL'];assert chains.maximum_chain_rule_error.max()<1e-10
    assert abs(chains.full_KL_reduction-chains.event_KL_reduction-chains.conditional_alive_KL_reduction).max()<1e-10
    envelope=[]
    for (profile,rho),sub in means.groupby(['profile','condition']):
        prior=sub[sub.label.isin(historical)];best=prior.loc[prior.mortality.idxmin()];own=sub[sub.label==PRIMARY].iloc[0]
        envelope.append(dict(profile=profile,condition=rho,descriptive_best_reference=best.label,
            reference_mortality_percent=100*best.mortality,candidate_mortality_percent=100*own.mortality,
            candidate_reduction_pp=100*(best.mortality-own.mortality),reward_change=own['return']-best['return'],
            discharge_change_pp=100*(own.discharge-best.discharge),unresolved_change_pp=100*(own.unresolved-best.unresolved)))
    envelope=pd.DataFrame(envelope)
    tables={'raw_n5':raw,'paired_comparisons_n5':comparison,'mean_metrics_n5':means,'fitting_n5':fit,
        'runtimes_n5':pd.DataFrame(runtimes),'primary_paired_n5':pd.concat(paired,ignore_index=True),'descriptive_reference_envelope_n5':envelope}
    tables.update({name+'_n5':value for name,value in diag.items()})
    for name,frame in tables.items():frame.to_csv(out/f'{name}.csv',index=False)
    primary=comparison[comparison.label==PRIMARY]
    signs={name:dict(positive=int((g.mean_reduction_pp>1e-10).sum()),negative=int((g.mean_reduction_pp < -1e-10).sum()),
        tied=int((abs(g.mean_reduction_pp)<=1e-10).sum())) for name,g in primary.groupby('comparator')}
    mortality=means.pivot(index='label',columns=['profile','condition'],values='mortality').reindex(columns=pd.MultiIndex.from_tuples(ORDER))*100
    effects=primary.pivot(index='comparator',columns=['profile','condition'],values='mean_reduction_pp').reindex(columns=pd.MultiIndex.from_tuples(ORDER))
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.5))
    for ax,comp in zip(axes,['anchor18_policy_bank_converged','anchor12_late_pool','anchor12_restricted_refit']):
        for kind,color in zip(CONFIGS,['#0f766e','#7c3aed','#6b7280','#b45309']):
            sub=comparison[(comparison.label==kind+':routing_sweep3')&(comparison.comparator==comp)]
            values=[float(sub[(sub.profile==p)&(sub.condition==r)].mean_reduction_pp.iloc[0]) for p,r in ORDER]
            ax.plot(range(5),values,'o-',color=color,label=kind,linewidth=1)
        ax.axhline(0,color='#b91c1c',linewidth=.8);ax.set_title('vs '+comp,fontsize=9)
        ax.set_xticks(range(5),['Main 0','Main .1','Main .3','O2/G .1','O2/G .3'],rotation=30);ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean mortality reduction (percentage points)');axes[0].legend(fontsize=8)
    fig.suptitle('Separated terminal / continuation calibration: five reused logs per condition',fontsize=11)
    fig.tight_layout();fig.savefig(out/'separated_risk_n5.png',dpi=160);fig.savefig(out/'separated_risk_n5.pdf', metadata={'CreationDate': None, 'ModDate': None});plt.close(fig)
    moment=diag['moment_diagnostic'];contrast=diag['policy_contrast']
    diagnostic=moment[(moment.config=='separated')&(moment.weighting=='true_reference_policy')].groupby(['profile','condition'])[['full_KL_reduction','cost_moment_MAE_reduction']].mean()
    event=chains[(chains.config=='separated')&(chains.weighting=='true_reference_policy')].groupby(['profile','condition'])[['event_KL_reduction','conditional_alive_KL_reduction','death_mass_MAE_reduction']].mean()
    rank=contrast[contrast.config=='separated'].groupby(['profile','condition'])[['fitted_gain_pp','actual_gain_pp']].mean()
    wrong=int(((rank.fitted_gain_pp>1e-8)&(rank.actual_gain_pp < -1e-8)).sum())
    state=stamp(goal_turn_classification='progress',goal_completed=False,development_only=True,no_new_p_values=True,
        primary=PRIMARY,primary_endpoint='H20 mortality; lower original reward allowed',sign_counts=signs,
        condition_log_datasets=25,variants=100,policy_evaluation_records=400,exact_error_records=200,event_KL_records=200,
        all_historical_mean_comparisons_positive=all(signs[x]['positive']==5 for x in historical),historical_reference_count=len(historical),
        maximum_identity_error=float(diag['policy_residual'].identity_error.max()),maximum_chain_rule_error=float(chains.maximum_chain_rule_error.max()),
        maximum_objective_gap_bound=float(fit.maximum_objective_gap_bound.max()),unfinished_optimizer_solves=int(fit.optimizer_unfinished.sum()),
        model_sources=sources,source_sha256=digest(__file__),validated_main_unchanged='anchor7 SL-MPI',independent_confirmation_completed=False,
        previous_confirmation_primary_passes=170,previous_confirmation_primary_total=175,
        true_reference_full_KL_better_conditions=int((diagnostic.full_KL_reduction>1e-12).sum()),
        true_reference_cost_moment_MAE_better_conditions=int((diagnostic.cost_moment_MAE_reduction>1e-12).sum()),
        true_reference_event_KL_better_conditions=int((event.event_KL_reduction>1e-12).sum()),
        true_reference_conditional_alive_KL_better_conditions=int((event.conditional_alive_KL_reduction>1e-12).sum()),
        true_reference_death_mass_MAE_better_conditions=int((event.death_mass_MAE_reduction>1e-12).sum()),
        fitted_mean_improvement_but_actual_mean_harm_conditions=wrong)
    write_json(out/'research_state.json',state)
    def table(frame):return '<div class="scroll">'+frame.to_html(float_format=lambda x:f'{x:.8f}')+'</div>'
    names=['SL_MPI','CAPS','routed','ensemble_mean_gate','anchor11_routed_mean','anchor12_restricted_refit','anchor12_late_pool',
        'event_shared_features','anchor17_policy_cost','anchor18_policy_bank_converged']+[x+':routing_sweep3' for x in CONFIGS]
    fit_table=fit.groupby(['config','profile','condition']).agg(validation_gain=('validation_gain','mean'),zero_heads=('zero_coefficients','sum'),
        observed_ll_change=('full_observed_ll_change','mean'),gap_upper=('maximum_objective_gap_bound','max'),unfinished=('optimizer_unfinished','sum'))
    event_table=chains.groupby(['config','profile','condition','weighting'])[['event_KL_reduction','conditional_alive_KL_reduction','full_KL_reduction','death_mass_MAE_reduction','discharge_mass_MAE_reduction']].mean()
    contrast_table=contrast.groupby(['config','profile','condition'])[['fitted_gain_pp','actual_gain_pp','initial_error_contrast_pp','immediate_death_error_contrast_pp','continuation_error_contrast_pp']].mean()
    content='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>사망 사건과 후속 위험을 분리한 모델</title><style>body{font:16px/1.8 system-ui;max-width:1250px;margin:36px auto;padding:0 24px;color:#182536}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px;width:100%}th,td{border:1px solid #ccd6df;padding:8px;text-align:right}img{max-width:100%}.note{background:#fffbeb;border-left:4px solid #b45309;padding:16px}</style><h1>사망 사건과 후속 위험을 분리한 모델</h1>'''
    content+='<p>사망·퇴원·계속 관찰 사건의 확률과, 계속 관찰되는 경우의 다음 상태 분포를 따로 보정했다. 지속형 잠재 교란의 posterior는 고정하며 최종 정책은 사망률을 최소화한다. 보상 감소는 허용하되 퇴원·미해결 비율과 함께 공개한다.</p>'
    content+=f'<p>주 후보의 평균 사망률 개선은 직전 수렴 보완 후보 대비 {signs["anchor18_policy_bank_converged"]["positive"]}/5, pooling 후보 대비 {signs["anchor12_late_pool"]["positive"]}/5, SL-MPI 대비 {signs["SL_MPI"]["positive"]}/5 조건이다. 공동 정규화 대비 {signs["joint_normalized:routing_sweep3"]["positive"]}/5 조건에서 개선됐다.</p>'
    content+='<div class="note">25개 재사용 개발 로그·100개 모델·400개 정책 평가다. 이번 결과는 새로운 독립 확인, p-value 또는 Holm 통과가 아니다. 기존 SL-MPI의 독립 확인은 주요 비교 175개 중 170개 통과·5개 미통과다. 이전 비교 정책 31개에는 같은 방법의 설정·개발 후보·최적화 보완도 포함되며 최신 논문 원본 구현 31개를 의미하지 않는다.</div>'
    content+='<h2>주요 정책의 사망률 (%)</h2>'+table(mortality.reindex(names))
    content+='<img src="separated_risk_n5.png" alt="분리 모델과 세 대조 모델의 조건별 평균 사망률 차이">'
    content+='<h2>조건별 이전 최저 평균과 비교</h2><p>설명용 최솟값이며 하나의 배포 정책이나 고정된 검정 대상이 아니다.</p>'+table(envelope.set_index(['profile','condition']))
    content+='<h2>모든 checkpoint·비교 정책</h2>'+table(mortality)+'<h2>주 후보의 짝지은 평균 사망률 감소 (pp)</h2><p>양수가 개선이다. 미세한 수치 차이를 실질적 또는 통계적 우위로 해석하지 않는다.</p>'+table(effects)
    content+='<h2>보상·퇴원율·미해결 비율</h2><p>H20 미해결 상태는 관찰 기간 내 사망·퇴원하지 않은 상태이며 완치나 장기 생존을 뜻하지 않는다.</p>'+table(means.set_index(['label','profile','condition']))
    content+='<h2>검증 선택·최적화</h2><p>λ=1, 0.1, 0.01, 0.001과 zero head를 관측 검증 우도로 비교했다. 같은 λ의 분리·event_only·shuffled_alive는 사건 블록을 똑같이 적합한다. 서로 다른 λ가 선택되면 최종 사건 확률은 달라진다. 전체 84개 저장 계수 중 event_only는 56개만 활성이다. 각 채널 tilt 한계는 4, log density ratio 한계는 8이다. 공동 모델은 최대 2,400회, 분리 모델은 블록당 최대 1,200회를 허용했다. 목적함수 최적화 오차 상한 10⁻⁸은 인과적 사망 위험의 신뢰구간이 아니다.</p>'+table(fit_table)
    content+='<h2>사건 확률 오차와 생존 후 분포 오차</h2><p>전체 KL은 사건 KL과 참 사건 질량으로 가중한 조건부 KL의 합이다. 사망·퇴원 내부 분포를 유지하므로 두 종결 조건부 KL의 변화는 0이다. 각 값은 모든 정책을 고정한 뒤 참 환경으로 계산한 진단이며 학습에 사용하지 않았다. 양수가 개선이다.</p>'+table(event_table)
    content+=f'<p>주 후보의 기준 정책 방문 분포에서 사건 KL 개선 {state["true_reference_event_KL_better_conditions"]}/5, 비종결 조건부 KL 개선 {state["true_reference_conditional_alive_KL_better_conditions"]}/5, 사망 확률 MAE 개선 {state["true_reference_death_mass_MAE_better_conditions"]}/5 조건이다.</p>'
    content+='<h2>같은 정책 비용 특징으로 비교한 오차</h2>'+table(moment.groupby(['config','profile','condition','weighting'])[['full_KL_reduction','cost_moment_MAE_reduction','base_death_hazard_MAE','candidate_death_hazard_MAE']].mean())
    content+='<h2>정책 변경의 오차 분해</h2><p>실제 개선 = 적합 모델의 예상 개선 + 초기 분포 오차 차이 + 즉시 사망 오차 차이 + 후속 가치 오차 차이다. 항별 차이는 개별 모듈의 인과적 효과가 아니다.</p>'+table(contrast_table)
    content+=f'<p>주 후보에서 적합 모델의 평균 개선 예상과 실제 평균 악화가 함께 나타난 조건은 {wrong}개다. 사건 확률을 분리하는 성질 자체가 새 정책의 사망률 우위를 보장하지는 않는다.</p>'
    content+='<h2>증거의 범위</h2><p>다섯 조건은 같은 공개 패혈증 시뮬레이터의 구조적 설정이며 다섯 임상 데이터셋이 아니다. 기준 모델 구조와 checkpoint 선택에도 같은 validation이 사용됐다. 독립 검증이나 cross-fitting으로 부르지 않으며 이번 개발 결과만으로 확인 모델 SL-MPI를 교체하지 않는다. PFN과 약한 overlap 조건은 추가하지 않았다.</p>'
    content+='<p><a href="THEORY_KO.html">이론·관련 논문</a> · <a href="development_design.json">고정 설계</a> · <a href="implementation_checks.json">모델 수치 검증</a> · <a href="diagnostic_checks.json">KL 진단의 독립 검증</a> · <a href="raw_n5.csv">모든 결과</a> · <a href="paired_comparisons_n5.csv">모든 비교</a> · <a href="event_conditional_KL_n5.csv">사건별 KL</a> · <a href="policy_contrast_n5.csv">정책 오차 분해</a> · <a href="../mortality_policy_bank_optimizer/RESULTS_KO.html">직전 최적화 보완</a> · <a href="../anchor7/RESULTS_KO.html">기존 독립 확인</a></p></html>'
    (out/'RESULTS_KO.html').write_text(content)
    reports={p.name:digest(p) for p in out.iterdir() if p.is_file() and 'manifest' not in p.name and 'integrity' not in p.name and 'bundle' not in p.name and not p.name.startswith('export_') and p.name!='MORTALITY_DECISION_KO.html'}
    write_json(out/'report_manifest.json',stamp(model_sources={p.name:digest(p) for p in (ROOT/'scripts').glob('separated_risk_*.py')},reports=reports,
        previous_anchor18_bundle_sha256=digest(ROOT/'reports/anchor18/final_bundle_audit.json'),
        previous_optimizer_audit_sha256=digest(ROOT/'reports/mortality_policy_bank_optimizer/final_integrity.json')))
    print('SEPARATED_RISK_READOUT',json.dumps(state),flush=True)


if __name__=='__main__':main()
