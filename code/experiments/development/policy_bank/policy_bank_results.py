"""Complete descriptive readout of policy-cost calibration; no fresh tests."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from experiment_utils import ROOT,stamp,digest,write_json
from ensemble_case_data import spec
from policy_cost_results import references as previous_references
from policy_bank_inputs import require_previous,folder
from policy_bank_model import CONFIGS

KEYS=['profile','condition','log_seed'];FIELDS=['mortality','return','discharge','unresolved']
PRIMARY='policy_bank:routing_sweep3'
ORDER=[('main',0.),('main',.1),('main',.3),('external',.1),('external',.3)]


def references(keep):
    refs=previous_references(keep);old=pd.read_csv(ROOT/'reports/anchor17/raw_n5.csv')
    for kind in ['policy_cost','immediate_death','shuffled_future']:
        refs['anchor17_'+kind]=old[(old.config==kind)&(old.method=='routing_sweep3')][KEYS+FIELDS].merge(keep,on=KEYS,validate='one_to_one')
    assert len(refs)==26
    for name,frame in refs.items():assert len(frame)==25 and not frame.duplicated(KEYS).any(),name
    return refs


def main():
    sources,_,_=require_previous();out=ROOT/'reports/anchor18'
    checks=json.loads((ROOT/'reports/anchor17/diagnostic_checks.json').read_text());assert checks['all_passed']
    assert checks['diagnostic_sha256']==digest(ROOT/'scripts/anchor17_diagnostic.py')
    info_checks=json.loads((out/'information_checks.json').read_text());assert info_checks['all_passed']
    assert info_checks['source_sha256']==digest(ROOT/'scripts/anchor18_information.py')
    parts=[];fits=[];contexts=[];errors=[];moments=[];contrasts=[];stages=[];locals_=[];coverages=[];runtimes=[];information=[]
    for index in range(25):
        c=spec(index,5);root=folder(c);ctx=json.loads((root/'context/completed.json').read_text())
        assert ctx['model_sources']==sources and not ctx['true_simulator_access']
        assert ctx['base_structure_and_checkpoint_selected_using_same_validation']
        for name,sha in ctx['artifacts'].items():assert digest(root/'context'/name)==sha
        for phase in ['training','full']:
            for detail in ctx['details'][phase]['policies']:
                contexts.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],phase=phase,channel=detail['name'],
                    **{k:detail[k] for k in ['reference_mortality','forward_backward_error','zero_visitation_rows']},
                    action_difference_from_primary=detail.get('action_difference_from_primary',0.)))
        for kind in CONFIGS:
            path=root/kind;done=json.loads((path/'completed.json').read_text());meta=json.loads((path/'frozen_before_evaluation.json').read_text())
            assert done['model_sources']==meta['model_sources']==sources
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
            fits.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,
                selected_ridge=f['selected_ridge'],zero_head_selected=f['zero_head_selected'],
                validation_gain=f['selected_validation_ll']-f['baseline_validation_ll'],
                full_observed_ll_change=f['full_training_ll']-f['baseline_full_training_ll'],
                full_frozen_gain=0. if refit is None else refit['frozen_training_gain'],
                zero_coefficients=meta['zero_head_identity_fallback'] is not None,
                maximum_coefficient=0. if refit is None else refit['maximum_coefficient'],
                maximum_channel_tilt=0. if refit is None else refit['maximum_channel_tilt'],
                maximum_row_total_tilt=0. if refit is None else refit['maximum_row_total_tilt'],
                parameters=meta['head_parameter_count'],optimizer_unfinished=sum(not x['optimizer_success'] for x in steps),
                fitted_mortality=meta['fitted']['routing_sweep3']['mortality'],
                actual_mortality=float(frame[frame.method=='routing_sweep3'].mortality.iloc[0]),
                numerical_H20_bound_pp=100*meta['planning_approximation']['H20_fixed_policy_mortality_error_bound']))
            runtimes.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,seconds=done['seconds'],job_id=done['slurm_job_id']))
        droot=root/'diagnostic';dm=json.loads((droot/'completed.json').read_text())
        assert dm['model_sources']==sources and dm['not_used_for_training_or_selection']
        assert dm['source_sha256']==digest(ROOT/'scripts/anchor18_diagnostic.py')
        for name,sha in dm['artifacts'].items():assert digest(droot/name)==sha
        for dest,name in [(errors,'policy_residual'),(moments,'moment_diagnostic'),(contrasts,'policy_contrast'),(stages,'stage_residuals'),(locals_,'local_prediction'),(coverages,'feature_coverage')]:dest.append(pd.read_csv(droot/f'{name}.csv'))
        iroot=root/'information';im=json.loads((iroot/'completed.json').read_text())
        assert im['model_sources']==sources and im['not_used_for_model_selection'] and not im['true_simulator_access']
        assert im['source_sha256']==digest(ROOT/'scripts/anchor18_information.py')
        for name,sha in im['artifacts'].items():assert digest(iroot/name)==sha
        information.append(pd.read_csv(iroot/'information.csv'))
    raw=pd.concat(parts,ignore_index=True);assert len(raw)==300 and not raw.duplicated(KEYS+['config','method']).any()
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
    comparison=pd.DataFrame(comparisons);means=pd.DataFrame(means);fit=pd.DataFrame(fits);context=pd.DataFrame(contexts)
    errors=pd.concat(errors,ignore_index=True);moments=pd.concat(moments,ignore_index=True);contrast=pd.concat(contrasts,ignore_index=True)
    stages=pd.concat(stages,ignore_index=True);local=pd.concat(locals_,ignore_index=True);coverage=pd.concat(coverages,ignore_index=True)
    assert len(errors)==150 and len(moments)==450 and len(contrast)==75 and len(stages)==3000 and len(local)==75 and len(coverage)==75
    assert (local.absolute_remainder<=local.second_order_bound+1e-9).all()
    information=pd.concat(information,ignore_index=True);assert len(information)==300
    envelope=[]
    for (profile,rho),sub in means.groupby(['profile','condition']):
        prior=sub[sub.label.isin(historical)];best=prior.loc[prior.mortality.idxmin()];own=sub[sub.label==PRIMARY].iloc[0]
        envelope.append(dict(profile=profile,condition=rho,descriptive_best_reference=best.label,
            reference_mortality_percent=100*best.mortality,candidate_mortality_percent=100*own.mortality,
            candidate_reduction_pp=100*(best.mortality-own.mortality),reward_change=own['return']-best['return'],
            discharge_change_pp=100*(own.discharge-best.discharge),unresolved_change_pp=100*(own.unresolved-best.unresolved)))
    envelope=pd.DataFrame(envelope)
    for name,frame in [('raw_n5',raw),('paired_comparisons_n5',comparison),('mean_metrics_n5',means),('fitting_n5',fit),
        ('context_n5',context),('runtimes_n5',pd.DataFrame(runtimes)),('policy_residual_n5',errors),('policy_contrast_n5',contrast),
        ('stage_residuals_n5',stages),('primary_paired_n5',pd.concat(paired,ignore_index=True)),('moment_diagnostic_n5',moments),
        ('local_prediction_n5',local),('feature_coverage_n5',coverage),('objective_geometry_n5',information),('descriptive_reference_envelope_n5',envelope)]:frame.to_csv(out/f'{name}.csv',index=False)
    primary=comparison[comparison.label==PRIMARY]
    signs={name:dict(positive=int((g.mean_reduction_pp>1e-10).sum()),negative=int((g.mean_reduction_pp < -1e-10).sum()),
        tied=int((abs(g.mean_reduction_pp)<=1e-10).sum())) for name,g in primary.groupby('comparator')}
    mortality=means.pivot(index='label',columns=['profile','condition'],values='mortality').reindex(columns=pd.MultiIndex.from_tuples(ORDER))*100
    effects=primary.pivot(index='comparator',columns=['profile','condition'],values='mean_reduction_pp').reindex(columns=pd.MultiIndex.from_tuples(ORDER))
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.5))
    for ax,comp in zip(axes,['anchor17_policy_cost','anchor12_late_pool','anchor12_restricted_refit']):
        for kind,color in zip(CONFIGS,['#0f766e','#6b7280','#b45309']):
            sub=comparison[(comparison.label==kind+':routing_sweep3')&(comparison.comparator==comp)]
            values=[float(sub[(sub.profile==p)&(sub.condition==r)].mean_reduction_pp.iloc[0]) for p,r in ORDER]
            ax.plot(range(5),values,'o-',color=color,label=kind,linewidth=1)
        ax.axhline(0,color='#b91c1c',linewidth=.8);ax.set_title('vs '+comp,fontsize=9)
        ax.set_xticks(range(5),['Main 0','Main .1','Main .3','O2/G .1','O2/G .3'],rotation=30);ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean mortality reduction (percentage points)');axes[0].legend(fontsize=8)
    fig.suptitle('Three policy-cost features: five reused development logs per condition',fontsize=11)
    fig.tight_layout();fig.savefig(out/'policy_bank_n5.png',dpi=160);fig.savefig(out/'policy_bank_n5.pdf', metadata={'CreationDate': None, 'ModDate': None});plt.close(fig)
    diagnostic=moments[(moments.config=='policy_bank')&(moments.weighting=='true_reference_policy')&(moments.channel=='mortality_routed')].groupby(['profile','condition'])[['full_KL_reduction','cost_moment_MAE_reduction']].mean()
    rank=contrast[contrast.config=='policy_bank'].groupby(['profile','condition'])[['fitted_gain_pp','actual_gain_pp']].mean()
    rank_wrong=int(((rank.fitted_gain_pp>1e-8)&(rank.actual_gain_pp < -1e-8)).sum())
    state=stamp(goal_turn_classification='progress',goal_completed=False,development_only=True,no_new_p_values=True,
        primary=PRIMARY,primary_endpoint='H20 mortality; lower original reward allowed',sign_counts=signs,
        condition_log_datasets=25,variants=75,policy_evaluation_records=300,exact_error_records=150,cost_moment_records=450,objective_geometry_records=300,
        all_historical_mean_comparisons_positive=all(signs[x]['positive']==5 for x in historical),historical_reference_count=len(historical),
        maximum_identity_error=float(errors.identity_error.max()),model_sources=sources,source_sha256=digest(__file__),
        validated_main_unchanged='anchor7 SL-MPI',independent_confirmation_completed=False,
        previous_confirmation_primary_passes=170,previous_confirmation_primary_total=175,
        true_reference_full_KL_better_conditions=int((diagnostic.full_KL_reduction>1e-12).sum()),
        true_reference_cost_moment_MAE_better_conditions=int((diagnostic.cost_moment_MAE_reduction>1e-12).sum()),
        fitted_mean_improvement_but_actual_mean_harm_conditions=rank_wrong)
    write_json(out/'research_state.json',state)
    def table(frame):return '<div class="scroll">'+frame.to_html(float_format=lambda x:f'{x:.8f}')+'</div>'
    names=['SL_MPI','CAPS','routed','ensemble_mean_gate','anchor11_routed_mean','anchor12_restricted_refit','anchor12_late_pool',
        'event_shared_features','anchor15_risk_h10','anchor16_policy_frozen','anchor17_policy_cost']+[x+':routing_sweep3' for x in CONFIGS]
    fit_table=fit.groupby(['config','profile','condition']).agg(validation_gain=('validation_gain','mean'),zero_heads=('zero_coefficients','sum'),
        observed_ll_change=('full_observed_ll_change','mean'),maximum_row_total_tilt=('maximum_row_total_tilt','max'),unfinished_optimizers=('optimizer_unfinished','sum'))
    moment_table=moments.groupby(['config','profile','condition','weighting','channel'])[['full_KL_reduction','cost_moment_MAE_reduction','base_death_hazard_MAE','candidate_death_hazard_MAE']].mean()
    contrast_table=contrast.groupby(['config','profile','condition'])[['fitted_gain_pp','actual_gain_pp','initial_error_contrast_pp','immediate_death_error_contrast_pp','continuation_error_contrast_pp']].mean()
    content='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>정책의 사망 위험에 맞춘 전이 모델</title><style>body{font:16px/1.8 system-ui;max-width:1250px;margin:36px auto;padding:0 24px;color:#182536}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px;width:100%}th,td{border:1px solid #ccd6df;padding:8px;text-align:right}img{max-width:100%}.note{background:#fffbeb;border-left:4px solid #b45309;padding:16px}</style><h1>정책의 사망 위험에 맞춘 전이 모델</h1>'''
    content+='<p>세 관측 메모리 정책의 미래 사망 위험에 맞춰 전이 확률을 보정했다. 잠재 유형 posterior는 고정하며 파라미터는 84개다. 같은 위험 특징을 반복한 대조군, 보조 두 정책의 미래 위험을 섞은 대조군도 같은 저장 파라미터 수로 비교했다. 최종 정책은 사망률을 최소화하며 원래 보상 감소를 허용한다.</p>'
    content+=f'<p>주 후보의 평균 사망률이 개선된 조건은 직전 단일 정책 특징 대비 {signs["anchor17_policy_cost"]["positive"]}/5, 기반 모델 대비 {signs["anchor12_restricted_refit"]["positive"]}/5, 구조 pooling 후보 대비 {signs["anchor12_late_pool"]["positive"]}/5다.</p>'
    content+='<div class="note">25개 재사용 개발 로그의 결과다. 새 독립 확인이나 p-value, Holm 통과를 주장하지 않는다. 기존 SL-MPI의 독립 확인은 주요 비교 175개 중 170개 통과·5개 미통과다. 26개 이전 비교 정책은 26개의 최신 논문 원본 구현을 뜻하지 않는다.</div>'
    content+='<h2>주요 정책의 사망률 (%)</h2>'+table(mortality.reindex(names))
    content+='<img src="policy_bank_n5.png" alt="여러 정책의 위험 특징과 반복·순열 대조 모델의 평균 사망률 차이">'
    content+='<h2>조건별 이전 최저 평균과 비교</h2><p>설명용 최솟값이며 하나의 배포 정책이나 고정된 검정 대상이 아니다.</p>'+table(envelope.set_index(['profile','condition']))
    content+='<h2>모든 checkpoint·비교 정책</h2>'+table(mortality)+'<h2>주 후보의 짝지은 평균 사망률 감소 (pp)</h2><p>양수가 개선이다. 수치 오차 범위의 차이를 실질적 개선으로 주장하지 않는다.</p>'+table(effects)
    content+='<h2>보상·퇴원율·미해결 비율</h2><p>H20 미해결 상태를 생존 확정이나 완치로 해석하지 않는다.</p>'+table(means.set_index(['label','profile','condition']))
    content+='<h2>검증 선택·최적화</h2><p>λ는 1, 0.1, 0.01, 0.001이며 검증 관측 우도로 선택했다. 직전 단일 모델 대비 파라미터 수(28→84), 전체 tilt 한계(4→12), 최적화 제한(80→160)도 바뀌었다. 새 세 후보끼리는 동일한 예산을 사용했다. 반복 대조군은 단일 특징에 λ/3을 적용한 것과 같으며 세 개의 독립 방향을 갖지는 않는다. 계수가 0이면 기존 정책을 그대로 재사용했다.</p>'+table(fit_table)
    content+='<h2>보조 정책의 다양성</h2><p>보상을 높이는 보조 정책도 사망률 민감도만 제공한다. 행동 차이는 전체 노드·상태의 비율이며 실제 방문 빈도나 성능 향상 그 자체가 아니다.</p>'+table(context.groupby(['phase','channel','profile','condition'])[['reference_mortality','action_difference_from_primary','zero_visitation_rows']].mean())
    content+='<h2>학습 목적함수의 곡률: 부가 분석</h2><p>zero head에서 고정 complete-score Hessian H₀를 계산했다. effective parameter count는 tr[H₀(H₀+λI)⁻¹]이다. 관측 우도의 정보행렬, 실제 인과 불확실성, 독립 표본 수 또는 confidence interval이 아니다. 학습·λ 선택에 사용하지 않은 부가 분석이며 같은 로그의 네 λ를 독립 실험으로 세지 않는다.</p>'+table(information.groupby(['config','profile','condition','ridge'])[['complete_score_numerical_rank','effective_parameter_count','regularized_condition_number']].mean())
    content+='<h2>미래 비용과 실제 전이 오차</h2><p>참 잠재 유형과 전이는 모든 정책을 고정한 후 진단에만 사용했다. 세 후보 모두 같은 세 정책의 비용 특징으로 비교했다. KL 감소와 비용 moment MAE 감소는 양수가 개선이다. 동일한 full KL이 세 채널에 반복되므로 독립 측정치 세 개로 세지 않는다.</p>'+table(moment_table)
    content+=f'<p>주 후보의 기준 정책 방문 분포에서 full KL이 좋아진 조건은 {state["true_reference_full_KL_better_conditions"]}/5, 미래 비용 moment MAE가 좋아진 조건은 {state["true_reference_cost_moment_MAE_better_conditions"]}/5다.</p>'
    content+='<h2>정책을 바꾸었을 때의 오차</h2><p>실제 개선 = 적합 모델의 예상 개선 + 초기 분포 오차 차이 + 즉시 사망 오차 차이 + 후속 가치 오차 차이다. 각 항은 별도 모듈의 인과 효과가 아니다.</p>'+table(contrast_table)
    content+=f'<p>적합 모델은 평균 개선을 예상했지만 실제 평균 사망률은 나빠진 조건이 {rank_wrong}개다. 세 정책의 특징을 사용해도 새 정책의 인과적 개선이 자동으로 보장되지는 않는다.</p>'
    content+='<h2>기준 정책이 방문하지 않은 행</h2><p>적합 모델의 방문량이 10⁻¹⁵ 이하인 행에 새 정책의 실제 방문 질량이 얼마나 놓이는지 진단했다. 여러 기준 정책을 합친 값은 한 정책의 값 이하이며, 이것을 작은 overlap 조건을 추가한 실험이나 안전 보장으로 해석하지 않는다.</p>'+table(coverage.groupby(['config','profile','condition'])[['primary_zero_visit_candidate_mass','bank_zero_visit_candidate_mass']].mean())
    content+='<h2>도함수와 2차 오차 한계</h2><p>기준 정책의 행동·메모리 갱신을 고정하고, 제공된 전이 모델 사이의 변화에 대해 검증했다. 75개 비교에서 잔차가 H(H−1)δ² 이내인지 확인했다. 이 모델 내부 검증은 미지의 참 환경에 대한 안전 보장이 아니다.</p>'+table(local.groupby(['config','profile','condition'])[['absolute_remainder','second_order_bound','maximum_row_TV']].max())
    content+='<h2>검증 자료 재사용과 범위</h2><p>사전 전체 재적합 전 모델을 사용해 tuning 특징을 만들었지만, 그 기반 모델의 구조·checkpoint 선택에는 같은 validation이 이미 사용됐다. 독립 검증이나 cross-fitting이라고 부르지 않는다. 다섯 조건은 하나의 공개 패혈증 시뮬레이터의 구조적 설정이며 다섯 임상 데이터셋이 아니다. 이번 개발 실험만으로 확인 모델을 교체하지 않는다.</p>'
    content+='<p><a href="THEORY_KO.html">이론·관련 논문</a> · <a href="development_design.json">고정 설계</a> · <a href="implementation_checks.json">모델 수치 검증</a> · <a href="../anchor17/diagnostic_checks.json">재사용한 진단 계산의 독립 검증</a> · <a href="raw_n5.csv">모든 결과</a> · <a href="paired_comparisons_n5.csv">모든 비교</a> · <a href="policy_contrast_n5.csv">정책 오차 분해</a> · <a href="../anchor17/MORTALITY_DECISION_KO.html">직전 비교</a> · <a href="../mortality_policy_feature_analysis/RESULTS_KO.html">직전 실패 원인</a> · <a href="../anchor7/RESULTS_KO.html">기존 독립 확인</a></p></html>'
    (out/'RESULTS_KO.html').write_text(content)
    reports={p.name:digest(p) for p in out.iterdir() if p.is_file() and 'manifest' not in p.name and 'integrity' not in p.name and 'bundle' not in p.name and not p.name.startswith('export_')}
    write_json(out/'report_manifest.json',stamp(model_sources={p.name:digest(p) for p in (ROOT/'scripts').glob('policy_bank_*.py')},
        reports=reports,previous_anchor17_bundle_sha256=digest(ROOT/'reports/anchor17/final_bundle_audit.json'),
        previous_mechanism_audit_sha256=digest(ROOT/'reports/mortality_policy_feature_analysis/final_integrity.json')))
    print('POLICY_BANK_READOUT',json.dumps(state),flush=True)


if __name__=='__main__':main()
