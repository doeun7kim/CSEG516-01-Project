"""Mortality-first complete readout of the frozen-calibration development pilot."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from experiment_utils import ROOT,stamp,digest,write_json
from ensemble_case_data import spec
from weighted_calibration_inputs import require_previous,folder
from weighted_calibration_model import CONFIGS

KEYS=['profile','condition','log_seed'];FIELDS=['mortality','return','discharge','unresolved']
PRIMARY='policy_frozen:routing_sweep3'


def references(keep):
    refs={};old=pd.read_csv(ROOT/'reports/anchor10/raw_n20.csv')
    for name in ['SL_MPI','CAPS','old_routing','belief','routed','ensemble_mean_gate','mean_minus_sd_gate','robust_contrast_lp']:
        refs[name]=old[old.method==name][KEYS+FIELDS].merge(keep,on=KEYS,validate='one_to_one')
    for stage,kinds,method,prefix in [
        (11,['routed_mean','routed_guarded'],'sweep3','anchor11_'),
        (12,['restricted_refit','late_drop','late_local','late_pool'],'routing_sweep3','anchor12_'),
        (14,['intercept','shared_features','latent_features'],'routing_sweep3','event_'),
        (15,['risk_h10','risk_h1','random3'],'routing_sweep3','anchor15_')]:
        prior=pd.read_csv(ROOT/f'reports/anchor{stage}/raw_n5.csv')
        for kind in kinds:refs[prefix+kind]=prior[(prior.config==kind)&(prior.method==method)][KEYS+FIELDS].merge(keep,on=KEYS,validate='one_to_one')
    for name,frame in refs.items():assert len(frame)==25 and not frame.duplicated(KEYS).any(),name
    assert len(refs)==20
    return refs


def main():
    sources,_,_=require_previous();out=ROOT/'reports/anchor16';parts=[];fits=[];contexts=[];diagnoses=[];groups=[];contrasts=[];stages=[];runtime=[]
    for index in range(25):
        c=spec(index,5);root=folder(c);context=json.loads((root/'context/completed.json').read_text())
        assert context['model_sources']==sources and context['training_context_uses_first_16000_episodes_only']
        for name,sha in context['artifacts'].items():assert digest(root/'context'/name)==sha
        for phase in ['training','full']:
            d=context[phase]
            contexts.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],phase=phase,
                **{key:d[key] for key in ['normalization','minimum_weight','maximum_weight','clipped_logging_mass','clipped_target_mass','model_weight_ESS_fraction','logging_expected_transitions','policy_expected_transitions']}))
        for kind in CONFIGS:
            path=root/kind;done=json.loads((path/'completed.json').read_text());meta=json.loads((path/'frozen_before_evaluation.json').read_text())
            assert done['model_sources']==meta['model_sources']==sources
            assert digest(path/'frozen_before_evaluation.json')==done['freeze_sha256']
            assert digest(path/'metrics.csv')==done['metrics_sha256'] and digest(path/'world.joblib')==meta['world_sha256']
            assert digest(path/'actions.npz')==meta['actions_sha256']
            for name,sha in meta['controller_hashes'].items():assert digest(path/f'{name}.joblib')==sha
            frame=pd.read_csv(path/'metrics.csv');assert len(frame)==4
            assert set(frame.method)=={'belief','action_sweep3','routing_sweep1','routing_sweep3'}
            assert np.max(abs(frame.mortality+frame.discharge+frame.unresolved-1))<1e-9
            assert np.max(abs(frame['return']-frame.discharge+frame.mortality))<1e-9
            frame['label']=frame.config+':'+frame.method;parts.append(frame)
            f=meta['fitting'];refit=f['full_data_refit'];optimizers=f['candidates']+([] if refit is None else [refit])
            assert all(x['objective_after']<=x['objective_before']+1e-10 for x in optimizers)
            fits.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,
                selected_ridge=f['selected_ridge'],zero_head_selected=f['zero_head_selected'],one_se_rejected=f['one_se_rejected'],
                validation_gain=f['selected_validation_gain'],validation_gain_se=f['selected_validation_gain_se'],
                maximum_validation_gain=max(x['validation_gain'] for x in f['candidates']),
                full_frozen_gain=f['full_frozen_gain'],full_observed_ll_change=f['full_training_ll']-f['baseline_full_training_ll'],
                zero_coefficients=refit is None or refit['maximum_coefficient']==0,
                maximum_coefficient=0. if refit is None else refit['maximum_coefficient'],parameters=meta['head_parameter_count'],
                optimizer_unfinished=sum(not x['optimizer_success'] for x in optimizers),
                fitted_mortality=meta['fitted']['routing_sweep3']['mortality'],
                actual_mortality=float(frame[frame.method=='routing_sweep3'].mortality.iloc[0]),
                numerical_H20_bound_pp=100*meta['planning_approximation']['H20_fixed_policy_mortality_error_bound']))
            runtime.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,seconds=done['seconds'],job_id=done['slurm_job_id']))
        droot=root/'diagnostic';dm=json.loads((droot/'completed.json').read_text())
        assert dm['model_sources']==sources and dm['not_used_for_training_or_selection']
        assert dm['source_sha256']==digest(ROOT/'scripts/anchor16_diagnostic.py')
        for name,sha in dm['artifacts'].items():assert digest(droot/name)==sha
        diagnoses.append(pd.read_csv(droot/'policy_residual.csv'));groups.append(pd.read_csv(droot/'group_diagnostic.csv'))
        contrasts.append(pd.read_csv(droot/'policy_contrast.csv'));stages.append(pd.read_csv(droot/'stage_residuals.csv'))
    raw=pd.concat(parts,ignore_index=True);assert len(raw)==300 and not raw.duplicated(KEYS+['config','method']).any()
    refs=references(raw[KEYS].drop_duplicates());historical_names=list(refs)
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
    for name in historical_names:
        for (profile,rho),sub in refs[name].groupby(['profile','condition']):means.append(dict(profile=profile,condition=rho,label=name,n=len(sub),**{f:float(sub[f].mean()) for f in FIELDS}))
    comparison=pd.DataFrame(comparisons);means=pd.DataFrame(means);fit=pd.DataFrame(fits);context=pd.DataFrame(contexts)
    errors=pd.concat(diagnoses,ignore_index=True);groups=pd.concat(groups,ignore_index=True);contrast=pd.concat(contrasts,ignore_index=True);stages=pd.concat(stages,ignore_index=True)
    assert len(errors)==150 and len(groups)==150 and len(contrast)==75 and len(stages)==3000
    envelope=[]
    for (profile,rho),sub in means.groupby(['profile','condition']):
        historical=sub[sub.label.isin(historical_names)];best=historical.loc[historical.mortality.idxmin()];own=sub[sub.label==PRIMARY].iloc[0]
        envelope.append(dict(profile=profile,condition=rho,descriptive_best_reference=best.label,
            reference_mortality_percent=100*best.mortality,candidate_mortality_percent=100*own.mortality,
            candidate_reduction_pp=100*(best.mortality-own.mortality),reward_change=own['return']-best['return'],
            discharge_change_pp=100*(own.discharge-best.discharge),unresolved_change_pp=100*(own.unresolved-best.unresolved)))
    envelope=pd.DataFrame(envelope)
    for name,frame in [('raw_n5',raw),('paired_comparisons_n5',comparison),('mean_metrics_n5',means),('fitting_n5',fit),
        ('context_n5',context),('runtimes_n5',pd.DataFrame(runtime)),('policy_residual_n5',errors),('policy_contrast_n5',contrast),
        ('stage_residuals_n5',stages),('primary_paired_n5',pd.concat(paired,ignore_index=True)),('group_diagnostic_n5',groups),
        ('descriptive_reference_envelope_n5',envelope)]:frame.to_csv(out/f'{name}.csv',index=False)
    primary=comparison[comparison.label==PRIMARY]
    signs={name:dict(positive=int((g.mean_reduction_pp>1e-10).sum()),negative=int((g.mean_reduction_pp < -1e-10).sum()),tied=int((abs(g.mean_reduction_pp)<=1e-10).sum())) for name,g in primary.groupby('comparator')}
    order=[('main',0.),('main',.1),('main',.3),('external',.1),('external',.3)]
    mortality=means.pivot(index='label',columns=['profile','condition'],values='mortality').reindex(columns=pd.MultiIndex.from_tuples(order))*100
    effects=primary.pivot(index='comparator',columns=['profile','condition'],values='mean_reduction_pp').reindex(columns=pd.MultiIndex.from_tuples(order))
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.5))
    for ax,comp in zip(axes,['anchor15_risk_h10','anchor12_late_pool','anchor12_restricted_refit']):
        for kind,color in zip(CONFIGS,['#0f766e','#6b7280','#b45309']):
            sub=comparison[(comparison.label==kind+':routing_sweep3')&(comparison.comparator==comp)]
            values=[float(sub[(sub.profile==p)&(sub.condition==r)].mean_reduction_pp.iloc[0]) for p,r in order]
            ax.plot(range(5),values,'o-',color=color,label=kind,linewidth=1)
        ax.axhline(0,color='#b91c1c',linewidth=.8);ax.set_title('vs '+comp,fontsize=9)
        ax.set_xticks(range(5),['Main 0','Main .1','Main .3','O2/G .1','O2/G .3'],rotation=30);ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean mortality reduction (percentage points)');axes[0].legend(fontsize=8)
    fig.suptitle('Frozen posterior and policy weighting: five reused development logs per condition',fontsize=11)
    fig.tight_layout();fig.savefig(out/'frozen_weight_n5.png',dpi=160);fig.savefig(out/'frozen_weight_n5.pdf', metadata={'CreationDate': None, 'ModDate': None});plt.close(fig)
    state=stamp(goal_turn_classification='progress',goal_completed=False,development_only=True,no_new_p_values=True,
        primary=PRIMARY,primary_endpoint='H20 mortality; lower original reward allowed',sign_counts=signs,
        condition_log_datasets=25,variants=75,policy_evaluation_records=300,exact_error_records=150,
        all_historical_mean_comparisons_positive=all(signs[x]['positive']==5 for x in historical_names),
        historical_reference_count=len(historical_names),maximum_identity_error=float(errors.identity_error.max()),
        model_sources=sources,source_sha256=digest(__file__),validated_main_unchanged='anchor7 SL-MPI',
        independent_confirmation_completed=False,previous_confirmation_primary_passes=170,previous_confirmation_primary_total=175)
    write_json(out/'research_state.json',state)
    def table(frame):return '<div class="scroll">'+frame.to_html(float_format=lambda x:f'{x:.8f}')+'</div>'
    main_names=['SL_MPI','CAPS','routed','ensemble_mean_gate','anchor11_routed_mean','anchor12_restricted_refit','anchor12_late_pool','event_shared_features','anchor15_risk_h10']+[x+':routing_sweep3' for x in CONFIGS]
    fit_table=fit.groupby(['config','profile','condition']).agg(validation_gain=('validation_gain','mean'),zero_heads=('zero_coefficients','sum'),one_se_rejections=('one_se_rejected','sum'),observed_ll_change=('full_observed_ll_change','mean'),unfinished_optimizers=('optimizer_unfinished','sum'))
    group_table=groups.groupby(['config','profile','condition','weighting'])[['group_KL_reduction','base_death_hazard_MAE','candidate_death_hazard_MAE']].mean()
    contrast_table=contrast.groupby(['config','profile','condition'])[['fitted_gain_pp','actual_gain_pp','initial_error_contrast_pp','immediate_death_error_contrast_pp','continuation_error_contrast_pp']].mean()
    diagnostic_primary=groups[(groups.config=='policy_frozen')&(groups.weighting=='true_reference_policy')].groupby(['profile','condition']).group_KL_reduction.mean()
    group_worse=int((diagnostic_primary < -1e-12).sum());group_better=int((diagnostic_primary > 1e-12).sum())
    rank=contrast[contrast.config=='policy_frozen'].groupby(['profile','condition'])[['fitted_gain_pp','actual_gain_pp']].mean()
    rank_wrong=int(((rank.fitted_gain_pp>1e-8)&(rank.actual_gain_pp < -1e-8)).sum())
    state.update(true_reference_group_KL_better_conditions=group_better,true_reference_group_KL_worse_conditions=group_worse,
        fitted_mean_improvement_but_actual_mean_harm_conditions=rank_wrong)
    write_json(out/'research_state.json',state)
    content='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>사망률 우선: 고정 사후확률과 정책 방문 가중</title><style>body{font:16px/1.8 system-ui;max-width:1250px;margin:36px auto;padding:0 24px;color:#182536}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px;width:100%}th,td{border:1px solid #ccd6df;padding:8px;text-align:right}img{max-width:100%}.note{background:#fffbeb;border-left:4px solid #b45309;padding:16px}</style><h1>사망률을 우선하는 모델 개선: 잠재 유형 피드백과 정책 방문 가중</h1>'''
    content+='<p>주 후보는 기존 잠재 모델의 posterior를 고정하고, 고정한 기준 정책이 방문하는 전이에 비중을 두어 미래 위험 그룹 확률을 보정한다. 같은 112개 파라미터로 가중치를 뺀 후보와 검증 이득에 one-SE 기준을 둔 후보를 비교했다. 사망률이 주지표이며 보상 감소를 허용한다.</p>'
    content+=f'<p>주 후보의 평균 사망률이 개선된 조건은 직전 joint-EM 위험 보정 대비 {signs["anchor15_risk_h10"]["positive"]}/5, 기반 모델 대비 {signs["anchor12_restricted_refit"]["positive"]}/5, 구조 pooling 후보 대비 {signs["anchor12_late_pool"]["positive"]}/5, 가중치를 뺀 matched ablation 대비 {signs["uniform_frozen:routing_sweep3"]["positive"]}/5다.</p>'
    content+='<div class="note">25개 재사용 개발 로그의 결과다. 새로운 독립 확인, p-value, Holm 통과를 주장하지 않는다. 기존 확인 모델 SL-MPI의 주요 비교 175개 중 170개 통과·5개 실패 기록은 그대로다. 이 파일의 20개 이전 비교 정책은 20개의 최신 논문 원본 구현을 뜻하지 않는다.</div>'
    content+='<h2>주요 비교의 사망률 (%)</h2>'+table(mortality.reindex(main_names))
    content+='<h2>20개 이전 비교 정책의 조건별 최저 평균과 비교</h2><p>조건별 최솟값은 설명용 기준이며 하나의 배포 정책이나 사전 고정한 검정 대상이 아니다.</p>'+table(envelope.set_index(['profile','condition']))
    content+='<img src="frozen_weight_n5.png" alt="고정 posterior와 정책 방문 가중 후보의 평균 사망률 비교">'
    content+='<h2>모든 checkpoint와 기존 정책의 사망률</h2>'+table(mortality)+'<h2>주 후보의 모든 짝지은 평균 사망률 감소 (pp)</h2><p>양수가 개선이며 아주 작은 차이는 수치 오차 한계와 함께 해석한다.</p>'+table(effects)
    content+='<h2>보상·퇴원율·미해결 비율</h2><p>사망률 감소와 함께 공개한다. H20 미해결 상태는 완치가 아니다.</p>'+table(means.set_index(['label','profile','condition']))
    content+='<h2>검증 선택과 최적화</h2><p>one-SE는 보수적 선택 휴리스틱이다. 가중 목적함수 개선이 관측 우도 개선과 같지 않다. 보정 계수가 0이면 기존 정책을 그대로 재사용했다.</p>'+table(fit_table)
    content+='<h2>훈련·전체 자료의 방문 가중치</h2><p>전체 자료로 재적합한 기반 모델은 validation 가중치에 사용하지 않았다. 하지만 pre-full-refit 기반 모델의 구조·checkpoint 선택에는 같은 validation이 이미 사용됐다. 가중치가 validation과 독립적이라는 뜻은 아니다. <a href="PROVENANCE_KO.html">초기 표현의 정정과 근거</a>를 공개한다. cap=20은 정규화 전이며 최종 가중치는 최대 40이다.</p>'+table(context.groupby(['phase','profile','condition'])[['maximum_weight','clipped_logging_mass','clipped_target_mass','model_weight_ESS_fraction']].mean())
    content+='<h2>실제 그룹 전이를 더 잘 추정했는가?</h2><p>참 U와 전이는 정책 고정 후 진단에만 사용했다. group KL 감소는 양수가 개선이며 모델 학습의 입력이 아니다.</p>'+table(group_table)
    content+=f'<p>고정한 기준 정책의 실제 방문 분포에서 주 후보의 그룹 KL은 기반 모델보다 {group_better}개 조건에서 감소하고 {group_worse}개 조건에서 증가했다. 검증 점수의 증가를 정확한 인과 전이 추정으로 읽을 수 있는지는 이 결과와 함께 판단해야 한다.</p>'
    content+='<h2>직전 joint-EM 후보 대비 정책 순위 오차</h2><p>실제 개선 = 적합 모델의 예상 개선 + 초기 분포 오차 차이 + 즉시 사망 오차 차이 + 후속 가치 오차 차이다.</p>'+table(contrast_table)
    content+=f'<p>적합 모델은 평균 개선을 예상했지만 실제 평균 사망률은 나빠진 조건이 {rank_wrong}개다. 이 분해는 학습 오차가 정책 순위를 바꾸는 경로를 보여 주지만, 각 항을 모듈의 별개 인과 효과로 해석하지 않는다. joint-EM 비교는 posterior 피드백 외에도 최적화 횟수와 검증 점수 정의가 달라 순수한 한 요소 실험이 아니다.</p>'
    content+='<p>다섯 조건은 공개 패혈증 시뮬레이터의 구조적 설정이다. 독립 임상 데이터셋 다섯 개로 해석하지 않는다. 이번 개발 실험으로 확인 모델을 자동 교체하지 않는다.</p>'
    content+='<p><a href="THEORY_KO.html">이론·반례</a> · <a href="LITERATURE_SCOPE_KO.html">추가 최신 문헌과 적용 범위</a> · <a href="development_design.json">고정 설계</a> · <a href="implementation_checks.json">독립 수치 검증</a> · <a href="raw_n5.csv">모든 결과</a> · <a href="paired_comparisons_n5.csv">모든 비교</a> · <a href="policy_contrast_n5.csv">정책 오차 분해</a> · <a href="../mortality_followup/RESULTS_KO.html">기존 확인 결과와 직전 종합</a> · <a href="../anchor7/RESULTS_KO.html">기존 독립 확인</a></p></html>'
    (out/'RESULTS_KO.html').write_text(content)
    reports={p.name:digest(p) for p in out.iterdir() if p.is_file() and 'manifest' not in p.name and 'integrity' not in p.name and not p.name.startswith('export_')}
    write_json(out/'report_manifest.json',stamp(model_sources={p.name:digest(p) for p in (ROOT/'scripts').glob('weighted_calibration_*.py')},reports=reports,
        previous_anchor15_bundle_sha256=digest(ROOT/'reports/anchor15/final_bundle_audit.json')))
    print('FROZEN_WEIGHT_MORTALITY_PERCENT\n'+mortality.reindex(main_names).to_string(),flush=True)
    print('FROZEN_WEIGHT_PRIMARY_REDUCTION_PP\n'+effects.to_string(),flush=True)
    print('SIGN_COUNTS',json.dumps(signs),flush=True)


if __name__=='__main__':main()
