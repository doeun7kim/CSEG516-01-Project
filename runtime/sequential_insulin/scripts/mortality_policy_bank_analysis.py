"""Descriptive mechanism analysis after the anchor18 archive is closed."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
import numpy as np
import pandas as pd
from experiment_utils import ROOT,stamp,digest,write_json
from policy_bank_inputs import require_previous,folder
from ensemble_case_data import spec


def check_closed():
    require_previous();root=ROOT/'reports/anchor18'
    audit=json.loads((root/'final_integrity_audit.json').read_text());assert audit['all_passed']
    assert digest(root/'report_manifest.json')==audit['report_manifest_sha256']
    manifest=json.loads((root/'report_manifest.json').read_text())
    for name,sha in manifest['reports'].items():assert digest(root/name)==sha,name
    for name,sha in manifest['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha,name
    bundle=json.loads((root/'final_bundle_audit.json').read_text());assert bundle['all_passed']
    for name,sha in bundle['artifacts'].items():assert digest(root/name)==sha,name
    return digest(root/'report_manifest.json'),digest(root/'final_bundle_audit.json')


def channel_geometry():
    """Covariance under fitted conditional transitions and frozen soft counts.

    This is not the marginal observed-data information or a causal precision
    estimate. The residual fraction projects onto the first channel with a
    single shared coefficient; it is not the full state/action feature span.
    """
    records=[];inputs={}
    for index in range(25):
        c=spec(index,5);path=folder(c)/'information'
        meta=json.loads((path/'completed.json').read_text())
        assert meta['not_used_for_model_selection'] and not meta['true_simulator_access']
        for name,sha in meta['artifacts'].items():assert digest(path/name)==sha
        inputs[str(path.relative_to(ROOT))]=digest(path/'completed.json')
        with np.load(path/'channel_covariance.npz') as saved:
            for kind in ['policy_bank','repeated_cost','shuffled_bank']:
                cov=saved[kind];assert cov.shape==(3,3) and abs(cov-cov.T).max()<1e-12
                assert np.linalg.eigvalsh(cov).min()>-1e-10
                diagonal=np.diag(cov);assert diagonal.min()>=-1e-12
                cross=cov[1:,0]
                residual=cov[1:,1:]-np.outer(cross,cross)/cov[0,0] if cov[0,0]>1e-15 else cov[1:,1:].copy()
                assert np.linalg.eigvalsh(residual).min()>-1e-10
                for j in [1,2]:
                    denom=np.sqrt(max(0.,cov[0,0]*cov[j,j]))
                    correlation=float(cov[0,j]/denom) if denom>1e-15 else np.nan
                    fraction=float(residual[j-1,j-1]/cov[j,j]) if cov[j,j]>1e-15 else np.nan
                    assert np.isnan(correlation) or abs(correlation)<=1+1e-8
                    assert np.isnan(fraction) or -1e-8<=fraction<=1+1e-8
                    if kind=='repeated_cost':assert np.isnan(fraction) or abs(fraction)<1e-8
                    records.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,
                        auxiliary_channel=j,variance=float(cov[j,j]),correlation_with_primary=correlation,
                        residual_variance_fraction=np.clip(fraction,0,1)))
    frame=pd.DataFrame(records);assert len(frame)==150
    return frame,inputs


def main():
    before=check_closed();root=ROOT/'reports/anchor18'
    out=ROOT/'reports/mortality_policy_bank_analysis';out.mkdir(parents=True,exist_ok=True)
    keys=['profile','condition','log_seed'];groups=['profile','condition'];primary='policy_bank:routing_sweep3'
    filenames=['fitting_n5.csv','policy_contrast_n5.csv','moment_diagnostic_n5.csv','primary_paired_n5.csv',
        'paired_comparisons_n5.csv','objective_geometry_n5.csv','feature_coverage_n5.csv']
    fit,contrast,moments,pairs,comparison,information,coverage=[pd.read_csv(root/name) for name in filenames]
    selected=fit[fit.config=='policy_bank'].copy()
    selected=selected.merge(contrast[contrast.config=='policy_bank'].drop(columns='config'),on=keys,validate='one_to_one')
    md=moments[(moments.config=='policy_bank')&(moments.weighting=='true_reference_policy')&(moments.channel=='mortality_routed')]
    selected=selected.merge(md.drop(columns=['config','weighting','channel']),on=keys,validate='one_to_one')
    selected=selected.merge(coverage[coverage.config=='policy_bank'][keys+['primary_zero_visit_candidate_mass','bank_zero_visit_candidate_mass']],on=keys,validate='one_to_one')
    assert len(selected)==25
    selected['death_hazard_MAE_reduction']=selected.base_death_hazard_MAE-selected.candidate_death_hazard_MAE
    selected['actual_harm']=selected.actual_gain_pp < -1e-10
    selected['actual_improvement']=selected.actual_gain_pp > 1e-10
    selected['moment_improved_but_actual_harm']=(selected.cost_moment_MAE_reduction>1e-12)&selected.actual_harm
    selected['observed_ll_improved_but_actual_harm']=(selected.full_observed_ll_change>1e-10)&selected.actual_harm
    selected.to_csv(out/'primary_log_mechanism.csv',index=False)
    condition=selected.groupby(groups).agg(n=('log_seed','size'),zero_heads=('zero_coefficients','sum'),
        actual_mortality=('actual_mortality','mean'),fitted_gain_pp=('fitted_gain_pp','mean'),actual_gain_pp=('actual_gain_pp','mean'),
        validation_gain=('validation_gain','mean'),observed_ll_gain=('full_observed_ll_change','mean'),
        full_KL_reduction=('full_KL_reduction','mean'),cost_moment_MAE_reduction=('cost_moment_MAE_reduction','mean'),
        death_hazard_MAE_reduction=('death_hazard_MAE_reduction','mean'),
        initial_error_contrast_pp=('initial_error_contrast_pp','mean'),immediate_death_error_contrast_pp=('immediate_death_error_contrast_pp','mean'),
        continuation_error_contrast_pp=('continuation_error_contrast_pp','mean'),actual_harm_logs=('actual_harm','sum'),
        actual_improvement_logs=('actual_improvement','sum'),moment_better_but_harm_logs=('moment_improved_but_actual_harm','sum'),
        primary_zero_visit_candidate_mass=('primary_zero_visit_candidate_mass','mean'),bank_zero_visit_candidate_mass=('bank_zero_visit_candidate_mass','mean'))
    condition.to_csv(out/'primary_condition_mechanism.csv')
    geometry,geometry_inputs=channel_geometry();geometry.to_csv(out/'channel_geometry.csv',index=False)
    ig=information.rename(columns={'ridge':'selected_ridge'})
    chosen=fit.merge(ig,on=keys+['config','selected_ridge'],how='left',validate='one_to_one')
    assert chosen.loc[~chosen.zero_coefficients,'effective_parameter_count'].notna().all()
    assert chosen.loc[chosen.zero_coefficients,'effective_parameter_count'].isna().all()
    chosen.to_csv(out/'selected_geometry.csv',index=False)
    sensitivity=[]
    for (profile,rho,name),g in pairs.groupby(groups+['comparator']):
        d=g.mortality_reduction_pp.to_numpy();assert len(d)==5;leave=(d.sum()-d)/4
        sensitivity.append(dict(profile=profile,condition=rho,comparator=name,mean_reduction_pp=float(d.mean()),
            minimum_leave_one_log_out_mean_pp=float(leave.min()),maximum_leave_one_log_out_mean_pp=float(leave.max()),
            positive_after_any_one_log_removed=bool(leave.min()>1e-10),negative_after_any_one_log_removed=bool(leave.max() < -1e-10),
            no_hypothesis_test=True))
    sensitivity=pd.DataFrame(sensitivity);sensitivity.to_csv(out/'descriptive_leave_one_log_out.csv',index=False)
    focus_names=['SL_MPI','CAPS','anchor12_restricted_refit','anchor12_late_pool','anchor17_policy_cost']
    focus=comparison[(comparison.label==primary)&comparison.comparator.isin(focus_names)]
    focus.to_csv(out/'primary_focus_comparisons.csv',index=False)
    controls=comparison[(comparison.label==primary)&comparison.comparator.isin(['repeated_cost:routing_sweep3','shuffled_bank:routing_sweep3'])]
    controls.to_csv(out/'matched_control_comparisons.csv',index=False)
    costs=fit.groupby(['config']+groups).agg(zero_heads=('zero_coefficients','sum'),unfinished_optimizers=('optimizer_unfinished','sum'),
        maximum_row_total_tilt=('maximum_row_total_tilt','max'),validation_gain=('validation_gain','mean'))
    costs.to_csv(out/'all_config_selection.csv')
    signs={name:dict(positive=int((g.mean_reduction_pp>1e-10).sum()),negative=int((g.mean_reduction_pp < -1e-10).sum()),
        tied=int((g.mean_reduction_pp.abs()<=1e-10).sum())) for name,g in pd.concat([focus,controls]).groupby('comparator')}
    result=stamp(all_passed=True,goal_turn_classification='progress',goal_completed=False,no_new_p_values=True,
        read_only_after_anchor18_closeout=True,primary_zero_head_count=int(selected.zero_coefficients.sum()),
        primary_observed_ll_improvement_and_actual_harm_logs=int(selected.observed_ll_improved_but_actual_harm.sum()),
        primary_cost_moment_improvement_and_actual_harm_logs=int(selected.moment_improved_but_actual_harm.sum()),
        primary_actual_improvement_logs=int(selected.actual_improvement.sum()),primary_actual_harm_logs=int(selected.actual_harm.sum()),
        comparison_signs=signs,independent_confirmation_unchanged=True,source_sha256=digest(__file__),
        anchor18_manifest_sha256=before[0],anchor18_bundle_sha256=before[1],
        inputs={p:digest(root/p) for p in filenames},information_inputs=geometry_inputs)
    write_json(out/'analysis.json',result)
    def table(frame):return '<div class="scroll">'+frame.to_html(float_format=lambda x:f'{x:.8f}')+'</div>'
    content='<!doctype html><html lang="ko"><meta charset="utf-8"><title>여러 정책 위험 특징: 효과와 한계</title><style>body{font:16px/1.8 system-ui;max-width:1200px;margin:40px auto;padding:0 24px}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:8px}</style><h1>여러 정책 위험 특징: 효과와 한계</h1>'
    content+='<p>사망률이 주지표이며 보상 감소를 허용했다. 각 설정의 5개 개발 로그를 모두 포함한다. 세 모델의 적합·평가를 끝낸 후 해석한 결과로, 새 p-value나 독립 확인 결과가 아니다. 이번 자료로 확인 모델 SL-MPI를 교체하지 않는다.</p>'
    content+=f'<p>주 후보의 평균 사망률이 낮아진 조건은 직전 단일 정책 특징 대비 {signs["anchor17_policy_cost"]["positive"]}/5, 기반 모델 대비 {signs["anchor12_restricted_refit"]["positive"]}/5, pooling 후보 대비 {signs["anchor12_late_pool"]["positive"]}/5다. 같은 특징을 반복한 대조군 대비 {signs["repeated_cost:routing_sweep3"]["positive"]}/5, 보조 특징을 섞은 대조군 대비 {signs["shuffled_bank:routing_sweep3"]["positive"]}/5다.</p>'
    content+='<h2>사망률과 함께 공개하는 부지표</h2><p>사망률 감소(pp)는 비교 모델−후보로 양수가 개선이다. 원래 보상 변화는 후보−비교 모델이다. H20 미해결 비율은 완치나 장기 생존율이 아니다.</p>'+table(focus.set_index(['comparator']+groups)[['mean_reduction_pp','mean_reward_change','mean_discharge_change_pp','mean_unresolved_change_pp','positive_logs','negative_logs','tied_logs']])
    content+='<h2>여러 정책의 정보가 도움이 되었는가?</h2><p>동일한 84개 저장 계수·ridge 후보·optimizer 예산의 대조군과 비교했다. 반복 대조군은 단일 특징 계수에 λ/3 penalty를 준 것과 같다. 주 후보가 직전 28개 계수 모델보다 좋아진 것만으로 여러 정책 정보의 효과라고 결론내릴 수 없다. 아래 비교도 개별 학습 요소의 인과 효과를 식별한 실험은 아니다.</p>'+table(controls.set_index(['comparator']+groups))
    content+='<h2>위험 특징의 중복</h2><p>적합된 전이와 고정 soft count로 평균한 행 내부 공분산이다. residual variance fraction은 보조 특징을 첫 특징 하나에 선형 투영한 뒤 남는 분산 비율이다. 이는 전체 상태·행동 특징 공간의 투영 오차도, 관측 우도의 정보행렬도, 인과적 불확실성도 아니다. 반복 대조군의 잔차는 수치 오차 이내로 0임을 확인했다.</p>'+table(geometry.groupby(['config','auxiliary_channel']+groups)[['correlation_with_primary','residual_variance_fraction']].mean())
    content+='<h2>실제 선택된 보정의 복잡도</h2><p>effective parameter count는 zero head에서 계산한 고정 complete-score Hessian과 선택된 λ의 요약이다. 최종 적합점에서의 자유도나 신뢰구간으로 해석하지 않는다. zero head가 선택된 로그에는 값을 부여하지 않았다.</p>'+table(chosen.groupby(['config']+groups).agg(nonzero_heads=('effective_parameter_count','count'),complete_score_rank=('complete_score_numerical_rank','mean'),effective_parameters=('effective_parameter_count','mean'),condition_number=('regularized_condition_number','mean')))
    content+=f'<h2>예상 개선과 실제 개선</h2><p>주 후보 25개 중 zero head는 {result["primary_zero_head_count"]}개다. 실제 사망률 개선은 {result["primary_actual_improvement_logs"]}개, 악화는 {result["primary_actual_harm_logs"]}개이며 미세한 수치 차이도 포함하므로 전체 오차 한계와 함께 해석한다. 관측 우도가 좋아지면서 실제 정책이 나빠진 로그는 {result["primary_observed_ll_improvement_and_actual_harm_logs"]}개다.</p>'+table(condition)
    content+='<p>초기 분포·즉시 사망·후속 가치 오차 차이를 예상 개선에 더하면 실제 개선이 된다. 이 항등식은 예측 오차의 위치를 알려주지만 각 모듈을 바꿨을 때의 인과 효과를 따로 증명하지는 않는다. 비용 moment가 맞아도 특징 공간 밖의 오차와 바뀐 정책의 방문 분포가 남는다.</p>'
    content+='<h2>특정 로그에 의존하는가?</h2><p>모든 로그의 원래 평균을 유지하고 한 로그씩 제외했을 때 부호만 점검했다. 검정이나 선택적 표본 제외에 사용하지 않았다.</p>'+table(sensitivity[sensitivity.comparator.isin(focus_names)].set_index(['comparator']+groups))
    content+='<h2>최신 비교 모델의 범위</h2><p><a href="https://proceedings.mlr.press/v306/li26ja.html">CFQL (ICML 2026)</a>과 <a href="https://github.com/CausalAILab/Causal-Flow-Q-Learning-for-Robust-Offline-Reinforcement-Learning">공식 코드</a>를 다시 확인했다. 프로젝트에는 이미 source commit 1895eea5da95136652215b2b2f8367cb707355f8과 finite-action CFQL-inspired 비교가 보존되어 있다. 이를 새로운 baseline 실험이나 원본 flow actor의 재현으로 세지 않는다. 26개 이전 정책 비교 역시 최신 논문 26개의 원본 재현을 뜻하지 않는다.</p>'
    content+='<p>여러 정책·가치 함수를 맞추는 일반 발상은 <a href="https://arxiv.org/abs/2011.03506">Value Equivalence Principle (2020)</a>에 이미 있다. 이번 구현의 기여 후보는 지속형 잠재 교란 아래의 관측 메모리 정책에 적용한 구체적 추정·보정이며, 그것이 더 좋은 정책을 만든다는 주장은 별도의 결과를 필요로 한다.</p>'
    content+='<h2>선택 결과</h2>'+table(costs)
    content+='<p>독립 확인 단계로 넘어갈 근거는 사망률의 일관된 개선이며, 같은 개발 로그에서 유의한 p-value를 얻는 것이 아니다. 반복·순열 대조군과의 차이, zero head 선택, 즉시 사망 오차를 함께 보고 다음 변경이 어떤 실패 원인을 겨냥하는지 정해야 한다.</p>'
    content+='<p><a href="../anchor18/MORTALITY_DECISION_KO.html">전체 결론</a> · <a href="../anchor18/RESULTS_KO.html">모든 checkpoint와 비교</a> · <a href="../anchor18/THEORY_KO.html">이론과 한계</a> · <a href="../anchor18/final_integrity_audit.json">재현성 검증</a> · <a href="../anchor7/RESULTS_KO.html">기존 독립 확인</a></p></html>'
    (out/'RESULTS_KO.html').write_text(content)
    assert check_closed()==before
    from ensemble_artifact_audit import Links
    parser=Links();parser.feed(content)
    for link in parser.links:assert (out/link).exists(),link
    write_json(out/'final_integrity.json',stamp(all_passed=True,source_sha256=digest(__file__),closed_anchor18_unchanged=True,
        anchor18_manifest_sha256=before[0],anchor18_bundle_sha256=before[1],
        artifacts={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='final_integrity.json'}))
    print('POLICY_BANK_MECHANISM_ANALYSIS',json.dumps(result),flush=True)
    print(condition.to_string(),flush=True)


if __name__=='__main__':main()
