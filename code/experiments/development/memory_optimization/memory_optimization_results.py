"""Complete, descriptive mortality-first development comparison; no fresh p-values."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ensemble_case_data import spec
from separated_risk_results import references as earlier_references
from memory_optimization_inputs import CONFIGS,REPORT,folder,require_frozen
from experiment_utils import ROOT,stamp,digest,write_json

KEYS=['profile','condition','log_seed'];FIELDS=['mortality','return','discharge','unresolved']
PRIMARY='joint_routing_refit:sweep3'
ORDER=[('main',0.),('main',.1),('main',.3),('external',.1),('external',.3)]


def references(keep):
    refs=earlier_references(keep);old=pd.read_csv(ROOT/'reports/anchor19/raw_n5.csv')
    for kind in ['separated','joint_normalized','event_only','shuffled_alive']:
        refs['anchor19_'+kind]=old[(old.config==kind)&(old.method=='routing_sweep3')][KEYS+FIELDS].merge(keep,on=KEYS,validate='one_to_one')
    assert len(refs)==35
    return refs


def main():
    design=require_frozen();parts=[];optimization=[];traces=[];runtimes=[];inputs=[]
    for case in range(25):
        c=spec(case,5)
        for kind in CONFIGS:
            path=folder(c)/kind;done=json.loads((path/'completed.json').read_text());meta=json.loads((path/'frozen_before_evaluation.json').read_text())
            assert done['model_sources']==meta['model_sources']==design['model_sources']
            assert meta['design_sha256']==digest(REPORT/'development_design.json') and not meta['true_evaluation_done']
            for name,sha in [('metrics.csv',done['metrics_sha256']),('frozen_before_evaluation.json',done['freeze_sha256']),
                ('policies.joblib',meta['policies_sha256']),('actor.joblib',meta['actor_sha256'])]:assert digest(path/name)==sha
            raw=pd.read_csv(path/'metrics.csv');assert len(raw)==4 and set(raw.sweep)=={0,1,2,3}
            assert abs(raw.mortality+raw.discharge+raw.unresolved-1).max()<1e-9
            assert abs(raw['return']-raw.discharge+raw.mortality).max()<1e-9
            raw['label']=raw.config+':sweep'+raw.sweep.astype(str);parts.append(raw)
            base=float(raw.loc[raw.sweep==0,'mortality'].iloc[0]);fitted=np.array(meta['fitted']);assert fitted.shape==(4,2,4)
            weight=np.array(meta['world_weights']);assert np.array_equal(weight,[.5,.5])
            assert abs(fitted[:,:,0]+fitted[:,:,1]+fitted[:,:,2]-1).max()<1e-9
            if not kind.startswith('single'):assert np.max(np.diff(fitted[:,:,0]@weight))<1e-9
            else:
                j=1 if kind.endswith('pool') else 0
                assert np.max(np.diff(fitted[:,j,0]))<1e-9
            if kind=='joint_guarded_refit':assert np.diff(fitted[:,:,0],axis=0).max()<1e-9
            for sweep in range(4):
                actual=float(raw.loc[raw.sweep==sweep,'mortality'].iloc[0]);delta=fitted[0,:,0]-fitted[sweep,:,0]
                optimization.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,sweep=sweep,
                    fitted_refit_gain_pp=100*delta[0],fitted_pool_gain_pp=100*delta[1],mean_fitted_gain_pp=100*float(weight@delta),
                    actual_gain_pp=100*(base-actual),fitted_mean_mortality=float(weight@fitted[sweep,:,0]),actual_mortality=actual,
                    fitted_gain_actual_harm=bool(weight@delta>1e-12 and base-actual < -1e-12)))
            for sweep,step in enumerate(meta['trace'],1):
                traces.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,sweep=sweep,
                    accepted=step['accepted'],skipped=step.get('skipped_identical_rejected_proposal',False),
                    forward_backward_error=step.get('forward_backward_error',step.get('forward_alpha_error',0.)),
                    telescoping_error=step.get('telescoping_error',np.nan),
                    action_changes=sum(x.get('action_changes',x.get('changed_coordinates',0)) for x in step.get('stage',[])),
                    routing_changes=sum(x.get('routing_changes',0) for x in step.get('stage',[])),
                    maximum_frontier_nodes=max([x.get('maximum_frontier_nodes',0) for x in step.get('stage',[])]+[0])))
            runtimes.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],config=kind,seconds=done['seconds'],
                actor_file_bytes=(path/'actor.joblib').stat().st_size,policy_file_bytes=(path/'policies.joblib').stat().st_size,job_id=done['slurm_job_id']))
            inputs.append(dict(path=str(path.relative_to(ROOT)),completed_sha256=digest(path/'completed.json'),
                freeze_sha256=done['freeze_sha256'],metrics_sha256=done['metrics_sha256'],policies_sha256=meta['policies_sha256'],actor_sha256=meta['actor_sha256']))
    raw=pd.concat(parts,ignore_index=True);assert len(raw)==700 and not raw.duplicated(KEYS+['config','sweep']).any()
    refs=references(raw[KEYS].drop_duplicates());historical=list(refs)
    for kind in CONFIGS:refs[kind+':sweep3']=raw[(raw.config==kind)&(raw.sweep==3)][KEYS+FIELDS]
    means=[];comparisons=[];paired=[]
    for label,group in raw.groupby('label'):
        for (profile,rho),sub in group.groupby(['profile','condition']):
            means.append(dict(label=label,profile=profile,condition=rho,n=len(sub),**{f:float(sub[f].mean()) for f in FIELDS}))
        for name,ref in refs.items():
            if name==label:continue
            pair=group.merge(ref,on=KEYS,suffixes=('','_reference'),validate='one_to_one');assert len(pair)==25
            for (profile,rho),sub in pair.groupby(['profile','condition']):
                delta=100*(sub.mortality_reference-sub.mortality).to_numpy();delta[abs(delta)<1e-10]=0
                comparisons.append(dict(label=label,comparator=name,profile=profile,condition=rho,n=len(sub),
                    mean_reduction_pp=float(delta.mean()),median_reduction_pp=float(np.median(delta)),paired_sd_pp=float(delta.std(ddof=1)),
                    positive_logs=int((delta>0).sum()),negative_logs=int((delta<0).sum()),tied_logs=int((delta==0).sum()),
                    mean_reward_change=float((sub['return']-sub['return_reference']).mean()),
                    mean_discharge_change_pp=100*float((sub.discharge-sub.discharge_reference).mean()),
                    mean_unresolved_change_pp=100*float((sub.unresolved-sub.unresolved_reference).mean())))
            if label==PRIMARY:
                part=pair[KEYS].copy();part['comparator']=name;part['mortality_reduction_pp']=100*(pair.mortality_reference-pair.mortality);paired.append(part)
    for name in historical:
        for (profile,rho),sub in refs[name].groupby(['profile','condition']):
            means.append(dict(label=name,profile=profile,condition=rho,n=len(sub),**{f:float(sub[f].mean()) for f in FIELDS}))
    means=pd.DataFrame(means);comparison=pd.DataFrame(comparisons);optimization=pd.DataFrame(optimization);traces=pd.DataFrame(traces)
    envelope=[]
    for profile,rho in ORDER:
        sub=means[(means.profile==profile)&(means.condition==rho)];prior=sub[sub.label.isin(historical)]
        best=prior.loc[prior.mortality.idxmin()];candidate=sub[sub.label==PRIMARY].iloc[0]
        envelope.append(dict(profile=profile,condition=rho,descriptive_best_reference=best.label,reference_mortality_percent=100*best.mortality,
            primary_mortality_percent=100*candidate.mortality,reduction_pp=100*(best.mortality-candidate.mortality)))
    envelope=pd.DataFrame(envelope)
    tables=dict(raw_n5=raw,mean_metrics_n5=means,paired_comparisons_n5=comparison,primary_paired_n5=pd.concat(paired),
        optimization_n5=optimization,optimization_trace_n5=traces,runtimes_n5=pd.DataFrame(runtimes),descriptive_reference_envelope_n5=envelope)
    for name,table in tables.items():table.to_csv(REPORT/(name+'.csv'),index=False)
    primary=comparison[comparison.label==PRIMARY]
    signs={name:dict(better=int((group.mean_reduction_pp>1e-10).sum()),worse=int((group.mean_reduction_pp < -1e-10).sum()),
        tied=int((abs(group.mean_reduction_pp)<=1e-10).sum())) for name,group in primary.groupby('comparator')}
    state=stamp(goal_completed=False,development_only=True,primary=PRIMARY,primary_outcome='mortality',
        no_new_p_values=True,independent_confirmation=False,main_confirmed_model='SL-MPI',transition_fits=0,
        policy_runs=175,policy_records=700,logs=25,conditions=5,historical_comparators=35,
        comparator_count_is_not_native_paper_count=True,primary_condition_signs=signs,
        primary_better_than_descriptive_historical_envelope=int((envelope.reduction_pp>1e-10).sum()),
        primary_fitted_gain_actual_harm_logs=int(optimization[(optimization.config=='joint_routing_refit')&(optimization.sweep==3)].fitted_gain_actual_harm.sum()),
        guard_rejected_proposals=int(((traces.config=='joint_guarded_refit')&(~traces.accepted)&(~traces.skipped)).sum()),
        maximum_forward_backward_error=float(traces.forward_backward_error.max()),maximum_telescoping_error=float(traces.telescoping_error.max()),
        node_budget_matched=True,parameter_storage_budget_matched=False)
    write_json(REPORT/'research_state.json',state)
    finals=[name+':sweep3' for name in CONFIGS]
    mortality=means.pivot(index='label',columns=['profile','condition'],values='mortality').reindex(columns=pd.MultiIndex.from_tuples(ORDER))*100
    fig,axes=plt.subplots(1,3,figsize=(13.7,4.7))
    for ax,comp in zip(axes,['SL_MPI','anchor12_late_pool','fixed_routing_refit:sweep3']):
        for kind in ['joint_routing_refit','joint_routing_pool','joint_guarded_refit','single_refit']:
            sub=comparison[(comparison.label==kind+':sweep3')&(comparison.comparator==comp)]
            assert len(sub)==5,(comp,kind)
            values=[float(sub[(sub.profile==p)&(sub.condition==r)].mean_reduction_pp.iloc[0]) for p,r in ORDER]
            ax.plot(range(5),values,'o-',label=kind,linewidth=1,markersize=4)
        ax.axhline(0,color='#b91c1c',linewidth=.8);ax.set_title('vs '+comp,fontsize=10)
        ax.set_xticks(range(5),['Main 0','Main .1','Main .3','O2/G .1','O2/G .3'],rotation=30);ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean mortality reduction (percentage points)');axes[-1].legend(fontsize=7)
    fig.tight_layout();fig.savefig(REPORT/'model_memory_n5.png',dpi=160);fig.savefig(REPORT/'model_memory_n5.pdf', metadata={'CreationDate': None, 'ModDate': None});plt.close(fig)
    def table(frame):return frame.to_html(float_format=lambda v:f'{v:.8f}',border=0)
    # Historical reference labels are preserved verbatim; no selective baseline removal.
    selected=[name for name in ['SL_MPI','CAPS','anchor12_restricted_refit','anchor12_late_pool','anchor19_separated'] if name in mortality.index]+finals
    html='<!doctype html><html lang="ko"><meta charset="utf-8"><title>행동·메모리 공동 개선의 사망률 비교</title><style>body{max-width:1400px;margin:30px auto;font-family:system-ui;line-height:1.6}table{border-collapse:collapse;font-size:12px}th,td{padding:5px 8px;border-bottom:1px solid #ddd}img{max-width:100%}</style><h1>행동·메모리 공동 개선의 사망률 비교</h1>'
    html+='<p>사망률을 1차 지표로 두고 7개 변형 × 25개 기존 개발 로그 × 4개 checkpoint를 모두 비교했다. 새 전이 모델 적합은 없으며 175개 정책 개선 실행과 700개 평가 기록이다. 같은 공개 시뮬레이터의 5개 설정이고 5개 임상 데이터셋이 아니다.</p>'
    html+=f'<p>사전에 지정한 주 후보는 {PRIMARY}다. 기존 35개 비교 설정의 조건별 최저 평균 사망률보다 낮은 조건은 {state["primary_better_than_descriptive_historical_envelope"]}/5다. 이 최저값 모음은 결과를 본 뒤 만든 기술적 비교선이며 하나의 배포 정책이 아니다. 모든 조건의 통계적 우위나 목표 달성을 주장하지 않는다.</p>'
    html+='<p>개발 로그를 재사용했으므로 새 p값과 Holm 통과 주장은 없다. 기존 독립 확인 모델 SL-MPI는 유지한다. 여기에 있는 35개 과거 비교 설정은 기존 논문의 서로 다른 35개 원본 구현이 아니며, 과거 확인 시험의 35개 primary baseline family와도 구성이 다르다.</p>'
    html+='<h2>최종 sweep의 평균 사망률 (%)</h2>'+table(mortality.loc[selected])+'<img src="model_memory_n5.png" alt="각 조건에서 비교 정책 대비 평균 사망률 감소"/>'
    html+='<h2>구성 요소 비교</h2><p>joint는 행동과 메모리 갱신을 함께 개선하고 fixed는 같은 초기 라우팅을 유지한 채 행동만 개선한다. single은 기존 단일 모델 방법의 추가 3회 sweep이다. guarded는 두 공급 모델 중 하나라도 악화하는 제안을 통째로 거절한다. refit과 pool은 초기 라우팅 정책을 나타낸다. 모두 81개 메모리 노드지만 저장량과 연산량은 같지 않다.</p>'
    html+=table(comparison[(comparison.label.isin(finals))&(comparison.comparator.isin(finals))].set_index(['label','comparator','profile','condition']))
    html+='<h2>적합 모델의 개선과 실제 개선</h2><p>양수가 초기 정책 대비 개선이다. 평균 적합 개선이 실제 악화와 함께 나타나면 두 모델의 공통 오차 또는 새 정책이 사용하는 상태의 오차가 남아 있다는 증거다. 이 표만으로 구체적인 구조 오류의 인과적 원인을 확정하지 않는다.</p>'
    html+=table(optimization[optimization.sweep==3].groupby(['config','profile','condition'])[['fitted_refit_gain_pp','fitted_pool_gain_pp','mean_fitted_gain_pp','actual_gain_pp']].mean())
    html+=f'<p>주 후보의 적합 평균 개선·실제 악화 로그는 {state["primary_fitted_gain_actual_harm_logs"]}개다. guarded의 최초 거절은 {state["guard_rejected_proposals"]}개 로그에서 발생했다. 순·역방향 최대 오차 {state["maximum_forward_backward_error"]:.3g}, 항등식 최대 오차 {state["maximum_telescoping_error"]:.3g}다.</p>'
    html+='<h2>보상·퇴원·미해결</h2><p>return=퇴원 확률−사망 확률이다. 사망률이 낮고 보상이 더 낮다면 퇴원율도 낮아졌는지 확인해야 한다. H20 미해결은 해당 기간 내 사망·퇴원하지 않은 상태이며 완치 또는 장기 생존으로 해석하지 않는다.</p>'+table(means[means.label.isin(selected)].set_index(['label','profile','condition']))
    html+='<h2>시간·저장 비용</h2><p>seconds는 이번 추가 실행의 모델 로드·정책 개선·저장·평가를 포함한다. 재사용한 두 전이 모델의 원래 학습 비용은 제외되어 있어 전체 학습 시간의 비교가 아니다. 단일 모델 대조군은 2개 잠재 성분으로 최적화하고, 다중 모델 후보는 4개 성분으로 최적화한다.</p>'+table(pd.DataFrame(runtimes).groupby('config')[['seconds','actor_file_bytes','policy_file_bytes']].median())
    html+='<h2>모든 checkpoint와 과거 비교 설정</h2>'+table(mortality)+'<h2>조건별 과거 최저 평균과 주 후보</h2>'+table(envelope)
    html+='<p><a href="THEORY_KO.html">이론·기존 연구·반례</a> · <a href="development_design.json">고정 설계</a> · <a href="implementation_checks.json">독립 구현 검증</a> · <a href="raw_n5.csv">모든 원자료</a> · <a href="paired_comparisons_n5.csv">모든 짝 비교</a> · <a href="optimization_n5.csv">모델 예측과 실제 변화</a> · <a href="runtimes_n5.csv">실행 비용</a> · <a href="../anchor7/RESULTS_KO.html">기존 독립 확인</a></p></html>'
    (REPORT/'RESULTS_KO.html').write_text(html)
    write_json(REPORT/'report_manifest.json',stamp(model_sources=design['model_sources'],summary_source_sha256=digest(__file__),
        inputs=inputs,reports={p.name:digest(p) for p in REPORT.iterdir() if p.is_file() and p.name not in ['report_manifest.json','final_integrity.json']},
        previous_archives=design['previous_archives']))
    print('MODEL_MEMORY_READOUT',json.dumps(state),flush=True)


if __name__=='__main__':main()
