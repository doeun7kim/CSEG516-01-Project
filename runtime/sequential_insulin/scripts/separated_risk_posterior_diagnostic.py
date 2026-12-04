"""Read-only diagnosis of frozen responsibility error; no oracle-trained policy."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import argparse,json,math,time,joblib
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from experiment_utils import ROOT,stamp,digest,write_json
from terminal_event_model import safe_log

REPORT=ROOT/'reports/mortality_separated_risk_analysis'
RESULT=ROOT/'results/mortality_separated_risk_analysis'


def check_closed():
    from separated_risk_inputs import require_previous
    require_previous();out=ROOT/'reports/anchor19'
    manifest=json.loads((out/'report_manifest.json').read_text());bundle=json.loads((out/'final_bundle_audit.json').read_text())
    assert bundle['all_passed']
    for name,sha in manifest['model_sources'].items():assert digest(ROOT/'scripts'/name)==sha
    for name,sha in manifest['reports'].items():assert digest(out/name)==sha
    for name,sha in bundle['artifacts'].items():assert digest(out/name)==sha
    audit=json.loads((out/'final_integrity_audit.json').read_text())
    assert audit['all_passed'] and audit['report_manifest_sha256']==digest(out/'report_manifest.json')
    assert bundle['source_sha256']==audit['source_sha256']==digest(ROOT/'scripts/anchor19_audit.py')
    return digest(out/'report_manifest.json'),digest(out/'final_bundle_audit.json')


def exact_posterior(probability,prior,initial,behavior,data):
    n=len(data['initial_s']);actions=behavior.shape[-1];g=data['s']*actions+data['a']
    component=safe_log(prior)[None]+safe_log(initial[:,data['initial_s']].T)
    for u in range(len(prior)):
        step=safe_log(behavior[u,data['s'],data['a']])+safe_log(probability[u,g,data['ns']])
        component[:,u]+=np.bincount(data['episode'],weights=step,minlength=n)
    ll=logsumexp(component,axis=1);assert np.isfinite(ll).all()
    return np.exp(component-ll[:,None]),ll


def counts_from_gamma(g,event,episode,gamma,groups):
    return np.stack([np.bincount(g*3+event,weights=gamma[episode,u],minlength=groups*3).reshape(groups,3) for u in range(2)])


def binary_gradient_bias(features,event_q,base_counts,oracle_counts,n):
    assert base_counts.shape==oracle_counts.shape==event_q.shape and event_q.shape[0]==2
    assert abs(base_counts.sum(0)-oracle_counts.sum(0)).max()<1e-8
    delta=(base_counts-oracle_counts).sum(-1)[1]
    expected=features.T@(delta[:,None]*(event_q[1,:,1:]-event_q[0,:,1:]))/n
    upper=float(np.sqrt(2)*np.sum(np.linalg.norm(features,axis=1)*abs(delta))/n)
    assert np.linalg.norm(expected)<=upper+1e-10
    return expected,upper


def checks():
    rng=np.random.default_rng(1908221);errors=[];gradient_errors=[]
    for trial in range(50):
        k=2;s=5;a=2;n=30
        p=rng.dirichlet(np.ones(s),size=(k,s*a));prior=rng.dirichlet(np.ones(k));initial=rng.dirichlet(np.ones(s),k)
        if trial%2==0:initial[1,0]=0;initial[1]/=initial[1].sum()
        behavior=rng.dirichlet(np.ones(a),size=(k,s));rows=[];starts=[]
        for ep in range(n):
            u=rng.choice(k,p=prior);state=rng.choice(s,p=initial[u]);starts.append(state)
            for t in range(4):
                action=rng.choice(a,p=behavior[u,state]);ns=rng.choice(s,p=p[u,state*a+action]);rows.append((ep,state,action,ns));state=ns
        rows=np.array(rows);data=dict(episode=rows[:,0],s=rows[:,1],a=rows[:,2],ns=rows[:,3],initial_s=np.array(starts))
        gamma,ll=exact_posterior(p,prior,initial,behavior,data)
        for ep in range(n):
            likelihood=[]
            for u in range(k):
                value=prior[u]*initial[u,starts[ep]]
                for e,state,action,ns in rows:
                    if e==ep:value*=behavior[u,state,action]*p[u,state*a+action,ns]
                likelihood.append(value)
            likelihood=np.array(likelihood);errors.extend([abs(math.log(likelihood.sum())-ll[ep]),float(abs(likelihood/likelihood.sum()-gamma[ep]).max())])
        swapped=exact_posterior(p[::-1],prior[::-1],initial[::-1],behavior[::-1],data)[0]
        assert abs(swapped-gamma[:,::-1]).max()<1e-12
        g=data['s']*a+data['a'];event=np.array([0,0,0,1,2])[data['ns']]
        alternative=rng.dirichlet(np.ones(2),n)
        cb=counts_from_gamma(g,event,data['episode'],alternative,s*a);co=counts_from_gamma(g,event,data['episode'],gamma,s*a)
        phi=rng.normal(size=(s*a,4));q=rng.dirichlet(np.ones(3),size=(2,s*a))
        got,upper=binary_gradient_bias(phi,q,cb,co,n)
        def gradient(counts):return phi.T@np.sum(counts.sum(-1)[:,:,None]*q[:,:,1:]-counts[:,:,1:],axis=0)/n
        gradient_errors.append(float(abs(got-gradient(cb)+gradient(co)).max()))
    assert max(errors)<1e-12 and max(gradient_errors)<1e-12
    REPORT.mkdir(parents=True,exist_ok=True)
    result=stamp(all_passed=True,random_cases=50,scalar_posterior_error=max(errors),binary_gradient_identity_error=max(gradient_errors),
        includes_zero_component_likelihood=True,source_sha256=digest(__file__))
    write_json(REPORT/'implementation_checks.json',result);print(result,flush=True)


def run(index):
    from ensemble_case_data import spec
    from separated_risk_inputs import folder
    from latent_refinement_experiments import observed
    closed=check_closed();check=json.loads((REPORT/'implementation_checks.json').read_text())
    assert check['all_passed'] and check['source_sha256']==digest(__file__)
    c=spec(index,5);out=RESULT/c['profile']/c['suffix'];out.mkdir(parents=True,exist_ok=True)
    if (out/'completed.json').exists():
        old=json.loads((out/'completed.json').read_text());assert old['source_sha256']==digest(__file__)
        assert digest(out/'metrics.csv')==old['metrics_sha256'];return
    start=time.monotonic();path=folder(c)/'separated';meta=json.loads((path/'frozen_before_evaluation.json').read_text())
    assert digest(path/'world.joblib')==meta['world_sha256'];world=joblib.load(path/'world.joblib')
    data,data_hash=observed(c);assert data_hash==meta['observed_data_sha256'];saved=world.theta.copy();world.theta[:]=0
    stats=world.frozen_statistics(data);world.theta=saved
    assert stats['posterior_sha256']==meta['fitting']['full_posterior_sha256']
    from three_common import environment
    from sepsis_core import SepsisEnvironment,S,A
    env=environment(c['rho']) if c['profile']=='main' else SepsisEnvironment(ROOT/'results/anchor4/external'/c['suffix']/'environment_oxygen_glucose.npz')
    probability=env.transition.transpose(0,2,1,3).reshape(2,S*A,S)
    oracle,ll=exact_posterior(probability,env.pu,env.initial,env.behavior(1.),data)
    droot=ROOT/'results/anchor12'/c['profile']/c['suffix']/'oracle_diagnostic';dm=json.loads((droot/'completed.json').read_text())
    assert digest(droot/'metrics.csv')==dm['metrics_sha256']
    permutation=json.loads(pd.read_csv(droot/'metrics.csv').set_index('config').loc['restricted_refit','oracle_label_permutation'])
    oracle=oracle[:,np.argsort(permutation)]
    prepared=stats['prepared'];oracle_counts=counts_from_gamma(prepared['g'],prepared['event'],prepared['episode'],oracle,len(world.features))
    oracle_stats={**stats,'event_counts':oracle_counts,'totals':oracle_counts.sum(-1)}
    base_gamma=stats['posterior'];after_gamma=world.posterior_prepared(prepared)[0];rows=[]
    for phase,theta in [('zero',np.zeros_like(saved)),('selected',saved)]:
        event_q=world.parts(theta)['event_q']
        # Ridge cancels from the difference, so compute unpenalized gradients.
        actual=(world.event_objective(theta[:,:2].ravel(),stats,0.)[1]-world.event_objective(theta[:,:2].ravel(),oracle_stats,0.)[1]).reshape(-1,2)
        expected,upper=binary_gradient_bias(world.features,event_q,stats['event_counts'],oracle_counts,prepared['n'])
        error=float(abs(actual-expected).max());assert error<1e-9
        rows.append(dict(profile=c['profile'],condition=c['rho'],log_seed=c['seed'],phase=phase,
            posterior_L1_before=float(abs(base_gamma-oracle).sum(1).mean()),posterior_L1_after=float(abs(after_gamma-oracle).sum(1).mean()),
            posterior_argmax_disagreement_before=float((base_gamma.argmax(1)!=oracle.argmax(1)).mean()),
            posterior_argmax_disagreement_after=float((after_gamma.argmax(1)!=oracle.argmax(1)).mean()),
            event_gradient_bias_l2=float(np.linalg.norm(actual)),event_gradient_bias_upper=upper,
            maximum_gradient_identity_error=error,maximum_latent_event_contrast=float(np.linalg.norm(event_q[1,:,1:]-event_q[0,:,1:],axis=1).max()),
            selected_ridge=meta['fitting']['selected_ridge'],zero_head=meta['fitting']['zero_head_selected'],
            true_observed_episode_log_likelihood=float(ll.mean())))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    assert check_closed()==closed
    write_json(out/'completed.json',stamp(all_passed=True,seconds=time.monotonic()-start,source_sha256=digest(__file__),
        anchor19_manifest_sha256=closed[0],anchor19_bundle_sha256=closed[1],closed_anchor19_unchanged=True,
        model_and_policy_unchanged=True,no_oracle_refit=True,diagnostic_only=True,world_sha256=meta['world_sha256'],
        observed_data_sha256=data_hash,metrics_sha256=digest(out/'metrics.csv')))
    print('FROZEN_RESPONSIBILITY_DIAGNOSIS_COMPLETE',index,rows,flush=True)


def summary():
    from ensemble_case_data import spec
    closed=check_closed();parts=[];inputs=[]
    for index in range(25):
        c=spec(index,5);path=RESULT/c['profile']/c['suffix'];meta=json.loads((path/'completed.json').read_text())
        assert meta['all_passed'] and meta['model_and_policy_unchanged'] and meta['no_oracle_refit']
        assert meta['source_sha256']==digest(__file__) and meta['anchor19_manifest_sha256']==closed[0] and meta['anchor19_bundle_sha256']==closed[1]
        assert digest(path/'metrics.csv')==meta['metrics_sha256'];parts.append(pd.read_csv(path/'metrics.csv'))
        inputs.append(dict(path=str(path.relative_to(ROOT)),metadata_sha256=digest(path/'completed.json'),metrics_sha256=meta['metrics_sha256']))
    frame=pd.concat(parts,ignore_index=True);assert len(frame)==50
    frame.to_csv(REPORT/'posterior_diagnostic_n5.csv',index=False)
    contrast=pd.read_csv(ROOT/'reports/anchor19/policy_contrast_n5.csv');contrast=contrast[contrast.config=='separated']
    selected=frame[frame.phase=='selected'].merge(contrast,on=['profile','condition','log_seed'],validate='one_to_one')
    selected.to_csv(REPORT/'posterior_policy_join_n5.csv',index=False)
    grouped=selected.groupby(['profile','condition'])[['posterior_L1_before','posterior_L1_after','event_gradient_bias_l2',
        'fitted_gain_pp','actual_gain_pp','immediate_death_error_contrast_pp','continuation_error_contrast_pp']].mean()
    grouped.to_csv(REPORT/'condition_means.csv')
    detail=stamp(goal_completed=False,development_only=True,no_new_p_values=True,no_oracle_refit=True,model_and_policy_unchanged=True,
        conditions=5,logs=25,gradient_identity_records=50,maximum_gradient_identity_error=float(frame.maximum_gradient_identity_error.max()),
        posterior_L1_increased_logs=int((selected.posterior_L1_after>selected.posterior_L1_before+1e-12).sum()),
        posterior_L1_decreased_logs=int((selected.posterior_L1_after<selected.posterior_L1_before-1e-12).sum()),
        fitted_gain_but_actual_harm_logs=int(((selected.fitted_gain_pp>1e-8)&(selected.actual_gain_pp < -1e-8)).sum()))
    write_json(REPORT/'research_state.json',detail)
    content='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>분리 모델에 남는 잠재 posterior 오차</title><style>body{font:16px/1.8 system-ui;max-width:1150px;margin:36px auto;padding:0 24px}.scroll{overflow:auto}table{border-collapse:collapse;font-size:13px}th,td{border:1px solid #ccd6df;padding:8px}pre{white-space:pre-wrap;background:#f1f5f9;padding:16px}</style><h1>사건 분리 이후에도 남는 잠재 posterior 오차</h1>'''
    content+='<p>완료된 모델·정책·보고서를 그대로 유지한 부가 진단이다. 같은 25개 로그에서 실제 환경의 전이·초기 분포·logging policy를 사용해 전체 관측 trajectory의 정확한 잠재 posterior γ*를 계산했다. 이를 학습이나 λ 선택에 사용하지 않았으며 oracle 모델이나 정책을 새로 적합하지 않았다. 잠재 label 정렬은 기존 기반 모델의 사후 진단 순열을 유지했다.</p>'
    content+='<h2>고정 posterior가 틀렸을 때의 사건 기울기</h2><p>잠재 유형이 둘이고 사건 계수가 공유되므로 관측 사건 count의 기울기는 두 posterior에서 상쇄된다. n은 episode 수, g는 관측 상태·행동 행, ΔN₁(g)는 두 posterior가 부여한 유형 1의 방문 count 차이다.</p>'
    content+='<pre>∇L_γ(θ_E) − ∇L_γ*(θ_E)\n  = (1/n) Σ_g φ(g) ΔN₁(g) [hθ(D,C|u=1,g) − hθ(D,C|u=0,g)]ᵀ.\n\n||∇L_γ − ∇L_γ*||_F ≤ (√2/n) Σ_g ||φ(g)||₂ |ΔN₁(g)| = B.</pre>'
    content+='<p>같은 λ와 계수 제약에서 두 완전 자료 목적함수의 정확한 최소점을 θ̂γ, θ̂*라 하면 강볼록성 및 최적성 조건으로 ||θ̂γ−θ̂*||₂≤B/λ다. 이 상한은 지정된 두 경험적 목적함수 사이의 관계다. γ*는 실제 환경이 알려진 이번 사후 진단에서만 계산할 수 있고, θ̂*도 참 causal parameter라고 단정할 수 없다. 이 식은 정책 사망률이나 일반화의 상한이 아니다.</p>'
    content+='<p>사건 블록을 후속 위험 블록에서 분리해도 잠재 posterior 오차에 대한 의존은 남는다. 유형별 사건 확률이 같거나 방문 count 오차가 없으면 위 기울기 차이는 0이다. 반대로 차이가 있다고 해서 그 자체가 해당 정책 손해의 유일한 원인이라고 단정할 수 없다. 모든 값은 동일한 개발 자료의 진단이며 원인 효과나 통계적 유의성을 추정하지 않는다.</p>'
    content+='<h2>조건별 평균</h2><p>posterior L1은 정확한 관측 posterior와의 평균 L1 차이다. 실제 잠재 label의 분류 오차나 causal identification 증명이 아니다. 사망률 개선 pp는 양수가 개선이다.</p><div class="scroll">'+grouped.to_html(float_format=lambda x:f'{x:.9f}')+'</div>'
    content+=f'<p>50개 기울기 항등식의 최대 오차는 {detail["maximum_gradient_identity_error"]:.3e}다. 분리 보정 후 posterior L1이 개선된 로그 {detail["posterior_L1_decreased_logs"]}개, 악화된 로그 {detail["posterior_L1_increased_logs"]}개다. 적합 모델의 개선 예상과 실제 악화가 함께 나타난 로그는 {detail["fitted_gain_but_actual_harm_logs"]}개다. 이 계산에 의한 정책 변경은 없다.</p>'
    content+='<h2>다음 모델에 주는 제약</h2><p>사건 정규화 분리의 구현이 정확하더라도 fixed posterior, 제한된 사건 특징, 기준 정책과 새 정책의 가치 차이는 남는다. 따라서 동일 자료의 우도 개선만으로 사망률 개선을 선언할 수 없다. 후속 개발은 관측 자료로 학습할 수 있는 잠재 모형·구조 및 결정 관련 오차를 검토해야 하며, 이번 oracle posterior를 배포 모델의 입력으로 사용할 수는 없다.</p>'
    content+='<p><a href="../anchor19/RESULTS_KO.html">네 모델의 전체 성능</a> · <a href="../anchor19/THEORY_KO.html">사건·후속 위험 분리 이론</a> · <a href="implementation_checks.json">독립 계산 검증</a> · <a href="posterior_diagnostic_n5.csv">전체 진단</a> · <a href="posterior_policy_join_n5.csv">정책 오차와 연결한 표</a></p></html>'
    (REPORT/'RESULTS_KO.html').write_text(content)
    from ensemble_artifact_audit import Links
    parser=Links();parser.feed(content)
    for link in parser.links:assert (REPORT/link.split('#')[0]).exists()
    assert check_closed()==closed
    names=['implementation_checks.json','posterior_diagnostic_n5.csv','posterior_policy_join_n5.csv','condition_means.csv','research_state.json','RESULTS_KO.html']
    write_json(REPORT/'final_integrity.json',stamp(all_passed=True,source_sha256=digest(__file__),closed_anchor19_unchanged=True,
        anchor19_manifest_sha256=closed[0],anchor19_bundle_sha256=closed[1],model_and_policy_unchanged=True,
        inputs=inputs,artifacts={name:digest(REPORT/name) for name in names},report_links_verified=len(parser.links)))
    print('POSTERIOR_READOUT',grouped.to_string(),detail,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checks',action='store_true');p.add_argument('--summary',action='store_true');p.add_argument('--index',type=int);a=p.parse_args()
    if a.checks:checks()
    elif a.summary:summary()
    else:run(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']))
