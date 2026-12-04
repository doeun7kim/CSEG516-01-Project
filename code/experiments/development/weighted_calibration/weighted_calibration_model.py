"""Frozen-responsibility, policy-weighted transition-group calibration.

The latent posterior and visitation weights are estimated from the unchanged
base model. They never receive feedback from a candidate calibration head.
This is a weighted expected complete-data objective, not observed likelihood.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import hashlib
import numpy as np
from scipy.optimize import minimize
from continuation_risk_model import RiskPartitionWorld
from terminal_event_model import RIDGES

CONFIGS=['policy_frozen','uniform_frozen','policy_frozen_1se']


def array_digest(value):
    value=np.ascontiguousarray(value,dtype=np.float64)
    return hashlib.sha256(value.tobytes()).hexdigest()


def visitation_weights(logging,policy,mix=.5,cap=20.):
    """Normalize both visitation measures, mix, clip, then normalize weights."""
    logging=np.asarray(logging,float);policy=np.asarray(policy,float)
    assert logging.shape==policy.shape and logging.min()>=0 and policy.min()>=0
    assert logging.sum()>0 and policy.sum()>0 and 0<=mix<=1 and cap>=1
    mu=logging/logging.sum();target=policy/policy.sum()
    unsupported=float(target[mu==0].sum());assert unsupported<1e-12
    ratio=np.divide(target,mu,out=np.zeros_like(target),where=mu>0)
    raw=(1-mix)+mix*ratio;clipped=np.minimum(raw,cap)
    normalization=float(np.sum(mu*clipped));assert normalization>0
    weights=clipped/normalization
    assert abs(np.sum(mu*weights)-1)<1e-12
    return weights,dict(policy_mixture=mix,pre_normalization_cap=cap,
        normalization=normalization,minimum_weight=float(weights.min()),maximum_weight=float(weights.max()),
        clipped_logging_mass=float(mu[raw>cap].sum()),clipped_target_mass=float(np.sum(mu*np.maximum(raw-cap,0))),
        unsupported_target_mass=unsupported,model_weight_ESS_fraction=float(1/np.sum(mu*weights**2)),
        logging_expected_transitions=float(logging.sum()),policy_expected_transitions=float(policy.sum()),
        normalization_is_over_fitted_logging_visitation=True,true_simulator_access=False)


class FrozenWeightedWorld(RiskPartitionWorld):
    def prepare_frozen(self,data,weights):
        assert not np.any(self.theta), 'Responsibilities must come from the unchanged base'
        prepared=self.prepare_data(data)
        responsibility,base_ll=self.posterior_prepared(prepared)
        weights=np.asarray(weights,float)
        assert weights.shape==(self.k,self.states*self.actions) and np.isfinite(weights).all() and weights.min()>=0
        _,baseline_delta=self.probabilities()
        groups=self.states*self.actions;counts=[]
        for u in range(self.k):
            mass=responsibility[prepared['episode'],u]*weights[u,prepared['g']]
            counts.append(np.bincount(prepared['g']*self.categories+prepared['y'][u],weights=mass,
                minlength=groups*self.categories).reshape(groups,self.categories))
        return dict(prepared=prepared,responsibility=responsibility,weights=weights.copy(),
            counts=np.stack(counts),baseline_delta=baseline_delta.copy(),base_ll=base_ll,
            responsibility_sha256=array_digest(responsibility),weights_sha256=array_digest(weights))

    def episode_gain(self,statistics,theta=None):
        prepared=statistics['prepared'];_,delta=self.probabilities(theta)
        change=delta-statistics['baseline_delta'];gain=np.zeros(prepared['n'])
        for u in range(self.k):
            contribution=statistics['weights'][u,prepared['g']]*change[u,prepared['g'],prepared['y'][u]]
            gain+=statistics['responsibility'][:,u]*np.bincount(prepared['episode'],weights=contribution,minlength=prepared['n'])
        assert np.isfinite(gain).all()
        return gain

    def fit_frozen(self,statistics,ridge):
        self.theta[:]=0;counts=statistics['counts'];episodes=statistics['prepared']['n']
        before=self.objective_gradient(self.theta.ravel(),counts,episodes,ridge)[0]
        result=minimize(self.objective_gradient,self.theta.ravel(),args=(counts,episodes,ridge),
            jac=True,method='L-BFGS-B',bounds=[(-4.,4.)]*self.theta.size,
            options=dict(maxiter=80,ftol=1e-12,gtol=1e-7,maxls=30))
        accepted=bool(np.isfinite(result.fun) and result.fun<=before+1e-10)
        if accepted:self.theta=result.x.reshape(self.theta.shape).copy()
        after=self.objective_gradient(self.theta.ravel(),counts,episodes,ridge)[0]
        assert after<=before+1e-10
        assert array_digest(statistics['responsibility'])==statistics['responsibility_sha256']
        assert array_digest(statistics['weights'])==statistics['weights_sha256']
        gain=self.episode_gain(statistics)
        assert abs(float(gain.mean())-.5*ridge*np.sum(self.theta**2)-(before-after))<1e-8
        return dict(ridge=float(ridge),accepted=accepted,objective_before=float(before),objective_after=float(after),
            optimizer_success=bool(result.success),optimizer_message=str(result.message),optimizer_iterations=int(result.nit),
            maximum_coefficient=float(abs(self.theta).max()),frozen_training_gain=float(gain.mean()),
            responsibility_sha256=statistics['responsibility_sha256'],weights_sha256=statistics['weights_sha256'])


def select_candidate(candidates,guard_one_se=False):
    """Zero head remains an option. One-SE is a heuristic, not a certificate."""
    selected=None;best=1e-8
    for index,item in enumerate(candidates):
        if item['validation_gain']>best:
            selected=index;best=item['validation_gain']
    rejected=False
    if selected is not None and guard_one_se:
        rejected=bool(candidates[selected]['validation_gain']<=candidates[selected]['validation_gain_se'])
        if rejected:selected=None
    return selected,rejected


def choose_and_refit(training_source,full_source,train,validation,full_data,kind,training_weights,full_weights):
    assert kind in CONFIGS
    training=FrozenWeightedWorld.from_fitted(training_source,'risk_h10')
    final=FrozenWeightedWorld.from_fitted(full_source,'risk_h10')
    if kind=='uniform_frozen':
        training_weights=np.ones((training.k,training.states*training.actions))
        full_weights=np.ones((final.k,final.states*final.actions))
    training_stats=training.prepare_frozen(train,training_weights)
    validation_stats=training.prepare_frozen(validation,training_weights)
    full_stats=final.prepare_frozen(full_data,full_weights)
    candidates=[]
    for ridge in RIDGES:
        detail=training.fit_frozen(training_stats,ridge)
        gain=training.episode_gain(validation_stats)
        detail.update(validation_gain=float(gain.mean()),validation_gain_se=float(gain.std(ddof=1)/np.sqrt(len(gain))),
            theta=training.theta.tolist())
        candidates.append(detail)
    selected,rejected=select_candidate(candidates,kind=='policy_frozen_1se')
    refit=None
    if selected is not None:refit=final.fit_frozen(full_stats,candidates[selected]['ridge'])
    return final,dict(kind=kind,selected_index=selected,selected_ridge=None if selected is None else candidates[selected]['ridge'],
        zero_head_selected=selected is None,one_se_rejected=rejected,one_se_is_heuristic_not_confidence_bound=True,
        selected_validation_gain=0. if selected is None else candidates[selected]['validation_gain'],
        selected_validation_gain_se=0. if selected is None else candidates[selected]['validation_gain_se'],
        candidates=candidates,full_data_refit=refit,coefficient_count=int(final.theta.size),
        baseline_full_training_ll=float(full_stats['base_ll'].mean()),full_training_ll=float(final.posterior(full_data)[1].mean()),
        full_frozen_gain=float(final.episode_gain(full_stats).mean()),
        training_responsibility_sha256=training_stats['responsibility_sha256'],
        validation_responsibility_sha256=validation_stats['responsibility_sha256'],
        full_responsibility_sha256=full_stats['responsibility_sha256'],
        training_weight_sha256=training_stats['weights_sha256'],full_weight_sha256=full_stats['weights_sha256'],
        objective='Frozen-posterior weighted expected complete transition log score; not observed likelihood',
        posterior_and_weights_unchanged_during_head_optimization=True,
        prior_initial_logger_and_base_transition_unchanged=True,true_U_or_simulator_targets=False,
        ordinary_tuning_and_full_refit_not_cross_fitting=True)
