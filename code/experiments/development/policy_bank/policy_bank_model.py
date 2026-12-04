"""A convex exponential tilt along three fixed policies' mortality costs."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from terminal_event_model import EventTiltWorld,safe_log
from policy_cost_model import PolicyCostWorld
from weighted_calibration_model import array_digest

CONFIGS=['policy_bank','repeated_cost','shuffled_bank']
RIDGES=[1.,.1,.01,.001]


class PolicyBankWorld(PolicyCostWorld):
    def __init__(self,base,features,kind='policy_bank'):
        assert kind in CONFIGS and features.shape[0]==3
        super().__init__(base,features[0],'policy_cost')
        self.kind=kind;self.statistic=np.asarray(features,float).copy();self.channels=len(features)
        assert self.statistic.shape==(3,)+self.base.shape
        assert self.statistic.min()>=0 and self.statistic.max()<=1
        if kind=='repeated_cost':self.statistic[1:]=self.statistic[0]
        if kind=='shuffled_bank':
            alive=np.flatnonzero(self.event_category==0)
            for j in [1,2]:
                permutation=np.random.default_rng(1800449+j).permutation(alive)
                self.statistic[j,:,:,alive]=self.statistic[j,:,:,permutation].copy()
        assert np.all(self.statistic[:,:,:,self.event_category==1]==1)
        assert np.all(self.statistic[:,:,:,self.event_category==2]==0)
        self.theta=np.zeros((self.features.shape[1],self.channels))

    @classmethod
    def from_fitted(cls,source,features,kind):
        return cls(EventTiltWorld.from_fitted(source,'shared_features'),features,kind)

    def moments(self,theta=None,probabilities=False):
        theta=self.theta if theta is None else np.asarray(theta).reshape(self.theta.shape)
        eta=self.features@theta;assert abs(eta).max()<4+1e-8
        logits=np.zeros_like(self.base)
        for j in range(self.channels):logits+=eta[None,:,j,None]*self.statistic[j]
        numerator=self.base*np.exp(logits);normalizer=numerator.sum(-1);assert normalizer.min()>0
        probability=numerator/normalizer[:,:,None]
        if probabilities:return probability,np.log(normalizer),eta
        moment=np.stack([(probability*self.statistic[j]).sum(-1) for j in range(self.channels)],axis=-1)
        return moment,np.log(normalizer),eta

    def prepare_data(self,data):
        n=len(data['initial_s']);g=data['s']*self.actions+data['a'];episode=data['episode'];ns=data['ns']
        component=safe_log(self.prior)[None]+safe_log(self.initial[:,data['initial_s']].T)
        outcome=np.empty((self.k,len(g),self.channels))
        for u in range(self.k):
            step=safe_log(self.behavior[u,data['s'],data['a']])+safe_log(self.base[u,g,ns])
            component[:,u]+=np.bincount(episode,weights=step,minlength=n)
            for j in range(self.channels):outcome[u,:,j]=self.statistic[j,u,g,ns]
        assert np.isfinite(logsumexp(component,axis=1)).all()
        return dict(n=n,g=g,episode=episode,component=component,outcome=outcome)

    def posterior_prepared(self,prepared,theta=None):
        _,logz,eta=self.moments(theta);component=prepared['component'].copy()
        for u in range(self.k):
            change=np.sum(eta[prepared['g']]*prepared['outcome'][u],axis=-1)-logz[u,prepared['g']]
            component[:,u]+=np.bincount(prepared['episode'],weights=change,minlength=prepared['n'])
        ll=logsumexp(component,axis=1);assert np.isfinite(ll).all()
        return np.exp(component-ll[:,None]),ll

    def frozen_statistics(self,data):
        assert not np.any(self.theta)
        prepared=self.prepare_data(data);posterior,ll=self.posterior_prepared(prepared)
        totals=[];observed=[]
        for u in range(self.k):
            weight=posterior[prepared['episode'],u]
            totals.append(np.bincount(prepared['g'],weights=weight,minlength=self.states*self.actions))
            observed.append(np.stack([np.bincount(prepared['g'],weights=weight*prepared['outcome'][u,:,j],
                minlength=self.states*self.actions) for j in range(self.channels)],axis=-1))
        return dict(prepared=prepared,posterior=posterior,base_ll=ll,totals=np.stack(totals),observed=np.stack(observed),
            posterior_sha256=array_digest(posterior))

    def objective_gradient(self,flat,stats,ridge):
        theta=np.asarray(flat).reshape(self.theta.shape);moment,logz,eta=self.moments(theta);n=stats['prepared']['n']
        loss=float(np.sum(stats['totals']*logz)-np.sum(stats['observed']*eta[None]))/n+.5*ridge*float(np.sum(theta**2))
        residual=np.sum(stats['totals'][:,:,None]*moment-stats['observed'],axis=0)/n
        gradient=self.features.T@residual+ridge*theta
        return loss,gradient.ravel()

    def fit_frozen(self,stats,ridge):
        self.theta[:]=0;before=self.objective_gradient(self.theta.ravel(),stats,ridge)[0]
        result=minimize(self.objective_gradient,self.theta.ravel(),args=(stats,ridge),jac=True,method='L-BFGS-B',
            bounds=[(-self.coefficient_bound,self.coefficient_bound)]*self.theta.size,
            options=dict(maxiter=160,ftol=1e-12,gtol=1e-7,maxls=30))
        accepted=bool(np.isfinite(result.fun) and result.fun<=before+1e-10)
        if accepted:self.theta=result.x.reshape(self.theta.shape).copy()
        after=self.objective_gradient(self.theta.ravel(),stats,ridge)[0];assert after<=before+1e-10
        _,ll=self.posterior_prepared(stats['prepared']);observed_gain=float((ll-stats['base_ll']).mean())
        complete_gain=float(before-after+.5*ridge*np.sum(self.theta**2));assert observed_gain>=complete_gain-1e-9
        assert array_digest(stats['posterior'])==stats['posterior_sha256']
        eta=self.features@self.theta
        return dict(ridge=ridge,accepted=accepted,objective_before=before,objective_after=after,
            optimizer_success=bool(result.success),optimizer_message=str(result.message),optimizer_iterations=int(result.nit),
            maximum_coefficient=float(abs(self.theta).max()),maximum_channel_tilt=float(abs(eta).max()),
            maximum_row_total_tilt=float(abs(eta).sum(-1).max()),frozen_training_gain=complete_gain,
            observed_training_gain=observed_gain,posterior_sha256=stats['posterior_sha256'])


def choose_and_refit(training_source,full_source,training_feature,full_feature,train,validation,full_data,kind):
    training=PolicyBankWorld.from_fitted(training_source,training_feature,kind)
    stats=training.frozen_statistics(train);va=training.prepare_data(validation)
    baseline=float(training.posterior_prepared(va)[1].mean());best=baseline;selected=None;candidates=[]
    for ridge in RIDGES:
        detail=training.fit_frozen(stats,ridge);score=float(training.posterior_prepared(va)[1].mean())
        detail.update(validation_ll=score,validation_gain=score-baseline,theta=training.theta.tolist());candidates.append(detail)
        if score>best+1e-8:best=score;selected=ridge
    training_hash=stats['posterior_sha256'];del training,stats,va
    final=PolicyBankWorld.from_fitted(full_source,full_feature,kind);full_stats=final.frozen_statistics(full_data)
    refit=None
    if selected is not None:refit=final.fit_frozen(full_stats,selected)
    return final,dict(kind=kind,selected_ridge=selected,zero_head_selected=selected is None,
        baseline_validation_ll=baseline,selected_validation_ll=best,candidates=candidates,full_data_refit=refit,
        full_training_ll=float(final.posterior(full_data)[1].mean()),baseline_full_training_ll=float(full_stats['base_ll'].mean()),
        parameter_count=final.theta.size,coefficient_bound=final.coefficient_bound,per_channel_tilt_bound=4.,total_tilt_bound=12.,
        training_posterior_sha256=training_hash,full_posterior_sha256=full_stats['posterior_sha256'],
        posterior_frozen=True,visitation_importance_weights_used=False,
        selection='Observed validation likelihood; zero head included; repeated development validation',
        base_structure_and_checkpoint_already_selected_on_same_validation=True,
        full_refit_base_not_used_to_compute_validation_feature=True,true_U_or_simulator_targets=False)
