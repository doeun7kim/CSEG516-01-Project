"""A 28-parameter exponential tilt along policy mortality sensitivity."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from scipy.optimize import minimize
from terminal_event_model import EventTiltWorld,safe_log
from weighted_calibration_model import array_digest

CONFIGS=['policy_cost','immediate_death','shuffled_future']
RIDGES=[1.,.1,.01,.001]


class PolicyCostWorld:
    def __init__(self,base,feature,kind='policy_cost'):
        assert kind in CONFIGS and np.max(abs(base.theta))==0
        self.k=base.k;self.states=base.states;self.actions=base.actions;self.kind=kind
        for name in ['prior','initial','behavior','features']:
            setattr(self,name,np.asarray(getattr(base,name)).copy())
        self.event_category=base.category.copy();self.feature_names=getattr(base,'feature_names',[])
        self.base=np.stack([np.stack([p.toarray() for p in row],axis=1).reshape(self.states*self.actions,self.states) for row in base.base_kernels])
        assert self.base.min()>=0 and abs(self.base.sum(-1)-1).max()<1e-10
        self.statistic=np.asarray(feature,float).copy();assert self.statistic.shape==self.base.shape
        assert self.statistic.min()>=0 and self.statistic.max()<=1
        if kind=='immediate_death':self.statistic[:]=self.event_category[None,None,:]==1
        if kind=='shuffled_future':
            alive=np.flatnonzero(self.event_category==0)
            permutation=np.random.default_rng(1700449).permutation(alive)
            self.statistic[:,:,alive]=self.statistic[:,:,permutation].copy()
        assert np.all(self.statistic[:,:,self.event_category==1]==1)
        assert np.all(self.statistic[:,:,self.event_category==2]==0)
        self.theta=np.zeros(self.features.shape[1])
        self.coefficient_bound=4./max(float(abs(self.features).sum(1).max()),1.)
        self.planning_threshold=1e-10

    @classmethod
    def from_fitted(cls,source,feature,kind):
        return cls(EventTiltWorld.from_fitted(source,'shared_features'),feature,kind)

    def moments(self,theta=None,probabilities=False):
        theta=self.theta if theta is None else theta;eta=self.features@theta
        assert abs(eta).max()<4+1e-8
        numerator=self.base*np.exp(eta[None,:,None]*self.statistic)
        normalizer=numerator.sum(-1);assert np.min(normalizer)>0
        probability=numerator/normalizer[:,:,None]
        if probabilities:return probability,np.log(normalizer),eta
        moment=np.sum(probability*self.statistic,axis=-1)
        return moment,np.log(normalizer),eta

    def prepare_data(self,data):
        n=len(data['initial_s']);g=data['s']*self.actions+data['a'];episode=data['episode'];ns=data['ns']
        component=safe_log(self.prior)[None]+safe_log(self.initial[:,data['initial_s']].T)
        outcome=np.empty((self.k,len(g)))
        for u in range(self.k):
            step=safe_log(self.behavior[u,data['s'],data['a']])+safe_log(self.base[u,g,ns])
            component[:,u]+=np.bincount(episode,weights=step,minlength=n)
            outcome[u]=self.statistic[u,g,ns]
        assert np.isfinite(logsumexp(component,axis=1)).all()
        return dict(n=n,g=g,episode=episode,component=component,outcome=outcome)

    def posterior_prepared(self,prepared,theta=None):
        _,logz,eta=self.moments(theta);component=prepared['component'].copy()
        for u in range(self.k):
            change=eta[prepared['g']]*prepared['outcome'][u]-logz[u,prepared['g']]
            component[:,u]+=np.bincount(prepared['episode'],weights=change,minlength=prepared['n'])
        ll=logsumexp(component,axis=1);assert np.isfinite(ll).all()
        return np.exp(component-ll[:,None]),ll

    def posterior(self,data):return self.posterior_prepared(self.prepare_data(data))

    def frozen_statistics(self,data):
        assert not np.any(self.theta)
        prepared=self.prepare_data(data);posterior,ll=self.posterior_prepared(prepared)
        totals=[];observed=[]
        for u in range(self.k):
            weight=posterior[prepared['episode'],u]
            totals.append(np.bincount(prepared['g'],weights=weight,minlength=self.states*self.actions))
            observed.append(np.bincount(prepared['g'],weights=weight*prepared['outcome'][u],minlength=self.states*self.actions))
        return dict(prepared=prepared,posterior=posterior,base_ll=ll,totals=np.stack(totals),observed=np.stack(observed),
            posterior_sha256=array_digest(posterior))

    def objective_gradient(self,theta,stats,ridge):
        moment,logz,eta=self.moments(theta);n=stats['prepared']['n']
        loss=float(np.sum(stats['totals']*logz-stats['observed']*eta[None]))/n+.5*ridge*float(theta@theta)
        residual=np.sum(stats['totals']*moment-stats['observed'],axis=0)/n
        return loss,self.features.T@residual+ridge*theta

    def fit_frozen(self,stats,ridge):
        self.theta[:]=0;before=self.objective_gradient(self.theta,stats,ridge)[0]
        result=minimize(self.objective_gradient,self.theta,args=(stats,ridge),jac=True,method='L-BFGS-B',
            bounds=[(-self.coefficient_bound,self.coefficient_bound)]*len(self.theta),
            options=dict(maxiter=80,ftol=1e-12,gtol=1e-7,maxls=30))
        accepted=bool(np.isfinite(result.fun) and result.fun<=before+1e-10)
        if accepted:self.theta=result.x.copy()
        after=self.objective_gradient(self.theta,stats,ridge)[0];assert after<=before+1e-10
        _,ll=self.posterior_prepared(stats['prepared']);observed_gain=float((ll-stats['base_ll']).mean())
        complete_gain=float(before-after+.5*ridge*np.sum(self.theta**2))
        assert observed_gain>=complete_gain-1e-9
        assert array_digest(stats['posterior'])==stats['posterior_sha256']
        return dict(ridge=ridge,accepted=accepted,objective_before=before,objective_after=after,
            optimizer_success=bool(result.success),optimizer_message=str(result.message),optimizer_iterations=int(result.nit),
            maximum_coefficient=float(abs(self.theta).max()),maximum_row_tilt=float(abs(self.features@self.theta).max()),
            frozen_training_gain=complete_gain,observed_training_gain=observed_gain,
            posterior_sha256=stats['posterior_sha256'])

    def make_kernels(self,threshold=None):
        threshold=self.planning_threshold if threshold is None else threshold
        probability,_,_=self.moments(probabilities=True);self.kernels=[];maximum_removed_mass=0.
        for u in range(self.k):
            row=[]
            for a in range(self.actions):
                p=probability[u,np.arange(self.states)*self.actions+a].copy()
                if threshold:
                    p[p<threshold]=0.;retained=p.sum(-1);assert retained.min()>0
                    maximum_removed_mass=max(maximum_removed_mass,float(np.max(1-retained)));p/=retained[:,None]
                assert np.max(abs(p.sum(-1)-1))<1e-10;row.append(sparse.csr_matrix(p))
            self.kernels.append(row)
        self.planning_approximation=dict(threshold=float(threshold),maximum_row_TV=maximum_removed_mass,
            H20_fixed_policy_mortality_error_bound=min(1.,20*maximum_removed_mass),
            definition='Frozen observed-memory controller; no optimized-policy stability claim')


def choose_and_refit(training_source,full_source,training_feature,full_feature,train,validation,full_data,kind):
    training=PolicyCostWorld.from_fitted(training_source,training_feature,kind)
    stats=training.frozen_statistics(train);va=training.prepare_data(validation)
    baseline=float(training.posterior_prepared(va)[1].mean());best=baseline;selected=None;candidates=[]
    for ridge in RIDGES:
        detail=training.fit_frozen(stats,ridge);score=float(training.posterior_prepared(va)[1].mean())
        detail.update(validation_ll=score,validation_gain=score-baseline,theta=training.theta.tolist());candidates.append(detail)
        if score>best+1e-8:best=score;selected=ridge
    training_hash=stats['posterior_sha256'];del training,stats,va
    final=PolicyCostWorld.from_fitted(full_source,full_feature,kind);full_stats=final.frozen_statistics(full_data)
    refit=None
    if selected is not None:refit=final.fit_frozen(full_stats,selected)
    return final,dict(kind=kind,selected_ridge=selected,zero_head_selected=selected is None,
        baseline_validation_ll=baseline,selected_validation_ll=best,candidates=candidates,full_data_refit=refit,
        full_training_ll=float(final.posterior(full_data)[1].mean()),baseline_full_training_ll=float(full_stats['base_ll'].mean()),
        parameter_count=len(final.theta),coefficient_bound=final.coefficient_bound,row_tilt_bound=4.,
        training_posterior_sha256=training_hash,full_posterior_sha256=full_stats['posterior_sha256'],
        posterior_frozen=True,visitation_importance_weights_used=False,
        selection='Observed validation likelihood; zero head included; repeated development validation',
        base_structure_and_checkpoint_already_selected_on_same_validation=True,
        full_refit_base_not_used_to_compute_validation_feature=True,true_U_or_simulator_targets=False)
