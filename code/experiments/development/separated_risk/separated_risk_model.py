"""Separate terminal-event mass from within-alive policy-cost calibration."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from terminal_event_model import EventTiltWorld,safe_log
from policy_cost_model import PolicyCostWorld
from weighted_calibration_model import array_digest
from policy_bank_stationarity import certificate

CONFIGS=['separated','joint_normalized','event_only','shuffled_alive']
RIDGES=[1.,.1,.01,.001]


class SeparatedRiskWorld(PolicyCostWorld):
    def __init__(self,base,feature,kind='separated'):
        assert kind in CONFIGS
        super().__init__(base,feature,'policy_cost');self.kind=kind
        self.base/=self.base.sum(-1,keepdims=True)
        self.alive=self.event_category==0
        self.statistic[:,:,~self.alive]=0.
        if kind=='event_only':self.statistic[:]=0.
        if kind=='shuffled_alive':
            alive=np.flatnonzero(self.alive);perm=np.random.default_rng(1900449).permutation(alive)
            self.statistic[:,:,alive]=self.statistic[:,:,perm].copy()
        self.event_base=np.stack([self.base[:,:,self.event_category==e].sum(-1) for e in range(3)],axis=-1)
        assert np.max(abs(self.event_base.sum(-1)-1))<1e-12 and self.event_base.min()>=0
        self.alive_base=self.base[:,:,self.alive].copy()
        mass=self.event_base[:,:,0]
        self.alive_base=np.divide(self.alive_base,mass[:,:,None],out=np.zeros_like(self.alive_base),where=mass[:,:,None]>0)
        self.alive_statistic=self.statistic[:,:,self.alive].copy()
        self.theta=np.zeros((self.features.shape[1],3))

    @classmethod
    def from_fitted(cls,source,feature,kind):
        return cls(EventTiltWorld.from_fitted(source,'shared_features'),feature,kind)

    def alive_parts(self,eta):
        numerator=self.alive_base*np.exp(eta[None,:,2,None]*self.alive_statistic)
        z=numerator.sum(-1);present=self.event_base[:,:,0]>0
        z=np.where(present,z,1.)
        q=numerator/z[:,:,None]
        return q,np.log(z),(q*self.alive_statistic).sum(-1)

    def parts(self,theta=None,probabilities=False):
        theta=self.theta if theta is None else np.asarray(theta).reshape(self.theta.shape)
        eta=self.features@theta;assert abs(eta).max()<=4+1e-8
        alive_q,log_alive_z,alive_moment=self.alive_parts(eta)
        event_logits=np.stack([np.zeros(len(eta)),eta[:,0],eta[:,1]],axis=-1)
        if self.kind=='joint_normalized':
            event_logits=np.broadcast_to(event_logits[None],self.event_base.shape).copy()
            event_logits[:,:,0]=log_alive_z
        else:event_logits=event_logits[None]
        logits=safe_log(self.event_base)+event_logits
        logz=logsumexp(logits,axis=-1)
        event_q=np.exp(logits-logz[:,:,None])
        result=dict(eta=eta,logz=logz,log_alive_z=log_alive_z,event_q=event_q,alive_moment=alive_moment)
        if probabilities:
            q=np.zeros_like(self.base)
            q[:,:,self.alive]=event_q[:,:,0,None]*alive_q
            for e in [1,2]:
                mask=self.event_category==e;mass=self.event_base[:,:,e]
                factor=np.divide(event_q[:,:,e],mass,out=np.zeros_like(mass),where=mass>0)
                q[:,:,mask]=self.base[:,:,mask]*factor[:,:,None]
            assert abs(q.sum(-1)-1).max()<1e-10
            result['probability']=q
        return result

    def moments(self,theta=None,probabilities=False):
        p=self.parts(theta,probabilities)
        moment=np.stack([p['event_q'][:,:,1],p['event_q'][:,:,2],p['event_q'][:,:,0]*p['alive_moment']],axis=-1)
        return (p['probability'] if probabilities else moment),p['logz'],p['eta']

    def prepare_data(self,data):
        n=len(data['initial_s']);g=data['s']*self.actions+data['a'];episode=data['episode'];ns=data['ns']
        component=safe_log(self.prior)[None]+safe_log(self.initial[:,data['initial_s']].T)
        outcome=np.empty((self.k,len(g)))
        for u in range(self.k):
            step=safe_log(self.behavior[u,data['s'],data['a']])+safe_log(self.base[u,g,ns])
            component[:,u]+=np.bincount(episode,weights=step,minlength=n)
            outcome[u]=self.statistic[u,g,ns]
        assert np.isfinite(logsumexp(component,axis=1)).all()
        return dict(n=n,g=g,episode=episode,component=component,outcome=outcome,event=self.event_category[ns])

    def posterior_prepared(self,prepared,theta=None):
        p=self.parts(theta);eta=p['eta'];component=prepared['component'].copy();g=prepared['g'];event=prepared['event']
        common=eta[g,0]*(event==1)+eta[g,1]*(event==2)
        for u in range(self.k):
            change=common+eta[g,2]*prepared['outcome'][u]-p['logz'][u,g]
            if self.kind!='joint_normalized':change-=p['log_alive_z'][u,g]*(event==0)
            component[:,u]+=np.bincount(prepared['episode'],weights=change,minlength=prepared['n'])
        ll=logsumexp(component,axis=1);assert np.isfinite(ll).all()
        return np.exp(component-ll[:,None]),ll

    def frozen_statistics(self,data):
        assert not np.any(self.theta)
        prepared=self.prepare_data(data)
        # Identical base responsibility for all four candidates, avoiding even
        # floating-point differences from alternative normalizer factorizations.
        ll=logsumexp(prepared['component'],axis=1);posterior=np.exp(prepared['component']-ll[:,None])
        event_counts=[];cost=[];groups=self.states*self.actions
        for u in range(self.k):
            weight=posterior[prepared['episode'],u]
            event_counts.append(np.bincount(prepared['g']*3+prepared['event'],weights=weight,minlength=groups*3).reshape(groups,3))
            cost.append(np.bincount(prepared['g'],weights=weight*prepared['outcome'][u],minlength=groups))
        counts=np.stack(event_counts)
        return dict(prepared=prepared,posterior=posterior,base_ll=ll,event_counts=counts,totals=counts.sum(-1),
            observed_cost=np.stack(cost),posterior_sha256=array_digest(posterior))

    def event_objective(self,flat,stats,ridge):
        theta=np.asarray(flat).reshape(-1,2);eta=self.features@theta
        event_logits=np.concatenate([np.zeros((len(eta),1)),eta],axis=1)
        logits=safe_log(self.event_base)+event_logits[None];logz=logsumexp(logits,axis=-1)
        q=np.exp(logits-logz[:,:,None]);counts=stats['event_counts'];n=stats['prepared']['n']
        loss=float(np.sum(stats['totals']*logz)-np.sum(counts[:,:,1:]*eta[None]))/n+.5*ridge*float(np.sum(theta**2))
        residual=np.sum(stats['totals'][:,:,None]*q[:,:,1:]-counts[:,:,1:],axis=0)/n
        return loss,(self.features.T@residual+ridge*theta).ravel()

    def alive_objective(self,theta,stats,ridge):
        eta=np.zeros((len(self.features),3));eta[:,2]=self.features@theta
        _,logz,moment=self.alive_parts(eta);counts=stats['event_counts'][:,:,0];n=stats['prepared']['n']
        loss=float(np.sum(counts*logz)-np.sum(stats['observed_cost']*eta[None,:,2]))/n+.5*ridge*float(theta@theta)
        residual=np.sum(counts*moment-stats['observed_cost'],axis=0)/n
        return loss,self.features.T@residual+ridge*theta

    def objective_gradient(self,flat,stats,ridge):
        theta=np.asarray(flat).reshape(self.theta.shape)
        if self.kind!='joint_normalized':
            e,ge=self.event_objective(theta[:,:2].ravel(),stats,ridge)
            a,ga=self.alive_objective(theta[:,2],stats,ridge)
            return e+a,np.column_stack([ge.reshape(-1,2),ga]).ravel()
        p=self.parts(theta);eta=p['eta'];counts=stats['event_counts'];n=stats['prepared']['n']
        linear=np.sum(counts[:,:,1:]*eta[None,:,:2])+np.sum(stats['observed_cost']*eta[None,:,2])
        loss=float(np.sum(stats['totals']*p['logz'])-linear)/n+.5*ridge*float(np.sum(theta**2))
        moment=np.stack([p['event_q'][:,:,1],p['event_q'][:,:,2],p['event_q'][:,:,0]*p['alive_moment']],axis=-1)
        observed=np.concatenate([counts[:,:,1:],stats['observed_cost'][:,:,None]],axis=-1)
        residual=np.sum(stats['totals'][:,:,None]*moment-observed,axis=0)/n
        return loss,(self.features.T@residual+ridge*theta).ravel()

    def fit_frozen(self,stats,ridge):
        self.theta[:]=0;before=self.objective_gradient(self.theta.ravel(),stats,ridge)[0];details=[]
        def solve(fun,x,limit):
            result=minimize(fun,x,args=(stats,ridge),jac=True,method='L-BFGS-B',
                bounds=[(-self.coefficient_bound,self.coefficient_bound)]*len(x),
                options=dict(maxiter=limit,maxcor=40,ftol=1e-14,gtol=1e-9,maxls=50))
            details.append(dict(success=bool(result.success),message=str(result.message),iterations=int(result.nit),maximum_iterations=limit))
            return result.x
        if self.kind=='joint_normalized':self.theta=solve(self.objective_gradient,self.theta.ravel(),2400).reshape(self.theta.shape)
        else:
            self.theta[:,:2]=solve(self.event_objective,self.theta[:,:2].ravel(),1200).reshape(-1,2)
            if self.kind!='event_only':self.theta[:,2]=solve(self.alive_objective,self.theta[:,2],1200)
        after,gradient=self.objective_gradient(self.theta.ravel(),stats,ridge);assert after<=before+1e-10
        gap=certificate(self.theta,gradient.reshape(self.theta.shape),ridge,self.coefficient_bound)
        assert gap['strong_convex_objective_gap_upper']<=1e-8,gap
        _,ll=self.posterior_prepared(stats['prepared']);observed_gain=float((ll-stats['base_ll']).mean())
        complete_gain=float(before-after+.5*ridge*np.sum(self.theta**2));assert observed_gain>=complete_gain-1e-9
        assert array_digest(stats['posterior'])==stats['posterior_sha256']
        return dict(ridge=ridge,objective_before=before,objective_after=after,optimizer_blocks=details,
            optimizer_success=all(x['success'] for x in details),optimizer_iterations=sum(x['iterations'] for x in details),
            maximum_coefficient=float(abs(self.theta).max()),maximum_channel_tilt=float(abs(self.features@self.theta).max()),
            frozen_training_gain=complete_gain,observed_training_gain=observed_gain,optimization_certificate=gap,
            posterior_sha256=stats['posterior_sha256'])


def choose_and_refit(training_source,full_source,training_feature,full_feature,train,validation,full_data,kind):
    training=SeparatedRiskWorld.from_fitted(training_source,training_feature,kind)
    stats=training.frozen_statistics(train);va=training.prepare_data(validation)
    baseline=float(training.posterior_prepared(va)[1].mean());best=baseline;selected=None;candidates=[]
    for ridge in RIDGES:
        detail=training.fit_frozen(stats,ridge);score=float(training.posterior_prepared(va)[1].mean())
        detail.update(validation_ll=score,validation_gain=score-baseline,theta=training.theta.tolist());candidates.append(detail)
        if score>best+1e-8:best=score;selected=ridge
    training_hash=stats['posterior_sha256'];del training,stats,va
    final=SeparatedRiskWorld.from_fitted(full_source,full_feature,kind);stats=final.frozen_statistics(full_data)
    refit=None
    if selected is not None:refit=final.fit_frozen(stats,selected)
    return final,dict(kind=kind,selected_ridge=selected,zero_head_selected=selected is None,
        baseline_validation_ll=baseline,selected_validation_ll=best,candidates=candidates,full_data_refit=refit,
        full_training_ll=float(final.posterior(full_data)[1].mean()),baseline_full_training_ll=float(stats['base_ll'].mean()),
        parameter_count=final.theta.size,active_parameter_count=2*len(final.features[0]) if kind=='event_only' else final.theta.size,
        coefficient_bound=final.coefficient_bound,per_channel_tilt_bound=4.,log_density_ratio_bound=8.,
        training_posterior_sha256=training_hash,full_posterior_sha256=stats['posterior_sha256'],
        posterior_frozen=True,base_structure_and_checkpoint_already_selected_on_same_validation=True,
        full_refit_base_not_used_to_compute_validation_feature=True,true_U_or_simulator_targets=False,
        selection='Observed validation likelihood; zero head included; reused development validation')
