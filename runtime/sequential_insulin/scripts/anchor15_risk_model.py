"""Prototype: calibrate nonterminal mass using a learned continuation critic.

The critic comes entirely from the fitted latent world. Conditional component
planning is used to form model features, never as an actor with access to true U.
This is a development prototype until its separate checks and benchmark pass.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import copy
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from anchor14_event_model import EventTiltWorld, safe_log, RIDGES


def component_critic(kernels, terminal_category, horizon):
    k=len(kernels);states=len(terminal_category)
    value=np.zeros((k,states));alive=terminal_category==0;death=(terminal_category==1).astype(float)
    for _ in range(horizon):
        next_value=np.zeros_like(value)
        for u,row in enumerate(kernels):
            q=np.stack([p.dot(death+value[u]*alive) for p in row])
            next_value[u]=q.min(0);next_value[u,~alive]=0
        value=next_value
    assert np.min(value)>=-1e-12 and np.max(value)<=1+1e-12
    return value


class RiskPartitionWorld(EventTiltWorld):
    @classmethod
    def from_event_base(cls,base,kind):
        assert kind in ('risk_h10','risk_h1','random3')
        assert np.max(abs(base.theta))==0 and not base.latent_specific
        out=cls.__new__(cls);out.__dict__=copy.deepcopy(base.__dict__)
        if hasattr(out,'kernels'):del out.kernels
        out.event_category=out.category.copy();out.categories=5;out.kind=kind
        nonterminal=np.flatnonzero(out.event_category==0);assert len(nonterminal)>=3
        horizon=10 if kind in ('risk_h10','random3') else 1
        critic=component_critic(out.base_kernels,out.event_category,horizon)
        random_order=np.random.default_rng(1599107).permutation(nonterminal)
        partition=np.broadcast_to(np.where(out.event_category==1,3,4),(out.k,out.states)).copy()
        widths=[];sizes=[]
        for u in range(out.k):
            order=(random_order if kind=='random3' else nonterminal[np.lexsort((nonterminal,critic[u,nonterminal]))])
            pieces=np.array_split(order,3);ww=[];nn=[]
            for group,ids in enumerate(pieces):
                partition[u,ids]=group;ww.append(float(np.ptp(critic[u,ids])));nn.append(len(ids))
            widths.append(ww);sizes.append(nn)
        out.category=partition;out.critic=critic
        out.h0=np.empty((out.k,out.states*out.actions,out.categories))
        for u,row in enumerate(out.base_kernels):
            for a,p in enumerate(row):
                for y in range(out.categories):
                    out.h0[u,np.arange(out.states)*out.actions+a,y]=np.asarray(p[:,partition[u]==y].sum(1)).ravel()
        out.log_h0=safe_log(out.h0);out.theta=np.zeros((1,out.features.shape[1],out.categories-1))
        out.partition_information=dict(kind=kind,critic_horizon=horizon,
            critic='Horizon-limited minimum mortality in each fitted latent component; not the actual true-U oracle',
            groups=['nonterminal_low','nonterminal_middle','nonterminal_high','death','discharge'],
            nonterminal_group_sizes=sizes,critic_widths=widths,
            equal_size_ordering_with_observed_state_index_tiebreak=True,random_partition_seed=1599107,
            true_simulator_access=False,component_specific_partition=True,shared_head_coefficients=True)
        return out

    @classmethod
    def from_fitted(cls,source,kind):
        return cls.from_event_base(EventTiltWorld.from_fitted(source,'shared_features'),kind)

    def probabilities(self,theta=None):
        theta=self.theta if theta is None else theta
        eta=np.zeros((len(theta),len(self.features),self.categories))
        eta[:,:,1:]=np.einsum('gf,ufc->ugc',self.features,theta)
        delta=eta-logsumexp(self.log_h0+eta,axis=2,keepdims=True)
        return np.exp(self.log_h0+delta),delta

    def prepare_data(self,data):
        n=len(data['initial_s']);g=data['s']*self.actions+data['a']
        base=safe_log(self.prior)[None]+safe_log(self.initial[:,data['initial_s']].T)
        step=safe_log(self.behavior[:,data['s'],data['a']].T)
        for u in range(self.k):
            p=np.zeros(len(g))
            for a in range(self.actions):
                ix=data['a']==a
                p[ix]=np.asarray(self.base_kernels[u][a][data['s'][ix],data['ns'][ix]]).ravel()
            step[:,u]+=safe_log(p)
            base[:,u]+=np.bincount(data['episode'],weights=step[:,u],minlength=n)
        assert np.all(np.isfinite(logsumexp(base,axis=1)))
        return dict(n=n,base=base,g=g,y=self.category[:,data['ns']],episode=data['episode'])

    def posterior_prepared(self,data,theta=None):
        _,delta=self.probabilities(theta);component=data['base'].copy()
        for u in range(self.k):
            correction=delta[u,data['g'],data['y'][u]]
            component[:,u]+=np.bincount(data['episode'],weights=correction,minlength=data['n'])
        score=logsumexp(component,axis=1);assert np.all(np.isfinite(score))
        return np.exp(component-score[:,None]),score

    def counts(self,data,responsibility):
        groups=len(self.features);classes=self.categories
        return np.stack([np.bincount(data['g']*classes+data['y'][u],
            weights=responsibility[data['episode'],u],minlength=groups*classes).reshape(groups,classes) for u in range(self.k)])

    def make_kernels(self,threshold=None):
        threshold=getattr(self,'planning_threshold',0.) if threshold is None else threshold
        assert threshold>=0
        _,delta=self.probabilities();self.kernels=[];maximum_removed_mass=0.
        for u,row in enumerate(self.base_kernels):
            kernels=[]
            for a,base in enumerate(row):
                p=base.copy();rr=np.repeat(np.arange(self.states),np.diff(p.indptr))
                p.data*=np.exp(delta[u,rr*self.actions+a,self.category[u,p.indices]])
                assert np.max(abs(np.asarray(p.sum(1)).ravel()-1))<1e-10
                if threshold:
                    p.data[p.data<threshold]=0;p.eliminate_zeros();retained=np.asarray(p.sum(1)).ravel()
                    assert np.min(retained)>0
                    maximum_removed_mass=max(maximum_removed_mass,float(np.max(1-retained)))
                    p=sparse.diags(1/retained).dot(p).tocsr()
                kernels.append(p)
            self.kernels.append(kernels)
        self.planning_approximation=dict(threshold=float(threshold),maximum_row_TV=maximum_removed_mass,
            H20_fixed_policy_mortality_error_bound=min(1.,20*maximum_removed_mass),
            definition='For a frozen observed-memory controller; not optimized-policy stability')


def choose_and_refit(training_source,full_source,train,validation,full_data,kind):
    world=RiskPartitionWorld.from_fitted(training_source,kind)
    tr=world.prepare_data(train);va=world.prepare_data(validation)
    baseline=float(world.posterior_prepared(va)[1].mean());best=baseline;selected=None;candidates=[]
    for ridge in RIDGES:
        world.theta[:]=0;detail=world.fit(tr,ridge,steps=8,validation=va)
        detail['validation_gain']=detail['selected_score']-baseline;candidates.append(detail)
        if detail['selected_score']>best+1e-8:best=detail['selected_score'];selected=ridge
    final=RiskPartitionWorld.from_fitted(full_source,kind);refit=None
    if selected is not None:refit=final.fit(final.prepare_data(full_data),selected,steps=16)
    return final,dict(kind=kind,selected_ridge=selected,zero_head_selected=selected is None,
        baseline_validation_ll=baseline,selected_validation_ll=best,candidates=candidates,
        full_data_refit=refit,full_training_ll=float(final.posterior(full_data)[1].mean()),
        feature_names=final.feature_names,coefficient_count=final.theta.size,
        training_partition=world.partition_information,final_partition=final.partition_information,
        zero_head_in_selection=True,initial_logger_and_base_transition_fixed=True,
        likelihood_uses_unpruned_positive_base=True,planning_truncation_audited_separately=True,
        critic_is_fitted_model_quantity_not_true_U_target=True,causal_identification_claim=False)
