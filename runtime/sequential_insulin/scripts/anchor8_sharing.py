"""Observed-likelihood selection of latent parent sharing in sparse worlds.

All inputs are observed trajectories and an observed-data fitted GraphWorld.
pool=-1 denotes an exactly shared transition table, never a negative prior.
This is predictive regularization, not identification of a causal graph.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import copy
import numpy as np
from scipy.special import logsumexp
from anchor7_initial_model import SparseInitialWorld


class LatentSharingWorld(SparseInitialWorld):
    @classmethod
    def from_graph(cls,source,logger_weight=1.):
        out=cls.__new__(cls);out.__dict__=copy.deepcopy(source.__dict__)
        if hasattr(out,'kernels'):del out.kernels
        out.logger_weight=float(logger_weight);out.logger_trace=[];out.initial_trace=[]
        out.selection_trace=[]
        return out

    def candidates(self,j,parents,mask,train,val,wtrain,wval,pools):
        groups,ng,parent,np_,mapping=self.groups(j,parents,mask);card=self.cards[j]
        g=groups[train['s'],train['a']];dest=self.codes[train['ns'],j]
        pg=parent[train['s'],train['a']]
        cc=np.stack([np.bincount(g*card+dest,weights=wtrain[:,u],minlength=ng*card).reshape(ng,card) for u in range(2)])
        base=np.bincount(g*card+dest,minlength=ng*card).reshape(ng,card)
        par=np.bincount(pg*card+dest,minlength=np_*card).reshape(np_,card)
        par=(par+1e-3)/(par.sum(1,keepdims=True)+card*1e-3)
        prior=(base+5*par[mapping])/(base.sum(1,keepdims=True)+5)
        vg=groups[val['s'],val['a']];vd=self.codes[val['ns'],j];best=None
        for alpha in pools:
            assert alpha==-1 or alpha>0
            table=np.repeat(prior[None],2,axis=0) if alpha==-1 else (cc+alpha*prior)/(cc.sum(-1,keepdims=True)+alpha)
            assert np.all(np.isfinite(table)) and np.min(table)>0
            assert np.max(abs(table.sum(-1)-1))<1e-12
            ll=np.log(table[:,vg,vd].T);score=float((wval*ll).sum()/len(vg))
            candidate=(score,dict(parents=list(parents),action_mask=int(mask),pool=float(alpha),groups=int(ng)),table)
            if best is None or score>best[0]+1e-12:best=candidate
        return best

    def block_logs(self,data,j,table):
        spec=self.specs[j];groups=self.groups(j,spec['parents'],spec['action_mask'])[0]
        log=np.log(np.maximum(table[:,groups[data['s'],data['a']],self.codes[data['ns'],j]].T,1e-300))
        return np.stack([np.bincount(data['episode'],weights=log[:,u],minlength=len(data['initial_s'])) for u in range(2)],1)

    def component_logs(self,data):
        logs=np.log(self.prior)[None]+np.log(np.maximum(self.initial[:,data['initial_s']].T,1e-300))
        behavior=np.log(np.maximum(self.behavior[:,data['s'],data['a']].T,1e-300))
        logs+=np.stack([np.bincount(data['episode'],weights=behavior[:,u],minlength=len(data['initial_s'])) for u in range(2)],1)
        for j,table in enumerate(self.tables):logs+=self.block_logs(data,j,table)
        return logs

    def select_sharing(self,train,val,kind='wide_pool',passes=2):
        assert kind in ['fixed_control','wide_pool','edge_select']
        if kind=='fixed_control':return self
        for step in range(passes):
            component=self.component_logs(val)
            for j,spec in enumerate(self.specs):
                soft=self.posterior(train)[0][train['episode']]
                val_soft=self.posterior(val)[0][val['episode']]
                old=self.block_logs(val,j,self.tables[j]);remainder=component-old
                score=float(logsumexp(component,axis=1).mean())
                before=score;chosen_table=self.tables[j];chosen_spec=copy.deepcopy(spec)
                pool_options=[spec['pool'],-1.]
                if kind=='wide_pool':pool_options += [.1,.5,2.,5.,20.,100.,1000.,10000.,100000.]
                details=[]
                for alpha in dict.fromkeys(pool_options):
                    _,candidate_spec,table=self.candidates(j,spec['parents'],spec['action_mask'],train,val,soft,val_soft,[alpha])
                    candidate_component=remainder+self.block_logs(val,j,table)
                    candidate_score=float(logsumexp(candidate_component,axis=1).mean())
                    details.append(dict(pool=alpha,observed_validation_ll=candidate_score))
                    if candidate_score>score+1e-8:
                        score=candidate_score;chosen_table=table;chosen_spec=candidate_spec
                self.tables[j]=chosen_table;self.specs[j]=chosen_spec
                component=remainder+self.block_logs(val,j,chosen_table)
                checked=float(self.posterior(val)[1].mean());assert abs(checked-score)<1e-9
                assert score>=before-1e-9
                self.selection_trace.append(dict(pass_index=step,block=j,features=list(self.blocks[j]),
                    old_pool=spec['pool'],selected_pool=chosen_spec['pool'],before=before,after=score,candidates=details))
        self.val_mean=float(self.posterior(val)[1].mean())
        return self


def fit_sharing(source,data,kind):
    from uc_latent import split_episodes
    train=split_episodes(data,0,16000);val=split_episodes(data,16000,20000)
    world=LatentSharingWorld.from_graph(source)
    world.val_mean=float(world.posterior(val)[1].mean())
    world.select_sharing(train,val,kind=kind,passes=2)
    world.refine(train,val,steps=15)
    selection_ll=float(world.posterior(val)[1].mean())
    world.val_mean=float(world.posterior(data)[1].mean());world.refine(data,data,steps=30)
    return world,dict(kind=kind,selected_validation_ll=selection_ll,
                      original_specs=source.specs,new_specs=world.specs,selection=world.selection_trace)
