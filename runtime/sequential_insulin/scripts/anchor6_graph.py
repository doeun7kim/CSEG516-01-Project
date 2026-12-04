"""Sparse-parent latent transitions, inspired by BECAUSE's structure modeling.

This is an adaptation, not BECAUSE's bilinear causal identification algorithm.
Only observed train/validation histories and fitted responsibilities are used.
"""
import os
import copy
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from sepsis_core import S,A,FEATURES,TERMINAL
from uc_latent import CARDS


def action_code(mask):
    out=np.zeros(A,dtype=int);card=1
    for j in range(3):
        if mask&(1<<j):out=out*2+((np.arange(A)>>j)&1);card*=2
    return out,card


class GraphWorld:
    def __init__(self,source):
        self.k=2;self.blocks=getattr(source,'blocks',[(j,) for j in range(7)])
        self.cards=[int(np.prod([CARDS[j] for j in b])) for b in self.blocks]
        self.codes=np.stack([np.ravel_multi_index(FEATURES[:,b].T,tuple(CARDS[j] for j in b)) for b in self.blocks],1)
        self.prior=source.prior.copy();self.initial=source.initial.copy();self.behavior=source.behavior.copy()
        self.specs=[];self.tables=[];self.trace=[]

    def groups(self,j,parents,mask):
        state=self.codes[:,j].copy();card=self.cards[j]
        for feature in parents:state=state*CARDS[feature]+FEATURES[:,feature];card*=CARDS[feature]
        ac,na=action_code(mask)
        groups=state[:,None]*na+ac[None]
        parent=self.codes[:,j,None]*na+ac[None]
        parmap=np.zeros(card*na,dtype=int);parmap[groups.ravel()]=parent.ravel()
        return groups,card*na,parent,self.cards[j]*na,parmap

    def candidates(self,j,parents,mask,train,val,wtrain,wval,pools):
        groups,ng,parent,np_,mapping=self.groups(j,parents,mask);card=self.cards[j]
        g=groups[train['s'],train['a']];dest=self.codes[train['ns'],j]
        pg=parent[train['s'],train['a']]
        cc=np.stack([np.bincount(g*card+dest,weights=wtrain[:,u],minlength=ng*card).reshape(ng,card) for u in range(2)])
        base=np.bincount(g*card+dest,minlength=ng*card).reshape(ng,card)
        par=np.bincount(pg*card+dest,minlength=np_*card).reshape(np_,card)
        par=(par+1e-3)/(par.sum(1,keepdims=True)+card*1e-3)
        prior=(base+5*par[mapping])/(base.sum(1,keepdims=True)+5)
        vg=groups[val['s'],val['a']];vd=self.codes[val['ns'],j]
        best=None
        for alpha in pools:
            table=(cc+alpha*prior)/(cc.sum(-1,keepdims=True)+alpha)
            ll=np.log(np.maximum(table[:,vg,vd].T,1e-300))
            score=float((wval*ll).sum()/len(vg))
            candidate=(score,dict(parents=list(parents),action_mask=int(mask),pool=float(alpha),groups=int(ng)),table)
            if best is None or score>best[0]+1e-12:best=candidate
        return best

    def select(self,source,train,val,extra=True):
        wtr=source.posterior(train)[0][train['episode']];wva=source.posterior(val)[0][val['episode']]
        for j,block in enumerate(self.blocks):
            best=None;tx=[f for f in range(4,7) if f not in block]
            for subset in range(1<<len(tx)):
                parents=tuple(f for bit,f in enumerate(tx) if subset&(1<<bit))
                for amask in range(8):
                    candidate=self.candidates(j,parents,amask,train,val,wtr,wva,[.1,.5,2.,5.,20.,100.])
                    if best is None or candidate[0]>best[0]+1e-12:best=candidate
            if extra:
                current=best
                for feature in range(4):
                    if feature in block:continue
                    parents=tuple(current[1]['parents'])+(feature,)
                    candidate=self.candidates(j,parents,current[1]['action_mask'],train,val,wtr,wva,[.5,2.,5.,20.,100.])
                    if candidate[0]>best[0]+1e-12:best=candidate
            self.specs.append(best[1]);self.tables.append(best[2])
        self.val_mean=float(self.posterior(val)[1].mean())
        return self

    def posterior(self,data):
        n=len(data['initial_s'])
        logs=np.log(self.prior)[None]+np.log(np.maximum(self.initial[:,data['initial_s']].T,1e-300))
        ll=np.log(np.maximum(self.behavior[:,data['s'],data['a']].T,1e-300))
        for j,(spec,table) in enumerate(zip(self.specs,self.tables)):
            groups=self.groups(j,spec['parents'],spec['action_mask'])[0]
            ll+=np.log(np.maximum(table[:,groups[data['s'],data['a']],self.codes[data['ns'],j]].T,1e-300))
        for u in range(2):logs[:,u]+=np.bincount(data['episode'],weights=ll[:,u],minlength=n)
        score=logsumexp(logs,axis=1)
        return np.exp(logs-score[:,None]),score

    def refine(self,train,val,steps=15):
        saved=copy.deepcopy((self.prior,self.initial,self.behavior,self.tables));best=self.val_mean
        for step in range(steps):
            resp,ll=self.posterior(train);wtr=resp[train['episode']]
            self.prior=(resp.sum(0)+.1)/(len(resp)+.2)
            group=train['s']*A+train['a'];bc=np.bincount(group,minlength=S*A).reshape(S,A)
            pb=(bc+.1)/(bc.sum(1,keepdims=True)+.1*A)
            base=np.bincount(train['initial_s'],minlength=S).astype(float)+.01;base[TERMINAL]=0;base/=base.sum()
            for u in range(2):
                init=np.bincount(train['initial_s'],weights=resp[:,u],minlength=S)+5*base
                self.initial[u]=init/init.sum()
                count=np.bincount(group,weights=wtr[:,u],minlength=S*A).reshape(S,A)
                self.behavior[u]=(count+5*pb)/(count.sum(1,keepdims=True)+5)
            wva=self.posterior(val)[0][val['episode']]
            for j,spec in enumerate(self.specs):
                self.tables[j]=self.candidates(j,spec['parents'],spec['action_mask'],train,val,wtr,wva,[spec['pool']])[2]
            score=float(self.posterior(val)[1].mean());self.trace.append(dict(step=step,val_ll=score))
            if score>best+1e-6:best=score;saved=copy.deepcopy((self.prior,self.initial,self.behavior,self.tables))
        self.prior,self.initial,self.behavior,self.tables=saved;self.val_mean=best
        return self

    def make_kernels(self):
        self.kernels=[];ss=np.repeat(np.arange(S),A);aa=np.tile(np.arange(A),S)
        for u in range(2):
            matrix=np.ones((S*A,S))
            for j,(spec,table) in enumerate(zip(self.specs,self.tables)):
                groups=self.groups(j,spec['parents'],spec['action_mask'])[0]
                matrix*=table[u,groups[ss,aa]][:,self.codes[:,j]]
            assert np.max(abs(matrix.sum(1)-1))<1e-8
            matrix[matrix<1e-10]=0;matrix/=matrix.sum(1,keepdims=True)
            matrix=sparse.csr_matrix(matrix)
            self.kernels.append([matrix[np.arange(S)*A+a].tocsr() for a in range(A)])
