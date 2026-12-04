"""Data-selected small joint transition blocks; alternative to independence."""
import os
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from sepsis_core import S,A,FEATURES,TERMINAL
from uc_latent import LatentWorld,CARDS

def observed_summary_initializations(data):
    """All observed feature means / action frequencies; no designated UC proxy."""
    from sklearn.cluster import KMeans
    n=len(data['initial_s']);counts=np.bincount(data['episode'],minlength=n)
    summaries=np.column_stack([np.bincount(data['episode'],weights=FEATURES[data['s'],j],minlength=n)/counts for j in range(7)]+[np.bincount(data['episode'],weights=(data['a']==a),minlength=n)/counts for a in range(A)])
    starts=[]
    for j in range(summaries.shape[1]):
        if summaries[:,j].std()<1e-8:continue
        lab=KMeans(n_clusters=2,n_init=5,random_state=910+j).fit_predict(summaries[:,j,None])
        if len(np.unique(lab))<2:continue
        starts.append((f'observed_summary_{j}',.9*np.eye(2)[lab]+.05))
    return starts

def fit_initialized(world,train,val,resp,max_iter=100):
    """EM burn-in avoids stopping before symmetry breaks; held-out selection."""
    import copy
    best=-np.inf;saved=None;stale=0;world.trace=[]
    for step in range(max_iter):
        world._mstep(train,resp);resp,ll=world.posterior(train);_,vl=world.posterior(val);score=float(vl.mean())
        world.trace.append({'step':step,'train_ll':float(ll.mean()),'val_ll':score})
        if score>best+1e-5:best=score;stale=0;saved=copy.deepcopy((world.prior,world.initial,world.behavior,world.tables))
        else:stale+=1
        if step>=30 and stale>=10:break
    world.prior,world.initial,world.behavior,world.tables=saved;world.val_ll=world.posterior(val)[1];world.val_mean=float(world.val_ll.mean());world.make_kernels();return world

class BlockWorld(LatentWorld):
    def __init__(self,pair=(0,1),k=2,pooling=5.,seed=0):
        super().__init__(k,'block',pooling,seed)
        self.pair=tuple(pair);self.blocks=[self.pair]+[(j,) for j in range(7) if j not in pair]
        self.cards=[int(np.prod([CARDS[j] for j in block])) for block in self.blocks]
        self.codes=np.stack([np.ravel_multi_index(FEATURES[:,block].T,tuple(CARDS[j] for j in block)) for block in self.blocks],axis=1)
        self.tx=FEATURES[:,4]*4+FEATURES[:,5]*2+FEATURES[:,6]
    def _mstep(self,data,resp):
        n=len(data['initial_s']);self.prior=(resp.sum(0)+.1)/(n+.1*self.k)
        base=np.bincount(data['initial_s'],minlength=S).astype(float)+.01;base[TERMINAL]=0;base/=base.sum()
        self.initial=np.zeros((self.k,S));self.behavior=np.zeros((self.k,S,A));group=data['s']*A+data['a']
        bc=np.bincount(group,minlength=S*A).reshape(S,A);pb=(bc+.1)/(bc.sum(1,keepdims=True)+.1*A)
        w=resp[data['episode']]
        for u in range(self.k):
            init=np.bincount(data['initial_s'],weights=resp[:,u],minlength=S)+5*base;self.initial[u]=init/init.sum()
            count=np.bincount(group,weights=w[:,u],minlength=S*A).reshape(S,A);self.behavior[u]=(count+5*pb)/(count.sum(1,keepdims=True)+5)
        self.tables=[]
        for j,card in enumerate(self.cards):
            current=self.codes[data['s'],j];dest=self.codes[data['ns'],j]
            gg=(current*8+self.tx[data['s']])*A+data['a'];ng=card*8*A;pg=current*A+data['a']
            base=np.bincount(gg*card+dest,minlength=ng*card).reshape(ng,card).astype(float)
            parent=np.bincount(pg*card+dest,minlength=card*A*card).reshape(card*A,card).astype(float)
            parent=(parent+1e-3)/(parent.sum(1,keepdims=True)+card*1e-3)
            groups=np.arange(ng);par_map=(groups//(8*A))*A+groups%A
            pooled=(base+5*parent[par_map])/(base.sum(1,keepdims=True)+5)
            tables=[]
            for u in range(self.k):
                cc=np.bincount(gg*card+dest,weights=w[:,u],minlength=ng*card).reshape(ng,card)
                tables.append((cc+self.pooling*pooled)/(cc.sum(1,keepdims=True)+self.pooling))
            self.tables.append(np.stack(tables))
    def posterior(self,data):
        n=len(data['initial_s']);logs=np.log(self.prior)[None,:]+np.log(np.maximum(self.initial[:,data['initial_s']].T,1e-300))
        for u in range(self.k):
            ll=np.log(np.maximum(self.behavior[u,data['s'],data['a']],1e-300))
            for j in range(len(self.blocks)):
                gg=(self.codes[data['s'],j]*8+self.tx[data['s']])*A+data['a']
                ll+=np.log(np.maximum(self.tables[j][u,gg,self.codes[data['ns'],j]],1e-300))
            logs[:,u]+=np.bincount(data['episode'],weights=ll,minlength=n)
        score=logsumexp(logs,axis=1);return np.exp(logs-score[:,None]),score
    def make_kernels(self):
        self.kernels=[];ss=np.repeat(np.arange(S),A);aa=np.tile(np.arange(A),S)
        for u in range(self.k):
            mat=np.ones((S*A,S))
            for j in range(len(self.blocks)):
                gg=(self.codes[ss,j]*8+self.tx[ss])*A+aa
                mat*=self.tables[j][u,gg][:,self.codes[:,j]]
            assert np.max(np.abs(mat.sum(1)-1))<1e-8
            mat[mat<1e-10]=0;mat/=mat.sum(1,keepdims=True);mat=sparse.csr_matrix(mat)
            self.kernels.append([mat[np.arange(S)*A+a].tocsr() for a in range(A)])
