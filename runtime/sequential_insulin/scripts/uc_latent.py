"""Finite-state persistent latent-world learners, no simulator access.

Mixture likelihood follows Kausik's public mcmix implementation, with log-sum-exp,
soft mixture weights, variable-length episodes and held-out early stopping.
Factorized dynamics and row pooling are explicit engineering extensions.
"""
import os
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from scipy.optimize import linprog
from sepsis_core import S, A, C, FEATURES, REWARD, TERMINAL, EmpiricalModel

CARDS = (3, 3, 2, 5, 2, 2, 2)

def split_episodes(data, lo, hi):
    mask = (data['episode'] >= lo) & (data['episode'] < hi)
    out = {k: v[mask].copy() for k, v in data.items() if not k.startswith('initial_')}
    out['episode'] -= lo
    out['initial_s'] = data['initial_s'][lo:hi].copy()
    out['initial_ctx'] = data['initial_ctx'][lo:hi].copy()
    return out

def feature_groups(s, a, j, architecture):
    if architecture == 'full':
        return s*A+a, S*A
    if architecture == 'local':
        return FEATURES[s, j]*A+a, CARDS[j]*A
    tx = FEATURES[s, 4]*4+FEATURES[s, 5]*2+FEATURES[s, 6]
    return (FEATURES[s,j]*8+tx)*A+a, CARDS[j]*8*A

class LatentWorld:
    def __init__(self, k=2, architecture='factor', pooling=5., seed=0, use_actions=True):
        self.k, self.architecture, self.pooling, self.seed = k, architecture, pooling, seed
        self.use_actions=use_actions
        self.trace = []

    def _mstep(self, data, resp):
        n = len(data['initial_s'])
        self.prior = (resp.sum(0)+.1)/(n+.1*self.k)
        init_base = np.bincount(data['initial_s'], minlength=S).astype(float)+.01
        init_base[TERMINAL] = 0
        init_base /= init_base.sum()
        self.initial = np.zeros((self.k, S))
        self.behavior = np.zeros((self.k, S, A))
        group = data['s']*A+data['a']
        base_count = np.bincount(group, minlength=S*A).reshape(S,A)
        base_b = (base_count+.1)/(base_count.sum(1,keepdims=True)+.1*A)
        w = resp[data['episode']]
        for u in range(self.k):
            init = np.bincount(data['initial_s'], weights=resp[:,u], minlength=S)+5*init_base
            self.initial[u] = init/init.sum()
            b = np.bincount(group, weights=w[:,u], minlength=S*A).reshape(S,A)
            self.behavior[u] = (b+5*base_b)/(b.sum(1,keepdims=True)+5)
        self.tables=[]
        if self.architecture == 'empirical':
            counts = sparse.coo_matrix((np.ones(len(group)), (group, data['ns'])), shape=(S*A,S)).tocsr()
            rowsum = np.asarray(counts.sum(1)).ravel()
            base = sparse.diags(1/np.maximum(rowsum,1))@counts
            # Observational fallback only. Unknown rows receive a self-loop.
            unknown = rowsum == 0
            base = base + sparse.coo_matrix((np.ones(unknown.sum()), (np.flatnonzero(unknown),np.flatnonzero(unknown)//A)),shape=base.shape).tocsr()
            for u in range(self.k):
                cc = sparse.coo_matrix((w[:,u],(group,data['ns'])),shape=(S*A,S)).tocsr()
                nn=np.asarray(cc.sum(1)).ravel()
                self.tables.append((sparse.diags(1/(nn+self.pooling))@(cc+self.pooling*base)).tocsr())
        else:
            for j, card in enumerate(CARDS):
                gg, ng = feature_groups(data['s'], data['a'], j, self.architecture)
                dest=FEATURES[data['ns'],j]
                base=np.bincount(gg*card+dest,minlength=ng*card).reshape(ng,card).astype(float)
                # Parent conditional uses only current component and action.
                pg, pn=feature_groups(data['s'],data['a'],j,'local')
                parent=np.bincount(pg*card+dest,minlength=pn*card).reshape(pn,card).astype(float)
                # Symmetric smoothing keeps held-out log likelihood finite.
                parent=(parent+1e-3)/(parent.sum(1,keepdims=True)+card*1e-3)
                all_s=np.repeat(np.arange(S),A); all_a=np.tile(np.arange(A),S)
                all_g,_=feature_groups(all_s,all_a,j,self.architecture)
                par_g,_=feature_groups(all_s,all_a,j,'local')
                par_map=np.zeros(ng,dtype=int); par_map[all_g]=par_g
                pooled=(base+5*parent[par_map])/(base.sum(1,keepdims=True)+5)
                table=[]
                for u in range(self.k):
                    cc=np.bincount(gg*card+dest,weights=w[:,u],minlength=ng*card).reshape(ng,card)
                    table.append((cc+self.pooling*pooled)/(cc.sum(1,keepdims=True)+self.pooling))
                self.tables.append(np.stack(table))

    def posterior(self, data):
        n=len(data['initial_s']); group=data['s']*A+data['a']
        logs=np.log(self.prior)[None,:]+np.log(np.maximum(self.initial[:,data['initial_s']].T,1e-300))
        for u in range(self.k):
            lt=np.log(np.maximum(self.behavior[u,data['s'],data['a']],1e-300)) if self.use_actions else np.zeros(len(group))
            if self.architecture=='empirical':
                pp=np.asarray(self.tables[u][group,data['ns']]).ravel()
                lt+=np.log(np.maximum(pp,1e-12))
            else:
                for j in range(7):
                    gg,_=feature_groups(data['s'],data['a'],j,self.architecture)
                    lt+=np.log(np.maximum(self.tables[j][u,gg,FEATURES[data['ns'],j]],1e-300))
            logs[:,u]+=np.bincount(data['episode'],weights=lt,minlength=n)
        ll=logsumexp(logs,axis=1)
        return np.exp(logs-ll[:,None]), ll

    def fit(self, train, val, max_iter=50, patience=7):
        import copy
        rng=np.random.default_rng(self.seed)
        resp=rng.dirichlet(np.ones(self.k)*.5, len(train['initial_s']))
        best=-np.inf; stale=0; saved=None
        for step in range(max_iter):
            self._mstep(train,resp)
            resp,trll=self.posterior(train)
            _,valll=self.posterior(val)
            score=valll.mean()
            self.trace.append({'step':step,'train_ll':float(trll.mean()),'val_ll':float(score)})
            if score>best+1e-5:
                best=score; stale=0
                saved=copy.deepcopy((self.prior,self.initial,self.behavior,self.tables))
            else: stale+=1
            if stale>=patience and step>=10: break
        self.prior,self.initial,self.behavior,self.tables=saved
        self.val_ll=self.posterior(val)[1]
        self.val_mean=float(self.val_ll.mean())
        self.make_kernels()
        return self

    def make_kernels(self):
        self.kernels=[]
        all_s=np.repeat(np.arange(S),A);all_a=np.tile(np.arange(A),S)
        for u in range(self.k):
            if self.architecture=='empirical':
                mat=self.tables[u]
            else:
                mat=np.ones((S*A,S),dtype=float)
                for j in range(7):
                    gg,_=feature_groups(all_s,all_a,j,self.architecture)
                    mat*=self.tables[j][u,gg][:,FEATURES[:,j]]
                assert np.max(np.abs(mat.sum(1)-1))<1e-8
                mat[mat<1e-10]=0
                mat/=mat.sum(1,keepdims=True)
                mat=sparse.csr_matrix(mat)
            self.kernels.append([mat[np.arange(S)*A+a].tocsr() for a in range(A)])
        assert abs(self.prior.sum()-1)<1e-10
        assert np.allclose(self.initial.sum(1),1)

    def values(self, policy, return_q=False):
        # policy H,S,A; component stays fixed throughout the episode.
        h=len(policy);value=np.zeros((self.k,S)); qs=[]
        for t in range(h-1,-1,-1):
            q=np.stack([np.stack([p.dot(REWARD+value[u]) for p in self.kernels[u]],axis=-1) for u in range(self.k)])
            q[:,TERMINAL]=0
            value=(q*policy[t][None,:,:]).sum(-1)
            if return_q:qs.append(q)
        out=float(np.einsum('u,us,us->',self.prior,self.initial,value))
        return (out,np.stack(qs[::-1])) if return_q else out

    def occupancy(self, policy):
        d=self.prior[:,None]*self.initial
        result=[]
        for pi in policy:
            result.append(d)
            nxt=np.zeros_like(d)
            for u in range(self.k):
                for a in range(A):
                    nxt[u]+=self.kernels[u][a].T.dot(d[u]*pi[:,a])
            nxt[:,TERMINAL]=0
            d=nxt
        return np.stack(result)

def optimize_mean_worlds(worlds, initial_policy, sweeps=3):
    """Backward policy-coordinate optimization; exact monotonic mean-world objective.

    Occupancy at t only depends on earlier policies, so backward updates using
    initial occupancies and newly updated future values are valid coordinates.
    """
    pi=initial_policy.copy(); hist=[]
    for sweep in range(sweeps):
        ds=[w.occupancy(pi) for w in worlds]
        vs=[np.zeros((w.k,S)) for w in worlds]
        old=np.mean([w.values(pi) for w in worlds])
        for t in range(len(pi)-1,-1,-1):
            scores=np.zeros((S,A));totalmass=np.zeros(S); qlist=[]
            for wi,w in enumerate(worlds):
                q=np.stack([np.stack([p.dot(REWARD+vs[wi][u]) for p in w.kernels[u]],axis=-1) for u in range(w.k)])
                q[:,TERMINAL]=0;qlist.append(q)
                scores+=(ds[wi][t,:,:,None]*q).sum(0)
                totalmass+=ds[wi][t].sum(0)
            chosen=(scores+1e-15*pi[t]).argmax(1)
            new=np.eye(A)[chosen]
            new[totalmass<1e-18]=pi[t,totalmass<1e-18]
            pi[t]=new
            for wi in range(len(worlds)):
                vs[wi]=(qlist[wi]*pi[t][None,:,:]).sum(-1)
        new=np.mean([w.values(pi) for w in worlds]);hist.append((float(old),float(new)))
        assert new>=old-1e-9, (old,new)
    return pi,hist

def causal_bound_policy(empirical, horizon, terminal_floor=True):
    """Finite-horizon tabular causal Bellman lower-bound specialization.

    Uses observed e(a|s), known total terminal-return floor -1, and no hidden
    teacher propensities. NOT the official Atari neural implementation.
    """
    value=np.zeros((1,S));pi=np.zeros((horizon,S,A))
    for t in range(horizon-1,-1,-1):
        q=empirical.backup(value)[0]
        floor=-1. if terminal_floor else -1.+min(0.,value.min())
        q=empirical.pb[0]*q+(1-empirical.pb[0])*floor
        q[TERMINAL]=0
        aa=q.argmax(1);value=q[np.arange(S),aa][None,:];pi[t]=np.eye(A)[aa]
    return pi

def collapse_latent(world):
    """Ablation: reset latent component at every step, retaining the same fit."""
    import copy
    out=copy.copy(world);out.k=1
    out.kernels=[[sum(world.prior[u]*world.kernels[u][a] for u in range(world.k)) for a in range(A)]]
    out.initial=(world.prior[:,None]*world.initial).sum(0,keepdims=True)
    out.prior=np.ones(1)
    return out

def cql_solve(target, pb, coefficient):
    """Exact tabular convex CQL regression, averaged conditional squared error.

    sum_a pb[a]*(q[a]-target[a])^2 + alpha*(logsumexp(q)-pb@q).
    Newton iterations with a per-state Armijo line search avoid optimizer artifacts.
    """
    if coefficient==0:return target.copy()
    q=target.copy(); eye=np.eye(A)[None,:,:]
    def loss(x):
        return (pb*(x-target)**2).sum(1)+coefficient*(logsumexp(x,axis=1)-(pb*x).sum(1))
    for it in range(35):
        soft=np.exp(q-logsumexp(q,axis=1)[:,None])
        grad=2*pb*(q-target)+coefficient*(soft-pb)
        if np.max(abs(grad))<1e-9:break
        hess=2*pb[:,:,None]*eye+coefficient*(soft[:,:,None]*eye-soft[:,:,None]*soft[:,None,:])
        delta=np.linalg.solve(hess,grad[:,:,None])[:,:,0]
        old=loss(q);slope=(grad*delta).sum(1);step=np.ones(len(q))
        for ls in range(25):
            proposal=q-step[:,None]*delta
            bad=loss(proposal)>old-1e-4*step*slope+1e-14
            if not bad.any():break
            step[bad]*=.5
        q=proposal
    assert np.max(abs(grad))<1e-6, float(np.max(abs(grad)))
    return q

def penalized_cql_policy(empirical, horizon, coefficient, penalty=None):
    v=np.zeros((1,S));pi=np.zeros((horizon,S,A))
    for t in range(horizon-1,-1,-1):
        target=empirical.backup(v)[0]
        if penalty is not None:target=target-penalty[t]
        q=cql_solve(target,empirical.pb[0],coefficient);q[TERMINAL]=0
        aa=(q+1e-12*np.log(empirical.pb[0])).argmax(1)
        v=q[np.arange(S),aa][None,:];pi[t]=np.eye(A)[aa]
    return pi

def delphic_policy(empirical, worlds, horizon, coefficient, centered=False):
    """Algorithm-2 Bellman penalty, finite-state world-model specialization.

    Uses Appendix-C alternative prior-averaged Q under the fixed BC reference.
    Models are EM mixtures, not the paper's variational neural models. Finite
    world variation includes estimation error; no uncertainty decomposition claim.
    """
    bc=empirical.bc(horizon)[:,0]
    worldq=[]
    for w in worlds:
        _,q=w.values(bc,True)
        qq=np.einsum('u,tusa->tsa',w.prior,q)
        if centered:
            qq=qq-(qq*bc).sum(-1,keepdims=True)
        worldq.append(qq)
    penalty=np.var(worldq,axis=0)
    v=np.zeros((1,S));pi=np.zeros((horizon,S,A))
    for t in range(horizon-1,-1,-1):
        q=empirical.backup(v)[0]-coefficient*penalty[t]
        q[TERMINAL]=0
        aa=(q+1e-12*np.log(empirical.pb[0])).argmax(1)
        v=q[np.arange(S),aa][None,:];pi[t]=np.eye(A)[aa]
    return pi,penalty

def robust_mixture(values, reference=None):
    """LP over an episode-level mixture of complete policies (not per-step mix)."""
    matrix=np.asarray(values)
    if reference is not None: matrix=matrix-matrix[:,reference,None]
    m,j=matrix.shape
    obj=np.r_[np.zeros(j),-1.]
    lhs=np.c_[-matrix,np.ones(m)]
    eq=np.r_[np.ones(j),0.][None,:]
    fit=linprog(obj,A_ub=lhs,b_ub=np.zeros(m),A_eq=eq,b_eq=[1.],bounds=[(0,1)]*j+[(None,None)],method='highs')
    if not fit.success:raise RuntimeError(fit.message)
    weights=np.maximum(fit.x[:j],0);weights/=weights.sum()
    score=float(np.min(matrix@weights))
    assert abs(score-fit.x[-1])<1e-7
    if reference is not None:assert score>=-1e-7
    return weights,score
