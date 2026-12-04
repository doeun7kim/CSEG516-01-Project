# Project evaluator/learners for the external off-policy Sepsis benchmark.
"""Independent tabular learners and evaluator for the pinned public sepsis kernel.

Learners receive logged observed transitions only. The simulator and exact evaluator
own latent state and true transition probabilities. Not a published-table replica.
"""
import os
import numpy as np
from scipy import sparse

S, A, C = 720, 8, 5
FEATURES = np.array(np.unravel_index(np.arange(S), (3,3,2,5,2,2,2))).T
abnormal = (FEATURES[:,:4] != np.array([1,1,1,2])).sum(axis=1)
REWARD = np.where(abnormal >= 3, -1., np.where((abnormal == 0) & (FEATURES[:,4:].sum(axis=1)==0), 1., 0.))
TERMINAL = REWARD != 0

def categorical(prob, uniforms):
    return np.minimum((uniforms[:,None] > np.cumsum(prob,axis=1)).sum(axis=1), prob.shape[1]-1)

class SepsisEnvironment:
    def __init__(self, path, horizon=20):
        src = np.load(path, allow_pickle=False)
        self.transition = src["tx_mat"]
        assert self.transition.shape == (2,A,S,S)
        assert np.allclose(self.transition.sum(axis=-1),1)
        # The public reward is deterministic given the next observed state.
        support = self.transition > 0
        assert np.allclose(src["r_mat"][support], np.broadcast_to(REWARD, self.transition.shape)[support])
        self.pu = np.array([.8,.2])
        self.initial = src["p_initial_state"].copy()
        self.initial[:,TERMINAL] = 0
        self.initial /= self.initial.sum(axis=1,keepdims=True)
        self.horizon = horizon
        b = src["behavior"]
        if b.shape == (2*S,A):
            b = b.reshape(2,S,A)
        assert b.shape == (2,S,A)
        self.expert_action = b.argmax(axis=-1)
        self.kernels = [[sparse.csr_matrix(self.transition[u,a]) for a in range(A)] for u in range(2)]
        self.marginal = [self.pu[0]*self.kernels[0][a]+self.pu[1]*self.kernels[1][a] for a in range(A)]
        degree = int(np.max(support.sum(axis=-1)))
        self.dest = np.zeros((2,A,S,degree),dtype=np.int16)
        self.cdf = np.ones((2,A,S,degree),dtype=float)
        for u in range(2):
            for a in range(A):
                for s in range(S):
                    ix = np.flatnonzero(support[u,a,s])
                    self.dest[u,a,s,:len(ix)] = ix
                    self.cdf[u,a,s,:len(ix)] = np.cumsum(self.transition[u,a,s,ix])
                    self.cdf[u,a,s,len(ix)-1:] = 1.

    def behavior(self, strength):
        expert = np.eye(A)[self.expert_action]
        conditional = .6*expert + .4/A
        common = np.einsum("u,usa->sa",self.pu,conditional)
        return (1-strength)*common[None,:,:] + strength*conditional

    def generate(self, n, seed, mode, strength):
        rng = np.random.default_rng(seed)
        latent = rng.choice(2,n,p=self.pu)
        s = categorical(self.initial[latent],rng.random(n))
        initial_s = s.copy()
        ctx = FEATURES[s,3].copy()
        active = np.ones(n,dtype=bool)
        behavior = self.behavior(strength)
        records = {k:[] for k in ["s","ctx","a","ns","r","done","episode","t"]}
        for t in range(self.horizon):
            ix = np.flatnonzero(active)
            if not len(ix):
                break
            u = latent[ix] if mode == "persistent" else rng.choice(2,len(ix),p=self.pu)
            ss = s[ix]
            aa = categorical(behavior[u,ss],rng.random(len(ix)))
            kk = (rng.random(len(ix))[:,None] > self.cdf[u,aa,ss]).sum(axis=1)
            ns = self.dest[u,aa,ss,kk]
            rr = REWARD[ns]
            vals = {"s":ss.copy(), "ctx":ctx[ix], "a":aa, "ns":ns, "r":rr,
                    "done":TERMINAL[ns], "episode":ix, "t":np.full(len(ix),t)}
            for k,v in vals.items():
                records[k].append(v)
            s[ix] = ns
            active[ix[TERMINAL[ns]]] = False
        data = {k:np.concatenate(v) for k,v in records.items()}
        data["initial_s"], data["initial_ctx"] = initial_s, ctx
        # No diabetes label or true transition kernel is returned to learners.
        return data

    def evaluate(self, policy, mode):
        """Exact finite-horizon return/death/discharge, with initial glucose history.

        policy: [H, C, S, A], observed information only. No simulation MC error.
        """
        assert policy.shape == (self.horizon,C,S,A)
        assert np.allclose(policy.sum(axis=-1),1) and policy.min() >= 0
        immediate = np.stack([REWARD,(REWARD<0).astype(float),(REWARD>0).astype(float)],axis=-1)
        n_u = 2 if mode == "persistent" else 1
        kernels = self.kernels if mode == "persistent" else [self.marginal]
        value = np.zeros((n_u,S,C,3))
        for t in range(self.horizon-1,-1,-1):
            nxt = np.zeros_like(value)
            for u in range(n_u):
                target = immediate[:,None,:] + value[u]
                for a in range(A):
                    q = kernels[u][a].dot(target.reshape(S,-1)).reshape(S,C,3)
                    nxt[u] += policy[t,:,:,a].T[:,:,None]*q
                nxt[u,TERMINAL] = 0
            value = nxt
        by_u = np.zeros((2,3))
        for u in range(2):
            vv = value[u if mode == "persistent" else 0,np.arange(S),FEATURES[:,3]]
            by_u[u] = np.einsum("s,sk->k",self.initial[u],vv)
        overall = self.pu@by_u
        return {"return":float(overall[0]),"mortality":float(overall[1]),"discharge":float(overall[2]),
                "return_u0":float(by_u[0,0]),"return_u1":float(by_u[1,0])}

    def oracle_and_logger(self, mode, strength):
        """Full-information ceilings and actual latent-aware logger values."""
        behavior = self.behavior(strength)
        values = {}
        for kind in ["oracle", "logger"]:
            value = np.zeros((2,S,3))
            immediate = np.stack([REWARD,(REWARD<0).astype(float),(REWARD>0).astype(float)],axis=-1)
            for t in range(self.horizon):
                new = np.zeros_like(value)
                for u in range(2):
                    continuation = value[u] if mode == "persistent" else np.einsum("u,usk->sk",self.pu,value)
                    q = np.stack([p.dot(immediate+continuation) for p in self.kernels[u]],axis=1)
                    if kind == "oracle":
                        new[u] = q[np.arange(S),q[:,:,0].argmax(axis=1)]
                    else:
                        new[u] = np.einsum("sa,sak->sk",behavior[u],q)
                    new[u,TERMINAL] = 0
                value = new
            by_u = np.einsum("us,usk->uk",self.initial,value)
            out = self.pu@by_u
            values[kind] = {"return":float(out[0]),"mortality":float(out[1]),"discharge":float(out[2]),
                            "return_u0":float(by_u[0,0]),"return_u1":float(by_u[1,0])}
        return values

def exact_robust_mean(prob, outcomes, propensity, gamma):
    """Scalar reference: alpha E[Y] + (1-alpha) lower-CVaR_{1/(1+Gamma)}."""
    if gamma == 1:
        return float(prob@outcomes)
    order = np.argsort(outcomes)
    p, y = prob[order], outcomes[order]
    tau = 1/(gamma+1)
    before = np.cumsum(p)-p
    mass = np.minimum(p,np.maximum(tau-before,0))
    alpha = propensity+(1-propensity)/gamma
    return float(alpha*(prob@outcomes)+(1-alpha)*(mass@y)/tau)

class EmpiricalModel:
    def __init__(self, data, history=False, pooling=0.):
        self.nc = C if history else 1
        self.nrows = self.nc*S*A
        group = ((data["ctx"] if history else 0)*S+data["s"])*A+data["a"]
        count = sparse.coo_matrix((np.ones(len(group)),(group,data["ns"])),shape=(self.nrows,S)).tocsr()
        n = np.asarray(count.sum(axis=1)).ravel()
        normal = sparse.diags(1/np.maximum(n,1))@count
        sa = n.reshape(self.nc,S,A)
        pb = (sa+.5)/(sa.sum(axis=-1,keepdims=True)+A*.5)
        self.raw_n = n.copy()
        if history and pooling > 0:
            base = sum((count[c*S*A:(c+1)*S*A] for c in range(C)))
            bn = np.asarray(base.sum(axis=1)).ravel()
            bp = sparse.diags(1/np.maximum(bn,1))@base
            w = n/(n+pooling)
            normal = sparse.diags(w)@normal + sparse.diags(1-w)@sparse.vstack([bp]*C)
            bsa = bn.reshape(S,A)
            bpb = (bsa+.5)/(bsa.sum(axis=-1,keepdims=True)+A*.5)
            pb = (sa+pooling*A*bpb[None,:,:])/(sa.sum(axis=-1,keepdims=True)+pooling*A)
        self.P = normal.tocsr()
        self.P.eliminate_zeros()
        self.rows = np.repeat(np.arange(self.nrows),np.diff(self.P.indptr))
        self.next_index = (self.rows//(S*A))*S+self.P.indices
        self.pb = pb
        self.known = np.asarray(self.P.sum(axis=1)).ravel() > .999
        assert np.allclose(np.asarray(self.P.sum(axis=1)).ravel()[self.known],1)

    def backup(self, value, gamma=1.):
        y = REWARD[self.P.indices]+value.ravel()[self.next_index]
        mean = np.bincount(self.rows,weights=self.P.data*y,minlength=self.nrows)
        if gamma > 1:
            order = np.lexsort((y,self.rows))
            rr, p, yy = self.rows[order],self.P.data[order],y[order]
            cum = np.cumsum(p)
            offset = np.r_[0.,cum][self.P.indptr[:-1]]
            before = cum-p-offset[rr]
            tau = 1/(gamma+1)
            mass = np.minimum(p,np.maximum(tau-before,0.))
            tail = np.bincount(rr,weights=mass*yy,minlength=self.nrows)/tau
            alpha = self.pb.ravel()+(1-self.pb.ravel())/gamma
            mean = alpha*mean+(1-alpha)*tail
        mean[~self.known] = -1.
        q = mean.reshape(self.nc,S,A)
        q[:,TERMINAL] = 0.
        return q

    def fit_policy(self, horizon=20, gamma=1., myopic=False):
        v = np.zeros((self.nc,S))
        policy = np.zeros((horizon,C,S,A))
        for t in range(horizon-1,-1,-1):
            q = self.backup(np.zeros_like(v) if myopic else v,gamma)
            aa = (q+1e-12*np.log(self.pb)).argmax(axis=-1)
            v = np.take_along_axis(q,aa[:,:,None],axis=-1)[:,:,0]
            pi = np.eye(A)[aa]
            policy[t] = np.broadcast_to(pi,(C,S,A))
        return policy,v

    def bc(self,horizon):
        return np.broadcast_to(self.pb,(horizon,C,S,A)).copy()

    def fit_value(self,policy,horizon,gamma=1.):
        value=np.zeros((self.nc,S))
        for t in range(horizon-1,-1,-1):
            q=self.backup(value,gamma)
            value=(policy[t,:self.nc]*q).sum(axis=-1)
        return value

    def log_likelihood(self,data):
        group = ((data["ctx"] if self.nc>1 else 0)*S+data["s"])*A+data["a"]
        pred = np.asarray(self.P[group,data["ns"]]).ravel()
        return float(np.log(np.maximum(pred,1e-12)).mean())

def subset(data,mask):
    return {k:v[mask] for k,v in data.items() if k not in ["initial_s","initial_ctx"]}

def select_pooling(data,n_episodes,candidates=(5.,20.,100.,500.)):
    fit = subset(data,data["episode"] < int(.8*n_episodes))
    val = subset(data,data["episode"] >= int(.8*n_episodes))
    scores = {}
    for lam in (0.,)+tuple(candidates):
        m = EmpiricalModel(fit,history=True,pooling=lam)
        scores[lam] = m.log_likelihood(val)
    chosen = max(scores,key=scores.get)
    return chosen,scores
