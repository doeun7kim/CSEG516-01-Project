"""Observed-trajectory calibration of competing terminal-event mass.

The intervention kernel is an exponential tilt of a fitted latent kernel.
Within each next-state outcome category the conditional distribution is kept.
No true latent labels, simulator kernels or policy evaluations enter fitting.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import copy
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp


def safe_log(x):
    out = np.full(np.shape(x), -np.inf, dtype=float)
    np.log(x, out=out, where=np.asarray(x) > 0)
    return out


def event_features(kind):
    from sepsis_core import S, A, FEATURES
    from uc_latent import CARDS
    if kind == 'intercept':
        return np.ones((S*A, 1)), ['intercept']
    assert kind in ('shared_features', 'latent_features')
    ss = np.repeat(np.arange(S), A); aa = np.tile(np.arange(A), S)
    columns = [np.ones(S*A)]; names = ['intercept']
    for j, card in enumerate(CARDS):
        for level in range(1, card):
            columns.append((FEATURES[ss, j] == level).astype(float)); names.append(f's{j}_{level}')
    for bit in range(3):
        action = ((aa >> bit) & 1).astype(float)
        columns.append(action); names.append(f'a{bit}')
        for j, normal in enumerate([1, 1, 1, 2]):
            columns.append(action*(FEATURES[ss, j] != normal)); names.append(f'a{bit}_abnormal{j}')
    return np.stack(columns, axis=1), names


class EventTiltWorld:
    def __init__(self, kernels, prior, initial, behavior, category, features, latent_specific=False):
        self.k = len(kernels); self.actions = len(kernels[0]); self.states = len(initial[0])
        self.base_kernels = [[p.copy().tocsr() for p in row] for row in kernels]
        self.prior = np.asarray(prior).copy(); self.initial = np.asarray(initial).copy()
        self.behavior = np.asarray(behavior).copy(); self.category = np.asarray(category, dtype=int).copy()
        self.features = np.asarray(features, dtype=float).copy(); self.latent_specific = bool(latent_specific)
        assert self.features.shape[0] == self.states*self.actions
        assert set(self.category) == {0, 1, 2}
        self.h0 = np.empty((self.k, self.states*self.actions, 3))
        for u, row in enumerate(self.base_kernels):
            for a, p in enumerate(row):
                assert np.max(abs(np.asarray(p.sum(1)).ravel()-1)) < 1e-10
                for y in range(3):
                    self.h0[u, np.arange(self.states)*self.actions+a, y] = np.asarray(p[:, self.category == y].sum(1)).ravel()
        self.log_h0 = safe_log(self.h0)
        self.theta = np.zeros((self.k if latent_specific else 1, self.features.shape[1], 2))

    @classmethod
    def from_fitted(cls, source, kind):
        from sepsis_core import REWARD, S, A
        source = copy.deepcopy(source)
        # GraphWorld uses positive factor tables for likelihood, and sparsifies
        # only for planning. Preserve that distinction: a pruned likelihood can
        # assign zero probability to an actually observed complete trajectory.
        kernels=[]; ss=np.repeat(np.arange(S), A); aa=np.tile(np.arange(A), S)
        for u in range(2):
            matrix=np.ones((S*A,S))
            for j,(spec,table) in enumerate(zip(source.specs,source.tables)):
                groups=source.groups(j,spec['parents'],spec['action_mask'])[0]
                matrix*=table[u,groups[ss,aa]][:,source.codes[:,j]]
            assert np.min(matrix)>0 and np.max(abs(matrix.sum(1)-1))<1e-10
            kernels.append([sparse.csr_matrix(matrix[np.arange(S)*A+a]) for a in range(A)])
        features, names = event_features(kind)
        category = np.where(REWARD < 0, 1, np.where(REWARD > 0, 2, 0))
        out = cls(kernels, source.prior, source.initial, source.behavior,
                  category, features, latent_specific=kind == 'latent_features')
        out.feature_names = names
        out.planning_threshold = 1e-10
        return out

    def probabilities(self, theta=None):
        theta = self.theta if theta is None else theta
        eta = np.zeros((len(theta), len(self.features), 3))
        eta[:, :, 1:] = np.einsum('gf,ufc->ugc', self.features, theta)
        log_z = logsumexp(self.log_h0+eta, axis=2, keepdims=True)
        delta = eta-log_z
        return np.exp(self.log_h0+delta), delta

    def prepare_data(self, data):
        n = len(data['initial_s']); g = data['s']*self.actions+data['a']
        base = safe_log(self.prior)[None]+safe_log(self.initial[:, data['initial_s']].T)
        per_step = safe_log(self.behavior[:, data['s'], data['a']].T)
        for u in range(self.k):
            p = np.zeros(len(g))
            for a in range(self.actions):
                ix = data['a'] == a
                p[ix] = np.asarray(self.base_kernels[u][a][data['s'][ix], data['ns'][ix]]).ravel()
            per_step[:, u] += safe_log(p)
            base[:, u] += np.bincount(data['episode'], weights=per_step[:, u], minlength=n)
        assert np.all(np.isfinite(logsumexp(base, axis=1))), 'Base truncation gives an unsupported observed episode'
        return dict(n=n, base=base, g=g, y=self.category[data['ns']], episode=data['episode'])

    def posterior_prepared(self, data, theta=None):
        _, delta = self.probabilities(theta)
        component = data['base'].copy()
        for u in range(self.k):
            correction = delta[u, data['g'], data['y']]
            component[:, u] += np.bincount(data['episode'], weights=correction, minlength=data['n'])
        score = logsumexp(component, axis=1)
        assert np.all(np.isfinite(score))
        return np.exp(component-score[:, None]), score

    def posterior(self, data):
        return self.posterior_prepared(self.prepare_data(data))

    def counts(self, data, responsibility):
        index = data['g']*3+data['y']; groups = len(self.features)
        return np.stack([np.bincount(index, weights=responsibility[data['episode'], u],
            minlength=groups*3).reshape(groups, 3) for u in range(self.k)])

    def objective_gradient(self, flat, counts, episodes, ridge):
        theta = flat.reshape(self.theta.shape)
        probability, delta = self.probabilities(theta)
        log_probability = self.log_h0+delta
        present = counts > 0
        assert np.all(np.isfinite(log_probability[present]))
        loss = -float(np.sum(counts[present]*log_probability[present]))/episodes+.5*ridge*float(np.sum(theta**2))
        residual = (probability*counts.sum(2, keepdims=True)-counts)/episodes
        gradient = np.einsum('gf,ugc->ufc', self.features, residual[:, :, 1:])
        if not self.latent_specific:
            gradient = gradient.sum(0, keepdims=True)
        gradient += ridge*theta
        return loss, gradient.ravel()

    def fit(self, train, ridge, steps=8, validation=None):
        assert ridge > 0
        chosen = self.theta.copy(); best = -np.inf; history = []
        selection = train if validation is None else validation
        def train_score():
            ll = float(self.posterior_prepared(train)[1].mean())
            return ll-.5*ridge*float(np.sum(self.theta**2)), ll
        penalized, ll = train_score()
        best = (penalized if validation is None else float(self.posterior_prepared(validation)[1].mean()))
        initial_score = best
        for step in range(steps):
            responsibility = self.posterior_prepared(train)[0]
            counts = self.counts(train, responsibility)
            before_theta = self.theta.copy(); before = penalized
            old_q = self.objective_gradient(self.theta.ravel(), counts, train['n'], ridge)[0]
            result = minimize(self.objective_gradient, self.theta.ravel(), args=(counts, train['n'], ridge),
                jac=True, method='L-BFGS-B', bounds=[(-4., 4.)]*self.theta.size,
                options=dict(maxiter=80, ftol=1e-12, gtol=1e-7, maxls=30))
            self.theta = result.x.reshape(self.theta.shape)
            penalized, ll = train_score()
            accepted = result.fun <= old_q+1e-10 and penalized >= before-1e-10
            if not accepted:
                self.theta = before_theta; penalized, ll = train_score()
            score = penalized if validation is None else float(self.posterior_prepared(validation)[1].mean())
            if score > best+1e-9:
                best = score; chosen = self.theta.copy()
            history.append(dict(step=step, accepted=bool(accepted), before_penalized_ll=before,
                after_penalized_ll=penalized, training_ll=ll, selection_score=score,
                q_objective_before=old_q, q_objective_proposed=float(result.fun),
                optimizer_success=bool(result.success), optimizer_message=str(result.message),
                optimizer_iterations=int(result.nit)))
            if not accepted or abs(penalized-before) < 1e-9:
                break
        self.theta = chosen
        return dict(ridge=float(ridge), requested_steps=steps, history=history,
            selection_uses_validation=validation is not None, initial_selection_score=initial_score,
            selected_score=best, nonzero_coefficients=int((abs(chosen)>1e-12).sum()),
            maximum_coefficient=float(abs(chosen).max()))

    def make_kernels(self, threshold=None):
        threshold = getattr(self, 'planning_threshold', 0.) if threshold is None else threshold
        assert threshold >= 0
        _, delta = self.probabilities()
        self.kernels = []; maximum_removed_mass=0.
        for u, base_row in enumerate(self.base_kernels):
            row = []
            for a, base in enumerate(base_row):
                p = base.copy(); rr = np.repeat(np.arange(self.states), np.diff(p.indptr))
                p.data *= np.exp(delta[u, rr*self.actions+a, self.category[p.indices]])
                assert np.all(np.isfinite(p.data)) and np.min(p.data) >= 0
                assert np.max(abs(np.asarray(p.sum(1)).ravel()-1)) < 1e-10
                if threshold:
                    p.data[p.data<threshold]=0.; p.eliminate_zeros()
                    retained=np.asarray(p.sum(1)).ravel(); assert np.min(retained)>0
                    maximum_removed_mass=max(maximum_removed_mass,float(np.max(1-retained)))
                    p=sparse.diags(1/retained).dot(p).tocsr()
                row.append(p)
            self.kernels.append(row)
        self.planning_approximation=dict(threshold=float(threshold),maximum_row_TV=maximum_removed_mass,
            H20_fixed_policy_mortality_error_bound=min(1.,20*maximum_removed_mass),
            definition='For a frozen observed-memory controller; no bound on change of the optimized policy')


RIDGES = [10., 1., .1, .01]


def choose_and_refit(training_source, full_source, train, validation, full_data, kind):
    world = EventTiltWorld.from_fitted(training_source, kind)
    prepared_train = world.prepare_data(train); prepared_val = world.prepare_data(validation)
    zero = world.theta.copy(); baseline = float(world.posterior_prepared(prepared_val)[1].mean())
    best = baseline; selected = None; candidates = []
    for ridge in RIDGES:
        world.theta = zero.copy()
        detail = world.fit(prepared_train, ridge, steps=8, validation=prepared_val)
        detail['validation_gain'] = detail['selected_score']-baseline
        candidates.append(detail)
        if detail['selected_score'] > best+1e-8:
            best = detail['selected_score']; selected = ridge
    final = EventTiltWorld.from_fitted(full_source, kind)
    refit = None
    if selected is not None:
        refit = final.fit(final.prepare_data(full_data), selected, steps=16)
    return final, dict(kind=kind, selected_ridge=selected, zero_head_selected=selected is None,
        baseline_validation_ll=baseline, selected_validation_ll=best, candidates=candidates,
        full_data_refit=refit, full_training_ll=float(final.posterior(full_data)[1].mean()),
        feature_names=final.feature_names, coefficient_count=final.theta.size,
        zero_head_in_selection=True, initial_logger_and_base_transition_fixed=True,
        likelihood_uses_unpruned_positive_base=True, planning_truncation_audited_separately=True,
        causal_identification_claim=False)
