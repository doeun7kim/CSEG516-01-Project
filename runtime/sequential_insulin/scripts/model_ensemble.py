"""Model-wise baseline-relative improvement with coordinated future changes.

No evaluation environment or hidden labels enter these planning operators.
The no-regression assertion concerns the supplied fitted augmented MDPs only.
"""
import os
import numpy as np


class ModelSet:
    def __init__(self, edges, bins, states, reward, terminal, initial, discount=1.):
        self.edges = edges
        self.m = len(edges)
        self.bins, self.states = bins, states
        self.actions = len(edges[0])
        self.reward = np.asarray(reward)
        self.terminal = np.asarray(terminal)
        self.initial = np.asarray(initial)
        self.discount = discount

    def q(self, value):
        result = np.zeros((self.m, self.bins, self.states, self.actions))
        for m, edges in enumerate(self.edges):
            for a, (rows, cols, probability, posterior) in enumerate(edges):
                target = self.reward[cols][None] + self.discount * value[m, posterior, cols[None]]
                weighted = probability * target
                result[m, :, :, a] = np.stack([
                    np.bincount(rows, weights=w, minlength=self.states)
                    for w in weighted])
        result[:, :, self.terminal] = 0.
        return result

    def reference(self, policy, with_q=True):
        h = len(policy)
        values = np.zeros((h + 1, self.m, self.bins, self.states))
        qs = []
        for t in range(h - 1, -1, -1):
            q = self.q(values[t + 1])
            values[t] = np.take_along_axis(q, policy[t][None, ..., None], -1)[..., 0]
            if with_q:
                qs.append(q)
        return values, np.stack(qs[::-1]) if with_q else None

    def initial_values(self, values):
        return (values[0] * self.initial[None]).sum((1, 2))

    def one_step(self, reference, active=(0, 1), objective='min'):
        v, q = self.reference(reference)
        advantage = q - v[:-1, ..., None]
        aa = advantage[:, active]
        allowed = aa.min(1) >= -1e-12
        score = aa.min(1) if objective == 'min' else aa.mean(1)
        score = np.where(allowed, score, -np.inf)
        score += 1e-9 * (np.arange(self.actions) == reference[..., None])
        policy = score.argmax(-1).astype(np.int8)
        after, _ = self.reference(policy, with_q=False)
        error = float((after[:, active] - v[:, active]).min())
        assert error >= -1e-9, error
        return policy, dict(fitted_before=self.initial_values(v).tolist(),
                            fitted_after=self.initial_values(after).tolist(),
                            min_statewise_gain=error,
                            changed_fraction=float((policy != reference).mean()))

    def coordinated(self, reference, active=(0, 1), objective='min'):
        """Backward improvement relative to the complete reference value.

        At each t, admit a only when each model's reward plus the already-fixed
        improved suffix is >= its own reference value. The reference action is
        feasible by backward induction. No likelihood-based causal guarantee.
        """
        vref, _ = self.reference(reference, with_q=False)
        value = np.zeros_like(vref[0])
        policy = np.zeros_like(reference)
        improvements = []
        for t in range(len(reference) - 1, -1, -1):
            q = self.q(value)
            gain = q - vref[t, ..., None]
            aa = gain[list(active)]
            allowed = aa.min(0) >= -1e-12
            assert np.take_along_axis(allowed, reference[t, ..., None], -1).all()
            score = aa.min(0) if objective == 'min' else aa.mean(0)
            score = np.where(allowed, score, -np.inf)
            score += 1e-10 * (np.arange(self.actions) == reference[t, ..., None])
            policy[t] = score.argmax(-1).astype(np.int8)
            value = np.take_along_axis(q, policy[t][None, ..., None], -1)[..., 0]
            improvements.append(float((value[list(active)] - vref[t, list(active)]).min()))
        after, _ = self.reference(policy, with_q=False)
        assert np.max(abs(after[0] - value)) < 1e-10
        assert min(improvements) >= -1e-9
        return policy, dict(fitted_before=self.initial_values(vref).tolist(),
                            fitted_after=self.initial_values(after).tolist(),
                            min_statewise_gain=min(improvements),
                            changed_fraction=float((policy != reference).mean()))


def sepsis_models(planner, nominal):
    from sepsis_core import S, A, REWARD, TERMINAL
    edges = []
    for a in range(A):
        matrix = nominal[np.arange(S) * A + a].tocsr()
        rows = np.repeat(np.arange(S), np.diff(matrix.indptr))
        cols = matrix.indices
        posterior = planner.update_index(a, planner.grid[:, None], rows[None], cols[None])
        edges.append((rows, cols, np.broadcast_to(matrix.data, (planner.bins, len(cols))), posterior))
    initial = np.zeros((planner.bins, S))
    joint = planner.world.prior[:, None] * planner.world.initial
    initial[planner.initial_index(), np.arange(S)] = joint.sum(0)
    return ModelSet([planner.edges, edges], planner.bins, S, REWARD, TERMINAL, initial)
