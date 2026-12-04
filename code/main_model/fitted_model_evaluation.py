"""Exact fitted-world evaluation of a finite-memory observed policy.

Persistent latent U is propagated jointly with the controller's memory. Unlike
an approximate belief MDP, this does not resample U at each rounded belief cell.
Inputs are learned world parameters only. True simulator objects are rejected.
"""
import os
import numpy as np
from sepsis_core import S, A, REWARD, TERMINAL
from sparse_planning import augmented_matrix


class FittedLatentEvaluator:
    def __init__(self, world, controller):
        assert not hasattr(world, 'transition'), 'Do not supply a true simulator to fitted evaluation'
        assert hasattr(world, 'prior') and hasattr(world, 'kernels')
        self.bins = controller.bins
        self.initial = np.zeros((world.k, self.bins*S))
        for u in range(world.k):
            self.initial[u, controller.initial_index()*S+np.arange(S)] = world.prior[u]*world.initial[u]
        self.matrices = []
        for kernels in world.kernels:
            group = []
            for a, p in enumerate(kernels):
                rows = np.repeat(np.arange(S), np.diff(p.indptr)); cols = p.indices
                posterior = controller.update_index(a, controller.grid[:,None], rows[None], cols[None])
                group.append(augmented_matrix(rows, cols, p.data, posterior, self.bins, S).T.tocsr())
            self.matrices.append(group)
        self.immediate = np.stack([np.tile(REWARD, self.bins), np.tile(REWARD<0, self.bins)])
        self.terminal = np.tile(TERMINAL, self.bins)

    def evaluate(self, policies, chunk_size=8):
        names = list(policies); result = {}
        for begin in range(0, len(names), chunk_size):
            chunk = names[begin:begin+chunk_size]
            table = np.stack([policies[name] for name in chunk], -1)
            d = np.repeat(self.initial[...,None], len(chunk), -1)
            total = np.zeros((2, len(chunk)))
            for t in range(len(table)):
                actions = table[t].reshape(self.bins*S, len(chunk))
                nxt = np.zeros_like(d)
                for u, matrices in enumerate(self.matrices):
                    for a, p in enumerate(matrices):
                        nxt[u] += p.dot(d[u]*(actions == a))
                total += self.immediate @ nxt.sum(0)
                nxt[:, self.terminal] = 0.; d = nxt
            for j, name in enumerate(chunk):
                result[name] = dict(reward=float(total[0,j]), death=float(total[1,j]))
        return result


def replace_latent_metrics(approximate, world, controller, policies):
    exact = FittedLatentEvaluator(world, controller).evaluate(policies)
    result = {name:{metric:np.asarray(value).copy() for metric,value in row.items()}
              for name,row in approximate.items()}
    for name in result:
        for metric in ['reward','death']:
            result[name][metric][0] = exact[name][metric]
    return result
