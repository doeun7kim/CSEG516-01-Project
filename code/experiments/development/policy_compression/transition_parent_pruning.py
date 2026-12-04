"""Observed-marginal-likelihood pruning of fitted latent transition parents.

This is predictive structure regularization, not causal graph identification.
Only observed logged trajectories and fitted latent responsibilities enter.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import copy
import numpy as np
from scipy.special import logsumexp
from latent_parameter_sharing import LatentSharingWorld


class MarginalPrunedWorld(LatentSharingWorld):
    def block_logs_for_spec(self, data, j, table, spec):
        groups = self.groups(j, spec['parents'], spec['action_mask'])[0]
        log = np.log(np.maximum(table[:, groups[data['s'], data['a']],
                                      self.codes[data['ns'], j]].T, 1e-300))
        return np.stack([np.bincount(data['episode'], weights=log[:, u],
                                    minlength=len(data['initial_s'])) for u in range(2)], 1)

    @staticmethod
    def neighbors(spec):
        parents = tuple(spec['parents']); mask = int(spec['action_mask'])
        yield 'refit', parents, mask
        for feature in parents:
            yield f'drop_parent_{feature}', tuple(f for f in parents if f != feature), mask
        for bit in range(3):
            if mask & (1 << bit):
                yield f'drop_action_{bit}', parents, mask & ~(1 << bit)

    def prune(self, train, val, passes=2):
        self.pruning_trace = []
        for step in range(passes):
            component = self.component_logs(val)
            for j in range(len(self.specs)):
                spec = copy.deepcopy(self.specs[j])
                soft = self.posterior(train)[0][train['episode']]
                val_soft = self.posterior(val)[0][val['episode']]
                remainder = component - self.block_logs_for_spec(val, j, self.tables[j], spec)
                score = float(logsumexp(component, axis=1).mean()); before = score
                chosen_table = self.tables[j]; chosen_spec = spec; chosen = 'incumbent'
                choices = []
                for label, parents, mask in self.neighbors(spec):
                    q_score, candidate_spec, table = self.candidates(
                        j, parents, mask, train, val, soft, val_soft, [spec['pool']])
                    candidate_component = remainder + self.block_logs_for_spec(val, j, table, candidate_spec)
                    candidate_score = float(logsumexp(candidate_component, axis=1).mean())
                    choices.append(dict(move=label, expected_complete_data_score=q_score,
                                        observed_validation_ll=candidate_score, spec=candidate_spec))
                    if candidate_score > score + 1e-8:
                        score = candidate_score; chosen_table = table; chosen_spec = candidate_spec; chosen = label
                self.tables[j] = chosen_table; self.specs[j] = chosen_spec
                component = remainder + self.block_logs_for_spec(val, j, chosen_table, chosen_spec)
                direct = float(self.posterior(val)[1].mean())
                assert abs(direct - score) < 1e-9
                assert score >= before - 1e-9
                self.pruning_trace.append(dict(pass_index=step, block=j, features=list(self.blocks[j]),
                    before=before, after=score, move=chosen, old_spec=spec, selected_spec=copy.deepcopy(chosen_spec),
                    candidates=choices))
        self.val_mean = float(self.posterior(val)[1].mean())
        return self


def fit_pruned(source, data):
    from uc_latent import split_episodes
    train = split_episodes(data, 0, 16000); val = split_episodes(data, 16000, 20000)
    world = MarginalPrunedWorld.from_graph(source)
    before = float(world.posterior(val)[1].mean())
    world.prune(train, val, passes=2)
    after_selection = world.val_mean
    world.refine(train, val, steps=15)
    after_refine = float(world.posterior(val)[1].mean())
    world.val_mean = float(world.posterior(data)[1].mean())
    world.refine(data, data, steps=30)
    world.refine_logger(data, 50).refine_initial(data, 10)
    return world, dict(original_validation_ll=before, selected_validation_ll=after_selection,
        refined_validation_ll=after_refine, original_specs=source.specs, new_specs=world.specs,
        selection=world.pruning_trace)
