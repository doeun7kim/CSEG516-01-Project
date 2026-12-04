"""Restricted-family latent fitting with late observed-likelihood refinement.

Structural EM and validation-based model selection are established ideas. This
module tests whether choosing transition parents with the *final* logger and
initial-state restrictions repairs a mismatch in the existing fitting pipeline.
No hidden labels, simulator transitions, policy returns or mortality enter.
"""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Execute through Slurm'
import copy
import numpy as np
from scipy.special import logsumexp
from transition_parent_pruning import MarginalPrunedWorld
from initial_state_model import projected_initial
from behavior_policy_model import fitted_behavior


PARAMETERS = ('prior', 'initial', 'behavior', 'tables')


def snapshot(world):
    return copy.deepcopy(tuple(getattr(world, name) for name in PARAMETERS))


def restore(world, state):
    for name, value in zip(PARAMETERS, state):
        setattr(world, name, copy.deepcopy(value))


class RestrictedRefinementWorld(MarginalPrunedWorld):
    def project_restrictions(self, train):
        """Projection changes model family; it need not increase likelihood."""
        before = float(self.posterior(train)[1].mean())
        responsibility = self.posterior(train)[0]
        self.logger_weight = 1.
        self.initial, initial_info = projected_initial(self, train, responsibility)
        self.behavior, logger_info = fitted_behavior(train, responsibility, 1.)
        after = float(self.posterior(train)[1].mean())
        self.restricted_trace = []
        self.late_trace = []
        return dict(before_train_ll=before, after_train_ll=after,
                    initial=initial_info, logger=logger_info,
                    monotonicity_claim=False)

    def restricted_proposal(self, train):
        """A smoothed EM proposal within the chosen restricted families."""
        resp = self.posterior(train)[0]
        soft = resp[train['episode']]
        self.prior = (resp.sum(0) + .1) / (len(resp) + .2)
        self.initial, initial_info = projected_initial(self, train, resp)
        self.behavior, logger_info = fitted_behavior(train, resp, 1.)
        for j, spec in enumerate(self.specs):
            self.tables[j] = self.candidates(j, spec['parents'], spec['action_mask'],
                train, train, soft, soft, [spec['pool']])[2]
        return dict(initial=initial_info, logger=logger_info)

    def restricted_refine(self, train, steps, validation=None, label='refine'):
        """Reject likelihood-decreasing proposals; optionally select a checkpoint.

        Pseudocounts mean that the raw proposal is not necessarily an MLE step.
        Acceptance uses actual observed training likelihood. Selecting a previous
        validation-best checkpoint can lower training likelihood, explicitly.
        """
        current = float(self.posterior(train)[1].mean())
        selected = snapshot(self)
        score_data = train if validation is None else validation
        best_score = float(self.posterior(score_data)[1].mean())
        best_iteration = -1
        history = []
        for step in range(steps):
            saved = snapshot(self)
            before = current
            detail = self.restricted_proposal(train)
            proposed = float(self.posterior(train)[1].mean())
            accepted = proposed >= before - 1e-12
            if accepted:
                current = proposed
            else:
                restore(self, saved)
            score = float(self.posterior(score_data)[1].mean())
            if score > best_score + 1e-9:
                best_score = score
                selected = snapshot(self)
                best_iteration = step
            history.append(dict(step=step, before_train_ll=before,
                proposed_train_ll=proposed, accepted=accepted, after_train_ll=current,
                selection_score=score, detail=detail))
            # Rejected deterministic proposals would repeat exactly.
            if not accepted:
                break
        restore(self, selected)
        self.val_mean = float(self.posterior(score_data)[1].mean())
        summary = dict(label=label, requested_steps=steps, actual_steps=len(history),
            selected_iteration=best_iteration, selection_uses_validation=validation is not None,
            selected_score=self.val_mean, selected_train_ll=float(self.posterior(train)[1].mean()),
            trace=history)
        self.restricted_trace.append(summary)
        return summary

    def late_neighbors(self, j, kind):
        spec = self.specs[j]
        parents = tuple(spec['parents']); mask = int(spec['action_mask'])
        yield 'refit', parents, mask, float(spec['pool'])
        if kind in ('late_drop', 'late_local'):
            for f in parents:
                yield f'drop_parent_{f}', tuple(x for x in parents if x != f), mask, float(spec['pool'])
            for bit in range(3):
                if mask & (1 << bit):
                    yield f'drop_action_{bit}', parents, mask & ~(1 << bit), float(spec['pool'])
        if kind == 'late_local':
            for f in range(7):
                if f not in self.blocks[j] and f not in parents:
                    yield f'add_parent_{f}', tuple(sorted(parents + (f,))), mask, float(spec['pool'])
            for bit in range(3):
                if not mask & (1 << bit):
                    yield f'add_action_{bit}', parents, mask | (1 << bit), float(spec['pool'])
        if kind == 'late_pool':
            for pool in [.1, .5, 2., 5., 20., 100., 1000.]:
                if pool != spec['pool']:
                    yield f'pool_{pool:g}', parents, mask, pool

    def late_select(self, train, validation, kind, round_index):
        assert kind in ('late_drop', 'late_local', 'late_pool')
        component = self.component_logs(validation)
        for j in range(len(self.specs)):
            old_spec = copy.deepcopy(self.specs[j])
            old_table = self.tables[j].copy()
            remainder = component - self.block_logs_for_spec(validation, j, old_table, old_spec)
            soft = self.posterior(train)[0][train['episode']]
            vsoft = self.posterior(validation)[0][validation['episode']]
            before = float(logsumexp(component, axis=1).mean())
            best = before; selected = 'incumbent'; chosen_spec = old_spec; chosen_table = old_table
            proposals = []
            for move, parents, mask, pool in self.late_neighbors(j, kind):
                qscore, candidate_spec, table = self.candidates(j, parents, mask,
                    train, validation, soft, vsoft, [pool])
                updated = remainder + self.block_logs_for_spec(validation, j, table, candidate_spec)
                score = float(logsumexp(updated, axis=1).mean())
                proposals.append(dict(move=move, observed_validation_ll=score,
                    expected_complete_data_score=qscore, spec=candidate_spec))
                if score > best + 1e-8:
                    best = score; selected = move; chosen_spec = candidate_spec; chosen_table = table
            self.specs[j] = chosen_spec; self.tables[j] = chosen_table
            component = remainder + self.block_logs_for_spec(validation, j, chosen_table, chosen_spec)
            direct = float(self.posterior(validation)[1].mean())
            assert abs(direct - best) < 1e-9
            assert best >= before - 1e-9
            self.late_trace.append(dict(round=round_index, kind=kind, block=j,
                features=list(self.blocks[j]), before=before, after=best, move=selected,
                original_spec=old_spec, selected_spec=copy.deepcopy(chosen_spec), candidates=proposals))
        self.val_mean = float(self.posterior(validation)[1].mean())


def prepare_calibration(source, train, validation):
    world = RestrictedRefinementWorld.from_graph(source)
    world.prune(train, validation, passes=2)
    world.refine(train, validation, steps=15)
    projection = world.project_restrictions(train)
    world.restricted_refine(train, 30, validation, 'calibration')
    return world, dict(projection=projection, validation_ll=world.val_mean,
        initial_pruning=world.pruning_trace, restricted_trace=copy.deepcopy(world.restricted_trace))


def fit_variant(calibration, train, validation, full_data, kind):
    assert kind in ('restricted_refit', 'late_drop', 'late_local', 'late_pool')
    world = copy.deepcopy(calibration)
    original_specs = copy.deepcopy(world.specs)
    before = float(world.posterior(validation)[1].mean())
    for round_index in range(2):
        if kind != 'restricted_refit':
            world.late_select(train, validation, kind, round_index)
        world.restricted_refine(train, 10, validation, f'round_{round_index}')
    selected = float(world.posterior(validation)[1].mean())
    world.restricted_refine(full_data, 50, label='full_observed_refit')
    return world, dict(kind=kind, original_specs=original_specs, final_specs=world.specs,
        before_validation_ll=before, selected_validation_ll=selected,
        full_data_training_ll=float(world.posterior(full_data)[1].mean()),
        late_selection=world.late_trace, restricted_trace=world.restricted_trace,
        fitted_episodes_before_selection=16000, validation_episodes=4000,
        final_refit_episodes=20000, ordinary_validation_tuning=True,
        causal_structure_identification_claim=False)
