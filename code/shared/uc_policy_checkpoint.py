"""Deploy a saved observed-history controller without the true environment."""
import os
assert os.environ.get('SLURM_JOB_ID'), 'Use Slurm'
import json
from pathlib import Path
import joblib
import numpy as np
from uc_belief import BeliefPlanner


class ObservedHistoryPolicy:
    """The caller supplies only observed state IDs; actions are interventions.

    `world_directory` contains worlds.joblib. `policy_directory` contains
    frozen.json and policies.npz, from either the belief or adaptive study.
    A controller instance maintains one episode's belief. Use one instance
    per concurrently deployed episode, or reset before a new episode.
    """

    def __init__(self, world_directory, policy_directory, qmdp=True):
        policy_directory = Path(policy_directory)
        metadata = json.loads((policy_directory / 'frozen.json').read_text())
        worlds = joblib.load(Path(world_directory) / 'worlds.joblib')
        adaptive = 'best_latent' in metadata
        index = metadata['best_latent'] if adaptive else metadata['world']
        world = worlds[index]
        world.make_kernels()
        self.planner = BeliefPlanner(world, metadata.get('bins', 41))
        key = 'qmdp' if qmdp else ('belief' if adaptive else 'belief_policy')
        with np.load(policy_directory / 'policies.npz') as arrays:
            self.policy = arrays[key].copy()
        self.belief_index = None
        self.step = 0

    def reset(self, observed_state):
        self.belief_index = int(self.planner.initial_index()[observed_state])
        self.step = 0

    def action(self, observed_state):
        if self.belief_index is None:
            raise RuntimeError('Call reset(observed_state) before an episode.')
        if self.step >= len(self.policy):
            raise RuntimeError('The trained planning horizon has ended.')
        return int(self.policy[self.step, self.belief_index, observed_state])

    def observe(self, previous_state, action_taken, next_state):
        """Call after an action and its observed transition, before next action."""
        if self.belief_index is None:
            raise RuntimeError('Call reset(observed_state) before an episode.')
        posterior = self.planner.update_index(
            action_taken, self.planner.grid[self.belief_index],
            previous_state, next_state, observational=False,
        )
        self.belief_index = int(posterior)
        self.step += 1
