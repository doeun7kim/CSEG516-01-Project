"""Load this project's saved research policies without rerunning training."""
import os
assert os.environ.get("SLURM_JOB_ID"), "Use Slurm"
import numpy as np
import torch
from torch import nn

class BCNet(nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(28, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, actions))
    def forward(self, x):
        return self.net(x)

class QNet(nn.Module):
    def __init__(self, actions, horizon=24):
        super().__init__()
        self.actions, self.horizon = actions, horizon
        self.enc = nn.Sequential(nn.Linear(29, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.mean = nn.Linear(64, actions)
        self.quantiles = nn.Linear(64, actions * 17)
    def forward(self, x, h):
        features = self.enc(torch.cat([x, h[:, None] / self.horizon], dim=1))
        return self.mean(features), self.quantiles(features).reshape(-1, self.actions, 17)

class CheckpointPolicy:
    def __init__(self, path):
        self.record = torch.load(path, map_location="cpu", weights_only=False)
        self.is_bc = "gamma" not in self.record
        actions = len(self.record["representatives"])
        self.model = BCNet(actions) if self.is_bc else QNet(actions, self.record["horizon"])
        self.model.load_state_dict(self.record["state_dict"], strict=True)
        self.model.eval()

    def __call__(self, state, remaining=24):
        state = np.asarray(state, dtype=np.float32)
        assert state.ndim == 2 and state.shape[1] == 28 and np.isfinite(state).all()
        assert 1 <= remaining <= 24
        normalized = np.clip((state-self.record["mean"])/self.record["std"], -8, 8).astype(np.float32)
        with torch.no_grad():
            x = torch.from_numpy(normalized)
            values = self.model(x) if self.is_bc else self.model(x, torch.full((len(x),), float(remaining)))[0]
        assert torch.isfinite(values).all()
        return self.record["representatives"][values.argmax(dim=-1).numpy()]
