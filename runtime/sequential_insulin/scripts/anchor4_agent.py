"""Non-PFN anchored agent components, shared by development and confirmation."""
import os
import numpy as np
import torch
from sepsis_core import S, A
from three_recurrent import STATE_FEATURES


def dense_logs(data):
    n = len(data['initial_s'])
    out = {k: np.zeros((n, 20), dtype=t) for k, t in [
        ('s', np.int16), ('ns', np.int16), ('a', np.int8), ('r', np.int8), ('mask', bool)]}
    e, t = data['episode'], data['t']
    for key in ['s', 'ns', 'a', 'r']:
        out[key][e, t] = data[key]
    out['mask'][e, t] = True
    return out


def distill_reference(rnn, planner, data, fallback):
    torch.set_num_threads(2)
    rnn.eval()
    d = dense_logs(data)
    n = len(d['s'])
    belief = planner.initial_index()[d['s'][:, 0]]
    hidden = None
    previous = np.zeros((n, A + 1), np.float32)
    counts = np.zeros((20, planner.bins, S, A))
    for t in range(20):
        x = np.concatenate([STATE_FEATURES[d['s'][:, t]], previous,
                            np.full((n, 1), t / 20, np.float32)], -1)
        with torch.no_grad():
            unused1, unused2, unused3, logits, hidden = rnn(torch.from_numpy(x[:, None]), hidden)
        answers = logits[:, 0].argmax(-1).numpy()
        mask = d['mask'][:, t]
        ix = (belief[mask] * S + d['s'][mask, t]) * A + answers[mask]
        counts[t] = np.bincount(ix, minlength=planner.bins * S * A).reshape(planner.bins, S, A)
        actual = d['a'][:, t]
        belief = planner.update_index(actual, planner.grid[belief], d['s'][:, t], d['ns'][:, t])
        previous.fill(0)
        previous[np.arange(n), actual] = 1.
        previous[:, -1] = d['r'][:, t]
    statecounts = counts.sum(1, keepdims=True)
    stateprob = statecounts / np.maximum(statecounts.sum(-1, keepdims=True), 1)
    reference = (counts + 2 * stateprob).argmax(-1).astype(np.int8)
    reference = np.where(statecounts.sum(-1) > 0, reference, fallback).astype(np.int8)
    return reference


def reference_features(metadata, anchor_diagnostics):
    values = {record['world']: record['val_ll'] for record in metadata['fits']}
    return np.array([
        abs(anchor_diagnostics['fitted_latent_before'] - anchor_diagnostics['fitted_nominal_before']),
        values[metadata['best_latent']] - values[7],
    ])


def choose_reference(features, thresholds):
    """Both features must exceed their frozen development thresholds."""
    features = np.asarray(features, float)
    assert features.shape == (2,) and np.isfinite(features).all()
    return bool((features > np.asarray(thresholds)).all())
