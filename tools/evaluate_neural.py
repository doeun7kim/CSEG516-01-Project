"""Evaluate the bundled neural policies with the original simulation seed schedule."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from reproduce import ROOT, PREPARED_DATA, digest, environment
from three_recurrent import HistoryIQL, monte_carlo
from causal_dqn import CausalQ


def benchmark_digest(path):
    """Hash numeric arrays independently of archive compression and file metadata."""
    checksum = hashlib.sha256()
    with np.load(path, allow_pickle=False) as arrays:
        for name in sorted(arrays.files):
            array = np.ascontiguousarray(arrays[name])
            checksum.update(json.dumps([name, array.dtype.str, array.shape]).encode())
            checksum.update(array.tobytes())
    return checksum.hexdigest()


def evaluate(kind, metadata, folder, env, episodes, verify_saved):
    record = metadata['checkpoints'][kind]
    path = folder / record['file']
    if digest(path) != record['sha256']:
        raise ValueError(f'Checkpoint checksum mismatch: {path}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    for key in ('kind', 'mode', 'recurrent', 'step'):
        if checkpoint[key] != record[key]:
            raise ValueError(f'Checkpoint configuration mismatch: {kind}, {key}')
    model = (HistoryIQL(recurrent=checkpoint['recurrent']) if kind == 'iql'
             else CausalQ(checkpoint['recurrent']))
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    deaths = discharges = 0
    batch_size = metadata['evaluation_batch_size']
    for block, start in enumerate(range(0, episodes, batch_size)):
        returns, _ = monte_carlo(
            env, model, n=min(batch_size, episodes-start),
            seed=metadata['evaluation_seed_base']+block)
        deaths += int(np.count_nonzero(returns < 0))
        discharges += int(np.count_nonzero(returns > 0))
    result = dict(kind=kind, profile=metadata['profile'], rho=metadata['rho'],
                  log_seed=metadata['log_seed'], horizon=metadata['horizon'],
                  eval_episodes=episodes, mortality=deaths/episodes,
                  discharge=discharges/episodes,
                  unresolved=(episodes-deaths-discharges)/episodes,
                  **{'return': (discharges-deaths)/episodes})
    if verify_saved:
        for key in ('mortality', 'discharge', 'unresolved', 'return'):
            np.testing.assert_allclose(result[key], record['saved_metrics'][key],
                                       rtol=0, atol=1e-12)
        result['matches_saved_result'] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['all', 'iql', 'rnn_fqi', 'causal_dqn'], default='all')
    parser.add_argument('--checkpoint-dir', type=Path, default=ROOT/'checkpoints/neural')
    parser.add_argument('--data', type=Path, default=PREPARED_DATA)
    parser.add_argument('--episodes', type=int, default=20000)
    parser.add_argument('--verify-saved', action='store_true')
    args = parser.parse_args()
    metadata = json.loads((args.checkpoint_dir/'config.json').read_text())
    if args.episodes < 1:
        parser.error('--episodes must be positive.')
    if args.verify_saved and args.episodes != metadata['saved_evaluation_episodes']:
        parser.error('--verify-saved requires --episodes 500000.')
    if not args.data.is_file():
        parser.error('Prepare the benchmark first with python tools/reproduce.py prepare.')
    if benchmark_digest(args.data) != metadata['benchmark_arrays_sha256']:
        parser.error('The benchmark file does not match the bundled checkpoint configuration.')
    env = environment(args.data, metadata['profile'], metadata['rho'])
    if env.horizon != metadata['horizon']:
        raise ValueError('Evaluation horizon does not match the checkpoint configuration.')
    kinds = list(metadata['checkpoints']) if args.kind == 'all' else [args.kind]
    for kind in kinds:
        result = evaluate(kind, metadata, args.checkpoint_dir, env, args.episodes, args.verify_saved)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
