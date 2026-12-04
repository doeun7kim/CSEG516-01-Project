"""Train the selected SL-MPI model or evaluate retained checkpoints."""
import argparse
import copy
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
PREPARED_DATA = ROOT / 'runtime/sequential_insulin/data/processed/sepsis_source.npz'
RETAINED_DATA = ROOT / 'experiments/large_artifacts/sequential_insulin/data/processed/sepsis_source.npz'
sys.path.insert(0, str(ROOT / 'runtime/sequential_insulin/scripts'))
import joblib
import numpy as np
from scipy import sparse
from sepsis_core import SepsisEnvironment, FEATURES, REWARD, S, A


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda x: x.item() if hasattr(x, 'item') else str(x)) + '\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(args):
    """Download the pinned public Git LFS objects and verify before conversion."""
    import pickle
    with (ROOT / 'third_party/SOURCES.csv').open() as stream:
        source = next(row for row in csv.DictReader(stream)
                      if row['project'] == 'sequential_insulin' and row['name'] == 'off-policy')
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    for filename in ('diab_txr_mats-replication.pkl', 'sepsisPol.npy'):
        pointer = (ROOT / source['local_path'] / 'mcmix/data' / filename).read_text()
        expected = next(line.split(':', 1)[1] for line in pointer.splitlines() if line.startswith('oid sha256:'))
        size = int(next(line.split()[1] for line in pointer.splitlines() if line.startswith('size ')))
        target = args.raw_dir / filename
        if not target.exists():
            url = f"https://media.githubusercontent.com/media/hetankevin/off-policy/{source['commit']}/mcmix/data/{filename}"
            temporary = target.with_suffix(target.suffix + '.partial')
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as stream:
                for chunk in iter(lambda: response.read(8 * 1024 * 1024), b''):
                    stream.write(chunk)
            if temporary.stat().st_size != size or digest(temporary) != expected:
                temporary.unlink()
                raise ValueError(f'Pinned artifact verification failed: {filename}')
            temporary.replace(target)
        if target.stat().st_size != size or digest(target) != expected:
            raise ValueError(f'Pinned artifact verification failed: {filename}')
        print('Verified pinned artifact:', filename, flush=True)
    # Deserialize only the upstream object checked against the pinned LFS digest.
    with (args.raw_dir / 'diab_txr_mats-replication.pkl').open('rb') as stream:
        arrays = pickle.load(stream)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError(f'Refusing to overwrite: {args.output}')
    np.savez_compressed(args.output, **arrays,
                        behavior=np.load(args.raw_dir / 'sepsisPol.npy', allow_pickle=False))
    SepsisEnvironment(args.output)
    print('Prepared benchmark:', args.output, flush=True)


def environment(source, profile, rho):
    """Recreate the fixed benchmark variant; used only for logging/evaluation."""
    if not 0 <= rho <= 1:
        raise ValueError('rho must lie in [0, 1].')
    if rho == 0:
        return SepsisEnvironment(source)
    with np.load(source, allow_pickle=False) as arrays:
        raw = dict(arrays)
    features = FEATURES.copy()
    if profile == 'main':
        features[:, 0] = (features[:, 0] + 1) % 3
        features[:, 1] = (features[:, 1] + 1) % 3
    else:
        features[:, 2] = 1 - features[:, 2]
        features[:, 3] = (features[:, 3] + 1) % 5
    mapping = np.ravel_multi_index(features.T, (3, 3, 2, 5, 2, 2, 2))
    transition = (1 - rho) * raw['tx_mat']
    transition[:, :, :, mapping] += rho * raw['tx_mat']
    raw['tx_mat'] = transition
    raw['r_mat'] = np.broadcast_to(REWARD, transition.shape)
    with tempfile.TemporaryDirectory(prefix='slmpi-kernel-') as directory:
        path = Path(directory) / 'environment.npz'
        np.savez_compressed(path, **raw)
        return SepsisEnvironment(path)


def fit(data, seed, output):
    """Fit from observed episodes only, with the selected main configuration."""
    from uc_latent import LatentWorld, split_episodes
    from uc_blocks import BlockWorld, observed_summary_initializations, fit_initialized
    from sparse_model_fitting import fit_graph
    from patient_model import WorldFactory
    from belief_memory import CausalMemoryPlanner
    from model_ensemble import sepsis_models
    from sparse_planning import SparseModels
    from fitted_model_evaluation import FittedLatentEvaluator
    from policy_construction import construct

    n = len(data['initial_s']); split = int(.8 * n)
    train = split_episodes(data, 0, split)
    validation = split_episodes(data, split, n)
    worlds = []
    for k in (1, 2):
        for pair in [None] + list(itertools.combinations(range(4), 2)):
            world = (LatentWorld(k, 'factor', 5., seed * 101) if pair is None
                     else BlockWorld(pair, k, 5., seed * 101))
            world.fit(train, validation, 50)
            del world.kernels
            worlds.append(world)
            print('backbone', k, pair, world.val_mean, flush=True)
    structure = max(worlds[7:], key=lambda w: w.val_mean)
    for label, responsibility in observed_summary_initializations(train):
        world = (BlockWorld(structure.pair, 2, 5., seed) if isinstance(structure, BlockWorld)
                 else LatentWorld(2, 'factor', 5., seed))
        fit_initialized(world, train, validation, responsibility)
        del world.kernels
        worlds.append(world)
        print('initialization', label, world.val_mean, flush=True)
    source = max(worlds[7:], key=lambda w: w.val_mean)
    no_latent = max(worlds[:7], key=lambda w: w.val_mean)
    no_latent.make_kernels()
    nominal = sparse.vstack(no_latent.kernels[0]).tocsr()[
        np.tile(np.arange(A), S) * S + np.repeat(np.arange(S), A)]
    graph, _ = fit_graph(source, train, validation)
    refit = copy.deepcopy(graph)
    refit.val_mean = float(refit.posterior(data)[1].mean())
    refit.refine(data, data, steps=30)
    world, info = WorldFactory(graph, refit, data, nominal).get(
        {'logger': 'structured', 'initial_factor': True})
    del worlds, source, no_latent, graph, refit
    world.make_kernels()
    planner = CausalMemoryPlanner(world, 'uniform', 81)
    models = SparseModels(sepsis_models(planner, nominal))
    evaluator = FittedLatentEvaluator(world, planner)
    policy, diagnostics = construct(planner, models, evaluator, 'c0_belief_sweep3')
    np.savez_compressed(output / 'policies.npz', main=policy)
    stored = copy.copy(world)
    del stored.kernels
    joblib.dump(stored, output / 'world.joblib', compress=3)
    write_json(output / 'frozen.json', dict(
        bins=81, memory_kind='uniform', configuration='c0_belief_sweep3',
        train_episodes=split, validation_episodes=n-split, final_refit_episodes=n,
        true_evaluation_done=False, fit=info, diagnostics=diagnostics,
        policy_sha256=digest(output / 'policies.npz'), world_sha256=digest(output / 'world.joblib')))


def evaluate(args):
    from belief_memory import CausalMemoryPlanner
    from policy_evaluation import JointBatchEvaluator
    folder = args.checkpoint
    if folder is None:
        folder = ROOT / 'checkpoints/final_confirmation' / args.profile / f'shock_{args.rho:g}' / f'seed_{args.seed}' / 'mortality_policies/main'
    metadata = json.loads((folder / 'frozen.json').read_text())
    for name, key in (('world.joblib', 'world_sha256'), ('policies.npz', 'policy_sha256')):
        if key in metadata and digest(folder / name) != metadata[key]:
            raise ValueError(f'Checkpoint checksum mismatch: {folder / name}')
    world = joblib.load(folder / 'world.joblib')
    world.make_kernels()
    planner = CausalMemoryPlanner(world, metadata.get('memory_kind', 'uniform'), metadata['bins'])
    with np.load(folder / 'policies.npz', allow_pickle=False) as arrays:
        policy = arrays[args.policy].copy()
    if args.horizon == 60:
        policy = np.concatenate([policy, np.repeat(policy[:1], 40, axis=0)])
    env = environment(args.data, args.profile, args.rho)
    metrics = JointBatchEvaluator(env, planner).evaluate({args.policy: policy})[args.policy]
    metrics['unresolved'] = 1 - metrics['mortality'] - metrics['discharge']
    if args.verify_saved:
        import pandas as pd
        frame = pd.read_csv(ROOT / 'experiments/confirmation/sl_mpi/mortality_confirmation_raw.csv')
        row = frame[(frame.profile == args.profile) & (frame.condition == args.rho)
                    & (frame.log_seed == args.seed) & (frame.method == args.policy)
                    & (frame.horizon == args.horizon)]
        if len(row) != 1:
            raise ValueError('Exactly one saved result must match the requested case.')
        for key in ('return', 'mortality', 'discharge', 'unresolved'):
            np.testing.assert_allclose(metrics[key], row.iloc[0][key], rtol=0, atol=1e-10)
        metrics['matches_saved_result'] = True
    result = dict(profile=args.profile, rho=args.rho, log_seed=args.seed,
                  horizon=args.horizon, policy=args.policy, **metrics)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--raw-dir', type=Path, default=ROOT / 'runtime/sequential_insulin/data/raw/sepsis')
    prep.add_argument('--output', type=Path, default=ROOT / 'runtime/sequential_insulin/data/processed/sepsis_source.npz')
    for name in ('train', 'evaluate'):
        p = sub.add_parser(name)
        p.add_argument('--data', type=Path, default=PREPARED_DATA if PREPARED_DATA.is_file() else RETAINED_DATA)
        p.add_argument('--profile', choices=['main', 'external'], default='main')
        p.add_argument('--rho', type=float, default=0.)
        p.add_argument('--seed', type=int, default=8101)
        p.add_argument('--output', type=Path)
        if name == 'train':
            p.add_argument('--episodes', type=int, default=20000)
            p.add_argument('--learning-seed', type=int,
                           help='Initialization seed. Defaults to the dataset log ID supplied with --seed.')
        else:
            p.add_argument('--checkpoint', type=Path)
            p.add_argument('--policy', default='main')
            p.add_argument('--horizon', type=int, choices=[20, 60], default=20)
            p.add_argument('--verify-saved', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args)
        return
    if not args.data.is_file():
        parser.error(f'Missing prepared benchmark: {args.data}. See README data preparation.')
    if args.command == 'evaluate':
        evaluate(args)
        return
    if args.episodes < 100:
        parser.error('--episodes must be at least 100; confirmation uses 20000.')
    learning_seed = args.seed if args.learning_seed is None else args.learning_seed
    output = args.output or ROOT / 'runtime/sequential_insulin/results/reproduction' / args.profile / f'shock_{args.rho:g}' / f'seed_{args.seed}'
    if args.output is None and learning_seed != args.seed:
        output = output / f'learning_{learning_seed}'
    if output.exists() and any(output.iterdir()):
        parser.error(f'Refusing to overwrite a nonempty training directory: {output}')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    env = environment(args.data, args.profile, args.rho)
    data = env.generate(args.episodes, args.seed * 1000 + 1, 'persistent', 1.)
    del env
    fit(data, learning_seed, output)
    write_json(output / 'training.json', dict(
        profile=args.profile, rho=args.rho, log_seed=args.seed, episodes=args.episodes,
        data_generation_seed=args.seed * 1000 + 1, learning_seed=learning_seed,
        horizon=20, source_sha256=digest(args.data), runner_sha256=digest(__file__),
        seconds=time.monotonic()-started))
    print('Saved selected SL-MPI controller:', output, flush=True)


if __name__ == '__main__':
    main()
