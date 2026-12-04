"""Verify executable sources, module copies, seed rules, and local documentation links."""
import os
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'vendor', 'repositories', 'dependencies', '__pycache__', '.git', '.deps'}


def files(directory, suffix):
    for base, directories, names in os.walk(directory, followlinks=False):
        directories[:] = [name for name in directories
                          if name not in SKIP and not (Path(base)/name).is_symlink()]
        for name in names:
            path = Path(base)/name
            if path.suffix == suffix and not path.is_symlink():
                yield path


def main():
    parsed = 0
    for directory in ['code', 'runtime', 'tools', 'report', 'plotting']:
        for path in files(ROOT/directory, '.py'):
            source = path.read_text()
            tree = ast.parse(source, filename=str(path.relative_to(ROOT)))
            parsed += 1
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func)
                    if name.endswith(('.seed', '.manual_seed', '.default_rng', '.RandomState')):
                        arguments = ' '.join(ast.unparse(arg) for arg in node.args)
                        assert not re.search(r'\b(?:time|datetime)\.', arguments), (path, node.lineno)
    hashes = {}
    for path in files(ROOT/'code', '.py'):
        hashes.setdefault(path.name, set()).add(hashlib.sha256(path.read_bytes()).hexdigest())
    mirrored = 0
    for directory in ['runtime/sequential_insulin/scripts', 'runtime/robust_dosage/src',
                      'runtime/robust_dosage/tests']:
        for path in files(ROOT/directory, '.py'):
            if path.name not in hashes:
                continue
            assert hashlib.sha256(path.read_bytes()).hexdigest() in hashes[path.name], path
            mirrored += 1
    shell_count = 0
    for path in files(ROOT/'slurm', '.sbatch'):
        subprocess.run(['bash', '-n', str(path)], check=True)
        shell_count += 1
    for path in files(ROOT/'tools', '.sh'):
        subprocess.run(['bash', '-n', str(path)], check=True)
        shell_count += 1
    readme = (ROOT/'README.md').read_text()
    markdown = list(files(ROOT, '.md'))
    assert markdown == [ROOT/'README.md'], 'Project documentation must be consolidated in README.md.'
    for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', readme):
        if '://' in target or target.startswith('#'):
            continue
        path = target.split('#', 1)[0]
        assert (ROOT/path).exists(), f'Broken README link: {target}'
    assert all(term in readme for term in ['--learning-seed', 'python tools/reproduce.py',
                                          'python tools/verify_package.py', 'third_party/SOURCES.csv'])
    design = json.loads((ROOT/'experiments/final/design.json').read_text())
    assert design['comparison_count'] == 260
    assert design['dataset_seeds_per_condition'] == 20
    assert design['learning_repetitions'] == 3
    import pandas as pd
    outcomes = pd.read_csv(ROOT/'experiments/reliability/learning_seed_outcomes.csv')
    assert (outcomes.learning_seed == outcomes.log_seed + 100000*outcomes.repetition).all()
    assert (outcomes.data_generation_seed == 1000*outcomes.log_seed + 1).all()
    sys.path.insert(0, str(ROOT/'runtime/sequential_insulin/scripts'))
    from sepsis_core import A, S, FEATURES
    from belief_memory import CausalMemoryPlanner
    from policy_construction import construct
    assert (A, S, FEATURES.shape) == (8, 720, (720, 7))
    assert callable(construct) and hasattr(CausalMemoryPlanner, 'update_index')
    print(json.dumps(dict(python_sources_parsed=parsed, identical_module_copies=mirrored,
                          shell_entry_points=shell_count, fixed_seed_rows=len(outcomes),
                          project_markdown_files=len(markdown), documentation_links_valid=True,
                          main_imports_valid=True), indent=2))


if __name__ == '__main__':
    main()
