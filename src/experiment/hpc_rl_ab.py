"""Package the local repository for RL A/B computation; no remote source edits.

The archive contains all src/data files (except Python bytecode), the root
entry/requirements/README, a hash manifest, and one phase-parameterized Slurm
script. Runtime outputs and caches are separate siblings of the code copy.
"""
import argparse
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_files():
    return sorted([ROOT / p for p in ('main.py', 'requirements.txt', 'README.md', '.gitignore')] +
        [p for folder in ('src', 'data') for p in (ROOT / folder).rglob('*')
         if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'])


def build_archive(path, remote_root, python):
    if not all(re.fullmatch(r'/[A-Za-z0-9_./-]+', value) for value in (remote_root, python)):
        raise ValueError('remote absolute paths must use simple shell-safe characters')
    script = f'''#!/bin/bash
#SBATCH --job-name=rl_ab
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output={remote_root}/logs/%x_%j.out
#SBATCH --error={remote_root}/logs/%x_%j.err
set -euo pipefail
phase="${{1:?phase required}}"
case "$phase" in base|a|b) ;; *) exit 2 ;; esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH={remote_root}/dependencies:{remote_root}/code
cd {remote_root}/code
{python} -m src.experiment.hpc_rl_ab verify --manifest {remote_root}/submission/manifest.json
{python} -m src.experiment.hpc_rl_ab environment --output {remote_root}/logs/environment_${{SLURM_JOB_ID}}.json
if [ "$phase" = base ]; then
    {python} -m unittest src.experiment.check_policy_selection src.experiment.check_standard_rl src.experiment.check_junction src.experiment.check_finalized_problem
fi
srun --cpu-bind=cores {python} -u -m src.experiment.rl_ab --phase "$phase" --workers 32
'''
    contents = {'code/' + p.relative_to(ROOT).as_posix(): p.read_bytes() for p in source_files()}
    contents['submission/run.sbatch'] = script.encode()
    manifest = dict(schema=1, remote_root=remote_root, python=python,
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        includes_working_tree_changes=True,
        files={name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()},
        phases=dict(base='new random base, batch_worlds=8, updates=10, lr=0.0005',
                    a='all pairs equally weighted', b='0.5 all pairs + 0.5 pairs touching rollout top3'),
        dependencies='A and B require successful base; no test-driven branch selection',
        output_layout=dict(code='code', results='results', cache='cache', logs='logs'))
    contents['submission/manifest.json'] = json.dumps(manifest, indent=2).encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, 'x:gz') as archive:
        for name, raw in contents.items():
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            member.mode = 0o644
            # A reproducible date that also works when training archives its
            # deployed sources into ZIP (which cannot represent Unix epoch).
            member.mtime = 946684800
            archive.addfile(member, io.BytesIO(raw))
    record = dict(archive=str(path.resolve()), sha256=digest(path), bytes=path.stat().st_size,
                  manifest=manifest)
    path.with_suffix(path.suffix + '.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in record.items() if k != 'manifest'}))


def verify(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    root = manifest_path.parent.parent
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
            raise ValueError(f'missing or changed frozen input: {name}')
    expected = {p for p in manifest['files'] if p.startswith('code/')}
    actual = {'code/' + p.relative_to(ROOT).as_posix() for p in source_files()}
    if expected != actual:
        raise ValueError('code/input inventory differs from submitted repository')
    print(f'Verified {len(manifest["files"])} code/input/submission files', flush=True)


def environment(output):
    names = ('numpy', 'pandas', 'scipy', 'matplotlib', 'networkx', 'Pillow',
             'torch', 'scikit-learn', 'requests', 'shapely')
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            # Study/plot dependencies need not be installed in a training-only
            # environment. Record absence; real imports are checked by tests.
            versions[name] = None
    value = dict(python=sys.version, executable=sys.executable, platform=platform.platform(), packages=versions)
    Path(output).write_text(json.dumps(value, indent=2), encoding='utf-8')
    print(json.dumps(value), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('bundle')
    build.add_argument('--archive', required=True)
    build.add_argument('--remote-root', required=True)
    build.add_argument('--python', required=True)
    check = sub.add_parser('verify')
    check.add_argument('--manifest', required=True)
    env = sub.add_parser('environment')
    env.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'bundle':
        build_archive(args.archive, args.remote_root, args.python)
    elif args.command == 'verify':
        verify(args.manifest)
    else:
        environment(args.output)


if __name__ == '__main__':
    main()
