"""One shared reward-logged base, then two independently selected improvements.

Run from a complete repository copy, locally or on an HPC compute node:
    python -m src.experiment.rl_ab --phase base --workers 32
    python -m src.experiment.rl_ab --phase a --workers 32
    python -m src.experiment.rl_ab --phase b --workers 32

A and B require the completed shared base. Neither reloads an older experiment.
Phase all is a sequential convenience entry for the same three operations.
"""
import argparse

from src.experiment.daily_rl import run
from src.methods.daily_improvement import ImprovementSettings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('base', 'a', 'b', 'all'), required=True)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--scenario-seed', type=int, default=42)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('workers must be positive')
    phases = ('base', 'a', 'b') if args.phase == 'all' else (args.phase,)
    for phase in phases:
        folder = run(n=11, training_behavior='response7d', seed=args.seed,
            scenario_seed=args.scenario_seed, workers=args.workers,
            phase='base' if phase == 'base' else 'improvement',
            improvement_settings=ImprovementSettings(focus_weight=.5 if phase == 'b' else 0.))
        print(f'Completed phase {phase}: {folder}', flush=True)


if __name__ == '__main__':
    main()
