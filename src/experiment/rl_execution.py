"""Execution safeguards for RL, with unchanged equations and acceptance precision.

Use spawn explicitly rather than inheriting a platform-dependent pool context.
A daily UE solve that exhausts its iteration cap gets one retry with three times
that cap, from the identical input and initial flow. Already converged results
are returned untouched. Errors other than a finite iteration-cap miss propagate.

The command-line adapter is for an existing frozen experiment only. It verifies
that experiment's original source manifest and adds this separately hashed
execution layer without rewriting its source identity or checkpoint contract.
"""
from concurrent.futures import ProcessPoolExecutor as _Pool
import argparse
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import pickle
import signal
import traceback


UE_RETRY_FACTOR = 3


def unblock_child_signal():
    if hasattr(signal, 'pthread_sigmask'):
        previous = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGCHLD})
        return signal.SIGCHLD in previous
    return False


def solve_ue_with_budget(edges, od_matrix, zone_ids, **kwargs):
    from src.environment.ue import solve_ue
    result = solve_ue(edges, od_matrix, zone_ids, **kwargs)
    convergence = result[1]
    target = float(kwargs.get('rgap', 1e-10))
    limit = int(kwargs.get('max_iter', 1000))
    if not math.isfinite(convergence.rgap):
        raise FloatingPointError('nonfinite daily UE relative gap')
    if convergence.rgap <= target:
        return result
    if convergence.iterations != limit:
        raise RuntimeError('unconverged UE did not exhaust its iteration cap')

    # Save exact failed numerical input before retrying. Nothing from this
    # unconverged solve is accepted as a trajectory, reward or training label.
    raw = pickle.dumps(dict(edges=edges, od_matrix=od_matrix, zone_ids=zone_ids,
                            kwargs=kwargs), protocol=5)
    digest = hashlib.sha256(raw).hexdigest()
    audit_dir = os.environ.get('ROAD_RL_EXECUTION_AUDIT')
    if audit_dir:
        folder = Path(audit_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'ue_input_{os.getpid()}_{digest}.pkl'
        if not path.exists():
            path.write_bytes(raw)
    event = dict(input_sha256=digest, pid=os.getpid(), target=target,
                 original_limit=limit, original_gap=convergence.rgap,
                 retry_limit=UE_RETRY_FACTOR * limit)
    try:
        retried = solve_ue(edges, od_matrix, zone_ids,
                           **dict(kwargs, max_iter=UE_RETRY_FACTOR * limit))
        event.update(retry_gap=retried[1].rgap,
                     retry_iterations=retried[1].iterations)
        if not math.isfinite(retried[1].rgap):
            raise FloatingPointError('nonfinite retried UE relative gap')
        if retried[1].rgap > target:
            raise RuntimeError(f'daily traffic UE retry did not converge: '
                               f'{retried[1].rgap:g} > {target:g}')
        event['passed'] = True
        return retried
    except BaseException as error:
        event.update(passed=False, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        print('UE_ITERATION_RETRY ' + json.dumps(event), flush=True)
        if audit_dir:
            with (Path(audit_dir) / f'ue_retries_{os.getpid()}.jsonl').open('a') as stream:
                stream.write(json.dumps(event) + '\n')


def install_solver_budget():
    from src.environment import daily_traffic
    daily_traffic.solve_ue = solve_ue_with_budget


def initialize_worker(initializer, initargs):
    unblock_child_signal()
    install_solver_budget()
    if initializer is not None:
        initializer(*initargs)


class ProcessPoolExecutor(_Pool):
    def __init__(self, max_workers=None, *, initializer=None, initargs=(), **kwargs):
        if 'mp_context' in kwargs:
            raise ValueError('RL execution fixes the process context to spawn')
        unblock_child_signal()
        super().__init__(max_workers=max_workers,
                         mp_context=multiprocessing.get_context('spawn'),
                         initializer=initialize_worker,
                         initargs=(initializer, initargs), **kwargs)

    def __exit__(self, error_type, error, tb):
        if error is not None:
            # Surface the original failure before waiting on pool teardown.
            traceback.print_exception(error_type, error, tb)
            if hasattr(self, 'terminate_workers'):
                self.terminate_workers()
            else:
                self.shutdown(wait=True, cancel_futures=True)
            return False
        return super().__exit__(error_type, error, tb)


def run_frozen():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen-root', type=Path, required=True)
    parser.add_argument('--phase', choices=('base', 'a', 'b'), required=True)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--audit-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.frozen_root.resolve()
    from src.experiment.hpc_rl_ab import ROOT, verify
    if ROOT.resolve() != root / 'code':
        raise ValueError('the imported repository is not the requested frozen copy')
    verify(root / 'submission/manifest.json')
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    os.environ['ROAD_RL_EXECUTION_AUDIT'] = str(args.audit_dir.resolve())
    unblocked = unblock_child_signal()
    install_solver_budget()
    from src.experiment import daily_rl
    if daily_rl.ProcessPoolExecutor is not _Pool:
        raise ValueError('unexpected executor in original frozen code')
    daily_rl.ProcessPoolExecutor = ProcessPoolExecutor
    record = dict(original_manifest_sha256=hashlib.sha256(
                      (root / 'submission/manifest.json').read_bytes()).hexdigest(),
                  execution_layer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  start_method='spawn', inherited_sigchld_unblocked=unblocked,
                  ue_retry_factor=UE_RETRY_FACTOR, original_precision_preserved=True,
                  scientific_source_unchanged=True, phase=args.phase,
                  job=os.environ.get('SLURM_JOB_ID'))
    (args.audit_dir / 'execution.json').write_text(json.dumps(record, indent=2))
    print('EXECUTION_POLICY ' + json.dumps(record), flush=True)
    from src.experiment.rl_ab import main
    main(['--phase', args.phase, '--workers', str(args.workers)])


if __name__ == '__main__':
    run_frozen()
