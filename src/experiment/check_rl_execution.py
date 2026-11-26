"""Operational regressions, including child exit with an inherited signal mask."""
import multiprocessing
import signal
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    from . import rl_execution as execution
except ImportError:
    import rl_execution as execution


def worker_result(value):
    if value < 0:
        raise ValueError('worker failure must reach the parent')
    return value * value, multiprocessing.get_start_method()


class ExecutionChecks(unittest.TestCase):
    def test_successful_ue_is_unchanged(self):
        original = (object(), SimpleNamespace(rgap=1e-7, iterations=20))
        with patch('src.environment.ue.solve_ue', return_value=original) as solve:
            self.assertIs(execution.solve_ue_with_budget(None, None, None,
                          max_iter=2000, rgap=1e-6), original)
            self.assertEqual(solve.call_count, 1)

    def test_only_cap_increases_and_same_input_seed(self):
        original = (object(), SimpleNamespace(rgap=3e-6, iterations=2000))
        retried = (object(), SimpleNamespace(rgap=9e-7, iterations=4001))
        seed = [1., 2.]
        with patch('src.environment.ue.solve_ue', side_effect=[original, retried]) as solve:
            self.assertIs(execution.solve_ue_with_budget(None, None, None,
                          max_iter=2000, rgap=1e-6, x0=seed), retried)
            self.assertEqual(solve.call_args_list[1].kwargs['max_iter'], 6000)
            self.assertEqual(solve.call_args_list[1].kwargs['rgap'], 1e-6)
            self.assertIs(solve.call_args_list[1].kwargs['x0'], seed)

    def test_unconverged_retry_is_not_accepted(self):
        results = [(None, SimpleNamespace(rgap=3e-6, iterations=2000)),
                   (None, SimpleNamespace(rgap=2e-6, iterations=6000))]
        with patch('src.environment.ue.solve_ue', side_effect=results):
            with self.assertRaisesRegex(RuntimeError, 'retry did not converge'):
                execution.solve_ue_with_budget(None, None, None, max_iter=2000, rgap=1e-6)

    def test_other_scientific_error_is_not_retried(self):
        with patch('src.environment.ue.solve_ue', side_effect=RuntimeError('UE solve stalled')) as solve:
            with self.assertRaisesRegex(RuntimeError, 'UE solve stalled'):
                execution.solve_ue_with_budget(None, None, None)
            self.assertEqual(solve.call_count, 1)

    def test_nonfinite_is_not_accepted(self):
        with patch('src.environment.ue.solve_ue', return_value=(None, SimpleNamespace(rgap=float('nan'), iterations=2000))):
            with self.assertRaises(FloatingPointError):
                execution.solve_ue_with_budget(None, None, None)

    def test_pool_closes_and_propagates_errors_with_blocked_sigchld(self):
        old_mask = None
        if hasattr(signal, 'pthread_sigmask'):
            old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGCHLD})
        try:
            with execution.ProcessPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(worker_result, [2, 3])), [(4, 'spawn'), (9, 'spawn')])
            with self.assertRaisesRegex(ValueError, 'worker failure must reach'):
                with execution.ProcessPoolExecutor(max_workers=2) as pool:
                    list(pool.map(worker_result, [-1, 1]))
        finally:
            if old_mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)


if __name__ == '__main__':
    unittest.main()
