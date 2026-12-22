"""Synthetic fixtures and read-only probes. No model or OCR execution."""
import json
import subprocess
import unittest
from unittest.mock import patch

import local_inference_processes as guard


class ProcessObservations(unittest.TestCase):
    def inspect(self, rows, paths=None, **kwargs):
        return guard.inspect_snapshot(rows, resolve=(paths or {}).get, **kwargs)

    def test_truncated_comm_cannot_hide_real_python_path(self):
        # Legacy comm would be /opt/homebrew/Ce. It is not a classifier input.
        exe = '/opt/homebrew/Cellar/python@3.12/3.12.8/bin/python3.12'
        row = f'123 1 {exe} scripts/system1_vision_benchmark.py --model secret'
        receipt = self.inspect(row, {123: exe})
        self.assertEqual(receipt['known_blockers'][0]['pid'], 123)
        self.assertEqual(receipt['known_blockers'][0]['stage'], 'system1_vision_benchmark.py')
        self.assertTrue(receipt['snapshot_complete'])

    def test_python_modules_and_flags(self):
        receipt = self.inspect('10 1 python3 -u -m mlx_vlm.generate --model x\n'
                               '11 1 python -I -m kev.serve\n12 1 python -m unrelated')
        self.assertEqual([p['stage'] for p in receipt['known_blockers']], ['mlx_vlm', 'kev.serve'])
        self.assertEqual(receipt['unknown_observations'][0]['kind'], 'python')

    def test_text_worker_blocks_but_lightweight_coordinator_does_not(self):
        rows = ('10 1 python scripts/fast_reference_pipeline.py --model-path private\n'
                '11 10 python scripts/text_backup.py --model-path private\n'
                '12 1 python scripts/text_backup.py --model-path private')
        receipt = self.inspect(rows, owned_roots=[11])
        self.assertEqual([p['pid'] for p in receipt['known_blockers']], [12])
        self.assertEqual([p['pid'] for p in receipt['unknown_observations']], [10])

    def test_actual_ocr_workers_with_truncated_comm(self):
        # Verified entry points in the OCR worktree. Legacy comm was /opt/homebrew/Ce.
        exe = '/opt/homebrew/Cellar/python@3.12/3.12.8/bin/python3.12'
        stages = ('ocr_native_crop_check.py', 'ocr_ctc_model_comparison.py',
                  'ocr_alternative_pilot.py')
        for stage in stages:
            with self.subTest(stage=stage):
                receipt = self.inspect(f'123 1 {exe} /repo/scripts/{stage} --output private',
                                       {123: exe})
                self.assertEqual(receipt['known_blockers'][0]['stage'], stage)
                self.assertEqual(receipt['unknown_observations'], [])

    def test_swift_and_native_ocr(self):
        receipt = self.inspect('10 1 /usr/bin/swift /repo/scripts/ocr.swift /images\n'
                               '11 1 /tmp/output/ocr-native --input private\n'
                               '12 1 /repo/scripts/ocr /images\n13 1 /usr/bin/swift other.swift\n'
                               '14 1 swift-frontend -frontend -interpret "/my repo/ocr.swift"')
        self.assertEqual([p['pid'] for p in receipt['known_blockers']], [10, 11, 12, 14])
        self.assertEqual(receipt['unknown_observations'][0]['pid'], 13)

    def test_owned_tree_excludes_descendants_not_foreign_sibling(self):
        receipt = self.inspect('5 1 /bin/codex\n10 5 python local_reference_sort.py\n'
                               '11 10 python -m mlx_vlm.generate\n12 11 /tmp/ocr\n'
                               '20 5 python d1_vision_benchmark.py', owned_roots=[10])
        self.assertEqual(receipt['excluded_pids'], [10, 11, 12])
        self.assertEqual([p['pid'] for p in receipt['known_blockers']], [20])
        self.assertEqual([p['pid'] for p in receipt['unknown_observations']], [5])

    def test_paths_with_spaces_native_and_unquoted_script(self):
        exe = '/Applications/Python Tools/python3.12'
        receipt = self.inspect(f'10 1 {exe} /my repo/scripts/local_reference_sort.py --output x\n'
                               '11 1 python3 "/my repo/scripts/fast_reference_sort.py"', {10: exe})
        self.assertEqual([p['stage'] for p in receipt['known_blockers']],
                         ['local_reference_sort.py', 'fast_reference_sort.py'])

    def test_malformed_duplicate_empty_and_disappeared(self):
        for rows in ('', 'nonsense', '0 1 python x', '10 1 python x\n10 1 python x'):
            self.assertFalse(self.inspect(rows)['snapshot_complete'])
        with patch.object(guard, 'executable_path', side_effect=ProcessLookupError):
            receipt = guard.inspect_snapshot('10 1 python local_reference_sort.py',
                                             resolve=guard.executable_path)
        self.assertEqual(receipt['known_blockers'][0]['pid'], 10)
        self.assertEqual(receipt['probe']['executable_path_unavailable'], 1)

    def test_missing_root_is_not_inferred_from_an_ancestor(self):
        receipt = self.inspect('11 10 python local_reference_sort.py', owned_roots=[10])
        self.assertEqual(receipt['probe']['absent_owned_roots'], [10])
        self.assertEqual(receipt['known_blockers'][0]['pid'], 11)

    def test_ps_failure_and_empty_output_never_become_complete(self):
        for error in (OSError('private'), subprocess.TimeoutExpired('private', 10),
                      subprocess.CalledProcessError(1, 'private', stderr='private')):
            with patch.object(guard.subprocess, 'run', side_effect=error):
                receipt = guard.snapshot()
            self.assertFalse(receipt['snapshot_complete'])
            self.assertNotIn('private', json.dumps(receipt))
        with patch.object(guard.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '')):
            self.assertFalse(guard.snapshot()['snapshot_complete'])

    def test_only_fixed_labels_and_pids_escape(self):
        rows = ('10 1 python local_reference_sort.py --api-key SECRET https://private/path\n'
                '11 1 python -c "print(SECRET); import mlx_vlm; local_reference_sort.py"\n'
                '12 1 /tmp/SECRET-native https://private\n'
                '13 1 python unknown_SECRET.py --token SECRET')
        receipt = self.inspect(rows)
        self.assertEqual([p['pid'] for p in receipt['known_blockers']], [10])
        encoded = json.dumps(receipt)
        for secret in ('SECRET', 'https:', 'print(', 'api-key', '/tmp/'):
            self.assertNotIn(secret, encoded)

    def test_ps_contract_requests_full_width_and_ppid(self):
        with patch.object(guard.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, '10 1 python x')) as run:
            guard.snapshot()
        self.assertEqual(run.call_args.args[0], ['/bin/ps', '-ww', '-axo', 'pid=,ppid=,args='])


if __name__ == '__main__':
    unittest.main()
