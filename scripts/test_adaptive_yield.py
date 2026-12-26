"""Regression checks for the Pass 2A stopping policy."""
import sys
import unittest
from unittest.mock import patch

import stage2_sponsor_attribution as stage2


class AdaptiveYieldTests(unittest.TestCase):
    def test_ready_filter_preserves_head_and_protected_tail_in_order(self):
        def row(i, z=0., source='none', **extra):
            fields = dict(id=i, file=f'{i}.jpg', stage1_rank=i + 1, crop_source=source,
                          visual_top5=[{'z_score': z}], safety_floor={'eligible': False},
                          ocr_hits=[], product_hits=[])
            return dict(fields, **extra)

        packets = [row(i) for i in range(8)] + [
            row(8, 2.49), row(9, 2.5), row(10, 1.5, 'ranker_hint:Acme'),
            row(11, 1.49, 'ranker_hint:Acme'), row(12, ocr_hits=[{}]),
            row(13, product_hits=[{}]), row(14, safety_floor={'eligible': True}),
            row(15, visual_top5=[]), row(16, source='shared_merch:shirt'),
        ]
        kept, deferred = stage2._prioritize_ready(packets, album_size=32, rescued_ids=[15])
        self.assertEqual([r['id'] for r in kept], list(range(8)) + [9, 10, 12, 13, 14, 15])
        self.assertEqual([r['id'] for r in deferred], [8, 11, 16])
        self.assertTrue(all(set(r) == {'id', 'file', 'stage1_rank'} for r in deferred))
        self.assertEqual(len(packets), len(kept) + len(deferred))

    def test_hits_require_high_confidence_and_an_eligible_route(self):
        sponsors = {'acme'}
        for route, primary, eligible in [
            ('sponsor', ['Other', 'ACME'], True),
            ('every_sponsor', [], True),
            ('sponsor', ['Other'], False),
            ('none', ['ACME'], False),
            ('uncertain', [], False),
        ]:
            for confidence in ('high', 'medium', 'low', None):
                with self.subTest(route=route, primary=primary, confidence=confidence):
                    row = dict(route=route, primary_sponsors=primary, confidence=confidence)
                    self.assertEqual(stage2._counts_for_yield(row, sponsors), eligible and confidence == 'high')
                    self.assertEqual(stage2._counts_for_yield(row, sponsors, 'any'), eligible)
        self.assertFalse(stage2._counts_for_yield({}, sponsors))

    def test_stage2_cli_defaults_and_control_modes(self):
        argv = ['stage2', '--stage1-dir', '.', '--output', 'unused', '--model-path', '.']
        for flags, enabled, confidence in [
            ([], True, 'high'),
            (['--prioritize-ready'], True, 'high'),
            (['--adaptive-stop-confidence', 'any'], True, 'any'),
            (['--no-adaptive-stop'], False, 'high'),
        ]:
            with (patch.object(sys, 'argv', argv + flags), patch('builtins.print'),
                  patch.object(stage2, 'run_stage2', return_value={}) as run):
                stage2.main()
            options = run.call_args.kwargs
            self.assertIs(options['prioritize_ready'], '--prioritize-ready' in flags)
            self.assertIs(options['adaptive_stop'], enabled)
            self.assertEqual(options['adaptive_stop_confidence'], confidence)
            self.assertEqual(options['adaptive_stop_min_yield'], .20)
            self.assertEqual(options['adaptive_stop_min_fraction'], .30)
            self.assertEqual(options['adaptive_stop_block_fraction'], .04)
            self.assertEqual(options['adaptive_stop_patience'], 2)
            self.assertEqual(options['shortlist_fraction'], .52)

    def test_head_percent_rounds_down_and_retains_strong_later_evidence(self):
        packets = [
            dict(id=i, file=str(i), stage1_rank=i, safety_floor={'eligible': False},
                 ocr_hits=[{}] if i == 9 else [], product_hits=[], visual_top5=[], crop_source='none')
            for i in range(10)
        ]
        for percent, length in [(0, 0), (15, 3), (20, 4), (25, 5), (100, 9)]:
            keep, skipped = stage2._prioritize_ready(packets, 21, [], percent)
            self.assertEqual([r['id'] for r in keep], [*range(length), 9])
            self.assertEqual(len(keep) + len(skipped), 10)
        for invalid in (-1, 101, 0.2):
            with self.assertRaises(ValueError):
                stage2._prioritize_ready(packets, 21, [], invalid)

    def test_ready_head_cli_requires_ready_mode(self):
        argv = ['stage2', '--stage1-dir', '.', '--output', 'unused', '--model-path', '.']
        for flags in ([], ['--prioritize-ready', '--ready-head-percent', '101']):
            with (patch.object(sys, 'argv', argv + (flags or ['--ready-head-percent', '20'])),
                  patch('sys.stderr'), self.assertRaises(SystemExit)):
                stage2.main()
        for percent in (0, 23, 25):
            flags = ['--prioritize-ready', '--ready-head-percent', str(percent)]
            with (patch.object(sys, 'argv', argv + flags), patch('builtins.print'),
                  patch.object(stage2, 'run_stage2', return_value={}) as run):
                stage2.main()
            self.assertEqual(run.call_args.kwargs['ready_head_percent'], percent)
