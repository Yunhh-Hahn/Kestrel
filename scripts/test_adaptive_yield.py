"""Regression checks for the Pass 2A stopping policy."""
import json
from pathlib import Path
import tempfile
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

    def test_stopping_processes_explicit_rescues_and_scans_warm_cache_once(self):
        packets = [dict(id=str(i), file=str(i), stage1_rank=i, crop_source='none', evidence_crop=None,
                        safety_floor={'eligible': False}, ocr_lines=[], ocr_hits=[], product_hits=[],
                        shared_hits=[], visual_top5=[]) for i in range(100)]
        built = dict(compact_context=stage2.compact_context(dict(sponsors=['Acme'])),
                     album_size=100, shortlist_packets=packets, stage1_deferred=[], rescued_ids=['99'],
                     embedding_by_id={}, make_packet=lambda i: packets[int(i)])
        with (tempfile.TemporaryDirectory() as folder,
              patch.object(stage2, 'build_stage1_packets', return_value=built),
              patch.object(stage2, 'detect_low_power_mode', return_value=False),
              patch('stage25_exemplar_rescue.select_rescue_candidates',
                    return_value=dict(candidates=[dict(id='99')], exemplar_counts={})),
              patch.object(stage2, 'cache_key_for', side_effect=lambda p, *a, **k: p['id']),
              patch('builtins.print')):
            root = Path(folder)
            for p in packets:
                answer = dict(route='sponsor', primary_sponsors=['Acme'], secondary_sponsors=[],
                              evidence='Acme', confidence='medium')
                (root / f"{p['id']}.json").write_text(json.dumps(
                    dict(id=p['id'], cache_key=p['id'], parsed=answer, raw='answer')))
            argv = ['stage2', '--stage1-dir', folder, '--cache-dir', folder, '--model-path', folder,
                    '--no-skip-pos-burst-dups', '--no-skip-neg-burst-dups', '--skip-photo-hash-verify',
                    '--rescue-from', folder]
            for name, flags, cutoff in [('adaptive', [], 54), ('ready', ['--prioritize-ready'], 25),
                                        ('any', ['--adaptive-stop-confidence', 'any'], 99),
                                        ('fixed', ['--no-adaptive-stop'], 99)]:
                out = root / name
                with (patch.object(sys, 'argv', argv + ['--output', str(out), *flags]),
                      patch.object(Path, 'exists', autospec=True, side_effect=Path.exists) as exists):
                    stage2.main()
                self.assertLess(exists.call_count, 5 * len(packets))
                raw = [json.loads(line)['id'] for line in (out / 'raw.jsonl').read_text().splitlines()]
                self.assertEqual(raw, [str(i) for i in range(cutoff)] + ['99'])
                stats = stage2.read_json(out / 'summary.json')
                self.assertEqual(stats['adaptive_stop_triggered'], name == 'adaptive')
                self.assertEqual(stats['fresh_calls'], 0)

            # The seventh visual lead is speculatively decoded but deferred after six misses.
            for pkt in packets:
                pkt['visual_top5'] = [dict(owner='Acme', z_score=2.6)]
            (root / '6.json').unlink()
            with patch.object(stage2, 'open_rgb', side_effect=OSError('discarded decode')) as decode:
                summary = stage2.run_stage2(root, root / 'defer', root, cache_dir=root, skip_photo_hash_verify=True,
                                           prioritize_ready=True, sponsor_yield=True, ready_head_percent=0,
                                           skip_neg_burst_dups=False, skip_pos_burst_dups=False)
                decode.assert_called_once_with('6')
            self.assertEqual(summary['sponsor_yield_omitted'], 94)
            self.assertEqual(summary['invalid_count'], 0)

    def test_incompatible_explicit_stop_options_are_rejected(self):
        for options in (dict(prioritize_ready=True, adaptive_stop_confidence='high'),
                        dict(prioritize_ready=True, adaptive_stop=True),
                        dict(adaptive_stop=False, adaptive_stop_patience=2)):
            with self.assertRaisesRegex(ValueError, 'adaptive stopping'):
                stage2.run_stage2('.', 'unused', '.', **options)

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
