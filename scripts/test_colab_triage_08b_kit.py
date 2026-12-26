"""Unit tests for dataset-bug fixes in train_orpo_v3 and colab_triage_08b_kit."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_orpo_v3 as orpo3
import stage2_sponsor_attribution as s2


class TestDatasetBugFixes(unittest.TestCase):
    def test_is_generic_fallback_evidence(self):
        self.assertTrue(orpo3.is_generic_fallback_evidence(''))
        self.assertTrue(orpo3.is_generic_fallback_evidence('Visible sponsor branding supports Kardium.'))
        self.assertTrue(orpo3.is_generic_fallback_evidence('No listed sponsor branding is visibly supported in this photo.'))
        self.assertTrue(orpo3.is_generic_fallback_evidence('Prior reviewed negative retained under the stricter focus policy.'))
        self.assertFalse(orpo3.is_generic_fallback_evidence('A bright blue booth banner reads Kardium above the table.'))

    def test_load_gt_2026_includes_other_exhibitors_and_flags_migrated(self):
        cctx = {'sponsors': ['Major League Hacking', 'Huawei'], 'name_equivalents': {'MLH': 'Major League Hacking'}}
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'a.json').write_text(json.dumps({
                'id': 'a',
                'matches': [],
                'other_exhibitors': [{'name': 'MLH', 'evidence': 'Red MLH banner behind table.'}],
                'shared_event_branding': False,
                'focus_summary': '',
            }))
            (d / 'b.json').write_text(json.dumps({
                'id': 'b',
                'matches': [],
                'other_exhibitors': [],
                'shared_event_branding': False,
                'focus_summary': 'Prior reviewed negative retained under the stricter focus policy.',
                'source_review_context': 'old_ctx',
            }))
            gt = orpo3.load_ground_truth_by_id(d, cctx)
            self.assertEqual(gt['a']['route'], 'sponsor')
            self.assertEqual(gt['a']['primary_sponsors'], ['Major League Hacking'])
            self.assertEqual(gt['a']['evidence'], 'Red MLH banner behind table.')
            self.assertFalse(gt['a']['uninspected_migrated'])
            self.assertEqual(gt['b']['route'], 'none')
            self.assertEqual(gt['b']['evidence'], '')
            self.assertTrue(gt['b']['uninspected_migrated'])

    def test_load_gt_2025_respects_discovery_relevant_and_no_boilerplate(self):
        cctx = {'sponsors': ['Kardium', 'AMD'], 'name_equivalents': {}}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'merged.json'
            p.write_text(json.dumps({
                'images': [
                    {
                        'id': 'p1',
                        'discovery_relevant': True,
                        'discovery_companies': ['Kardium'],
                        'notes': '',
                    },
                    {
                        'id': 'p2',
                        'discovery_relevant': False,
                        'supported_companies': ['AMD'],
                        'notes': 'False alarm.',
                    },
                ]
            }))
            gt = orpo3.load_ground_truth_by_id(p, cctx)
            self.assertEqual(gt['p1']['route'], 'sponsor')
            self.assertEqual(gt['p1']['primary_sponsors'], ['Kardium'])
            self.assertEqual(gt['p1']['evidence'], '')
            self.assertEqual(gt['p2']['route'], 'none')
            self.assertEqual(gt['p2']['primary_sponsors'], [])

    def test_stage2_cli_accepts_overview_max_edge(self):
        help_text = s2.__doc__ or ''
        self.assertTrue(len(help_text) > 0)
        import subprocess
        res = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / 'stage2_sponsor_attribution.py'), '--help'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('--overview-max-edge', res.stdout)


if __name__ == '__main__':
    unittest.main()
