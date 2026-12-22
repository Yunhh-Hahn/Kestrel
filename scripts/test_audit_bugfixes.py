"""Regression tests for the 6 audit-report bug fixes."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import export_reference_candidates
import stage1_signal_fusion
from shared_reference_candidates import propose as propose_shared
from stage25_exemplar_rescue import _select_exemplar_crops, build_exemplar_bank
from stage3_meta_fusion import extract_candidate_features

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent


class AuditBugfixesTests(unittest.TestCase):
    def test_bug1_heic_exif_read_returns_timestamp_and_camera(self):
        heic_files = sorted((REPO_ROOT / 'Source Photos/2025').glob('*.[hH][eE][iI][cC]'))
        if not heic_files:
            self.skipTest('No HEIC fixtures available in Source Photos/2025')
        found_ts = False
        for path in heic_files[:5]:
            ts, cam = stage1_signal_fusion._read_exif_meta(str(path))
            if ts is not None and cam != '||':
                found_ts = True
                break
        self.assertTrue(found_ts, 'Expected at least one HEIC photo to yield EXIF timestamp and camera metadata')

    def test_bug2_exemplar_crops_retain_quarter_scale_crops(self):
        # 50 crops: 1 full (0), 9 half-scale (1..9), 40 quarter-scale (10..49)
        feats = np.arange(50 * 4, dtype=np.float32).reshape(50, 4)
        all_selected = _select_exemplar_crops(feats, max_exemplar_crops=None)
        self.assertEqual(all_selected.shape[0], 50)
        capped = _select_exemplar_crops(feats, max_exemplar_crops=10)
        self.assertEqual(capped.shape[0], 10)
        # Last selected crop must reach the quarter-scale range (index 49), not stop at index 9.
        self.assertTrue(np.array_equal(capped[-1], feats[-1]))

        manifest = {'auto_attributed': [{'id': 'a1', 'route': 'sponsor', 'primary_sponsors': ['Acme']}]}
        bank = build_exemplar_bank(manifest, {'a1': feats})
        self.assertEqual(bank['Acme'].shape[0], 50)

    def test_bug3_stage3_background_sample_uses_deferred_not_top_shortlist(self):
        packets = [
            {'id': f'top_{i}', 'file': f'/tmp/top_{i}.jpg', 'stage1_rank': i + 1, 'crop_source': 'none',
             'ocr_hits': [], 'visual_top5': [], 'product_hits': []}
            for i in range(4)
        ]
        deferred = [
            {'id': f'def_{i}', 'file': f'/tmp/def_{i}.jpg', 'stage1_rank': 10 + i}
            for i in range(60)
        ]
        raw_by_id = {
            'top_0': {'parsed': {'route': 'sponsor', 'primary_sponsors': ['Acme'], 'secondary_sponsors': [], 'confidence': 'high', 'evidence': 'Acme'}},
            'top_1': {'parsed': {'route': 'sponsor', 'primary_sponsors': ['Acme'], 'secondary_sponsors': [], 'confidence': 'high', 'evidence': 'Acme'}},
            'top_2': {'parsed': {'route': 'none', 'primary_sponsors': [], 'secondary_sponsors': [], 'confidence': 'high', 'evidence': 'none'}},
            'top_3': {'parsed': {'route': 'none', 'primary_sponsors': [], 'secondary_sponsors': [], 'confidence': 'high', 'evidence': 'none'}},
        }
        cctx = {'event': 'Test', 'sponsors': [{'name': 'Acme'}]}
        captured = {}

        def fake_guardrails(parsed, pkt, ctx):
            if parsed and parsed['route'] == 'sponsor':
                return {
                    'tier': 'auto_attributed', 'route': 'sponsor',
                    'primary_sponsors': parsed['primary_sponsors'], 'secondary_sponsors': [],
                    'folder': parsed['primary_sponsors'][0], 'corroborated': True,
                    'override_used': False, 'host_guard_triggered': False, 'off_list_rejected': False,
                }
            return {
                'tier': 'rejected', 'route': 'none', 'primary_sponsors': [], 'secondary_sponsors': [],
                'folder': None, 'corroborated': False,
                'override_used': False, 'host_guard_triggered': False, 'off_list_rejected': False,
            }

        def spy_compute_z(anchor_rows, target_ids, bg_ids, stage1_dir, **kwargs):
            captured['bg_ids'] = list(bg_ids)
            captured['max_exemplar_crops'] = kwargs.get('max_exemplar_crops')
            return {}

        with patch('stage25_exemplar_rescue.compute_exemplar_zscores', side_effect=spy_compute_z):
            extract_candidate_features(
                packets=packets, deferred_list=deferred, raw_by_id=raw_by_id, cctx=cctx,
                stage1_dir=Path('/tmp'), enable_exemplar_signal=True, enable_rep_face_signal=False,
                apply_guardrails_fn=fake_guardrails, canon_key_fn=lambda s: s.lower(),
            )
        self.assertIsNone(captured['max_exemplar_crops'])
        self.assertEqual(captured['bg_ids'][0], 'def_0')
        self.assertNotIn('top_2', captured['bg_ids'])

    def test_bug4_recompiled_ocr_binary_supports_new_flags(self):
        ocr_bin = SCRIPTS_DIR / 'ocr'
        ocr_src = SCRIPTS_DIR / 'ocr.swift'
        self.assertGreaterEqual(ocr_bin.stat().st_mtime, ocr_src.stat().st_mtime)
        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [str(ocr_bin), td, '--candidate-count', '2', '--language-correction', '--custom-word', 'Acme'],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            bad = subprocess.run(
                [str(ocr_bin), td, '--custom-word', 'Acme'],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn('--custom-word requires --language-correction', bad.stderr)

    def test_bug5_no_hardcoded_sponsor_facts(self):
        import stage2_sponsor_attribution
        self.assertFalse(hasattr(stage1_signal_fusion, 'GENERIC_OCR_STOP'))
        self.assertFalse(hasattr(stage2_sponsor_attribution, 'GENERIC_SAFETY_FLOOR_TERMS'))
        self.assertEqual(export_reference_candidates.DISPLAY, {'everysponsor': 'Every sponsor'})
        self.assertEqual(export_reference_candidates.safe_name('MLH'), 'MLH')
        self.assertEqual(export_reference_candidates.destinations({'shared_event_branding': False, 'food_indomie': 'YES', 'candidates': []}), [])
        # Verify optional generic_ocr_stop flows from context.json into build_safety_floor
        cctx = stage2_sponsor_attribution.compact_context({'event': 'Test', 'sponsors': [{'name': 'Cloud'}], 'generic_ocr_stop': ['Cloud']})
        self.assertEqual(cctx['generic_ocr_stop'], ['cloud'])
        sf_blocked = stage2_sponsor_attribution.build_safety_floor(
            [{'owner': 'Cloud', 'term': 'cloud', 'alnum_len': 5}], [], generic_ocr_stop=cctx['generic_ocr_stop'],
        )
        self.assertFalse(sf_blocked['eligible'])
        sf_allowed = stage2_sponsor_attribution.build_safety_floor(
            [{'owner': 'Cloud', 'term': 'cloud', 'alnum_len': 5}], [], generic_ocr_stop=(),
        )
        self.assertTrue(sf_allowed['eligible'])

    def test_bug6_shared_reference_z_branch_enforces_cosine_floor(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref_img = td / 'ref.png'
            Image.new('RGB', (32, 32), color=(100, 100, 100)).save(ref_img)

            # Reference unit vector = e0
            ref_vec = np.zeros((1, 768), dtype=np.float32)
            ref_vec[0, 0] = 1.0

            class _FixedEncoder:
                cache_signature = {'mock': '1'}
                def encode(self, imgs):
                    return ref_vec

            # 10 low-similarity photos (sim=0.10), 1 outlier noise photo (sim=0.40 -> high z, below 0.55 floor),
            # and 1 genuine match (sim=0.60 -> high z and >= 0.55 floor).
            sims = [0.10] * 10 + [0.40, 0.60]
            rows = []
            for idx, s in enumerate(sims):
                v = np.zeros((1, 768), dtype=np.float32)
                v[0, 0] = s
                v[0, 1] = float(np.sqrt(max(0.0, 1.0 - s * s)))
                ep = td / f'emb_{idx}.npz'
                np.savez(ep, features=v)
                rows.append({'id': f'p{idx}', 'embedding_file': str(ep), 'boxes': [[0, 0, 32, 32]]})

            rankings = {'images': rows}
            report = propose_shared(
                rankings,
                [{'file': str(ref_img), 'variant': 'shirt'}],
                _FixedEncoder(),
                td / 'cache',
                context_sha256='ctx',
                threshold=0.68,
                z_threshold=1.5,
                z_sim_floor=0.55,
            )
            by_id = {im['id']: im['candidates'] for im in report['images']}
            # p10 has sim=0.40 (below 0.55 floor) -> must NOT be admitted even with high z
            self.assertEqual(by_id['p10'], [])
            # p11 has sim=0.60 (>= 0.55 floor and high z) -> MUST be admitted
            self.assertEqual(len(by_id['p11']), 1)


if __name__ == '__main__':
    unittest.main()
