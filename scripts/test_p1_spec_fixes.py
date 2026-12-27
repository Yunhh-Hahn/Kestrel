"""Regression tests for P1 Stage 1, OCR, Stage 2, Stage 2.5, rep-face, and Stage 3 fixes."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from ocr_reference_candidates import proposals
from rep_face_rescue import FaceEmbedder, build_rep_face_bank, filter_roaming_reps
from stage1_signal_fusion import _read_exif_meta, build_fused_shortlist, compute_family_evidence
from stage2_sponsor_attribution import (
    apply_guardrails,
    attach_lora_adapter,
    build_system_prompt,
    cache_key_for,
    can_skip_burst_sibling,
    compact_context,
    select_evidence_crop,
)
from stage25_exemplar_rescue import compute_exemplar_zscores
from stage3_meta_fusion import calibrate_conformal_thresholds, emeans_rescue_rejected


class P1SpecFixTests(unittest.TestCase):
    def test_exif_prefers_datetime_original_and_empty_cam(self):
        class FakeExif(dict):
            def get_ifd(self, tag):
                return {36867: '2025:10:04 12:00:00'} if tag == 0x8769 else {}

        class FakeImg:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def getexif(self):
                return FakeExif({306: '2025:10:05 22:00:00'})

        with mock.patch('stage1_signal_fusion.is_heif', return_value=False), \
             mock.patch('stage1_signal_fusion.Image.open', return_value=FakeImg()):
            ts, cam = _read_exif_meta('/fake/photo.jpg')
        self.assertIsNotNone(ts)
        self.assertEqual(cam, '')
        from datetime import datetime
        self.assertEqual(ts, datetime(2025, 10, 4, 12, 0, 0).timestamp())

    def test_round_robin_shortlist_prevents_alphabetical_starvation(self):
        order = ['a1', 'a2', 'a3', 'z1', 'z2']
        fusion = {
            'shared_ids': set(),
            'multi_ocr_ids': set(),
            'per_sponsor_ranked': {
                'Alpha': [(1.0, 2, 'a1'), (0.9, 2, 'a2'), (0.8, 2, 'a3')],
                'Zulu': [(1.0, 2, 'z1'), (0.9, 2, 'z2')],
            },
        }
        selected, _, _ = build_fused_shortlist(order, fusion, shortlist_fraction=0.6, per_sponsor_quota=3)
        self.assertIn('a1', selected)
        self.assertIn('z1', selected)
        self.assertEqual(len(selected), 3)

    def test_short_exact_ocr_votes_in_family_count(self):
        M_z = np.array([[0.0]])
        fusion = compute_family_evidence(
            ['p1'],
            ['AMD'],
            M_z,
            {'p1': [{'owner': 'AMD', 'term': 'amd', 'alnum_len': 3, 'exact_token': True, 'height': 0.05}]},
            {},
            {},
        )
        self.assertEqual(fusion['family_counts'].get(('p1', 'AMD')), 2)

    def test_ocr_blocks_interior_five_letter_false_matches(self):
        ctx = {'sponsors': [{'name': 'Intel'}, {'name': 'Shell'}]}
        def img(text):
            return {'id': 'p1', 'source_sha256': 's', 'rotations': [{
                'rotation_clockwise': 0,
                'text': [{'text': text, 'confidence': 0.9, 'box_in_region': [0.1, 0.1, 0.2, 0.1], 'region_index': 0}],
            }]}
        self.assertEqual(proposals(img('Artificial Intelligence'), ctx)['candidates'], [])
        self.assertEqual(proposals(img('seashells by the shore'), ctx)['candidates'], [])
        self.assertEqual([c['name'] for c in proposals(img('Intel Inside'), ctx)['candidates']], ['Intel'])

    def test_ranker_hint_crop_fallback(self):
        box, src = select_evidence_crop(
            [], [],
            [{'owner': 'Defang', 'z_score': 0.96, 'crop_box': [10, 10, 100, 100]}],
            1000, 1000,
            z_min=2.0,
            ranker_hint={'owner': 'Defang', 'crop_box': [20, 20, 120, 120], 'margin_z': 0.64},
        )
        self.assertEqual(box, [20, 20, 120, 120])
        self.assertEqual(src, 'ranker_hint:Defang')

    def test_burst_skip_vetoes_visual_shared_and_low_conf(self):
        rep_ok = {'parsed': {'route': 'none', 'primary_sponsors': [], 'secondary_sponsors': [], 'confidence': 'high'}, 'logprob_margins': {'route_sponsor_vs_none': -3.0}}
        rep_pkt = {'safety_floor': {'eligible': False}}
        sib_plain = {'safety_floor': {'eligible': False}, 'ocr_hits': [], 'product_hits': [], 'shared_hits': [], 'crop_source': 'none', 'visual_top5': [{'z_score': 0.5}]}
        self.assertTrue(can_skip_burst_sibling(sib_plain, rep_pkt, rep_ok))

        sib_vis = dict(sib_plain, crop_source='visual_z:T1')
        self.assertFalse(can_skip_burst_sibling(sib_vis, rep_pkt, rep_ok))

        sib_shared = dict(sib_plain, shared_hits=[{'owner': 'Every sponsor'}])
        self.assertFalse(can_skip_burst_sibling(sib_shared, rep_pkt, rep_ok))

        rep_weak = {'parsed': {'route': 'none', 'primary_sponsors': [], 'secondary_sponsors': [], 'confidence': 'low'}}
        self.assertFalse(can_skip_burst_sibling(sib_plain, rep_pkt, rep_weak))

        rep_borderline = {'parsed': {'route': 'none', 'primary_sponsors': [], 'secondary_sponsors': [], 'confidence': 'high'}, 'logprob_margins': {'route_sponsor_vs_none': -0.3}}
        self.assertFalse(can_skip_burst_sibling(sib_plain, rep_pkt, rep_borderline))

    def test_guardrails_sap_several_can_and_rule4c(self):
        cctx = {
            'sponsors': ['AMD', 'SAP', 'Major League Hacking'],
            'host_names': ['StormHacks'],
            'partner_display_mappings': {'ElevenLabs': 'Major League Hacking'},
            'opt_out_sponsors': [],
        }
        pkt = {'ocr_hits': [], 'product_hits': [], 'shared_hits': [], 'visual_top5': [], 'family_counts': {}}

        # "has a purple" must NOT match SAP
        d1 = apply_guardrails({
            'evidence': 'T-shirt has a purple AMD logo on the front.',
            'route': 'sponsor', 'primary_sponsors': ['AMD'], 'secondary_sponsors': [], 'confidence': 'high',
        }, pkt, cctx)
        self.assertEqual(d1['route'], 'sponsor')
        self.assertEqual(d1['primary_sponsors'], ['AMD'])

        # "Several people wearing StormHacks t-shirts" must NOT auto-route Every sponsor
        d2 = apply_guardrails({
            'evidence': 'Several people wearing StormHacks t-shirts.',
            'route': 'every_sponsor', 'primary_sponsors': [], 'secondary_sponsors': [], 'confidence': 'high',
        }, pkt, cctx)
        self.assertNotEqual(d2['tier'], 'auto_attributed')

        # Rule 4c must NOT turn a multi-sponsor grid slide into a single partner
        d3 = apply_guardrails({
            'evidence': 'Projected sponsor grid slide showing ElevenLabs, AMD, and other sponsors.',
            'route': 'every_sponsor', 'primary_sponsors': [], 'secondary_sponsors': [], 'confidence': 'high',
        }, pkt, cctx)
        self.assertEqual(d3['route'], 'every_sponsor')

        # Rule 4c converting none -> sponsor must NOT stay high confidence auto_attributed
        pkt_ocr = dict(pkt, family_counts={'Major League Hacking': 2})
        d4 = apply_guardrails({
            'evidence': 'Laptop on a table showing ElevenLabs website.',
            'route': 'none', 'primary_sponsors': [], 'secondary_sponsors': [], 'confidence': 'high',
        }, pkt_ocr, cctx)
        self.assertEqual(d4['route'], 'sponsor')
        self.assertEqual(d4['tier'], 'needs_review')

    def test_exemplar_zscore_excludes_self_match(self):
        rng = np.random.default_rng(0)
        v1 = rng.standard_normal((1, 8)).astype(np.float32)
        v1 /= np.linalg.norm(v1)
        v2 = rng.standard_normal((1, 8)).astype(np.float32)
        v2 /= np.linalg.norm(v2)
        v3 = rng.standard_normal((1, 8)).astype(np.float32)
        v3 /= np.linalg.norm(v3)
        bg = {}
        for i in range(6):
            b = rng.standard_normal((1, 8)).astype(np.float32)
            bg[f'bg{i}'] = b / np.linalg.norm(b)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            all_vecs = {'a1': v1, 'a2': v2, 'a3': v3, **bg}
            rank_imgs = []
            for pid, vec in all_vecs.items():
                ep = td / f'{pid}.npz'
                np.savez(ep, features=vec)
                rank_imgs.append({'id': pid, 'embedding_file': str(ep)})
            (td / 'rankings.json').write_text(__import__('json').dumps({'images': rank_imgs}))
            anchors = [
                {'id': 'a1', 'primary_sponsors': ['Acme']},
                {'id': 'a2', 'primary_sponsors': ['Acme']},
                {'id': 'a3', 'primary_sponsors': ['Acme']},
            ]
            zs = compute_exemplar_zscores(anchors, ['a1', 'a2', 'a3'], list(bg.keys()), td, min_anchors=2)
            # Without self-match, orthogonal random anchors must NOT score huge positive z
            self.assertLess(zs['a1']['Acme'], 3.0)

    def test_rep_face_backend_and_roaming_negative_exclusion(self):
        emb = FaceEmbedder(backend='insightface_buffalo_l')
        self.assertEqual(emb._resolve_backend(), 'insightface_buffalo_l')

        v = np.zeros(8, dtype=np.float32)
        v[0] = 1.0
        auto_rows = [
            {'id': f'p{i}', 'route': 'sponsor', 'primary_sponsors': ['Acme']}
            for i in range(3)
        ]
        embs = {f'p{i}': np.stack([v]) for i in range(3)}
        for i in range(3):
            embs[f'n{i}'] = np.stack([v])
        self.assertIn('Acme', build_rep_face_bank(auto_rows, embs, min_anchor_appearances=3))
        self.assertEqual(
            build_rep_face_bank(
                auto_rows, embs, min_anchor_appearances=3,
                negative_face_ids=['n0', 'n1', 'n2'],
            ),
            {},
        )
        # filter_roaming_reps drops roaming auto-discovered reps but preserves user_headshot seeds
        bank = {
            'Acme': [
                {'centroid': v, 'anchor_count': 3, 'anchor_ids': ['p0', 'p1', 'p2']},
                {'centroid': v, 'anchor_count': 1, 'anchor_ids': ['hs0'], 'source': 'user_headshot'},
            ]
        }
        filtered = filter_roaming_reps(bank, embs, ['n0', 'n1', 'n2'])
        self.assertEqual(len(filtered['Acme']), 1)
        self.assertEqual(filtered['Acme'][0].get('source'), 'user_headshot')

    def test_conformal_thresholds_fail_closed(self):
        probs = np.array([0.99, 0.98, 0.97, 0.96])
        y = np.array([0, 0, 0, 0])
        gate = np.array([True, True, True, True])
        t_auto, t_rev = calibrate_conformal_thresholds(probs, y, gate)
        self.assertGreater(t_auto, 1.0)
        self.assertGreater(t_rev, 1.0)

    def test_conformal_thresholds_recheck_ties_clamps_and_rounding(self):
        for positive, negative in ((.9, .9), (.99, .96), (.82222, .82221)):
            threshold, _ = calibrate_conformal_thresholds(
                [positive] * 20 + [negative] * 20, [1] * 20 + [0] * 20, [True] * 40)
            self.assertGreater(threshold, 1.)

    def test_emeans_rescue_skips_verified_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            basis = np.eye(256, dtype=np.float32)
            np.savez(td / 'match.npz', features=basis[:1])
            np.savez(td / 'noise.npz', features=basis[1:2])
            rows = [dict(id=str(i), file=str(i), stage1_rank=i, crop_source='none') for i in range(25)]
            idx = [dict(id=i, embedding_file=str(td / ('match.npz' if i in ('0', 'a') else 'noise.npz')))
                   for i in ['a', *(row['id'] for row in rows)]]
            (td / 'embedding-index.json').write_text(json.dumps(dict(images=idx)))
            anchors = [dict(id='a', route='sponsor', primary_sponsors=['Acme'])]
            rescued, _, _ = emeans_rescue_rejected(anchors, rows, td)
            self.assertEqual([r['id'] for r in rescued], ['0'])
            for change in (dict(route='verified_none'), dict(route='stage2_skipped'), dict(named_only_excluded=True)):
                trial = [dict(rows[0], **change), *rows[1:]]
                rescued, remaining, _ = emeans_rescue_rejected(anchors, trial, td)
                self.assertFalse(rescued)
                self.assertEqual(remaining, trial)

    def test_attach_lora_alpha_zero_skips_wrapping(self):
        with tempfile.TemporaryDirectory() as td:
            ap = Path(td) / 'lora.safetensors'
            ap.write_bytes(b'')
            ap.with_suffix('.json').write_text('{"rank": 16, "alpha": 32.0, "layer_start": 0}')
            class DummyModel:
                def freeze(self):
                    raise AssertionError('Should not wrap or freeze when lora_alpha == 0.0')
            meta = attach_lora_adapter(DummyModel(), ap, 0.0, None)
            self.assertEqual(meta['rank'], 16)

    def test_generic_ocr_stop_excluded_from_vlm_prompt_and_cache_key(self):
        ctx_base = {'event': 'Test', 'sponsors': [{'name': 'Acme'}]}
        ctx_stop = {'event': 'Test', 'sponsors': [{'name': 'Acme'}], 'generic_ocr_stop': ['cloud', 'safety']}
        c_base = compact_context(ctx_base)
        c_stop = compact_context(ctx_stop)
        self.assertIn('generic_ocr_stop', c_stop)
        self.assertNotIn('generic_ocr_stop', build_system_prompt(c_stop))
        pkt = {'id': 'abc', 'ocr_lines': [], 'evidence_crop': None}
        self.assertEqual(cache_key_for(pkt, c_base, 'rev', {}), cache_key_for(pkt, c_stop, 'rev', {}))


if __name__ == '__main__':
    unittest.main()
