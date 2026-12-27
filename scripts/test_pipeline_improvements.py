"""Unit tests for product z-score Review routing, evidence-crop exemplar banks,
also_check suggestions, queue expansion, blocked-rejection safeguarding,
multi-primary rep_face_match export, and recheck fallback without review_buffer.
"""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from review_recovery import restore_recheck_reviews
from select_context_review_queue import select as select_review_queue
from stage25_exemplar_rescue import _filter_tiles_by_evidence_crop, build_exemplar_bank
from stage2_sponsor_attribution import sponsor_folders
from stage3_unified_router import (
    attach_also_check_suggestions,
    recover_product_z_review,
    route_and_fuse_album,
    score_verified_product_z,
)


def _save_vec(path, arr):
    np.savez_compressed(path, features=arr.astype(np.float32))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PipelineImprovementsTests(unittest.TestCase):
    def test_product_z_review_cosine_floor_cap_blocked_and_immutability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            dim = 768
            ref_vec = np.zeros((1, dim), dtype=np.float32)
            ref_vec[0, 0] = 1.0
            ref_path = root / 'ref.npz'
            ref_sha = _save_vec(ref_path, ref_vec)

            embeddings = {}
            boxes = [[0, 0, 100, 100], [10, 10, 60, 60]]
            ranking_images = []
            for idx in range(60):
                pid = f'p{idx:03d}'
                v = rng.normal(0, 0.05, size=(2, dim)).astype(np.float32)
                v = v / np.linalg.norm(v, axis=1, keepdims=True)
                if idx in (0, 1, 2, 3, 5):
                    vec = np.zeros(dim, dtype=np.float32)
                    vec[0] = 0.72
                    vec[1] = np.sqrt(1.0 - 0.72 ** 2)
                    v[1] = vec
                elif idx == 4:
                    vec = np.zeros(dim, dtype=np.float32)
                    vec[0] = 0.60
                    vec[1] = np.sqrt(1.0 - 0.60 ** 2)
                    v[1] = vec
                ep = root / f'{pid}.npz'
                _save_vec(ep, v)
                embeddings[pid] = str(ep)
                ranking_images.append({'id': pid, 'embedding_file': str(ep), 'boxes': boxes})

            (root / 'rankings.json').write_text(json.dumps({'images': ranking_images}))
            (root / 'product-candidates.json').write_text(json.dumps({
                'references': [{
                    'name': 'Acme',
                    'kind': 'product',
                    'variant': 'Acme bowl',
                    'visually_verified': True,
                    'sha256': 'ref-src-sha',
                    'embedding_file': str(ref_path),
                    'embedding_sha256': ref_sha,
                }],
            }))
            cctx = {'sponsors': ['Acme', 'Other'], 'opt_out_sponsors': [], 'product_mappings': {}}
            built = {'embedding_by_id': embeddings}
            hits, meta = score_verified_product_z(root, built, cctx, z_threshold=3.0, cos_floor=0.65, max_per_ref=10)
            self.assertEqual(meta['refs'], 1)
            self.assertIn('p000', hits)
            self.assertIn('p003', hits)
            self.assertIn('p005', hits)
            self.assertNotIn('p004', hits)
            self.assertGreaterEqual(hits['p003'][0]['z'], 3.0)

            manifest = {
                'auto_attributed': [{
                    'id': 'p000', 'file': str(root / 'p000.jpg'), 'tier': 'auto_attributed',
                    'route': 'sponsor', 'folder': 'Other', 'primary_sponsors': ['Other'],
                    'secondary_sponsors': [], 'evidence': 'Other booth',
                }],
                'needs_review': [
                    {
                        'id': 'p001', 'file': str(root / 'p001.jpg'), 'tier': 'needs_review',
                        'route': 'sponsor', 'folder': 'Other', 'primary_sponsors': ['Other'],
                        'secondary_sponsors': [], 'evidence': 'Other logo',
                    },
                    {
                        'id': 'p002', 'file': str(root / 'p002.jpg'), 'tier': 'needs_review',
                        'route': 'uncertain', 'folder': 'Company unresolved', 'primary_sponsors': [],
                        'secondary_sponsors': [], 'evidence': 'unclear',
                    },
                    {
                        'id': 'p006', 'file': str(root / 'p006.jpg'), 'tier': 'needs_review',
                        'route': 'every_sponsor', 'folder': 'Every sponsor', 'primary_sponsors': [],
                        'secondary_sponsors': [], 'evidence': 'sponsor grid',
                    },
                ],
                'rejected': [
                    {
                        'id': 'p003', 'file': str(root / 'p003.jpg'), 'tier': 'rejected',
                        'route': 'none', 'folder': None, 'primary_sponsors': [],
                        'secondary_sponsors': [], 'evidence': 'none',
                    },
                    {
                        'id': 'p005', 'file': str(root / 'p005.jpg'), 'tier': 'rejected',
                        'route': 'verified_none', 'folder': None, 'primary_sponsors': [],
                        'secondary_sponsors': [], 'evidence': 'rejected by 9B',
                    },
                ],
                'folder_counts': {'needs_review': {}},
            }
            rep = recover_product_z_review(root, built, manifest, cctx, hits_by_id=hits, blocked={'p005'})
            self.assertEqual(rep['added'], 1)
            self.assertEqual(rep['named'], 1)
            self.assertEqual(manifest['auto_attributed'][0]['folder'], 'Other')
            self.assertEqual(manifest['needs_review'][0]['folder'], 'Other')
            self.assertEqual(manifest['needs_review'][1]['folder'], 'Acme')
            self.assertEqual(manifest['needs_review'][-1]['id'], 'p003')
            self.assertEqual(manifest['needs_review'][-1]['folder'], 'Acme')
            # p005 was blocked (9B verified_none) and must stay rejected.
            self.assertEqual([r['id'] for r in manifest['rejected']], ['p005'])

            # Every sponsor row with a verified product hit now gets an also_check chip too.
            hits['p006'] = [{'sponsor': 'Acme', 'z': 3.5, 'cos': 0.72, 'crop': [0, 0, 10, 10], 'variant': 'Acme bowl'}]
            ac = attach_also_check_suggestions(manifest, hits, {}, cctx)
            self.assertEqual(ac['annotated'], 3)
            self.assertEqual(manifest['auto_attributed'][0]['also_check'][0]['sponsor'], 'Acme')
            self.assertEqual(manifest['auto_attributed'][0]['tier'], 'auto_attributed')
            self.assertEqual(manifest['auto_attributed'][0]['folder'], 'Other')
            self.assertEqual(manifest['needs_review'][2]['also_check'][0]['sponsor'], 'Acme')

    def test_product_z_caps_both_overflowing_bands_before_display_rounding(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            def vector(name, cosine):
                path = root / f'{name}.npz'
                _save_vec(path, np.array([[cosine, np.sqrt(1 - cosine ** 2)]]))
                return str(path)
            reference = vector('reference', 1.)
            ref = dict(name='Acme', kind='product', visually_verified=True, variant='Bowl',
                       embedding_file=reference, embedding_sha256=hashlib.sha256(Path(reference).read_bytes()).hexdigest())
            (root / 'product-candidates.json').write_text(json.dumps(dict(references=[ref])))
            strong, secondary, bg = vector('strong', .9), vector('secondary', .72), vector('bg', 0.)
            files = {str(i): strong if i < 25 else secondary if i < 50 else bg for i in range(499)}
            (root / 'rankings.json').write_text(json.dumps(dict(images=[dict(id=i) for i in files])))
            ctx = dict(sponsors=['Acme'])
            built = dict(embedding_by_id=files)
            hits, info = score_verified_product_z(root, built, ctx)
            self.assertEqual(info['cap_per_ref'], 14)
            self.assertEqual(len(hits), 28)
            self.assertEqual(sum(rows[0]['z'] >= 3 for rows in hits.values()), 14)
            self.assertEqual(sum(2.5 <= rows[0]['z'] < 3 for rows in hits.values()), 14)
            for i in range(50):
                files[str(i)] = strong
            hits, info = score_verified_product_z(root, built, ctx)
            self.assertEqual(len(hits), 14)
            self.assertEqual(info['candidates'], 0)
            self.assertTrue(all(2.995 < rows[0]['z'] < 3 for rows in hits.values()))
            self.assertEqual(score_verified_product_z(root, built, dict(ctx, opt_out_sponsors=['ACME']))[0], {})

    def test_weak_product_suggestion_requires_guarded_model_secondary(self):
        ctx = dict(sponsors=['Acme', 'Other', 'Rival'], name_equivalents={'AC': 'Acme'})
        raw = {'p': dict(parsed=dict(route='sponsor', primary_sponsors=['Other'], secondary_sponsors=['AC']))}
        row = dict(id='p', folder='Other', primary_sponsors=['Other'], secondary_sponsors=['Rival'])
        hits = {'p': [dict(sponsor=s, cos=.72, z=2.99, crop=[]) for s in ('Acme', 'Rival')]}
        attach_also_check_suggestions(dict(needs_review=[row]), hits, raw, ctx)
        self.assertEqual([h['sponsor'] for h in row['also_check']], ['Acme'])

    def test_evidence_crop_exemplar_bank_excludes_background_tiles(self):
        feats = np.arange(16, dtype=np.float32).reshape(4, 4)
        boxes = [
            [0, 0, 100, 100],
            [0, 0, 40, 40],
            [60, 60, 100, 100],
            [10, 10, 50, 50],
        ]
        filtered = _filter_tiles_by_evidence_crop(feats, boxes, [5, 5, 45, 45])
        self.assertEqual(filtered.shape, (2, 4))
        np.testing.assert_array_equal(filtered, feats[[1, 3]])

        manifest = {'auto_attributed': [{'id': 'a1', 'route': 'sponsor', 'primary_sponsors': ['Acme']}]}
        bank_filtered = build_exemplar_bank(
            manifest, {'a1': feats}, boxes_by_id={'a1': boxes}, evidence_crops_by_id={'a1': [5, 5, 45, 45]},
        )
        np.testing.assert_array_equal(bank_filtered['Acme'], feats[[1, 3]])
        bank_legacy = build_exemplar_bank(manifest, {'a1': feats})
        np.testing.assert_array_equal(bank_legacy['Acme'], feats)
        # Disjoint, missing or mismatched crop metadata preserves the original bank.
        for evidence, bounds in [([120, 120, 150, 150], boxes), (None, boxes), ([0, 0, 10, 10], boxes[:-1])]:
            bank = build_exemplar_bank(manifest, {'a1': feats}, boxes_by_id={'a1': bounds},
                                       evidence_crops_by_id={'a1': evidence})
            np.testing.assert_array_equal(bank['Acme'], feats)
        np.testing.assert_array_equal(_filter_tiles_by_evidence_crop(
            feats, boxes, [2, 39, 5, 41], min_cover=.99, fallback_top_k=1), feats[[1]])

    def test_select_review_queue_expands_budget_for_logo_dense_albums(self):
        ids = [f'i{k}' for k in range(10)]
        protected = ids[:6]  # 60% > 35% requested fraction
        tail = ids[6:]
        ranking = {'ids': ids, 'protected': protected, 'graph_order': tail}
        ocr = {
            'images': [
                {'id': pid, 'source_sha256': pid, 'rotations': [{'text': []}]}
                for pid in ids
            ],
        }
        ctx = {'sponsors': ['Acme'], 'host_names': []}
        q = select_review_queue(ranking, ctx, ocr, 0.35)
        self.assertEqual(q['review_count'], 6)
        self.assertEqual(set(q['review_ids']), set(protected))

    def test_shared_decisions_suppress_names_before_rescue_in_both_modes(self):
        ctx = dict(sponsors=['Acme', 'Other'])
        base = dict(file='unused', stage1_rank=1, crop_source='none', shared_hits=[{}])
        packets = [dict(base, id='burst', burst_only=True), dict(base, id='vgr'),
                   dict(base, id='grid', shared_hits=[]),
                   dict(base, id='escalated', safety_floor=dict(eligible=True, sponsors=['Acme']),
                        ocr_hits=[dict(owner='Acme', alnum_len=8)])]
        shared = dict(parsed=dict(route='every_sponsor', confidence='high', evidence='A sponsor grid'))
        negative = dict(parsed=dict(route='none', confidence='high', evidence='Nothing'))
        raw = dict(burst=shared, grid=shared, vgr=negative, escalated=negative)
        kwargs = dict(schema_version='test', album_size=5, packets=packets,
                      deferred_list=[dict(base, id='limited', route='stage2_skipped')],
                      raw_by_id=raw, cctx=ctx, vgr_by_id={'vgr': dict(lineup_pick='Every sponsor')},
                      esc_by_id={'escalated': shared}, enable_rep_face_fusion=True)
        from unittest.mock import patch
        for mode in ('rules', 'meta'):
            face_hits = {i: ('Acme', .98, 3) for i in (*raw, 'limited')}
            with patch('rep_face_rescue.representative_matches', return_value=(face_hits, dict(backend='test'))):
                m, _ = route_and_fuse_album(**kwargs, fusion_mode=mode)
                self.assertEqual([r['id'] for r in m['auto_attributed']], ['escalated'])
                self.assertEqual({r['id'] for r in m['needs_review']}, {'burst', 'vgr', 'grid'})
                for r in m['needs_review'] + m['auto_attributed']:
                    self.assertEqual(r['folder'], 'Every sponsor')
                    self.assertEqual(r['burst_only'], r['id'] == 'burst')
                    self.assertFalse(r['collision'])
                    self.assertTrue(r['meta_source'])
                self.assertEqual(m['rejected'][0]['route'], 'stage2_skipped')
                m, _ = route_and_fuse_album(**kwargs, fusion_mode=mode, named_only=True)
                self.assertEqual({r['id'] for r in m['rejected'] if r.get('named_only_excluded')}, set(raw))
                hits = {i: [dict(sponsor='Acme', z=7., cos=.9, crop=[])] for i in face_hits}
                report = recover_product_z_review(None, {}, m, ctx, hits_by_id=hits)
                self.assertEqual(report['added'], 0)
                self.assertEqual(len(m['rejected']), 5)

    def test_top_secondary_cannot_duplicate_ready_or_win_from_ocr(self):
        ctx = dict(sponsors=['Alpha', 'Beta'])
        pkt = dict(id='p', file='unused', stage1_rank=1, crop_source='none',
                   safety_floor=dict(eligible=True, sponsors=['Beta']), ocr_hits=[dict(owner='Beta', alnum_len=8)],
                   visual_top5=[dict(owner='Beta', z_score=6.)], family_counts={'Alpha': 2})
        raw = dict(p=dict(parsed=dict(route='sponsor', confidence='high', evidence='Alpha booth',
                                      primary_sponsors=['Alpha'], secondary_sponsors=['Beta'])))
        from stage3_meta_fusion import DEFAULT_META_MODEL
        model = dict(DEFAULT_META_MODEL, bias=2., weights=[0., 0., 0., 2.] + [0.] * 8)
        m, _ = route_and_fuse_album(schema_version='test', album_size=1, packets=[pkt], deferred_list=[],
                                    raw_by_id=raw, vgr_by_id={}, esc_by_id={}, cctx=ctx, meta_model=model)
        winner = m['auto_attributed'][0]
        self.assertEqual(winner['primary_sponsors'], ['Alpha'])
        self.assertEqual(winner['secondary_sponsors'], ['Beta'])
        self.assertEqual(winner['model_secondaries'], ['Beta'])

    def test_partner_display_downgrade_survives_rules_verification(self):
        ctx = dict(sponsors=['Alpha'], partner_display_mappings={'Example': 'Alpha'})
        pkt = dict(id='p', file='unused', stage1_rank=1, crop_source='none')
        mapped = dict(parsed=dict(route='none', evidence='Example booth', confidence='high'))
        named = dict(parsed=dict(route='sponsor', primary_sponsors=['Alpha'], evidence='Alpha', confidence='high'))
        for first, verifier in ((mapped, named), (named, mapped)):
            m, _ = route_and_fuse_album(schema_version='test', album_size=1, packets=[pkt], deferred_list=[],
                                        raw_by_id={'p': first}, vgr_by_id={}, esc_by_id={}, cctx=ctx,
                                        verify_by_id={'p': verifier}, fusion_mode='rules')
            self.assertFalse(m['auto_attributed'])
            self.assertEqual(m['needs_review'][0]['confidence'], 'medium' if first is mapped else 'high')

    def test_sponsor_folders_expands_multi_primary_rep_face_match(self):
        row = {'route': 'rep_face_match', 'folder': 'RBC', 'primary_sponsors': ['RBC', 'Huawei']}
        self.assertEqual(sponsor_folders(row), ['RBC', 'Huawei'])

    def test_restore_recheck_reviews_works_with_empty_buffer(self):
        row = {
            'id': 'r1', 'file': '/tmp/r1.jpg', 'tier': 'rejected', 'route': 'none',
            'folder': None, 'primary_sponsors': [], 'secondary_sponsors': [],
            'confidence': 'high', 'evidence': 'none',
        }
        manifest = {'rejected': [row], 'needs_review': [], 'folder_counts': {'needs_review': {}}}
        raw = {'r1': {'raw': '{}', 'parsed': {'route': 'none', 'primary_sponsors': [], 'secondary_sponsors': []}}}
        ctx = {'sponsors': ['Acme'], 'opt_out_sponsors': [], 'host_names': [], 'organizer_names': []}
        noms = {'r1': {'product': ('Acme', 5.2, 3)}}
        restored = restore_recheck_reviews(manifest, raw, {}, ctx, noms)
        self.assertEqual(restored, 1)
        self.assertEqual(manifest['needs_review'][0]['folder'], 'Acme')
        self.assertEqual(manifest['needs_review'][0]['review_reason'], 'recheck')


if __name__ == '__main__':
    unittest.main()
