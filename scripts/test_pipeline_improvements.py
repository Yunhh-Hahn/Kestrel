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
            rep = recover_product_z_review(root, built, manifest, {}, cctx, hits_by_id=hits, blocked={'p005'})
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
        restored = restore_recheck_reviews(None, manifest, raw, {}, ctx, noms)
        self.assertEqual(restored, 1)
        self.assertEqual(manifest['needs_review'][0]['folder'], 'Acme')
        self.assertEqual(manifest['needs_review'][0]['review_reason'], 'recheck')


if __name__ == '__main__':
    unittest.main()
