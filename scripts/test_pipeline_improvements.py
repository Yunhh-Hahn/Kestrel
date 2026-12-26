"""Unit tests for product z-score Review routing, evidence-crop exemplar banks,
also_check suggestions, protected-head ordering, and prewarmed fast-track precedence.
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

from stage25_exemplar_rescue import _filter_tiles_by_evidence_crop, build_exemplar_bank
from stage2_sponsor_attribution import _order_protected_head_evidence_first, prewarm_ocr_vlm_cache
from stage3_unified_router import (
    attach_also_check_suggestions,
    recover_product_z_review,
    score_verified_product_z,
)


def _save_vec(path, arr):
    np.savez_compressed(path, features=arr.astype(np.float32))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PipelineImprovementsTests(unittest.TestCase):
    def test_product_z_review_cosine_floor_cap_and_immutability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(7)
            dim = 768
            # Reference vector along axis 0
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
                # p000: high cosine & z (Ready, must stay untouched)
                # p001: high cosine & z (named Review, must stay untouched)
                # p002: high cosine & z (Company unresolved -> named Steve's)
                # p003: high cosine & z (rejected -> needs_review Steve's)
                # p004: z >= 3 but low cosine (0.50 < 0.58) -> MUST BE FILTERED OUT
                if idx in (0, 1, 2, 3):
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
                ],
                'rejected': [{
                    'id': 'p003', 'file': str(root / 'p003.jpg'), 'tier': 'rejected',
                    'route': 'none', 'folder': None, 'primary_sponsors': [],
                    'secondary_sponsors': [], 'evidence': 'none',
                }],
                'folder_counts': {'needs_review': {}},
            }
            rep = recover_product_z_review(root, built, manifest, {}, cctx, hits_by_id=hits)
            self.assertEqual(rep['added'], 1)
            self.assertEqual(rep['named'], 1)
            self.assertEqual(manifest['auto_attributed'][0]['folder'], 'Other')
            self.assertEqual(manifest['needs_review'][0]['folder'], 'Other')
            self.assertEqual(manifest['needs_review'][1]['folder'], 'Acme')
            self.assertEqual(manifest['needs_review'][2]['id'], 'p003')
            self.assertEqual(manifest['needs_review'][2]['folder'], 'Acme')

            ac = attach_also_check_suggestions(manifest, hits, {}, cctx)
            self.assertEqual(ac['annotated'], 2)
            self.assertEqual(manifest['auto_attributed'][0]['also_check'][0]['sponsor'], 'Acme')
            self.assertEqual(manifest['auto_attributed'][0]['tier'], 'auto_attributed')
            self.assertEqual(manifest['auto_attributed'][0]['folder'], 'Other')

    def test_evidence_crop_exemplar_bank_excludes_background_tiles(self):
        feats = np.arange(16, dtype=np.float32).reshape(4, 4)
        boxes = [
            [0, 0, 100, 100],   # 0: full frame (excluded when evidence crop exists)
            [0, 0, 40, 40],     # 1: overlaps evidence_crop [5, 5, 45, 45]
            [60, 60, 100, 100], # 2: background (zero overlap)
            [10, 10, 50, 50],   # 3: overlaps evidence_crop [5, 5, 45, 45]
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

    def test_protected_head_ordering_leaves_tail_unchanged(self):
        pkts = [
            {'id': 'weak_h1', 'ocr_hits': [], 'product_hits': [], 'shared_hits': [], 'visual_top5': [{'z_score': 0.5}]},
            {'id': 'ocr_h2', 'ocr_hits': [{'owners': ['Acme']}], 'product_hits': [], 'shared_hits': [], 'visual_top5': []},
            {'id': 'vis_h3', 'ocr_hits': [], 'product_hits': [], 'shared_hits': [], 'visual_top5': [{'z_score': 2.5}]},
            {'id': 'tail_1', 'ocr_hits': [], 'product_hits': [], 'shared_hits': [], 'visual_top5': []},
            {'id': 'tail_2', 'ocr_hits': [{'owners': ['Acme']}], 'product_hits': [], 'shared_hits': [], 'visual_top5': []},
        ]
        # album_size=20, head_percent=15 -> head=3
        ordered = _order_protected_head_evidence_first(pkts, 20, 15)
        self.assertEqual([p['id'] for p in ordered], ['ocr_h2', 'vis_h3', 'weak_h1', 'tail_1', 'tail_2'])

    def test_prewarm_ocr_vlm_cache_resolves_model_dir_name(self):
        import threading

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / 'mock-rev-123'
            model_dir.mkdir()
            ctx_path = root / 'context.json'
            ctx_path.write_text(json.dumps({
                'event': 'Test Event',
                'sponsors': ['Acme'],
                'host_names': ['Host'],
                'name_equivalents': {},
                'product_mappings': {},
            }))
            result = prewarm_ocr_vlm_cache(
                inputs_manifest={'images': []},
                ocr_readings={'images': []},
                context_path=ctx_path,
                model_path=model_dir,
                cache_dir=root / 'cache',
                stop_event=threading.Event(),
            )
            self.assertEqual(result, {'prewarmed': 0, 'candidates': 0})


if __name__ == '__main__':
    unittest.main()
