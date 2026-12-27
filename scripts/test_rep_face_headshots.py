"""Unit tests for optional user-supplied rep/speaker headshot seeding."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rep_face_rescue as rfr
from stage3_unified_router import route_and_fuse_album


class _FakeEmbedder:
    backend = 'insightface_buffalo_l'

    def __init__(self, embs_map):
        self._map = embs_map

    def embed_photo(self, photo_path, photo_id, cache_dir=None):
        return self._map.get(photo_id, (np.zeros((0, 512), dtype=np.float32), np.zeros((0, 4), dtype=np.float32)))


class TestHeadshotSeeds(unittest.TestCase):
    def test_merge_headshot_seeds_adds_largest_face_and_skips_empty(self):
        vec_small = np.zeros(512, dtype=np.float32); vec_small[0] = 1.0
        vec_large = np.zeros(512, dtype=np.float32); vec_large[1] = 1.0
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            img1 = d / 'rep1.png'; img1.write_bytes(b'fake1')
            img2 = d / 'rep2.png'; img2.write_bytes(b'fake2')
            js = d / 'rep-headshots.json'
            js.write_text(json.dumps({
                'headshots': [
                    {'name': 'Acme Corp', 'file': str(img1), 'sha256': rfr.sha256_file(img1)},
                    {'name': 'NoFace Corp', 'file': str(img2)},
                ]
            }))
            emb = _FakeEmbedder({
                'headshot-' + rfr.sha256_file(img1): (
                    np.stack([vec_small, vec_large]),
                    np.array([[0, 0, 10, 10], [0, 0, 100, 100]], dtype=np.float32),
                ),
            })
            bank, added = rfr.merge_headshot_seeds({}, js, emb, context={'sponsors': ['Acme Corp', 'NoFace Corp']},
                                                    album_ids=set())
            self.assertEqual(added, 1)
            self.assertIn('Acme Corp', bank)
            self.assertEqual(bank['Acme Corp'][0]['anchor_count'], 1)
            # A supplied portrait is trusted at the regular threshold, unlike a discovered small bank.
            face = np.stack([.55 * vec_large])
            self.assertTrue(rfr.score_face_against_rep_bank(face, *rfr.flatten_rep_bank(bank), .45, .08)[4])
            with self.assertRaisesRegex(ValueError, 'Album contains'):
                rfr.load_headshot_entries(js, context={'sponsors': ['Acme Corp']}, album_ids={rfr.sha256_file(img1)})
            self.assertNotIn('NoFace Corp', bank)
            self.assertEqual(bank['Acme Corp'][0]['source'], 'user_headshot')
            self.assertAlmostEqual(float(bank['Acme Corp'][0]['centroid'][1]), 1.0, places=5)

    def test_alias_opt_out_and_face_only_tier_in_both_modes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            seed = root / 'portrait'
            seed.write_bytes(b'portrait')
            manifest = root / 'headshots.json'
            entry = dict(name='AC', file=seed.name)
            manifest.write_text(json.dumps(dict(headshots=[entry])))
            context = dict(sponsors=['Acme Corp'], name_equivalents={'AC': 'Acme Corp'})
            vec = np.array([[1., 0.]], dtype=np.float32)
            pkt = dict(id='missing', file='missing', stage1_rank=1, crop_source='none')
            raw = dict(missing={'parsed': dict(route='none', confidence='high', evidence='No marks')})
            for mode in ('meta', 'rules'):
                for excluded in (True, False):
                    ctx = dict(context, opt_out_sponsors=['ACME CORP'] if excluded else [])
                    with patch.object(rfr.FaceEmbedder, 'embed_photo', return_value=(vec, None)) as embed:
                        result, _ = route_and_fuse_album(
                            schema_version='test', album_size=1, packets=[pkt], deferred_list=[],
                            raw_by_id=raw, vgr_by_id={}, esc_by_id={}, cctx=ctx, fusion_mode=mode,
                            enable_rep_face_fusion=True, face_embs_by_id={'missing': vec},
                            rep_headshots_path=manifest,
                        )
                    self.assertFalse(result['auto_attributed'])
                    if excluded:
                        embed.assert_not_called()
                        self.assertFalse(result['needs_review'])
                    else:
                        self.assertEqual(result['needs_review'][0]['folder'], 'Acme Corp')
                        self.assertEqual(result['needs_review'][0]['rep_face_anchors'], 1)
                        self.assertEqual(embed.call_args.args[1], 'headshot-' + rfr.sha256_file(seed))
            for fields in ({'sha256': 'invalid'}, {'source_sha256': 'album'}):
                manifest.write_text(json.dumps(dict(headshots=[dict(entry, **fields)])))
                with (patch.object(rfr.FaceEmbedder, 'embed_photo') as embed, self.assertRaises(ValueError)):
                    rfr.merge_headshot_seeds({}, manifest, rfr.FaceEmbedder(), context=context, album_ids={'album'})
                embed.assert_not_called()

    def test_explicit_backend_fails_closed_and_auto_restarts_warm_batch(self):
        with patch.dict(sys.modules, {'onnxruntime': None}), self.assertRaises(ImportError):
            rfr.FaceEmbedder('insightface_buffalo_l')._ensure_loaded()
        with tempfile.TemporaryDirectory() as folder:
            emb = rfr.FaceEmbedder()
            with patch('importlib.util.find_spec', return_value=True):
                emb._save_cache(emb._cache_file(folder, 'warm'), np.array([[1.]]), np.empty((1, 4)))
                def fallback():
                    emb.backend = 'facenet_vggface2'
                with (patch.object(emb, '_ensure_loaded', side_effect=fallback),
                      patch.object(rfr, '_load_resized_rgb', side_effect=OSError)):
                    batch = emb.embed_photos_batch([('x', 'warm'), ('y', 'cold')], folder)
                self.assertEqual(set(batch), {'warm', 'cold'})
                self.assertEqual(len(batch['warm']), 0)


if __name__ == '__main__':
    unittest.main()
