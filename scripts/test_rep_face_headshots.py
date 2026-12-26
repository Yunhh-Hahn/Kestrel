"""Unit tests for optional user-supplied rep/speaker headshot seeding."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import rep_face_rescue as rfr
import stage3_meta_fusion as s3m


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
                    {'name': 'Acme Corp', 'file': str(img1), 'sha256': 'aaa111222333'},
                    {'name': 'NoFace Corp', 'file': str(img2), 'sha256': 'bbb111222333'},
                ]
            }))
            emb = _FakeEmbedder({
                'headshot-aaa111222333': (
                    np.stack([vec_small, vec_large]),
                    np.array([[0, 0, 10, 10], [0, 0, 100, 100]], dtype=np.float32),
                ),
            })
            bank, added = rfr.merge_headshot_seeds({}, js, emb)
            self.assertEqual(added, 1)
            self.assertIn('Acme Corp', bank)
            self.assertNotIn('NoFace Corp', bank)
            self.assertEqual(bank['Acme Corp'][0]['source'], 'user_headshot')
            self.assertAlmostEqual(float(bank['Acme Corp'][0]['centroid'][1]), 1.0, places=5)


if __name__ == '__main__':
    unittest.main()
