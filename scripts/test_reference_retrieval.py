import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from reference_retrieval import crop_boxes, embeddings, load_inputs, rank_matches, rerank_index, retrieve, shortlist


class FakeEncoder:
    def __init__(self):
        self.calls = 0

    def encode(self, images):
        self.calls += 1
        vectors = np.array([np.asarray(i).mean(axis=(0, 1)) for i in images]) + 1
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class RetrievalTests(unittest.TestCase):
    def test_crops_cover_edges_and_tiny_image(self):
        boxes = crop_boxes(101, 73)
        self.assertEqual(boxes[0], (0, 0, 101, 73))
        self.assertTrue(any(b[2:] == (101, 73) for b in boxes[1:]))
        self.assertEqual(len(boxes), len(set(boxes)))
        self.assertEqual(crop_boxes(1, 1), [(0, 0, 1, 1)])
        with self.assertRaises(ValueError):
            crop_boxes(10, 10, overlap=1)

    def test_ranking_tracks_best_crop_and_reference(self):
        refs = [dict(name='A', file='logo', kind='logo'), dict(name='B', file='booth', kind='booth', source_id='source')]
        ranked = rank_matches(np.eye(2), [(0, 0, 1, 1), (1, 1, 2, 2)], refs, np.array([[0, 1], [0.8, 0.6]]))
        self.assertEqual(ranked[0]['name'], 'A')
        self.assertEqual(ranked[0]['matches'][0]['target_crop'], [1, 1, 2, 2])
        result = dict(images=[dict(id='x', file='target', ranking=ranked)])
        self.assertEqual(len(shortlist(result, top_k=1)['jobs'][0]['candidates']), 1)
        self.assertEqual(shortlist(result, threshold=1.1)['jobs'], [])
        self.assertEqual(shortlist(result, top_k=2)['jobs'][0]['candidates'][1]['reference_source_ids'], ['source'])

    def test_exclusions_cache_and_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            for name, color in [('ref', 'red'), ('source', 'green'), ('target', 'blue')]:
                Image.new('RGB', (20, 16), color).save(base / (name + '.png'))
            (base / 'copy.png').write_bytes((base / 'ref.png').read_bytes())
            gallery = base / 'gallery.json'
            gallery.write_text(json.dumps(dict(references=[dict(name='A', file='ref.png', kind='logo', source_id='source')])))
            targets = base / 'targets.json'
            targets.write_text(json.dumps(dict(images=[dict(id=n, file=n + '.png') for n in ['copy', 'source', 'target']])))
            refs, included, excluded = load_inputs(gallery, targets)
            self.assertEqual([r['id'] for r in included], ['target'])
            self.assertEqual(len(excluded), 2)
            encoder = FakeEncoder()
            result = retrieve(gallery, targets, base / 'rank.json', base / 'cache', encoder, scales=(0.5,))
            self.assertEqual(result['images'][0]['ranking'][0]['name'], 'A')
            # Fresh consumers must see the same configuration as cached JSON consumers.
            self.assertEqual(result['crop_settings'], {'scales': [0.5], 'overlap': 0.25})
            self.assertEqual(result['crop_settings'], json.loads((base / 'rank.json').read_text())['crop_settings'])
            index = json.loads((base / 'embedding-index.json').read_text())
            self.assertTrue(Path(index['images'][0]['embedding_file']).is_absolute())
            ranked = rerank_index(index)
            self.assertEqual(ranked['images'][0]['ranking'][0]['name'], 'A')
            learned = dict(index['images'][0], name='Self', kind='booth', source_id='target')
            ranked = rerank_index(index, [*index['references'], learned])
            self.assertEqual([r['name'] for r in ranked['images'][0]['ranking']], ['A'])
            self.assertEqual(len(ranked['images']), 1)
            calls = encoder.calls
            retrieve(gallery, targets, base / 'rank.json', base / 'cache', encoder, scales=(0.5,))
            self.assertEqual(encoder.calls, calls)
            embeddings(included[0], [(0, 0, 2, 2)], encoder, base / 'cache')
            self.assertEqual(encoder.calls, calls + 1)
            # Growing visual memory reranks old targets and only encodes the new reference.
            gallery.write_text(json.dumps(dict(references=[
                dict(name='A', file='ref.png', kind='logo', source_id='source'),
                dict(name='B', file='source.png', kind='booth', source_id='source')])))
            result = retrieve(gallery, targets, base / 'rank.json', base / 'cache', encoder, scales=(0.5,))
            self.assertTrue(result['images'][0]['embedding_cache_hit'])
            self.assertEqual(len(result['images'][0]['ranking']), 2)
            self.assertEqual(encoder.calls, calls + 2)
            from reference_background_calibration import fit, apply
            cached = json.loads((base / 'rank.json').read_text())
            calibration = fit(cached)
            self.assertEqual(apply(result, calibration), apply(cached, calibration))

    def test_single_decode_embeddings_and_periodic_save(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            Image.new('RGB', (20, 16), 'red').save(base / 'ref.png')
            for i in range(3):
                Image.new('RGB', (20, 16), (10 * i, 50, 100)).save(base / f't{i}.png')
            gallery = base / 'gallery.json'
            gallery.write_text(json.dumps(dict(references=[dict(name='A', file='ref.png', kind='logo')])))
            targets = base / 'targets.json'
            targets.write_text(json.dumps(dict(images=[dict(id=f't{i}', file=f't{i}.png') for i in range(3)])))
            encoder = FakeEncoder()
            result = retrieve(gallery, targets, base / 'rank.json', base / 'cache', encoder, scales=(0.5,), save_every=2)
            self.assertEqual(len(result['images']), 3)
            self.assertEqual(len(json.loads((base / 'rank.json').read_text())['images']), 3)
            self.assertEqual(len(json.loads((base / 'embedding-index.json').read_text())['images']), 3)


if __name__ == '__main__':
    unittest.main()
