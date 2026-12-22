import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

from image_decode import decoder_identity, is_heif, open_rgb
from ocr_reference_candidates import proposals, run_ocr
from reference_retrieval import embedding_cache_path, embeddings

HAS_HEIF = importlib.util.find_spec('pillow_heif') is not None
ROOT = Path(__file__).resolve().parents[1]


class ImageDecodeTests(unittest.TestCase):
    def test_jpeg_with_heic_suffix_keeps_pixels_orientation_and_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'photo.heic'
            pixels = Image.new('RGB', (12, 8), 'red')
            exif = pixels.getexif()
            exif[274] = 6
            pixels.save(path, format='JPEG', exif=exif)
            with patch('image_decode.importlib.import_module', side_effect=ImportError):
                self.assertIsNone(decoder_identity(path))
                with open_rgb(path) as actual, Image.open(path) as original:
                    expected = ImageOps.exif_transpose(original).convert('RGB')
                    self.assertEqual(actual.size, (8, 12))
                    self.assertEqual(actual.tobytes(), expected.tobytes())
                    self.assertEqual(actual.getexif().get(274, 1), 1)
                row = dict(file=str(path), sha256='original-sha')
                _, settings = embedding_cache_path(row, [(0, 0, 8, 12)], object(), temporary)
                self.assertNotIn('decoder', settings)
                self.assertEqual(settings['sha256'], 'original-sha')

    def test_missing_optional_dependency_is_actionable_for_heif_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'content.jpg'
            path.write_bytes(b'\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic')
            self.assertTrue(is_heif(path))
            with patch('image_decode.importlib.import_module', side_effect=ImportError):
                with self.assertRaisesRegex(RuntimeError, 'uv pip install.*--no-deps pillow-heif==1.8.1'):
                    decoder_identity(path)
                with self.assertRaisesRegex(RuntimeError, 'HEIF decoding requires'):
                    with open_rgb(path):
                        pass

    def test_heif_feature_cache_version_and_metadata_are_bound(self):
        class Encoder:
            def encode(self, images):
                return np.ones((len(images), 3))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'image.jpg'
            Image.new('RGB', (4, 2)).save(path)
            row = dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            boxes = [(0, 0, 4, 2)]
            encoder = Encoder()
            with patch('reference_retrieval.decoder_identity', return_value={'policy':'v1','version':'1'}):
                embeddings(row, boxes, encoder, temporary)
                cached, settings = embedding_cache_path(row, boxes, encoder, temporary)
                self.assertEqual(settings['sha256'], row['sha256'])
                self.assertTrue(embeddings(row, boxes, encoder, temporary)[1])
                metadata = cached.with_suffix('.json')
                data = json.loads(metadata.read_text())
                data.pop('decoder')
                metadata.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, 'HEIF feature cache'):
                    embeddings(row, boxes, encoder, temporary)
            with patch('reference_retrieval.decoder_identity', return_value={'policy':'v1','version':'2'}):
                self.assertNotEqual(embedding_cache_path(row, boxes, encoder, temporary)[0], cached)
            with patch('reference_retrieval.decoder_identity', return_value={'policy':'v2','version':'1'}):
                self.assertNotEqual(embedding_cache_path(row, boxes, encoder, temporary)[0], cached)

    def test_ocr_decoder_version_changes_cache_and_retains_source_sha(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            path = base / 'photo.jpg'
            Image.new('RGB', (4, 2)).save(path)
            source_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            inputs = dict(images=[dict(id=source_sha, file=str(path))])
            binary = base / 'ocr'
            binary.write_bytes(b'mocked')
            def process(command, **kwargs):
                return '\n'.join(json.dumps(dict(file=str(file.resolve()), seconds=0, text=[]))
                                 for file in Path(command[1]).glob('*.jpg'))
            with patch('ocr_reference_candidates.subprocess.check_output', side_effect=process) as calls:
                with patch('ocr_reference_candidates.decoder_identity', return_value={'policy':'v1'}):
                    first = run_ocr(inputs, base / 'cache', binary)
                    second = run_ocr(inputs, base / 'cache', binary)
                    self.assertTrue(second['images'][0]['cache_hit'])
                with patch('ocr_reference_candidates.decoder_identity', return_value={'policy':'v2'}):
                    third = run_ocr(inputs, base / 'cache', binary)
                self.assertEqual(calls.call_count, 2)
                self.assertNotEqual(first['images'][0]['cache_key'], third['images'][0]['cache_key'])
                self.assertEqual(third['images'][0]['source_sha256'], source_sha)
                self.assertEqual(third['images'][0]['decoder'], {'policy':'v2'})

    @unittest.skipUnless(HAS_HEIF, 'optional pillow-heif is absent')
    def test_heif_container_orientation_is_applied_once(self):
        import pillow_heif
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'rotated.heic'
            image = Image.new('RGB', (32, 16), 'red')
            image.getexif()[274] = 6
            image.info['exif'] = image.getexif().tobytes()
            pillow_heif.from_bytes(image.mode, image.size, image.tobytes()).save(
                path, exif=image.getexif().tobytes())
            with open_rgb(path) as actual:
                self.assertEqual(actual.size, (16, 32))
                self.assertEqual(actual.mode, 'RGB')
                self.assertEqual(actual.getexif().get(274, 1), 1)
                with ImageOps.exif_transpose(actual) as again:
                    self.assertEqual(again.tobytes(), actual.tobytes())
            class Encoder:
                def encode(self, images):
                    return np.ones((len(images), 3))
            row = dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            boxes = [(0, 0, 16, 32)]
            encoder = Encoder()
            embeddings(row, boxes, encoder, temporary)
            cached, settings = embedding_cache_path(row, boxes, encoder, temporary)
            self.assertEqual(settings['decoder'], decoder_identity(path))
            reading = dict(id=row['sha256'], file=str(path), decoder=decoder_identity(path), rotations=[])
            candidate = proposals(reading, {})
            self.assertEqual(candidate['decoder'], decoder_identity(path))
            candidate['decoder']['policy'] = 'changed-copy'
            self.assertNotEqual(candidate['decoder'], reading['decoder'])
            reading.pop('decoder')
            self.assertNotIn('decoder', proposals(reading, {}))
            metadata = cached.with_suffix('.json')
            data = json.loads(metadata.read_text())
            data.pop('decoder')
            metadata.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'HEIF feature cache'):
                embeddings(row, boxes, encoder, temporary)

    @unittest.skipUnless(HAS_HEIF and (ROOT / 'Results/event2025/heic-readability.json').exists(),
                         'optional decoder or local original inventory is absent')
    def test_original_heic_inventory_readability_without_copies(self):
        rows = json.loads((ROOT / 'Results/event2025/heic-readability.json').read_text())['files']
        if not all(Path(row['file']).is_file() for row in rows):
            self.skipTest('local original files are absent')
        true_heif = 0
        for row in rows:
            path = Path(row['file'])
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.subTest(file=path.name), open_rgb(path) as actual:
                self.assertEqual(actual.mode, 'RGB')
                self.assertGreater(actual.width, 0)
                self.assertGreater(actual.height, 0)
                self.assertEqual(is_heif(path), not row['pillow_readable'])
                if is_heif(path):
                    true_heif += 1
                    expected = (2252, 4000) if path.name == '20251004_083622.heic' else (4032, 3024)
                    self.assertEqual(actual.size, expected)
                else:
                    self.assertIsNone(decoder_identity(path))
            self.assertEqual(before, row['id'])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
        self.assertEqual(true_heif, 5)
        self.assertEqual(len(rows) - true_heif, 19)


if __name__ == '__main__':
    unittest.main()
