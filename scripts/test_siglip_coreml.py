"""CPU-only tests for the default SigLIP2 runtime and its MPS fallback."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference_retrieval as rr
import siglip_coreml as cm
import sponsor_album_pipeline as pipeline


class CoreMLTests(unittest.TestCase):
    def test_package_binding_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp).resolve() / 'export.mlpackage'
            package.mkdir()
            manifest = package / 'Manifest.json'
            manifest.write_text('{}')
            data = dict(contract=cm.CONTRACT, sha256=cm.package_hashes(package))
            cm.manifest_path(package).write_text(json.dumps(data))
            self.assertEqual(cm.bind_package(package)[str(manifest)], rr.digest(manifest))
            manifest.write_text('edited')
            with self.assertRaisesRegex(ValueError, 'contents differ'):
                cm.bind_package(package)
            data.update(contract=dict(cm.CONTRACT, revision='different'))
            cm.manifest_path(package).write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'contract'):
                cm.bind_package(package)

    def test_layout_normalization_and_backend_identity(self):
        runtime = Mock(__version__='9.0')
        predict = runtime.models.MLModel.return_value.predict
        predict.return_value = {'features': np.ones((1, 768), np.float16)}
        with patch.dict(sys.modules, coremltools=runtime):
            encoder = cm.CoreMLEncoder('export.mlpackage', 'hash')
            other = cm.CoreMLEncoder('export.mlpackage', 'second')
        self.assertEqual(runtime.models.MLModel.call_args.kwargs['compute_units'],
                         runtime.ComputeUnit.CPU_AND_NE)
        rgb = np.zeros((2, 224, 224, 3), np.uint8)
        rgb[0, 0, 1, 2] = 255
        vectors = encoder.encode_prepared([{'_fast_uint8_nhwc': rgb}])
        self.assertEqual(predict.call_count, 2)
        pixels = predict.call_args_list[0].args[0]['pixels']
        self.assertEqual(pixels.shape, (1, 3, 224, 224))
        self.assertEqual(pixels.dtype, np.float16)
        self.assertEqual((pixels[0, 0, 0, 1], pixels[0, 2, 0, 1]), (-1, 1))
        self.assertEqual(vectors.shape, (2, 768))
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
        def path(enc):
            with patch.object(rr, 'decoder_identity', return_value=None):
                return rr.embedding_cache_path({'sha256': 'x', 'file': 'test.jpg'}, [], enc, Path('.'))[0]

        self.assertNotEqual(path(encoder), path(other))
        self.assertNotEqual(path(encoder), path(Mock(cache_signature={'dtype': 'float16'})))
        for bad in [np.zeros((1, 768)), np.full((1, 768), np.nan), np.ones((2, 768))]:
            predict.return_value = {'features': bad}
            with self.assertRaises(cm.CoreMLUnavailable):
                encoder.encode_prepared([{'_fast_uint8_nhwc': rgb}])

    def test_successful_coreml_and_forced_mps_run_once(self):
        config = dict(siglip_coreml='tower.mlpackage', bindings={'tower.mlpackage.json': 'hash'})
        with (patch.object(cm, 'CoreMLEncoder') as core, patch.object(rr, 'Encoder') as mps,
              patch.object(pipeline, '_retrieve_album') as run):
            output = Path('unused')
            self.assertEqual(pipeline._retrieve_with_fallback({}, output)[1], 'mps')
            core.assert_not_called()
            run.assert_called_once_with({}, output, mps.return_value)
            run.reset_mock()
            self.assertEqual(pipeline._retrieve_with_fallback(config, output)[1], 'coreml')
            mps.assert_called_once()
            run.assert_called_once_with(config, output, core.return_value)

    def test_opt_in_fallback_retries_whole_retrieval_only_for_backend_errors(self):
        output = Path('unused')
        config = dict(siglip_coreml='tower.mlpackage', bindings={'tower.mlpackage.json': 'hash'})
        result = ({}, {}, None)
        runtime = Mock(__version__='9.0')
        predict = runtime.models.MLModel.return_value.predict
        predict.side_effect = [{'features': np.ones((1, 768))}, Exception('framework unavailable')]
        rgb = np.zeros((2, 224, 224, 3), np.uint8)

        def retrieve(config, output, encoder):
            encoder.encode_prepared([{'_fast_uint8_nhwc': rgb}])
            return result

        with (patch.dict(sys.modules, coremltools=runtime), patch.object(rr, 'Encoder') as mps,
              patch.object(pipeline, '_retrieve_album', side_effect=retrieve) as run,
              patch.object(sys, 'stderr', io.StringIO())):
            self.assertEqual(pipeline._retrieve_with_fallback(config, output), (result, 'mps'))
            self.assertEqual(predict.call_count, 2)
            self.assertIsInstance(run.call_args_list[0].args[2], cm.CoreMLEncoder)
            self.assertIs(run.call_args_list[1].args[2], mps.return_value)
            mps.return_value.encode_prepared.assert_called_once_with([{'_fast_uint8_nhwc': rgb}])
            run.side_effect = ValueError('bad reference hash')
            with self.assertRaisesRegex(ValueError, 'bad reference hash'):
                pipeline._retrieve_with_fallback(config, output)
            mps.assert_called_once_with(device='mps', batch_size=64)
            runtime.models.MLModel.side_effect = Exception('unsupported specification')
            with self.assertRaises(cm.CoreMLUnavailable):
                cm.CoreMLEncoder('tower.mlpackage', 'hash')

    def test_products_and_shared_references_use_the_album_encoder(self):
        encoder = Mock(cache_signature={'backend': 'coreml'})
        config = dict(settings={'scales': [.25], 'overlap': .25}, embedding_cache='cache',
                      product_gallery='product.json', shared_gallery='shared.json',
                      product_threshold=.7, shared_threshold=.8, shared_z_threshold=2.)
        with (patch.object(pipeline, '_verified_retrieve', return_value={}) as retrieve,
              patch('product_reference_candidates.propose') as products,
              patch('shared_reference_candidates.propose') as shared,
              patch.object(pipeline, 'read', return_value={'references': []}),
              patch.object(pipeline, 'digest', return_value='hash')):
            ranked, product_rows, shared_rows = pipeline._retrieve_album(config, Path('output'), encoder)
        self.assertIs(retrieve.call_args.args[2], encoder)
        for call in (products, shared):
            self.assertIs(call.call_args.args[0], ranked)
            self.assertIs(call.call_args.args[2], encoder)
            self.assertEqual(call.call_args.args[3], Path('cache'))
        self.assertEqual(ranked['runtime'], encoder.cache_signature)
        self.assertIs(product_rows, products.return_value)
        self.assertIs(shared_rows, shared.return_value)

    def test_load_failure_retries_mps_without_coremltools(self):
        config = dict(siglip_coreml='tower.mlpackage', bindings={'tower.mlpackage.json': 'hash'})
        with (patch.dict(sys.modules, coremltools=None), patch.object(rr, 'Encoder') as mps,
              patch.object(pipeline, '_retrieve_album') as run, patch.object(sys, 'stderr', io.StringIO())):
            pipeline._retrieve_with_fallback(config, Path('output'))
            run.assert_called_once_with(config, Path('output'), mps.return_value)

    def test_cli_supports_full_and_yield_based_runs(self):
        argv = ['pipeline', 'album', '--gallery', 'g', '--context', 'c', '--profile', 'p',
                '--ocr-binary', 'ocr', '--output', 'unused', '--attribution-model', 'model']
        with (tempfile.TemporaryDirectory() as tmp, patch.object(pipeline, 'pipeline') as invoke,
              patch.object(pipeline, 'DEFAULT_SIGLIP_COREML', Path(tmp) / 'default.mlpackage') as package):
            with patch.object(sys, 'argv', argv), patch.object(sys, 'stderr', io.StringIO()) as err:
                pipeline.main()
            self.assertIsNone(invoke.call_args.args[0].siglip_coreml)
            self.assertIn('Using MPS', err.getvalue())
            package.mkdir()
            with patch.object(sys, 'argv', argv):
                pipeline.main()
            args = invoke.call_args.args[0]
            self.assertEqual(args.siglip_coreml, package)
            self.assertFalse(args.no_adaptive_stop)
            self.assertEqual(args.shortlist_fraction, .52)
            with patch.object(sys, 'argv', argv + ['--siglip-mps', '--adaptive-stop-confidence', 'any']):
                pipeline.main()
            args = invoke.call_args.args[0]
            self.assertIsNone(args.siglip_coreml)
            self.assertEqual(args.adaptive_stop_confidence, 'any')
            flags = ['--siglip-coreml', 'tower.mlpackage', '--no-adaptive-stop', '--shortlist-fraction', '.36']
            with patch.object(sys, 'argv', argv + flags):
                pipeline.main()
            args = invoke.call_args.args[0]
            self.assertEqual(args.siglip_coreml, Path('tower.mlpackage'))
            self.assertTrue(args.no_adaptive_stop)
            self.assertEqual(args.shortlist_fraction, .36)
