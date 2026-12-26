"""Synthetic Stage 1 regressions. Only --benchmark reads local event photos."""
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import logo_rank_stage
import logo_score_ranker as logo
import ocr_reference_candidates as ocr
import portable_candidate_ranking as ranking
import sponsor_album_pipeline as pipeline
from fast_reference_sort import assemble
from reference_retrieval import crop_boxes

MODELS = SCRIPTS.parent / 'Sponsors/models'
MODEL = MODELS / 'logo-score-v1.json'
FINE = {'scales': [.25], 'overlap': .25}


class TileTests(unittest.TestCase):
    def cli(self, *options):
        argv = ['pipeline', 'album', '--gallery', 'g', '--context', 'c',
                '--profile', 'profile', '--ocr-binary', 'ocr', '--output', 'out', *options]
        with patch.object(sys, 'argv', argv), patch.object(pipeline, 'pipeline') as run:
            pipeline.main()
        return run.call_args.args[0]

    def test_pipeline_defaults_and_legacy_flags(self):
        profile = pipeline.read(MODELS / 'album-profile.json')
        for flags, scales, upright in [
            ([], [.25], True),
            (['--tile-scales', '0.5,0.25', '--full-ocr-rotations'], [.5, .25], False),
        ]:
            args = self.cli(*flags)
            settings = pipeline.evidence_settings(profile, args.tile_scales, not args.full_ocr_rotations)
            self.assertEqual(settings['scales'], scales)
            self.assertIs(settings['ocr_upright_first'], upright)
        with patch.object(sys, 'stderr', io.StringIO()), self.assertRaises(SystemExit):
            self.cli('--tile-scales', '0.5')
        profile['evidence_contract']['overlap'] = .5
        with self.assertRaises(ValueError):
            pipeline.evidence_settings(profile, '0.25', True)

    def test_evidence_worker_forwards_both_modes(self):
        profile = pipeline.read(MODELS / 'album-profile.json')
        for scales, upright in [('0.25', True), ('0.5,0.25', False)]:
            settings = pipeline.evidence_settings(profile, scales, upright)
            config = dict(settings=settings, gallery='gallery', embedding_cache='embeddings',
                          ocr_cache='cache', ocr_binary='ocr', bindings={}, code_sha256={})
            with (
                patch.dict(sys.modules, torch=Mock(), huggingface_hub=Mock()),
                patch.object(pipeline, 'read', return_value={'images': []}),
                patch('prepare_reference_logos.prepare'),
                patch('reference_retrieval.Encoder'),
                patch('reference_retrieval.retrieve', side_effect=StopIteration) as retrieve,
                patch.object(ocr, 'run_ocr') as recognize,
                self.assertRaises(StopIteration),
            ):
                pipeline.evidence(config, Path('unused'))
            self.assertEqual(retrieve.call_args.kwargs['scales'], tuple(settings['scales']))
            self.assertIs(recognize.call_args.kwargs['upright_first'], upright)

    def test_frozen_weights_support_only_approved_crops(self):
        model = logo.load_model(MODEL)
        features = np.ones((2, 2, 4))
        for crop in (FINE, logo.CROP_SETTINGS):
            self.assertEqual(logo.score(features, model, encoder=logo.ENCODER, crop_settings=crop).shape, (2, 2))
        for crop in (dict(FINE, scales=[.5]), dict(FINE, overlap=.5), dict(FINE, scales=[])):
            with self.assertRaises(ValueError):
                logo.score(features, model, encoder=logo.ENCODER, crop_settings=crop)
            with self.assertRaises(ValueError):
                logo.validate_model(dict(model, crop_settings=crop))
            with self.assertRaises(ValueError):
                logo.validate_model(dict(model, inference_crop_settings=crop))

    def test_inference_settings_reach_portable_ranking(self):
        with tempfile.TemporaryDirectory() as folder:
            ranked = {'crop_settings': FINE}
            path = pipeline.ranking_logo_model(MODEL, Path(folder), ranked, FINE)
            model = logo.load_model(path)
            self.assertEqual(model['crop_settings'], logo.CROP_SETTINGS)
            with self.assertRaises(ValueError):
                logo.score(np.ones((2, 2, 4)), model, encoder=logo.ENCODER, crop_settings=logo.CROP_SETTINGS)
            with self.assertRaises(ValueError):
                pipeline.ranking_logo_model(MODEL, Path(folder), ranked, logo.CROP_SETTINGS)
            with patch.object(ranking, 'score', wraps=logo.score) as score:
                ranking.initial_order(['a', 'b'], ['Alpha', 'Beta'], [[.1, .2], [.3, .4]],
                                      [[.1, .1], [.2, .2]], [[.1], [.2]], [{'owner': 'Alpha'}],
                                      {i: dict(names=[], queued=False) for i in 'ab'}, set(), model, np.zeros(5))
            self.assertEqual(score.call_args.kwargs['crop_settings'], FINE)

    def test_logo_stage_binds_fine_tiles_and_checks_boxes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            context = {'sponsors': [{'name': name} for name in ('Alpha', 'Beta')]}
            refs = [dict(kind='logo', name=s['name'], sha256=s['name']) for s in context['sponsors']]
            boxes = [list(b) for b in crop_boxes(100, 80, **FINE)]
            rows = [dict(id=i, file=i, boxes=boxes, width=100, height=80, ranking=[]) for i in 'ab']
            ranked = dict(logo.ENCODER, crop_settings=FINE, references=refs, images=rows)
            report = assemble(rows, ranked, {'images': []}, context)

            def features(row, runtime=None, reference=False):
                if reference:
                    vector = [1, 0] if row['name'] == 'Alpha' else [0, 1]
                    return np.array([vector], dtype=np.float32), {}
                vector = [.6, .8] if row['id'] == 'a' else [.8, .6]
                return np.tile(np.array(vector, dtype=np.float32), (len(boxes), 1)), {}

            config = logo_rank_stage.configuration(MODEL, 2, 1)
            with patch.object(logo_rank_stage, 'feature_assets', return_value={}), \
                    patch('shared_reference_advisory.features', side_effect=features):
                receipt = logo_rank_stage.run_stage(report, ranked, context, root, config)
                self.assertEqual(receipt['status'], 'complete')
                self.assertEqual(pipeline.read(root / 'binding.json')['crop_settings'], FINE)
                rows[0]['boxes'] = boxes[:-1]
                with self.assertRaisesRegex(ValueError, 'crop boxes'):
                    logo_rank_stage.run_stage(report, ranked, context, root / 'invalid', config)


class OcrSpeedTests(unittest.TestCase):
    def test_five_character_literals_match_complete_contiguous_token_spans(self):
        context = dict(sponsors=[dict(name=n) for n in ('C-SPAN', 'AI Lab', 'FedEx', 'Intel', 'Shell')])
        for text, expected in [
            ('Watch C-SPAN today', ['C-SPAN']),
            ('Visit AI Lab here', ['AI Lab']),
            ('Shipped via Fed Ex', ['FedEx']),
            ('A I L A B', ['AI Lab']),
            ('Artificial Intelligence and seashells', []),
            ('Unfed Ex or Fed Express', []),
            ('AI research Lab', []),
            ('Fed https://example.com Ex', []),
        ]:
            with self.subTest(text=text):
                image = dict(rotations=[dict(rotation_clockwise=0, text=[dict(text=text)])])
                matches = ocr.proposals(image, context)['candidates']
                self.assertEqual([(c['name'], c['basis']) for c in matches],
                                 [(name, 'ocr_literal') for name in expected])

    def test_handles_duplicates_and_short_acronyms_keep_their_rules(self):
        context = dict(sponsors=[dict(name=n) for n in ('Indomie', 'Figma', 'ABC Open Source Society')],
                       product_mappings={'Chitato': 'Indomie'}, company_suffix_acronyms=True)
        for text, expected in [('@myChitato', ['Indomie']), ('Figmaa', ['Figma']), ('O.S.S.', [])]:
            with self.subTest(text=text):
                image = dict(rotations=[dict(rotation_clockwise=0, text=[dict(text=text)])])
                matches = ocr.proposals(image, context)['candidates']
                self.assertEqual([c['name'] for c in matches if c['basis'] == 'ocr_literal'], expected)
                self.assertEqual(len(matches), len(expected))

    def test_native_and_pil_cache_keys_follow_actual_preprocessing(self):
        from PIL import Image

        def directory_ocr(command, **kwargs):
            return '\n'.join(json.dumps(dict(file=str(p.resolve()), seconds=.01, text=[dict(text='jpeg')]))
                             for p in Path(command[1]).glob('*.jpg'))

        native = [dict(rotation_clockwise=a, text=[dict(text='native')]) for a in (0, 90, 180, 270)]
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(ocr, '_start_ocr_daemon', return_value=None) as start,
            patch.object(ocr, '_run_daemon_request', return_value=([32, 16], native)) as request,
            patch.object(ocr.subprocess, 'check_output', side_effect=directory_ocr) as recognize,
        ):
            source = Path(folder) / 'synthetic.png'
            with Image.new('RGB', (32, 16)) as image:
                image.save(source)
            inputs = dict(images=[dict(id=ocr.digest(source), file=str(source))])
            binary = SCRIPTS / 'ocr.swift'
            cache = Path(folder) / 'cache'

            def run(**options):
                return ocr.run_ocr(inputs, cache=cache, binary=binary, **options)['images'][0]

            # Startup failure must write and subsequently read the PIL entry only.
            fallback = run()
            self.assertFalse(fallback['cache_hit'])
            self.assertTrue(run()['cache_hit'])
            start.return_value = Mock()
            start.return_value.poll.return_value = None
            daemon = run()
            self.assertFalse(daemon['cache_hit'])
            binding = dict(source_sha256=ocr.digest(source), settings=ocr.SETTINGS,
                           executable_sha256=ocr.digest(binary))
            legacy_key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
            self.assertEqual(daemon['cache_key'], legacy_key)
            self.assertNotEqual(fallback['cache_key'], daemon['cache_key'])
            start.reset_mock()
            for options, expected in [({}, daemon), ({'use_daemon': False}, fallback),
                                      ({'observer': Mock()}, fallback)]:
                row = run(**options)
                self.assertTrue(row['cache_hit'])
                self.assertEqual(row['cache_key'], expected['cache_key'])
                self.assertEqual(row['rotations'], expected['rotations'])
            start.assert_not_called()
            recognize.assert_called_once()
            request.assert_called_once()

    def test_only_upright_or_complete_rotations_are_valid(self):
        def readings(angles):
            return [dict(rotation_clockwise=a, text=[]) for a in angles]
        ocr.validate_readings(readings([0]), upright_first=True)
        ocr.validate_readings(readings([0, 90, 180, 270]), upright_first=True)
        with self.assertRaises(ValueError):
            ocr.validate_readings(readings([0]))
        for angles in ([], [90], [0, 90], [0, 0], [0, 90, 180, 180]):
            with self.assertRaises(ValueError):
                ocr.validate_readings(readings(angles), upright_first=True)

    def test_daemon_flag_cache_isolation_and_reuse_in_both_directions(self):
        def daemon(command, **kwargs):
            angles = [0] if '--upright-first' in command else [0, 90, 180, 270]
            result = dict(file=str(source.resolve()), original_exif_oriented_size=[80, 80],
                          rotations=[dict(rotation_clockwise=a, text=[]) for a in angles])
            proc = Mock(stdin=io.StringIO(), stdout=io.StringIO('{"daemon_ready":true}\n' + json.dumps(result)))
            proc.poll.return_value = None
            return proc

        with tempfile.TemporaryDirectory() as folder, patch.object(ocr.subprocess, 'Popen', side_effect=daemon) as start:
            source = Path(folder) / 'synthetic.jpg'
            source.write_bytes(b'only the mock reads this')
            inputs = dict(images=[dict(id=ocr.digest(source), file=str(source))])
            options = dict(cache=Path(folder) / 'cache', binary=SCRIPTS / 'ocr.swift')
            full = ocr.run_ocr(inputs, **options)
            fast = ocr.run_ocr(inputs, **options, upright_first=True)
            self.assertEqual(full['settings'], ocr.SETTINGS)
            self.assertNotEqual(full['images'][0]['cache_key'], fast['images'][0]['cache_key'])
            self.assertEqual(len(full['images'][0]['rotations']), 4)
            self.assertEqual(len(fast['images'][0]['rotations']), 1)
            ocr.validate_ocr_settings(fast, upright_first=True)
            with self.assertRaises(ValueError):
                ocr.validate_ocr_settings(fast)
            with self.assertRaises(ValueError):
                ocr.validate_ocr_settings(full, upright_first=True)
            for flag in (True, False):
                cached = ocr.run_ocr(inputs, **options, upright_first=flag)
                self.assertTrue(cached['images'][0]['cache_hit'])
            self.assertEqual(start.call_count, 2)

    @unittest.skipUnless(sys.platform == 'darwin' and (SCRIPTS / 'ocr').is_file(), 'Requires Apple Vision')
    def test_native_upright_text_and_blank_fallback(self):
        from PIL import Image, ImageDraw, ImageFont
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f'{name}.png' for name in ('text', 'blank')]
            with Image.new('RGB', (1100, 500), 'white') as image:
                image.save(paths[1])
                draw = ImageDraw.Draw(image)
                font = ImageFont.load_default(size=64)
                for i, text in enumerate(('Welcome everyone', 'Registration desk', 'Conference program')):
                    draw.text((60, 50 + i * 130), text, fill='black', font=font)
                image.save(paths[0])
            inputs = dict(images=[dict(id=ocr.digest(p), file=str(p)) for p in paths])
            result = ocr.run_ocr(inputs, upright_first=True, workers=2)
            self.assertEqual([[r['rotation_clockwise'] for r in row['rotations']] for row in result['images']],
                             [[0], [0, 90, 180, 270]])
            legacy = ocr.run_ocr(dict(images=inputs['images'][:1]))
            self.assertEqual(len(legacy['images'][0]['rotations']), 4)


def benchmark_sample(run):
    """Six photos with prior OCR proposals and six without, in SHA order."""
    context = pipeline.read(run / 'context.json')
    excluded = {ref.get(key) for gallery in run.glob('*gallery.json')
                for ref in pipeline.read(gallery)['references']
                for key in ('sha256', 'source_id', 'source_sha256')}
    saved = {r['id']: r for r in pipeline.read(run / 'ocr-readings.json')['images']}
    quota = {True: 6, False: 6}
    sample = []
    for row in sorted(pipeline.read(run / 'inputs.json')['images'], key=lambda r: r['id']):
        if row['id'] in excluded:
            continue
        proposed = bool(ocr.proposals(saved[row['id']], context)['candidates'])
        if quota[proposed]:
            sample.append(row)
            quota[proposed] -= 1
        if len(sample) == 12:
            break
    return sample, context


def benchmark():
    """Time cold OCR only. Reverse the order for the second event to balance startup effects."""
    base = SCRIPTS.parent / 'Results/system1'
    samples = [benchmark_sample(base / ('organizer-pipeline' + year)) for year in ('2024-v1', '2025-v2')]
    photos = [row for sample, _ in samples for row in sample]
    if len({row['id'] for row in photos}) != 24 or any(ocr.digest(r['file']) != r['id'] for r in photos):
        raise ValueError('Need 24 distinct, unchanged originals')
    elapsed = {False: 0., True: 0.}
    tokens, candidates = {}, {}
    fallbacks = 0
    cache = Path(subprocess.check_output(['mktemp', '-d'], text=True).strip())
    try:
        for (sample, context), order in zip(samples, [(False, True), (True, False)]):
            for fast in order:
                # Fail if a daemon cannot start. Never prepare temporary JPEGs for this benchmark.
                with patch.object(ocr, 'open_rgb', side_effect=AssertionError('Expected native daemon')):
                    start = time.perf_counter()
                    result = ocr.run_ocr({'images': sample}, cache=cache, upright_first=fast,
                                         verify_source_hashes=False, workers=4)
                    elapsed[fast] += time.perf_counter() - start
                for image in result['images']:
                    if image['cache_hit']:
                        raise RuntimeError('Unexpected warm cache')
                    if fast and len(image['rotations']) == 4:
                        fallbacks += 1
                    key = (image['id'], fast)
                    tokens[key] = {t for rot in image['rotations'] for line in rot['text']
                                   for t in ocr.tokens(line['text'])}
                    candidates[key] = {c['name'] for c in ocr.proposals(image, context)['candidates']}
    finally:
        shutil.rmtree(cache)
    print(f"Full {elapsed[False]:.3f}s, upright-first {elapsed[True]:.3f}s, "
          f"{elapsed[False]/elapsed[True]:.3f}x, {fallbacks}/24 fallbacks, cleanup={not cache.exists()}")
    for label, values in [('tokens', tokens), ('candidates', candidates)]:
        pairs = [(values[r['id'], False], values[r['id'], True]) for r in photos]
        print(label, 'full', sum(len(a) for a, b in pairs), 'upright-first', sum(len(b) for a, b in pairs),
              'intersection', sum(len(a & b) for a, b in pairs), 'union', sum(len(a | b) for a, b in pairs),
              'identical photos', sum(a == b for a, b in pairs))


if __name__ == '__main__':
    if sys.argv[1:] == ['--benchmark']:
        benchmark()
    else:
        unittest.main()
