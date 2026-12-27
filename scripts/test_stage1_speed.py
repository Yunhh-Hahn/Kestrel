"""Synthetic Stage 1 regressions. Only --benchmark reads local event photos."""
import hashlib
import io
import json
from pathlib import Path
import sys
import subprocess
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
import stage1_signal_fusion as fusion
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

    def test_cli_rejects_invalid_limits_and_keeps_optional_boundary_controls(self):
        for flag, value in [('--shared-z-threshold', v) for v in ('0', 'nan', 'inf', '-1')] + [
            ('--auto-rescue-fraction', '-.01'), ('--auto-rescue-fraction', 'nan'),
            ('--max-unresolved-fraction', '0'), ('--max-unresolved-fraction', '0.05')]:
            with self.subTest(flag=flag, value=value), patch.object(sys, 'stderr', io.StringIO()), self.assertRaises(SystemExit):
                self.cli(flag, value)
        args = self.cli('--boundary-cache-only', '--boundary-cache', 'cached', '--boundary-model', 'model')
        self.assertTrue(args.boundary_cache_only)
        self.assertEqual(self.cli('--attribution-model', 'model', '--max-unresolved-fraction', '0').max_unresolved_fraction, 0)

    def test_failed_status_snapshot_still_reaps_child(self):
        with (tempfile.TemporaryDirectory() as folder, patch.object(subprocess, 'Popen') as start,
              patch.object(pipeline, 'write_json_atomic', side_effect=[OSError('disk full'), None])):
            child = start.return_value
            child.poll.return_value = None
            child.wait.side_effect = [subprocess.TimeoutExpired('worker', 10), -9]
            with self.assertRaisesRegex(OSError, 'disk full'):
                pipeline.stage(Path(folder), [], 'evidence', ['worker'], {}, {})
            child.terminate.assert_called_once()
            child.kill.assert_called_once()
            self.assertEqual(child.wait.call_count, 2)

    def test_headshot_identity_is_resolved_checked_and_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).resolve() / 'headshots.json'
            asset = path.with_name('head.png')
            asset.write_bytes(b'synthetic')
            entry = dict(name='Alpha', file=asset.name)
            sha = pipeline.digest(asset)
            for extra, album in [({}, {sha}), ({'sha256': 'wrong'}, set()),
                                 ({'source_id': 'album'}, {'album'}), ({'source_sha256': 'album'}, {'album'})]:
                path.write_text(json.dumps(dict(headshots=[dict(entry, **extra)])))
                with self.assertRaises(ValueError):
                    pipeline._validated_headshots(path, album)
            path.write_text(json.dumps(dict(headshots=[entry])))
            data, bindings = pipeline._validated_headshots(path, set())
            self.assertEqual(bindings, {str(asset): sha, str(path): pipeline.digest(path)})
            self.assertEqual(data['headshots'][0], dict(entry, file=str(asset), sha256=sha))

    def test_attribution_cache_persists_written_judgments_on_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source'
            source.write_bytes(b'original')
            config = dict(code_sha256={}, bindings={str(source): pipeline.digest(source)})
            cache = root / 'cache'
            cache.mkdir()
            (cache / 'old.json').write_text('prior')
            with self.assertRaises(ValueError):
                with pipeline._attribution_cache(cache) as shared:
                    self.assertEqual(shared, cache.resolve())
                    self.assertEqual((shared / 'old.json').read_text(), 'prior')
                    (shared / 'new.json').write_text('judgment')
                    source.write_bytes(b'changed')
                    pipeline._verify_run(config)
            self.assertEqual((cache / 'old.json').read_text(), 'prior')
            self.assertEqual((cache / 'new.json').read_text(), 'judgment')

    def test_changed_embedding_miss_never_publishes_and_unchanged_keys_reuse(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder, patch.object(sys, 'stdout', io.StringIO()):
            root = Path(folder).resolve()
            cache = root / 'cache'
            ref, photo = root / 'logo.png', root / 'photo.png'
            Image.new('RGB', (32, 32), 'black').save(ref)
            Image.new('RGB', (32, 32), 'white').save(photo)
            (root / 'prepared-logos').mkdir()
            pipeline.write(root / 'prepared-logos/gallery.json',
                           dict(references=[dict(file=str(ref), kind='logo', name='Alpha')]))
            pipeline.write(root / 'inputs.json', dict(images=[dict(id=pipeline.digest(photo), file=str(photo))]))
            config = dict(embedding_cache=cache, settings=FINE)
            encoder = Mock(spec=['encode', 'cache_signature'], cache_signature={})

            def encode(images):
                if len(images) > 1:
                    photo.write_bytes(b'changed during inference')
                return np.ones((len(images), 1), np.float32)

            encoder.encode.side_effect = encode
            with self.assertRaisesRegex(ValueError, 'during embedding'):
                pipeline._verified_retrieve(config, root, encoder)
            self.assertEqual(list(cache.iterdir()), [])
            Image.new('RGB', (32, 32), 'white').save(photo)
            encoder.encode.side_effect = lambda images: np.ones((len(images), 1), np.float32)
            cold = pipeline._verified_retrieve(config, root, encoder)
            encoder.encode.side_effect = AssertionError('Unexpected cache miss')
            warm = pipeline._verified_retrieve(config, root, encoder)
            self.assertTrue(warm['images'][0]['embedding_cache_hit'])
            for group in ('images', 'references'):
                path = Path(cold[group][0]['embedding_file'])
                self.assertEqual(path.parent, cache)
                self.assertTrue(path.exists())
                self.assertEqual(str(path), warm[group][0]['embedding_file'])

    def test_final_queue_membership_tracks_swaps_without_mutating_baseline(self):
        baseline = dict(review_order=list('abc'), deferred_order=['d'], review_ids=list('abc'),
                        deferred_ids=['d'], limits=['baseline'])
        swaps = dict(review_order=list('bad'), deferred_order=['c'], limits=['boundary'])
        final = pipeline._final_queue(baseline, list('abcd'), swaps)
        self.assertEqual(final['review_order'], list('bad'))
        self.assertEqual(final['review_ids'], list('abd'))
        self.assertEqual(final['deferred_ids'], ['c'])
        self.assertEqual(final['limits'], ['baseline', 'boundary'])
        self.assertEqual(baseline['review_ids'], list('abc'))
        self.assertEqual(baseline['deferred_order'], ['d'])

    def test_queue_digests_and_historical_multi_event_format(self):
        import select_context_review_queue as queues
        from run_vlm_boundary import select_band
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            context, readings, ranking, output = [root / n for n in ('context', 'ocr', 'rank', 'queue')]
            pipeline.write(context, dict(sponsors=['Alpha']))
            pipeline.write(readings, dict(images=[dict(id='a', source_sha256='a', rotations=[dict(text=[])])]))
            baseline = dict(ids=['a'], protected=['a'], graph_order=[])
            argv = ['queue', '--ranking', str(ranking), '--context', str(context), '--ocr', str(readings),
                    '--output', str(output), '--context-sha256', pipeline.digest(context), '--event-key', 'event']
            with patch.object(sys, 'argv', argv), patch.object(sys, 'stdout', io.StringIO()):
                for key in ('ocr_sha256', 'context_sha256'):
                    ranking.write_text(json.dumps({'event': dict(baseline, **{key: 'wrong'})}))
                    with self.assertRaisesRegex(ValueError, 'ranking input'):
                        queues.main()
                    self.assertFalse(output.exists())
                ranking.write_text(json.dumps({'event': baseline}))
                queues.main()
                self.assertEqual(pipeline.read(output)['review_ids'], ['a'])
        ids = list(range(100))
        for cut, protected in [(10, ids[:10]), (100, []), (0, [])]:
            self.assertEqual(select_band(dict(review_order=ids[:cut], deferred_order=ids[cut:]), protected)[1], [])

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
                patch('reference_retrieval.load_inputs', side_effect=StopIteration) as load_inputs,
                patch.object(ocr, 'run_ocr') as recognize,
                self.assertRaises(StopIteration),
            ):
                pipeline.evidence(config, Path('unused'))
            self.assertTrue(load_inputs.call_args.kwargs['verify_hashes'])
            self.assertTrue(recognize.call_args.kwargs['verify_source_hashes'])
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


class FusionTests(unittest.TestCase):
    def test_ocr_weight_breaks_full_precision_tie(self):
        votes = fusion.compute_family_evidence(
            ['a'], ['Visual'], np.array([[3.]]), {'a': [dict(owner='Alpha', term='alpha', alnum_len=5)]},
            {}, {})
        self.assertEqual(votes['fused_top1_by_id']['a'], ('Alpha', round(1/9, 6), 2))

    def test_shared_and_multi_ocr_obey_ceiling_before_rescue(self):
        order = list('abcdefghij')
        for shared in [set('abcdef'), set('ab'), set()]:
            votes = dict(shared_ids=shared, multi_ocr_ids=set('abcdef'), per_sponsor_ranked={})
            selected, deferred, rescued = fusion.build_fused_shortlist(
                order, votes, .3, extra_ids=['a', 'g', 'g', 'outside'])
            self.assertEqual(selected, list('abcg'))
            self.assertEqual(rescued, ['g'])
            self.assertEqual(deferred, list('defhij'))

    def test_shared_cap_counts_only_new_photos_after_ocr_and_quotas(self):
        order = list('abcdefghijklmnop')
        votes = dict(multi_ocr_ids={'p'}, shared_ids=set('hijklmnp'),
                     per_sponsor_ranked={'Alpha': [(1., 1, 'm')], 'Beta': [(1., 1, 'h')]})
        selected, deferred, rescued = fusion.build_fused_shortlist(order, votes, .5, per_sponsor_quota=1)
        self.assertEqual(selected, list('pmhijabc'))
        self.assertEqual(deferred, list('defgklno'))
        self.assertEqual(rescued, [])

    def test_one_owner_constant_and_singleton_cohorts_keep_direct_evidence(self):
        for raw in ([[.2]], [[.2], [.5]], [[.2, .5], [.2, .8]]):
            ids = list('ab')[:len(raw)]
            core = {i: dict(names=['Alpha'] if i == 'a' else [], queued=i == 'a') for i in ids}
            result = ranking.initial_order(ids, ['Alpha', 'Beta'][:len(raw[0])], raw, np.zeros_like(raw),
                                           [[.1]] * len(ids), [dict(owner='Other')], core, {'a'},
                                           logo.load_model(MODEL), np.zeros(5))
            self.assertEqual(result['protected'], ['a'])
            self.assertEqual(result['order'], ids[1:])
            self.assertEqual(result['candidates'], core)
            order, _ = ranking.graph_order(ids, ['a'], ids[1:], np.eye(1, 1536).repeat(len(ids), 0), {'a'})
            self.assertEqual(order, ids[1:])

    def test_variants_compete_only_against_other_owners(self):
        from portable_candidate_evidence import build
        ctx = dict(sponsors=[dict(name=n) for n in ['Alpha', 'Beta', 'NoLogo']],
                   name_equivalents={'A Inc': 'Alpha'})
        with tempfile.TemporaryDirectory() as folder:
            vectors = np.eye(3, 768, dtype=np.float32)
            refs = []
            for idx, name in enumerate(['Alpha', 'A Inc', 'Beta']):
                path = Path(folder) / f'{idx}.npz'
                np.savez(path, features=vectors[idx:idx+1])
                refs.append(dict(name=name, embedding_file=str(path)))
            photo = Path(folder) / 'photo.npz'
            np.savez(photo, features=np.array([[.5, .8, .2]], dtype=np.float32) @ vectors)
            row = dict(id='a', sha256='a', file='a', ranking=[], width=20, height=20,
                       boxes=[[0, 0, 20, 20]], embedding_file=str(photo))
            data, _, _ = build(dict(images=[row], references=refs),
                               dict(images=[dict(id='a', rotations=[])]), ctx,
                               [dict(text='text', owner='NoLogo')], ['text'], vectors[:1])
            self.assertEqual(data['owners'], ['Alpha', 'Beta'])
            np.testing.assert_allclose(data['raw'], [[.8, .2]])
            np.testing.assert_allclose(data['margin'], [[.6, -.6]])
            self.assertEqual(data['queries'][0]['owner'], 'NoLogo')


class OcrSpeedTests(unittest.TestCase):
    def test_five_character_literals_match_complete_contiguous_token_spans(self):
        context = dict(sponsors=[dict(name=n) for n in ('C-SPAN', 'AI Lab', 'FedEx', 'Intel', 'Shell')])
        for text, expected in [
            ('Watch C-SPAN today', ['C-SPAN']),
            ('Visit AI Lab here', ['AI Lab']),
            ('Shipped via Fed Ex', ['FedEx']),
            ('A I L A B', ['AI Lab']),
            ('Artificial Intelligence and seashells', []),
            ('Artificial Intelligence #event', []),
            ('seashells and @organizer', []),
            ('@myIntel and seashells', ['Intel']),
            ('#TeamShell and Intelligence', ['Shell']),
            ('Unfed Ex or Fed Express', []),
            ('AI research Lab', []),
            ('Fed https://example.com Ex', []),
        ]:
            with self.subTest(text=text):
                image = dict(rotations=[dict(rotation_clockwise=0, text=[dict(text=text)])])
                matches = ocr.proposals(image, context)['candidates']
                self.assertEqual([(c['name'], c['basis']) for c in matches],
                                 [(name, 'ocr_literal') for name in expected])

    def test_short_acronym_is_not_a_literal(self):
        context = dict(sponsors=[dict(name='ABC Open Source Society')], company_suffix_acronyms=True)
        image = dict(rotations=[dict(rotation_clockwise=0, text=[dict(text='O.S.S.')])])
        self.assertEqual(ocr.proposals(image, context)['candidates'], [])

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
    with tempfile.TemporaryDirectory() as folder:
        cache = Path(folder)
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
