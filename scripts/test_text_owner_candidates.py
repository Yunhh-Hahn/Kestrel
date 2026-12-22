"""Synthetic owner math and cache contracts. No model or OCR inference."""
import copy
import contextlib
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import text_owner_candidates as tool
import test_text_backup as fixtures
import test_fast_reference_sort as sort_fixtures


class OwnerMathTests(unittest.TestCase):
    def test_raw_owner_max_precedes_population_z(self):
        queries = [dict(owner='A'), dict(owner='A'), dict(owner='B')]
        scores, stats = tool.owner_scores([[.9, .1, .1], [.8, .9, .2], [.7, .2, .3]], queries)
        self.assertAlmostEqual(stats[0]['mean'], (.9 + .9 + .7) / 3)
        self.assertAlmostEqual(stats[0]['std'], np.std([.9, .9, .7], ddof=0))
        self.assertEqual([s['owner'] for s in scores], ['A', 'A', 'B'])
        self.assertAlmostEqual(scores[0]['score'], 1 / np.sqrt(2))

    def test_all_photos_normalize_before_filtering_and_floor_total_quota(self):
        rows = [dict(id=str(i), reviewed=False, final=dict(candidates=[]), review_destinations=[]) for i in range(10)]
        from export_reference_candidates import destinations
        for row in rows[:8]:
            row['final']['candidates'] = [dict(name='Existing', match='UNCERTAIN')]
            row['review_destinations'] = destinations(row['final'])
        scores, _ = tool.owner_scores([[i] for i in range(10)], [dict(owner='A')])
        selected, quota = tool.select_hints(rows, scores, 17.2)
        self.assertEqual([hint['id'] for hint in selected], ['9'])
        self.assertEqual(quota, dict(budget_percent=17.2, cohort_size=10, quota=1, available_unassigned=2, selected=1))
        self.assertAlmostEqual(selected[0]['score'], (9 - 4.5) / np.std(range(10), ddof=0))
        self.assertEqual(tool.select_hints(rows, scores, 100)[1]['selected'], 2)
        self.assertEqual(tool.select_hints(rows, scores, 0)[0], [])
        self.assertEqual(tool.select_hints(rows, scores, 9.9)[0], [])

    def test_ties_inactive_owners_and_invalid_budgets(self):
        scores, stats = tool.owner_scores([[1, 1, 0], [0, 0, 0]], [dict(owner='B'), dict(owner='A'), dict(owner='C')])
        self.assertEqual([s['owner'] for s in scores], ['A', 'A'])
        self.assertFalse(stats[2]['active'])
        rows = [dict(id=i, reviewed=False, final=dict(candidates=[]), review_destinations=[]) for i in ('b', 'a')]
        scores = [dict(owner='A', score=1, raw_cos=.2)] * 2
        self.assertEqual(tool.select_hints(rows, scores, 50)[0][0]['id'], 'a')
        for percent in (-1, 101, float('nan'), float('inf'), True):
            with self.subTest(percent=percent), self.assertRaises(ValueError):
                tool.budget_percent(percent)
        with self.assertRaisesRegex(ValueError, 'inactive'):
            tool.owner_scores([[1], [1]], [dict(owner='A')])

    def test_only_supplied_names_products_and_owner_validation(self):
        context = dict(sponsors=[dict(name='B'), dict(name='A')], product_mappings={'Product': 'B', 'product': 'B'},
                       project_mappings={'project': 'A'}, name_equivalents={'Alias': 'A'}, event_facts=['not a query'])
        config = tool.configuration(context, 17.2)
        self.assertEqual(config['queries'], [dict(owner='A', group='names', text='this is a photo of the a logo.'),
                                           dict(owner='B', group='names', text='this is a photo of the b logo.'),
                                           dict(owner='B', group='products', text='this is a photo of product.')])
        context['product_mappings']['Bad'] = 'Unknown'
        with self.assertRaises(ValueError): tool.configuration(context, 17.2)


class OwnerCacheTests(unittest.TestCase):
    write = fixtures.TextBackupTests.write
    persist = fixtures.TextBackupTests.persist

    def setUp(self):
        fixtures.TextBackupTests.setUp(self)
        for row in self.review['images']:
            row.update(first_pass=copy.deepcopy(row['final']), status='unassigned', shared_status='unknown')
        self.review.update(summary=dict(possible_named_assignments=1), policy='Synthetic baseline.')
        self.persist()

    def run_stage(self, percent=34):
        return tool.run(self.review, self.source, json.loads(self.context.read_text()), self.features_path,
                        self.root / 'owner', self.root / 'local-checkpoint', percent)

    def test_additive_hints_preserve_first_pass_shared_and_weak_evidence(self):
        before = copy.deepcopy(self.review)
        with patch('text_backup.model_identity', return_value={}), patch.object(tool, 'encode_queries', side_effect=fixtures.TextBackupTests.fake_encode) as encode:
            result = self.run_stage()
        self.assertEqual(encode.call_count, 1)
        self.assertEqual(result['quota']['selected'], 1)
        changed = self.review['images'][0]
        self.assertEqual(changed['first_pass'], before['images'][0]['first_pass'])
        self.assertEqual(changed['final']['possible_no_candidates'], before['images'][0]['final']['possible_no_candidates'])
        self.assertEqual(changed['final']['shared_event_branding'], before['images'][0]['final']['shared_event_branding'])
        self.assertEqual(changed['final']['candidates'][0]['match'], 'UNCERTAIN')
        self.assertEqual(changed['final']['candidates'][0]['sources'][0]['kind'], 'text_owner_rank_hint')
        self.assertEqual(self.review['images'][1:], before['images'][1:])
        self.assertIn('Candidates/Arc’teryx', changed['review_destinations'])
        self.assertEqual(tool.validate_saved(self.root / 'owner')['hints'], result['hints'])
        with patch.object(tool, 'encode_queries', side_effect=AssertionError('no repeat inference')), patch('text_backup.model_identity', return_value={}):
            self.review = before
            self.assertEqual(self.run_stage()['hints'], result['hints'])

    def test_binding_budget_queries_baseline_runtime_features_and_cache_tampering(self):
        before = copy.deepcopy(self.review)
        with patch('text_backup.model_identity', return_value={}), patch.object(tool, 'encode_queries', side_effect=fixtures.TextBackupTests.fake_encode):
            self.run_stage()
        self.review = copy.deepcopy(before)
        with patch('text_backup.model_identity', return_value={}), patch.object(tool, 'encode_queries', side_effect=AssertionError('must not infer')):
            with self.assertRaisesRegex(ValueError, 'binding changed'): self.run_stage(35)
            context = json.loads(self.context.read_text()); context['product_mappings'] = {'new': 'Arc’teryx'}
            self.write(self.context, context)
            with self.assertRaisesRegex(ValueError, 'binding changed'): self.run_stage()
            self.write(self.context, dict(sponsors=[dict(name='Arc’teryx')], product_mappings={}))
            self.review['images'][0]['final']['unresolved_claims'].append('new')
            with self.assertRaisesRegex(ValueError, 'binding changed'): self.run_stage()
        with patch.object(importlib.metadata, 'version', return_value='changed'):
            with self.assertRaisesRegex(ValueError, 'runtime changed'): tool.validate_saved(self.root / 'owner')
        feature = Path(self.source['images'][0]['embedding_file'])
        original = feature.read_bytes(); feature.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'source binding changed'): tool.validate_saved(self.root / 'owner')
        feature.write_bytes(original)
        (self.root / 'owner/text-vectors.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'sealed artifacts changed'): tool.validate_saved(self.root / 'owner')

    def test_shared_and_unresolved_routes_never_receive_hints(self):
        from export_reference_candidates import destinations
        for row, change in zip(self.review['images'][:2], (dict(shared_event_branding=True), dict(unresolved_claims=['existing claim']))):
            row['final'].update(change); row['review_destinations'] = destinations(row['final'])
        with patch('text_backup.model_identity', return_value={}), patch.object(tool, 'encode_queries', side_effect=fixtures.TextBackupTests.fake_encode):
            result = self.run_stage(100)
        self.assertEqual(result['hints'], [])
        self.assertTrue(self.review['images'][0]['final']['shared_event_branding'])
        self.assertEqual(self.review['images'][1]['final']['unresolved_claims'], ['existing claim'])

    def test_encoder_runs_in_separate_process_and_reuses_existing_encoder(self):
        payload = dict(vectors=[[1.] + [0.] * 767], tokens=[dict(native_keys=['input_ids'])], timing=dict(text_encode_seconds=1))
        with patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout=json.dumps(payload))) as execute:
            timing = {}; vectors, _ = tool.encode_queries(['query'], self.root, timing)
        self.assertEqual(vectors.dtype, np.float32)
        self.assertEqual(timing['text_encode_seconds'], 1)
        self.assertEqual(execute.call_args.args[0][0], sys.executable)
        self.assertIn('from text_backup import encode', execute.call_args.args[0][2])
        self.assertTrue(execute.call_args.kwargs['check'])

    def test_current_no_stays_no_without_contradictory_hint(self):
        row = self.review['images'][0]
        row['final']['candidates'] = [dict(name='Arc’teryx', match='NO', sources=[dict(kind='existing')])]
        row['first_pass'] = copy.deepcopy(row['final'])
        before = copy.deepcopy(row)
        with patch('text_backup.model_identity', return_value={}), patch.object(tool, 'encode_queries', side_effect=fixtures.TextBackupTests.fake_encode):
            result = self.run_stage(100)
        self.assertEqual(row, before)
        self.assertEqual([hint['id'] for hint in result['hints']], ['b' * 64])
        with self.assertRaisesRegex(ValueError, 'duplicates'):
            tool.apply_hints(self.review, [dict(id=row['id'], owner='Arc’teryx', score=1, raw_cos=1)], dict(binding_sha256='synthetic'))

    def test_partial_vectors_or_tokens_without_cache_receipt_fail_before_encoding(self):
        before = copy.deepcopy(self.review)
        with patch('text_backup.model_identity', return_value={}), patch.object(tool, 'encode_queries', side_effect=fixtures.TextBackupTests.fake_encode):
            self.run_stage()
        folder = self.root / 'owner'
        (folder / 'seal.json').unlink()
        (folder / 'text-cache.json').unlink()
        vector_bytes = (folder / 'text-vectors.npz').read_bytes()
        for remaining in ('text-vectors.npz', 'tokens.json'):
            with self.subTest(remaining=remaining):
                self.review = copy.deepcopy(before)
                if remaining == 'tokens.json':
                    (folder / 'text-vectors.npz').unlink()
                else:
                    (folder / 'tokens.json').unlink()
                with patch('text_backup.model_identity', return_value={}), patch.object(tool, 'encode_queries', side_effect=AssertionError('must not infer')):
                    with self.assertRaisesRegex(ValueError, 'Query vectors/tokens exist without text-cache.json. Use a new output.'):
                        self.run_stage()
                if remaining == 'text-vectors.npz':
                    (folder / 'tokens.json').write_text('[]')
                    self.assertEqual((folder / 'text-vectors.npz').read_bytes(), vector_bytes)


class OwnerSortIntegrationTests(unittest.TestCase):
    write = sort_fixtures.CachedRunTests.write

    def setUp(self):
        sort_fixtures.CachedRunTests.setUp(self)
        from PIL import Image
        from reference_retrieval import digest, crop_boxes
        self.options.update(ocr_candidates=None, skip_ocr=True)
        self.model = self.root / 'local-model'; self.model.mkdir()
        runtime = {name: importlib.metadata.version(name) for name in ('transformers', 'torch', 'Pillow', 'torchvision')}
        rows = [self.row]
        for color in ('green', 'blue'):
            original = self.root / (color + '.png'); Image.new('RGB', (3, 3), color).save(original)
            rows.append(dict(id=digest(original), file=str(original)))
        self.inputs = self.write('inputs.json', dict(images=rows))
        self.options['inputs'] = self.inputs
        self.ranked.update(target_manifest_sha256=digest(self.inputs), runtime=runtime,
                           crop_settings=dict(scales=[.5, .25], overlap=.25))
        ranked = []
        for i, row in enumerate(rows):
            metadata = dict(sha256=row['id'], model=self.ranked['model'], revision=self.ranked['model_revision'],
                            preprocess=self.ranked['preprocess'], runtime=runtime, boxes=[list(b) for b in crop_boxes(3, 3)])
            stem = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
            self.write(stem + '.json', metadata)
            vectors = np.zeros((len(metadata['boxes']), 768), np.float32); vectors[:, i] = 1
            np.savez_compressed(self.root / (stem + '.npz'), features=vectors)
            entry = copy.deepcopy(self.ranked['images'][0])
            entry.update(row, sha256=row['id'], embedding_file=str(self.root / (stem + '.npz')),
                         boxes=metadata['boxes'], width=3, height=3)
            entry['ranking'][0]['score'] = .9 if i == 0 else .1
            ranked.append(entry)
        self.ranked['images'] = ranked
        self.rankings = self.write('rankings.json', self.ranked); self.options['rankings'] = self.rankings

    def encode(self, *args):
        vectors = np.zeros((1, 768), np.float32); vectors[0, 1] = 1
        return vectors, [dict(input_ids=[[0] * 64], native_keys=['input_ids'])]

    def test_core_integration_off_resume_changed_budget_and_feature_failure(self):
        from fast_reference_sort import run
        with patch.object(tool, 'run', side_effect=AssertionError('off')), patch.object(tool, 'validate_saved', side_effect=AssertionError('off')):
            run(**self.options)
        baseline = json.loads((self.options['output'] / 'review-manifest.json').read_text())
        options = dict(self.options, output=self.root / 'enabled', model_path=self.model, text_owner_budget_percent=34)
        with patch('text_backup.model_identity', return_value={}), patch.object(tool, 'encode_queries', side_effect=self.encode) as encode, \
             patch('local_inference_processes.snapshot', return_value=sort_fixtures.process_receipt()), \
             patch('reference_retrieval.Encoder', side_effect=AssertionError('no duplicate image encoding')), \
             patch('ocr_reference_candidates.run_ocr', side_effect=AssertionError('no OCR')):
            run(**options)
            report = json.loads((options['output'] / 'review-manifest.json').read_text())
            self.assertEqual(report['images'][0], baseline['images'][0])
            self.assertEqual(report['images'][2], baseline['images'][2])
            self.assertEqual(report['images'][1]['first_pass'], baseline['images'][1]['first_pass'])
            self.assertEqual(report['images'][1]['final']['candidates'][0]['name'], 'EA')
            self.assertEqual(report['summary']['text_owner_review_photos'], 1)
            self.assertEqual(report['summary']['candidate_review_photos'], 2)
            self.assertTrue(run(**options)['artifact_reused']); self.assertEqual(encode.call_count, 1)
            with self.assertRaisesRegex(ValueError, 'Output binding changed'):
                run(**dict(options, text_owner_budget_percent=35))
            feature = Path(self.ranked['images'][0]['embedding_file']); feature.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'source binding changed'): run(**options)




if __name__ == '__main__': unittest.main()
