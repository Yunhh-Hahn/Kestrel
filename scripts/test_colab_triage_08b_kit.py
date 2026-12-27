"""Unit tests for dataset-bug fixes in train_orpo_v3 and colab_triage_08b_kit."""
import ast
import io
import json
import os
import zipfile
from unittest.mock import Mock, patch

from PIL import Image
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_orpo_v3 as orpo3
import colab_triage_08b_kit as kit
import colab_orpo_v3_kit as orpo_kit
import stage2_sponsor_attribution as s2


class TestDatasetBugFixes(unittest.TestCase):
    def test_exact_canonical_agreement_for_borrowed_evidence(self):
        resolve = s2.make_resolver(s2.compact_context(dict(
            sponsors=['Example', 'Another'], name_equivalents={'X': 'Example'})))
        gt = dict(route='sponsor', primary_sponsors=['Example'])
        raw = dict(route='sponsor', primary_sponsors=['X'], evidence='X on the banner')
        self.assertEqual(orpo3.target_evidence(gt, raw, resolve), raw['evidence'])
        for prediction in [dict(raw, route='uncertain'), dict(raw, primary_sponsors=['X', 'Another']),
                           dict(raw, primary_sponsors=['X', 'Unlisted'])]:
            self.assertEqual(orpo3.target_evidence(gt, prediction, resolve), '')
        both = dict(gt, primary_sponsors=['Example', 'Another'])
        self.assertEqual(orpo3.target_evidence(both, raw, resolve), '')

    def test_import_checks_migrated_negatives_independent_corrections_and_originals(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ctx = dict(sponsors=['Example'])
            cctx = s2.compact_context(ctx)
            resolve = s2.make_resolver(cctx)
            neg = orpo3.normalize_target_json(dict(route='none', evidence='Blank wall'), resolve)
            pos = orpo3.normalize_target_json(dict(route='sponsor', primary_sponsors=['Example']), resolve)
            packet = dict(ocr_lines=[], evidence_crop=None)
            rows = []
            for i in range(3):
                path = root / str(i)
                path.write_bytes(bytes([i]))
                rows.append(dict(packet, file=str(path), id=s2.sha256_file(path), year=2026,
                                 compact_context=cctx, category='fp_to_none', source='gt_vs_base4b',
                                 chosen=neg, rejected=pos))
            rows[2].update(category='teacher_correction', source='teacher_vs_base4b')
            labels = {r['id']: dict(neg, uninspected_migrated=i != 1) for i, r in enumerate(rows)}
            cfg = dict(stage1_dir=root, context_path=root/'context.json', labels_path=root/'gt.json')
            cfg['context_path'].write_text(json.dumps(ctx))
            (root/'inputs.json').write_text(json.dumps(dict(images=rows)))
            src = root / 'legacy.jsonl'
            orpo3.write_rows(src, rows)
            with (patch.dict(orpo3.DEFAULT_SOURCES, {2026: cfg}),
                  patch.object(orpo3, 'holdout_ids', return_value=set()) as holdout,
                  patch.object(orpo3, 'load_ground_truth_by_id', return_value=labels),
                  patch.object(orpo3, 'build_stage1_packets', return_value=dict(shortlist_packets=rows)),
                  patch.object(orpo3, 'source_predictions', return_value=({r['id']: pos for r in rows}, {})),
                  patch.object(orpo3, '_teacher_records', return_value={(2026, rows[2]['id']): dict(target=neg)})):
                self.assertEqual(orpo3.read_training_rows(src, importing=True), rows[1:])
                with self.assertRaises(ValueError):
                    orpo3.read_training_rows(src)
                holdout.return_value = {rows[1]['id']}
                with self.assertRaisesRegex(ValueError, 'holdout'):
                    orpo3.read_training_rows(src, importing=True)
                holdout.return_value = set()
                Path(rows[1]['file']).write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    orpo3.read_training_rows(src, importing=True)

    def test_both_notebooks_compile_with_quoted_basenames_and_block_cloud_event_data(self):
        bundle = 'sample "quoted".zip'
        artifact = 'student"; raise RuntimeError(); #'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'kit.ipynb'
            for module, options in [(kit, dict(artifact_name=artifact)), (orpo_kit, {})]:
                module.build_colab_notebook(path, bundle_name=bundle, **options)
                cells = [''.join(c['source']) for c in json.loads(path.read_text())['cells'] if c['cell_type']=='code']
                for cell in cells:
                    ast.parse(''.join(line for line in cell.splitlines(True) if not line.startswith('!')))
                self.assertIn(json.dumps(bundle), cells[1])
                if module is kit:
                    self.assertIn(json.dumps(artifact), cells[-1])
                self.assertIn('mm_token_type_ids', cells[-2])
                with patch.dict(os.environ, COLAB_RELEASE_TAG='test', KESTREL_LOCAL_BUNDLE_DIR=folder):
                    with self.assertRaisesRegex(RuntimeError, 'local machine'):
                        exec(cells[1], {})
                with self.assertRaises(FileExistsError):
                    module.build_colab_notebook(path)
                path.unlink()
            for kwargs in [dict(artifact_name='../outside'), dict(bundle_name='bad\n.zip'), dict(base_model='unknown')]:
                with self.assertRaises(ValueError):
                    kit.build_colab_notebook(path, **kwargs)

    def test_distinct_crops_and_production_prompt_turns(self):
        with tempfile.TemporaryDirectory() as folder, io.BytesIO() as stream:
            photo = Path(folder) / 'synthetic.png'
            Image.new('RGB', (40, 20), 'white').save(photo)
            ctx = dict(sponsors=['Example'], generic_ocr_stop=['scorer_secret'])
            row = dict(year=2026, file=str(photo), id=s2.sha256_file(photo), compact_context=ctx,
                       ocr_lines=['untrusted'], evidence_crop=[0, 0, 10, 10])
            second = dict(row, evidence_crop=[1, 1, 12, 12])
            with zipfile.ZipFile(stream, 'w') as archive:
                kit._pack_rows(archive, 'rows', [row, second, row], {}, 90, True)
            with zipfile.ZipFile(stream) as archive:
                packed = [json.loads(line) for line in archive.read('rows').splitlines()]
                self.assertEqual(len(archive.namelist()), 5)
                self.assertNotEqual(packed[0]['images'], packed[1]['images'])
                self.assertEqual(packed[0]['images'], packed[2]['images'])
                self.assertEqual(packed[0]['system_prompt'], s2.build_system_prompt(
                    s2.compact_context(ctx), addendum=s2.ENUM_ESCAPE_ADDENDUM))
                self.assertEqual(packed[0]['user_prompt'], s2.build_user_prompt(row['ocr_lines'], True))
                self.assertNotIn('scorer_secret', packed[0]['system_prompt'])

    def test_atomic_publication_loses_race_without_clobbering_results(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder)/'weights', Path(folder)/'metadata'
            with self.assertRaises(FileExistsError):
                with orpo3.new_outputs(a, b) as (first, second):
                    first.write_bytes(b'new')
                    second.write_bytes(b'new')
                    b.write_bytes(b'prior')
            self.assertEqual(list(Path(folder).iterdir()), [b])
            self.assertEqual(b.read_bytes(), b'prior')

    def test_eval_persists_inputs_and_raw_failures_without_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            model = root / 'test-revision'
            model.mkdir()
            adapter = root / 'model.safetensors'
            adapter.write_bytes(b'synthetic')
            adapter.with_suffix('.json').write_text(json.dumps(dict(alpha=1, rank=1)))
            ctx_path = root / 'context.json'
            ctx_path.write_text(json.dumps(dict(sponsors=['Example'])))
            cctx = s2.compact_context(json.loads(ctx_path.read_text()))
            labels = root / 'labels.json'
            packets, gt = [], {}
            for i, color in enumerate(('white', 'blue')):
                path = root / f'{i}.png'
                Image.new('RGB', (24, 24), color).save(path)
                pid = s2.sha256_file(path)
                packets.append(dict(file=str(path), id=pid, evidence_crop=None, ocr_lines=[]))
                gt[pid] = dict(route='none', primary_sponsors=[])
            labels.write_text(json.dumps(gt))
            output = root / 'report.json'
            mlx = Mock()
            vlm = Mock()
            vlm.load.return_value = (Mock(), Mock())
            config = dict(name='test', enum_escape=False, adapter=adapter, lora_alpha=0.5)
            with (patch.dict(sys.modules, {'mlx': mlx, 'mlx.core': mlx.core, 'mlx_vlm': vlm,
                                           'mlx_vlm.structured': vlm.structured}),
                  patch.dict(os.environ), patch.object(sys, 'stdout', io.StringIO()),
                  patch.dict(orpo3.DEFAULT_SOURCES, {2024: dict(labels_path=labels, context_path=ctx_path)}),
                  patch.object(orpo3, 'select_2024_n40_subset', return_value=({}, cctx, gt, packets)),
                  patch.object(orpo3, 'attach_lora_adapter'),
                  patch.object(orpo3.StaticSystemPrefixCache, 'try_build') as build):
                build.return_value.generate.side_effect = [Mock(text='malformed'), RuntimeError('inference failed')]
                orpo3.eval_2024_n40(model, adapter, output, [config])
                with self.assertRaises(FileExistsError):
                    orpo3.eval_2024_n40(model, adapter, output, [config])
            summary = json.loads(output.read_text())
            self.assertEqual(summary['selected_ids'], list(gt))
            self.assertEqual(summary['model_revision'], model.name)
            self.assertEqual(summary['results'][0]['adapter']['adapter_sha256'], s2.sha256_file(adapter))
            raw = output.parent / summary['raw_file']
            self.assertEqual(summary['raw_sha256'], s2.sha256_file(raw))
            records = [json.loads(line) for line in raw.read_text().splitlines()]
            self.assertEqual(records[0]['raw'], 'malformed')
            self.assertIn('inference failed', records[1]['error'])

    def test_train_consumes_built_pairs_and_eval_requires_adapter(self):
        with tempfile.TemporaryDirectory() as folder:
            argv = ['train', '--out-dir', folder]
            with (patch.object(sys, 'argv', argv + ['--build-dataset', '--train']),
                  patch.object(orpo3, 'build_orpo_v3_dataset', return_value=dict(pairs_file='returned')),
                  patch.object(orpo3, 'train_orpo_v3') as train, patch.object(sys, 'stdout', io.StringIO())):
                orpo3.main()
                self.assertEqual(train.call_args.kwargs['pairs_path'], Path('returned'))
            with (patch.object(sys, 'argv', argv + ['--eval-2024-n40']),
                  patch.object(sys, 'stderr', io.StringIO()), self.assertRaises(SystemExit)):
                orpo3.main()
            with (patch.object(sys, 'argv', argv + ['--eval-2024-n40', '--enum-escape-only']),
                  patch.object(orpo3, 'eval_2024_n40') as evaluate):
                orpo3.main()
                self.assertIsNone(evaluate.call_args.kwargs['adapter_path'])

    def test_is_generic_fallback_evidence(self):
        self.assertTrue(orpo3.is_generic_fallback_evidence(''))
        self.assertTrue(orpo3.is_generic_fallback_evidence('Visible sponsor branding supports Kardium.'))
        self.assertTrue(orpo3.is_generic_fallback_evidence('No listed sponsor branding is visibly supported in this photo.'))
        self.assertTrue(orpo3.is_generic_fallback_evidence('Prior reviewed negative retained under the stricter focus policy.'))
        self.assertFalse(orpo3.is_generic_fallback_evidence('A bright blue booth banner reads Kardium above the table.'))

    def test_load_gt_2026_includes_other_exhibitors_and_flags_migrated(self):
        cctx = {'sponsors': ['Major League Hacking', 'Huawei'], 'name_equivalents': {'MLH': 'Major League Hacking'}}
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / 'a.json').write_text(json.dumps({
                'id': 'a',
                'matches': [],
                'other_exhibitors': [{'name': 'MLH', 'evidence': 'Red MLH banner behind table.'}],
                'shared_event_branding': False,
                'focus_summary': '',
            }))
            (d / 'b.json').write_text(json.dumps({
                'id': 'b',
                'matches': [],
                'other_exhibitors': [],
                'shared_event_branding': False,
                'focus_summary': 'Prior reviewed negative retained under the stricter focus policy.',
                'source_review_context': 'old_ctx',
            }))
            gt = orpo3.load_ground_truth_by_id(d, cctx)
            self.assertEqual(gt['a']['route'], 'sponsor')
            self.assertEqual(gt['a']['primary_sponsors'], ['Major League Hacking'])
            self.assertEqual(gt['a']['evidence'], 'Red MLH banner behind table.')
            self.assertFalse(gt['a']['uninspected_migrated'])
            self.assertEqual(gt['b']['route'], 'none')
            self.assertEqual(gt['b']['evidence'], '')
            self.assertTrue(gt['b']['uninspected_migrated'])

    def test_load_gt_2025_respects_discovery_relevant_and_no_boilerplate(self):
        cctx = {'sponsors': ['Kardium', 'AMD'], 'name_equivalents': {}}
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'merged.json'
            p.write_text(json.dumps({
                'images': [
                    {
                        'id': 'p1',
                        'discovery_relevant': True,
                        'discovery_companies': ['Kardium'],
                        'notes': '',
                    },
                    {
                        'id': 'p2',
                        'discovery_relevant': False,
                        'supported_companies': ['AMD'],
                        'notes': 'False alarm.',
                    },
                ]
            }))
            gt = orpo3.load_ground_truth_by_id(p, cctx)
            self.assertEqual(gt['p1']['route'], 'sponsor')
            self.assertEqual(gt['p1']['primary_sponsors'], ['Kardium'])
            self.assertEqual(gt['p1']['evidence'], '')
            self.assertEqual(gt['p2']['route'], 'none')
            self.assertEqual(gt['p2']['primary_sponsors'], [])

    def test_stage2_cli_accepts_overview_max_edge(self):
        help_text = s2.__doc__ or ''
        self.assertTrue(len(help_text) > 0)
        import subprocess
        res = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / 'stage2_sponsor_attribution.py'), '--help'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('--overview-max-edge', res.stdout)


if __name__ == '__main__':
    unittest.main()
