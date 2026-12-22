"""In-process pipeline regressions using synthetic evidence and no model loads."""
import unittest
from unittest.mock import Mock, patch

import text_backup
from stage3_meta_fusion import route_album_with_meta_fusion


class PipelineFixTests(unittest.TestCase):
    def test_text_backup_continues_when_interop_threads_are_already_set(self):
        for threads in (1, 4):
            with self.subTest(threads=threads):
                torch = Mock()
                torch.get_num_interop_threads.return_value = threads
                torch.set_num_interop_threads.side_effect = RuntimeError('already initialized')
                transformers = Mock()
                # Stop at the first checkpoint access, just after thread setup.
                transformers.AutoTokenizer.from_pretrained.side_effect = FileNotFoundError('no tokenizer')
                with (
                    patch.dict('sys.modules', torch=torch, transformers=transformers),
                    patch.object(text_backup, 'random'),
                    patch.object(text_backup, 'np'),
                    self.assertRaisesRegex(FileNotFoundError, 'no tokenizer'),
                ):
                    text_backup.encode(['logo'], 'unused', {})
                if threads == 1:
                    torch.set_num_interop_threads.assert_not_called()
                else:
                    torch.set_num_interop_threads.assert_called_once_with(1)

    def test_shared_merch_ignores_single_brand_fallbacks(self):
        packet = {
            'id': 'tote', 'file': 'tote.jpg', 'stage1_rank': 1, 'crop_source': 'ocr',
            'ocr_hits': [{'owner': 'Trulioo', 'alnum_len': 7}],
            'safety_floor': {'eligible': True, 'sponsors': ['Trulioo']},
        }
        shared = {'parsed': {
            'route': 'every_sponsor', 'confidence': 'high',
            'evidence': 'Shared multi-sponsor tote bag.',
            'primary_sponsors': [], 'secondary_sponsors': [],
        }}
        for named_only in (False, True):
            with self.subTest(named_only=named_only):
                manifest, _ = route_album_with_meta_fusion(
                    schema_version='test/v1', album_size=1, packets=[packet], deferred_list=[],
                    raw_by_id={'tote': shared}, cctx={'sponsors': ['Trulioo']}, named_only=named_only,
                )
                active = manifest['auto_attributed'] + manifest['needs_review']
                if named_only:
                    self.assertEqual(active, [])
                    self.assertEqual([row['id'] for row in manifest['rejected']], ['tote'])
                else:
                    self.assertEqual([row['folder'] for row in active], ['Every sponsor'])
                    self.assertEqual(active[0]['primary_sponsors'], [])
                    self.assertEqual(manifest['rejected'], [])
