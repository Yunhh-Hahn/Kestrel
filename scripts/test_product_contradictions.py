import copy
import json
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import product_contradictions as audit


class ProductConflictsTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(id='a', route='sponsor', meta_source='vlm_4b', folder='Snack',
                        primary_sponsors=['Snack', 'Audio'], evidence='The Audio logo is on a box. A Snack cup.',
                        review_evidence=dict(reason='verified_product'))
        self.packet = dict(ocr_hits=[], product_hits=[], shared_hits=[], visual_top5=[], ocr_lines=['blurry'])
        # The two overlapping tiles show the same logo and model in the same place.
        self.hits = [dict(region_index=r, confidence=1., text=t, box_in_region=[x, .3, .02, .03])
                     for r, base in [(1, .75), (2, .75 - 2/3)]
                     for t, x in [('ABC', base), ('MODEL123', base+.06)]]
        self.ocr = dict(rotations=[dict(rotation_clockwise=0, text=self.hits)],
                        original_exif_oriented_size=[1000, 750])

    def test_missing_brand_on_first_pass_does_not_prevent_a_check(self):
        self.assertEqual(audit.text_conflicts(self.row, set()), [])
        self.assertTrue(audit.should_read(self.row, self.packet))
        self.assertEqual(audit.disputed_owner(self.row, self.packet), 'Audio')
        self.assertEqual(audit.packages(self.ocr, set())[0]['marks'], ['ABC'])

    def test_owner_must_match_a_complete_normalized_span(self):
        row = dict(self.row, primary_sponsors=['Snack', 'SAP'], evidence='This is a package.')
        self.assertIsNone(audit.disputed_owner(row, self.packet))
        row['evidence'] = 'The ASAP package.'
        self.assertIsNone(audit.disputed_owner(row, self.packet))
        row['evidence'] = 'The Sap package.'
        self.assertEqual(audit.disputed_owner(row, self.packet), 'SAP')
        row.update(primary_sponsors=['Snack', 'Acme Corp'], evidence='ACME   Corp headset.')
        self.assertEqual(audit.disputed_owner(row, self.packet), 'Acme Corp')

    def test_keep_sponsor_aliases_and_registered_products(self):
        ctx = dict(sponsors=['Audio'], name_equivalents={'ABC': 'Audio'}, product_mappings={'DEF': 'Audio'})
        protected = audit._protected_terms(ctx)
        self.assertEqual(audit.packages(self.ocr, protected)[0]['marks'], [])
        self.row['evidence'] = 'DEF headphones'
        self.assertEqual(audit.text_conflicts(self.row, protected), [])

    def test_repeated_coordinates_and_distinct_tiles_required(self):
        self.hits[2]['box_in_region'][0] += .1
        self.assertEqual(audit.packages(self.ocr, set())[0]['marks'], [])
        self.hits[3]['region_index'] = 1
        self.assertFalse(audit.packages(self.ocr, set()))

    def test_do_not_resolve_when_both_sponsors_have_support_or_neither_does(self):
        self.packet['ocr_hits'] = [dict(owner='Audio')]
        self.assertFalse(audit.should_read(self.row, self.packet))
        self.assertIsNone(audit.disputed_owner(self.row, self.packet))
        self.packet['ocr_hits'].clear()
        self.row.pop('review_evidence')
        self.assertIsNone(audit.disputed_owner(self.row, self.packet))

    def test_shared_merch_and_face_only_are_out_of_scope(self):
        for route in ('every_sponsor', 'rep_face_match'):
            self.assertFalse(audit.should_read(dict(self.row, route=route), self.packet))
        self.packet['shared_hits'] = [dict(owner='Every sponsor')]
        self.assertIsNone(audit.disputed_owner(self.row, self.packet))

    def test_no_cascade_or_auto_change_from_a_matching_code(self):
        direct = dict(id='a', claimed_owner='Audio', flag=True, packages=[dict(code='MODEL123', marks=['ABC'])])
        linked = dict(id='b', claimed_owner='Audio', flag=False, packages=[dict(code='MODEL123', marks=[])])
        data = {'a': self.row, 'b': dict(self.row, id='b')}
        before = copy.deepcopy(data)
        proposals = audit.review_proposals([direct, linked], data)
        self.assertEqual(proposals[0]['suggested_primaries'], ['Snack'])
        self.assertEqual(proposals[1]['source_ids'], ['a'])
        self.assertNotIn('suggested_primaries', proposals[1])
        self.assertEqual(data, before)
        collision = dict(direct, id='c', packages=[dict(code='MODEL123', marks=['XYZ'])])
        self.assertEqual(audit.review_proposals([direct, linked, collision], data), [])

    def test_default_checks_the_package_without_enabling_experimental_routing(self):
        self.row.pop('review_evidence')
        linked = dict(self.row, id='b', primary_sponsors=['Audio'], folder='Audio')
        album = dict(needs_review=[self.row], auto_attributed=[linked])
        before = copy.deepcopy(album)
        packets = {'a': self.packet, 'b': dict(self.packet, ocr_lines=['MODEL123'])}
        built = dict(compact_context=dict(sponsors=['Snack', 'Audio']), make_packet=packets.get,
                     album_size=2, embedding_by_id={})
        other = copy.deepcopy(self.ocr)
        other['rotations'][0]['text'] = self.hits[1::2]
        with patch.object(audit, '_read_ocr', return_value={'a': self.ocr, 'b': other}), \
             patch('deferred_recheck.product_matches', return_value={'a': ('Snack', 5.2)}):
            report = audit.annotate_product_warnings('.', built, album, 'ocr')
        self.assertEqual((report['checked'], report['direct'], report['same_code_only']), (2, 1, 1))
        self.assertEqual(self.row.pop('product_warning'), dict(
            reason='mark_and_code', disputed_owner='Audio', possible_brand='ABC', code='MODEL123'))
        self.assertEqual(linked.pop('product_warning')['reason'], 'same_code_only')
        self.assertEqual(album, before)

    def test_optional_ocr_failure_keeps_assignments_but_integrity_failures_stop(self):
        album = dict(needs_review=[self.row], auto_attributed=[])
        built = dict(compact_context=dict(sponsors=['Snack', 'Audio']), make_packet=lambda _: self.packet,
                     album_size=1)
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / 'source'
            source.write_bytes(b'original')
            self.row.update(file=str(source), id=audit.sha256_file(source))
            before = copy.deepcopy(album)
            with patch.object(audit.subprocess, 'run', side_effect=FileNotFoundError) as run:
                report = audit.annotate_product_warnings('.', built, album, 'ocr')
                run.assert_called_once()
            self.assertEqual(report['status'], 'unavailable')
            self.assertEqual(album, before)
            source.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Photo changed'):
                audit.annotate_product_warnings('.', built, album, 'ocr')
            source.unlink()
            with self.assertRaises(FileNotFoundError):
                audit.annotate_product_warnings('.', built, album, 'ocr')

    def test_replay_uses_saved_packet_configuration_and_legacy_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest, config = root / 'manifest.json', root / 'config.json'
            manifest.write_text(json.dumps(dict(auto_attributed=[], needs_review=[], rejected=[], invalid=[])))
            for i, overrides in enumerate(({}, dict(context_path='event', shared_candidates_path='shared',
                                                     settings={'visual_crop_z_min': 3.5}))):
                config.write_text(json.dumps(dict(stage1_dir=td, shortlist_fraction=.42, **overrides)))
                argv = ['audit', '--config', str(config), '--manifest', str(manifest), '--ocr-binary',
                        str(config), '--output', str(root / str(i))]
                built = dict(compact_context={'sponsors': []}, embedding_by_id={}, album_size=0)
                with (patch.object(sys, 'argv', argv), patch('builtins.print'),
                      patch.object(audit, 'build_stage1_packets', return_value=built) as build):
                    audit.main()
                for key in ('context_path', 'shared_candidates_path', 'settings'):
                    self.assertEqual(build.call_args.kwargs[key], overrides.get(key))
                self.assertEqual(build.call_args.kwargs['shortlist_fraction'], .42)
