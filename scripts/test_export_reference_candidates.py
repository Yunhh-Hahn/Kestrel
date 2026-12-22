"""Candidate export tests use temporary byte fixtures, never the photo archive."""
import hashlib
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from export_reference_candidates import destinations, export, safe_name, main, LOCAL_REVIEW_FORMAT


class CandidateExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.predictions = self.root / 'predictions.json'

    def photo(self, filename, parsed, **extra):
        source = self.root / filename
        source.write_bytes(('original photo bytes ' + filename).encode())
        return dict(id=hashlib.sha256(source.read_bytes()).hexdigest(), file=str(source),
                    final=parsed, **extra)

    def write(self, rows, **extra):
        self.predictions.write_text(json.dumps(dict(images=rows, config={
            'model':'test-model', 'revision':'pinned-test', 'initial_context':{'sha256':'context'}},
            discoveries=[{'name':'test-evidence'}], **extra)))

    def human(self, row):
        row.update(reviewed=True, status='manual_review_saved',
                   review=dict(notes='Synthetic human decision', active_seconds=1, verified_truth=False))
        return row

    def write_human(self, rows):
        self.write(rows, local_review=dict(format=LOCAL_REVIEW_FORMAT,
                   binding=dict(format=LOCAL_REVIEW_FORMAT, source_sha256='a'*64), revision=1))

    def test_optional_weak_lane_deduplicates_photos_without_company_routes(self):
        parsed = dict(shared_event_branding=None, candidates=[dict(name='EA', match='NO')], possible_no_candidates=[
            dict(name='AMD', match='POSSIBLE_NO', sources=[dict(text='uncertain')]),
            dict(name='EA', match='POSSIBLE_NO', sources=[dict(text='other')])])
        self.write([self.photo('weak.jpg', parsed, reviewed=False)])
        before = self.predictions.read_bytes()
        default = export(self.predictions, self.root/'default-weak')
        optional = export(self.predictions, self.root/'optional-weak', include_possible_no=True)
        self.assertEqual(default['copies'], [])
        self.assertNotIn('include_possible_no', default)
        self.assertEqual(optional['possible_no_review_photos'], 1)
        self.assertEqual(len(optional['copies']), 1)
        self.assertEqual(Path(optional['copies'][0]['destination']).parent.as_posix(), 'Review possible no')
        self.assertEqual(optional['photos'][0]['raw_decisions'], parsed)
        self.assertFalse(optional['copies'][0]['materialized'])
        self.assertEqual(self.predictions.read_bytes(), before)

    def test_weak_lane_preserves_primary_shared_and_saved_human_decisions(self):
        weak = [dict(name='EA', match='POSSIBLE_NO')]
        company = self.photo('primary.jpg', dict(shared_event_branding=False,
                            candidates=[dict(name='AMD', match='UNCERTAIN')], possible_no_candidates=weak))
        shared = self.photo('shared.jpg', dict(shared_event_branding=True, candidates=[], possible_no_candidates=weak))
        rejected = self.human(self.photo('rejected.jpg', dict(shared_event_branding=False,
                             candidates=[dict(name='EA', match='NO')], possible_no_candidates=weak)))
        self.write_human([company, shared, rejected])
        result = export(self.predictions, self.root/'preserved-weak', include_possible_no=True)
        routes = [[Path(p).parent.as_posix() for p in r['destinations']] for r in result['photos']]
        self.assertEqual(routes, [['Candidates/AMD'], ['Every sponsor'], []])
        self.assertEqual(result['possible_no_review_photos'], 0)

    def test_weak_lane_rejects_malformed_evidence_and_accepted_only_before_output(self):
        for index, weak in enumerate(({}, [None], [dict(name='EA', match='YES')])):
            self.write([self.photo(f'bad-{index}.jpg', dict(candidates=[], possible_no_candidates=weak))])
            output = self.root/f'bad-output-{index}'
            with self.assertRaisesRegex(ValueError, 'POSSIBLE_NO'):
                export(self.predictions, output, include_possible_no=True)
            self.assertFalse(output.exists())
        output = self.root/'accepted-with-weak'
        with self.assertRaisesRegex(ValueError, 'Accepted-only'):
            export(self.predictions, output, accepted_only=True, include_possible_no=True)
        self.assertFalse(output.exists())
        with self.assertRaisesRegex(ValueError, 'boolean'):
            export(self.predictions, self.root/'bad-option', include_possible_no=1)

    def test_cli_can_plan_optional_weak_lane_without_materializing_images(self):
        self.write([self.photo('cli-weak.jpg', dict(candidates=[], possible_no_candidates=[
            dict(name='EA', match='POSSIBLE_NO')]))])
        output = self.root/'cli-optional'
        with patch('sys.argv', ['export_reference_candidates', '--predictions', str(self.predictions),
                                '--output', str(output), '--include-possible-no']), contextlib.redirect_stdout(io.StringIO()):
            main()
        result = json.loads((output/'manifest.json').read_text())
        self.assertEqual(result['possible_no_review_photos'], 1)
        self.assertFalse((output/'Review possible no').exists())

    def test_shared_grid_conflicts_never_populate_brand_folders(self):
        parsed = {'shared_event_branding':True, 'candidates':[
            {'name':'AMD','match':'YES'}, {'name':'Trulioo','match':'UNCERTAIN'}]}
        row = self.photo('grid.jpg', parsed, source_fact_versions=3)
        self.write([row])
        output = self.root / 'export'
        result = export(self.predictions, output, mode='copy')
        self.assertFalse((output / 'Candidates').exists())
        self.assertEqual({Path(c['destination']).parent.as_posix() for c in result['copies']},
                         {'Every sponsor','Review shared conflicts'})
        self.assertEqual(result['photos'][0]['raw_decisions'],parsed)
        self.assertEqual(result['photos'][0]['evidence']['source_fact_versions'],3)
        self.assertEqual(result['config']['revision'],'pinned-test')

    def test_unknown_shared_status_keeps_supported_candidates_and_review(self):
        for flag in ({}, {'shared_event_branding':None}):
            with self.subTest(flag=flag):
                parsed = dict(flag, candidates=[{'name':"Arc'teryx",'match':'YES'},
                    {'name':'AMD','match':'UNCERTAIN'}, {'name':'Safety','match':'NO'}])
                before = json.dumps(parsed, sort_keys=True)
                self.assertEqual(destinations(parsed), ['Candidates/AMD', "Candidates/Arc'teryx",
                                                       'Review shared conflicts'])
                self.assertEqual(json.dumps(parsed, sort_keys=True), before)
                parsed['shared_event_branding'] = True
                self.assertEqual(destinations(parsed), ['Every sponsor', 'Review shared conflicts'])

    def test_unknown_shared_without_brand_does_not_invent_candidate(self):
        self.assertEqual(destinations({'shared_event_branding':None,'candidates':[]}), [])
        self.assertEqual(destinations({'shared_event_branding':None,'unresolved_claims':['tiny logo']}),
                         ['Review shared conflicts'])
        self.assertEqual(destinations({'shared_event_branding':'false',
                                      'candidates':[{'name':'AMD','match':'YES'}]}),
                         ['Review shared conflicts'])

    def test_yes_uncertain_are_real_byte_copies_and_negatives_manifest_only(self):
        parsed = {'shared_event_branding':False, 'candidates':[
            {'name':'MLH','match':'UNCERTAIN'}, {'name':'AMD','match':'YES'}]}
        row = self.photo('booth.JPG', parsed)
        no_match = self.photo('negative.jpg', {'shared_event_branding':False,'candidates':[]})
        pending = self.photo('pending.jpg', None)
        self.write([row, no_match, pending])
        output = self.root / 'export'
        result = export(self.predictions, output, mode='copy')
        self.assertEqual(len(result['copies']),2)
        self.assertEqual(len(result['photos']),3)
        self.assertFalse(result['photos'][2]['reviewed'])
        self.assertEqual({Path(c['destination']).parent.as_posix() for c in result['copies']},
                         {'Candidates/AMD','Candidates/MLH'})
        for entry in result['copies']:
            target, source = output / entry['destination'], Path(row['file'])
            self.assertFalse(target.is_symlink())
            self.assertNotEqual(target.stat().st_ino, source.stat().st_ino)
            self.assertEqual(target.read_bytes(),source.read_bytes())
        self.assertTrue((output / 'manifest.json').is_file())

    def test_unresolved_claims_preserve_valid_brand_without_new_brand_folder(self):
        parsed = {'shared_event_branding':False,'candidates':[{'name':'Enactus SFU','match':'YES'}],
                  'unresolved_claims':[{'field':'matches','id':'SFU Women in Computing Science',
                    'evidence':'unverified model claim','reason':'out_of_shortlist_name'}]}
        row = self.photo('claims.jpg',parsed)
        self.write([row])
        output = self.root / 'claims-export'
        result = export(self.predictions,output)
        folders = {Path(c['destination']).parent.as_posix() for c in result['copies']}
        self.assertEqual(folders,{'Candidates/Enactus SFU','Review unresolved claims'})
        self.assertEqual(result['photos'][0]['raw_decisions']['unresolved_claims'],parsed['unresolved_claims'])
        self.assertEqual({p.name for p in output.iterdir()},
                         {'manifest.json','.reference-candidates-export.json'})
        parsed['shared_event_branding'] = True
        self.write([row])
        shared = export(self.predictions,self.root / 'shared-claims-export')
        self.assertEqual({Path(c['destination']).parent.as_posix() for c in shared['copies']},
                         {'Every sponsor','Review shared conflicts'})

    def test_default_manifest_keeps_plans_without_image_files(self):
        row = self.photo('manifest.jpg', {'shared_event_branding':False, 'candidates':[
            {'name':'AMD','match':'UNCERTAIN'}]})
        self.write([row])
        output = self.root / 'manifest-export'
        result = export(self.predictions, output)
        self.assertEqual(result['mode'],'manifest')
        self.assertEqual({p.name for p in output.iterdir()},
                         {'manifest.json','.reference-candidates-export.json'})
        self.assertEqual(len(result['copies']),1)
        self.assertEqual(Path(result['copies'][0]['destination']).parent.as_posix(),'Candidates/AMD')
        self.assertFalse(result['copies'][0]['materialized'])
        self.assertFalse(result['photos'][0]['materialized'])
        self.assertFalse(result['photos'][0]['reviewed'])
        self.assertTrue(result['photos'][0]['destinations'])
        self.assertEqual(json.loads((output / 'manifest.json').read_text()),result)

    def test_default_routes_stay_compatible_but_legacy_model_review_is_not_human(self):
        row = self.photo('automatic.jpg', dict(shared_event_branding=None,
                    candidates=[dict(name='AMD', match='YES'), dict(name='Safety', match='UNCERTAIN')]),
                    reviewed=True, status='reviewed', review=dict(model='test-model'))
        self.write_human([row])
        result = export(self.predictions, self.root/'default')
        self.assertEqual({Path(c['destination']).parent.as_posix() for c in result['copies']},
                         {'Candidates/AMD','Candidates/Safety','Review shared conflicts'})
        self.assertFalse(result['photos'][0]['reviewed'])
        self.assertTrue(result['photos'][0]['evidence']['reviewed'])
        accepted = export(self.predictions, self.root/'accepted', accepted_only=True)
        self.assertEqual(accepted['copies'], [])
        self.assertEqual(accepted['photos'][0]['acceptance']['reason'], 'no_explicit_human_review')

    def test_accepted_only_filters_automatic_and_uncertain_but_keeps_all_evidence(self):
        parsed = dict(shared_event_branding=False, candidates=[dict(name='New Exhibitor',match='YES'),
            dict(name='Safety',match='UNCERTAIN'), dict(name='AMD',match='NO')],
            discoveries=[dict(name='Other Company',match='YES')],
            possible_no_candidates=[dict(name='Weak',match='POSSIBLE_NO')])
        human = self.human(self.photo('human.jpg',parsed,first_pass={'keep':'original evidence'},source_fact_versions=3))
        automatic = self.photo('auto-yes.jpg',dict(shared_event_branding=False,candidates=[dict(name='AMD',match='YES')]))
        pending = self.photo('auto-uncertain.jpg',dict(candidates=[dict(name='Safety',match='UNCERTAIN')]))
        self.write_human([human,automatic,pending]); before = self.predictions.read_bytes()
        result = export(self.predictions,self.root/'accepted-plan',accepted_only=True)
        self.assertEqual({Path(c['destination']).parent.as_posix() for c in result['copies']},
                         {'Candidates/New Exhibitor','Candidates/Other Company'})
        self.assertEqual(len(result['photos']),3)
        self.assertTrue(result['photos'][0]['reviewed'])
        self.assertEqual(result['photos'][0]['raw_decisions'],parsed)
        self.assertEqual(result['photos'][0]['first_pass'],human['first_pass'])
        self.assertEqual(result['photos'][0]['evidence']['review'],human['review'])
        self.assertEqual(result['photos'][0]['evidence']['source_fact_versions'],3)
        self.assertFalse(any(p['materialized'] for p in result['photos']))
        self.assertEqual({p.name for p in (self.root/'accepted-plan').iterdir()},
                         {'manifest.json','.reference-candidates-export.json'})
        self.assertEqual(self.predictions.read_bytes(),before)
        self.assertTrue(result['accepted_only'])

    def test_human_negative_omitted_and_shared_only_original_copied_only_explicitly(self):
        negative = self.human(self.photo('negative.jpg',dict(shared_event_branding=False,candidates=[dict(name='AMD',match='NO')])))
        shared = self.human(self.photo('shared.jpg',dict(shared_event_branding=True,
            possible_shared_event_branding=False,candidates=[dict(name='AMD',match='NO')],unresolved_claims=[])))
        self.write_human([negative,shared])
        result = export(self.predictions,self.root/'accepted-copies',mode='copy',accepted_only=True)
        self.assertEqual(len(result['copies']),1)
        self.assertEqual(Path(result['copies'][0]['destination']).parent.as_posix(),'Every sponsor')
        self.assertEqual(result['photos'][0]['destinations'],[])
        target = self.root/'accepted-copies'/result['copies'][0]['destination']
        self.assertFalse(target.is_symlink())
        self.assertEqual(target.read_bytes(),Path(shared['file']).read_bytes())
        self.assertNotEqual(target.stat().st_ino,Path(shared['file']).stat().st_ino)

    def test_accepted_unresolved_or_conflicting_shared_fails_before_creating_output(self):
        base = dict(shared_event_branding=False,candidates=[dict(name='AMD',match='YES')])
        changes = [dict(shared_event_branding=True),dict(shared_event_branding=None),
                   dict(shared_event_branding='false'),
                   dict(candidates=[dict(name='Every sponsor',match='YES')])]
        for i, change in enumerate(changes):
            row = self.human(self.photo('conflict.jpg',dict(base,**change)))
            self.write_human([row]); output = self.root/f'conflict-{i}'
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,'Accepted-only'):
                export(self.predictions,output,mode='copy',accepted_only=True)
            self.assertFalse(output.exists())


    def test_shared_yes_omits_uncertain_routes_without_clearing_source_evidence(self):
        row = self.human(self.photo('possible-company.jpg',dict(shared_event_branding=True,
            candidates=[dict(name='AMD',match='UNCERTAIN')],possible_shared_event_branding=True,
            unresolved_claims=['Unverified software name'])))
        self.write_human([row])
        result = export(self.predictions,self.root/'shared-accepted',accepted_only=True)
        self.assertEqual([Path(c['destination']).parent.as_posix() for c in result['copies']],['Every sponsor'])
        self.assertEqual(result['photos'][0]['raw_decisions'],row['final'])

    def test_accepted_cli_and_invalid_api_parameter(self):
        row = self.human(self.photo('cli.jpg',dict(shared_event_branding=False,candidates=[dict(name='AMD',match='YES')])))
        self.write_human([row]); output = self.root/'cli'
        with patch('sys.argv',['export_reference_candidates.py','--predictions',str(self.predictions),
                               '--output',str(output),'--accepted-only']),contextlib.redirect_stdout(io.StringIO()):
            main()
        result = json.loads((output/'manifest.json').read_text())
        self.assertTrue(result['accepted_only']); self.assertEqual(result['mode'],'manifest')
        with self.assertRaisesRegex(ValueError,'boolean'):
            export(self.predictions,self.root/'invalid-flag',accepted_only='true')

    def test_human_looking_row_without_local_review_wrapper_is_not_accepted(self):
        row = self.human(self.photo('no-wrapper.jpg',dict(shared_event_branding=False,
            candidates=[dict(name='AMD',match='YES')])))
        self.write([row])
        result = export(self.predictions,self.root/'no-wrapper-export',accepted_only=True)
        self.assertFalse(result['photos'][0]['reviewed'])
        self.assertEqual(result['copies'],[])
        self.assertEqual(result['photos'][0]['acceptance']['reason'],'no_explicit_human_review')
        self.assertEqual(result['photos'][0]['evidence']['review'],row['review'])

    def test_unrecognized_legacy_food_field_is_not_hardcoded(self):
        row = self.human(self.photo('food.jpg',dict(shared_event_branding=False,
            food_indomie='YES',candidates=[])))
        self.write_human([row])
        result = export(self.predictions,self.root/'food-export',accepted_only=True)
        self.assertEqual(result['copies'], [])
        self.assertEqual(result['photos'][0]['raw_decisions']['food_indomie'],'YES')

    def test_explicit_symlink_mode_and_invalid_mode(self):
        row = self.photo('linked.jpg', {'shared_event_branding':False, 'candidates':[
            {'name':'AMD','match':'YES'}]})
        self.write([row])
        output = self.root / 'symlink-export'
        result = export(self.predictions,output,mode='symlink')
        target = output / result['copies'][0]['destination']
        self.assertTrue(target.is_symlink())
        self.assertEqual(target.resolve(),Path(row['file']).resolve())
        self.assertTrue(result['copies'][0]['materialized'])
        self.assertTrue(result['photos'][0]['materialized'])
        with self.assertRaisesRegex(ValueError,'Mode must'):
            export(self.predictions,self.root / 'invalid',mode='other')
        self.assertFalse((self.root / 'invalid').exists())

    def test_ownership_unsafe_names_and_hash_mismatch_fail_before_output(self):
        row = self.photo('safe.jpg', {'shared_event_branding':False,'candidates':[]})
        self.write([row])
        existing = self.root / 'existing'
        existing.mkdir()
        sentinel = existing / 'keep.txt'
        sentinel.write_text('preserve')
        with self.assertRaisesRegex(ValueError,'new directory'):
            export(self.predictions,existing)
        self.assertEqual(sentinel.read_text(),'preserve')
        link = self.root / 'output-link'
        link.symlink_to(existing, target_is_directory=True)
        with self.assertRaises(ValueError):
            export(self.predictions,link)
        for name in ('../AMD', 'AMD/../../escape', 'x\\escape', '..', 'CON', 'bad:folder'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                safe_name(name)
        row['final']['candidates'] = [{'name':'../../escape','match':'YES'}]
        self.write([row])
        output = self.root / 'unsafe-export'
        with self.assertRaisesRegex(ValueError,'Unsafe candidate'):
            export(self.predictions,output)
        self.assertFalse(output.exists())
        row['final']['candidates'] = []
        Path(row['file']).write_bytes(b'changed')
        self.write([row])
        with self.assertRaisesRegex(ValueError,'Source bytes differ'):
            export(self.predictions,output)
        self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
