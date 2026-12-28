"""Local synthetic cases for opt-in Review suggestions from a single camera."""
import unittest
from pathlib import Path
import tempfile
import json

import stage2_sponsor_attribution as stage2
from unittest.mock import patch

import numpy as np

import stage3_unified_router as bursts


class ReviewBurstTests(unittest.TestCase):
    def setUp(self):
        def anchor(i, owner):
            return dict(id=i, file=i, folder=owner, route='sponsor', primary_sponsors=[owner],
                        tier='auto_attributed', meta_source='vlm_4b', confidence='high')

        a, b = anchor('a', 'Acme'), anchor('b', 'Other')
        self.target = dict(id='x', file='x', tier='rejected', route='stage1_filtered',
                           folder=None, primary_sponsors=[])
        self.raw = {r['id']: dict(raw='model', parsed=r.copy()) for r in (a, b)}
        self.m = dict(auto_attributed=[a, b], needs_review=[], rejected=[self.target], folder_counts={})
        self.packets = {i: dict(ocr_hits=[], product_hits=[], shared_hits=[]) for i in 'abcxy'}
        names = {i: i for i in self.packets}
        self.built = dict(compact_context=dict(sponsors=['Acme', 'Other']), file_by_id=names,
                          embedding_by_id=names, make_packet=self.packets.__getitem__)
        self.meta = {i: (10, 'camera') for i in names}
        self.vectors = {i: np.array([1., 0.]) for i in names}
        self.vectors['b'] = np.array([0., 1.])

    def run_bursts(self, blocked=()):
        with (patch.object(bursts, '_read_exif_meta', side_effect=self.meta.__getitem__),
              patch.object(bursts, '_load_global_vec', side_effect=self.vectors.__getitem__)):
            return bursts.recover_bursts(self.built, self.m, self.raw, blocked)

    def test_one_suggestion_per_anchor_never_promotes_or_chains(self):
        self.m['rejected'].append(dict(self.target, id='y', file='y'))
        self.vectors['y'] = np.array([.90, .43589])
        before = [r.copy() for r in self.m['auto_attributed']]
        result = self.run_bursts()
        self.assertEqual((result['added'], result['proposed']), (1, 2))
        self.assertEqual(self.m['auto_attributed'], before)
        self.assertEqual([r['id'] for r in self.m['rejected']], ['y'])
        self.assertEqual(self.target['tier'], 'needs_review')
        self.assertEqual(self.target['review_evidence']['anchors'], ['a'])
        bursts.finalize_manifest(self.m, None)
        self.assertEqual(self.m['folder_counts']['needs_review'], {'Acme': 1})

    def test_stacks_require_all_destinations_and_isolate_warnings(self):
        rows = [dict(id=str(i), file=str(i), route='sponsor', folder=names[0],
                     primary_sponsors=list(names)) for i, names in enumerate(('A', 'AB', 'BA', 'AB', 'AB'))]
        for r in rows[-2:]:
            r['product_warning'] = {'reason': 'mark_and_code'}
        manifest = dict(auto_attributed=[], needs_review=rows)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            np.savez(path / 'e.npz', features=[[1., 0.]])
            (path / 'rankings.json').write_text(json.dumps({'images': [
                dict(id=r['id'], embedding_file=str(path / 'e.npz')) for r in rows]}))
            with patch.object(bursts, '_read_exif_meta', return_value=(10, 'cam')):
                bursts.finalize_manifest(manifest, path)
        self.assertEqual(manifest['needs_review_unique_stacks'], 4)
        self.assertEqual([r['review_stack_representative'] for r in rows], [True, True, False, True, True])
        self.assertEqual(rows[1]['review_stack_id'], rows[2]['review_stack_id'])
        self.assertEqual(manifest['folder_counts']['needs_review'], {'A': 5, 'B': 4})

    def test_named_and_protected_decisions_survive(self):
        self.m['needs_review'].append(dict(self.target, id='y', file='y', folder='Other',
                                           tier='needs_review', route='sponsor', primary_sponsors=['Other']))
        self.assertEqual(self.run_bursts({'x'})['added'], 0)
        self.assertEqual(self.m['needs_review'][0]['folder'], 'Other')
        for flag in ('named_only_excluded', 'vgr_used', 'escalated', 'host_guard_triggered', 'off_list_rejected', 'override_used'):
            self.target[flag] = True
            self.assertEqual(self.run_bursts()['added'], 0)
            del self.target[flag]
        for key in ('host_names', 'organizer_names', 'opt_out_sponsors'):
            self.built['compact_context'][key] = ['ACME']
            self.assertEqual(self.run_bursts()['added'], 0)
            del self.built['compact_context'][key]
        for key in ('shared_hits', 'ocr_hits', 'product_hits'):
            self.packets['x'][key] = [dict(owner='Other')]
            self.assertEqual(self.run_bursts()['added'], 0)
            self.packets['x'][key] = []

    def test_rejection_requires_two_distinct_model_or_direct_sources(self):
        self.target.update(route='none')
        self.raw['x'] = dict(parsed=dict(route='none'), raw='none')
        self.assertEqual(self.run_bursts()['added'], 0)
        c = dict(self.m['auto_attributed'][0], id='c', file='c', rep_face_sim=.9)
        self.m['auto_attributed'].append(c)
        c['meta_source'] = 'fast_track_positive'
        self.packets['c'].update(visual_top5=[dict(owner='Acme', z_score=3.1)],
                                 ocr_hits=[dict(owner='Acme', term='acme', alnum_len=4, exact_token=True)])
        self.raw['c'] = stage2._fast_track_record({'id': 'c'}, self.packets['c'])
        self.assertEqual(self.run_bursts()['added'], 0)
        del c['rep_face_sim']
        direct = self.packets['c'].pop('ocr_hits')
        self.packets['c']['ocr_hits'] = []
        self.assertEqual(self.run_bursts()['added'], 0)
        self.packets['c']['ocr_hits'] = direct
        self.assertEqual(self.run_bursts()['added'], 1)
        self.assertEqual(self.target['review_evidence']['anchors'], ['a', 'c'])

    def test_fill_existing_empty_review_only_with_time_and_visual_agreement(self):
        self.target.update(tier='needs_review', folder='Company unresolved', route='uncertain',
                           meta_source='deferred_unassigned')
        self.m['needs_review'].append(self.m['rejected'].pop())
        for meta in [(None, 'camera'), (56, 'camera'), (11, 'other'), (11, '||')]:
            self.meta['x'] = meta
            self.assertEqual(self.run_bursts()['named'], 0)
        self.meta['x'] = (55, 'camera')
        self.vectors['x'] = np.array([.76, .65])
        self.assertEqual(self.run_bursts()['named'], 0)
        self.vectors['x'] = np.array([1., 0.])
        self.vectors['b'] = np.array([.98, .20])
        self.assertEqual(self.run_bursts()['named'], 0)
        self.vectors['b'] = np.array([0., 1.])
        result = self.run_bursts()
        self.assertEqual((result['added'], result['named']), (0, 1))
        self.assertEqual(self.target['folder'], 'Acme')

    def test_tight_burst_grouping_splits_loose_pairs_and_chains(self):
        dest = {k: frozenset({'RBC'}) for k in ('a', 'b', 'c', 'd', 'e', 'f')}
        stems = {'a': 'dsc_3445', 'b': 'dsc_3448', 'c': 'dsc_3022', 'd': 'dsc_3023', 'e': 'dsc_0231', 'f': 'dsc_0231'}
        # a <-> b is 41s apart with sim=0.81 (must NOT stack)
        # c <-> d is 1s apart with sim=0.98 (MUST stack)
        # e <-> f is same stem re-export with sim=0.97 (MUST stack)
        meta = {
            'a': ((0.0, 'cam'), np.array([1.0, 0.0])),
            'b': ((41.0, 'cam'), np.array([0.81, np.sqrt(1 - 0.81**2)])),
            'c': ((100.0, 'cam'), np.array([0.0, 1.0])),
            'd': ((101.0, 'cam'), np.array([0.19, np.sqrt(1 - 0.19**2)])),
            'e': ((200.0, 'cam'), np.array([0.7071, -0.7071])),
            'f': ((250.0, 'cam'), np.array([0.69, -0.7238])),
        }
        groups = bursts._group_tight_review_bursts(list(dest), meta, destinations=dest, stems=stems)
        self.assertNotEqual(groups['a'], groups['b'])
        self.assertEqual(groups['c'], groups['d'])
        self.assertEqual(groups['e'], groups['f'])

        # Complete linkage: x matches y, y matches z, x does not match z -> z starts its own stack.
        c_dest = {k: frozenset({'RBC'}) for k in ('x', 'y', 'z')}
        c_stems = {k: k for k in c_dest}
        c_meta = {
            'x': ((0.0, 'cam'), np.array([1.0, 0.0])),
            'y': ((2.0, 'cam'), np.array([0.94, np.sqrt(1 - 0.94**2)])),
            'z': ((4.0, 'cam'), np.array([0.766, np.sqrt(1 - 0.766**2)])),
        }
        c_groups = bursts._group_tight_review_bursts(['x', 'y', 'z'], c_meta, destinations=c_dest, stems=c_stems)
        self.assertEqual(c_groups['x'], c_groups['y'])
        self.assertNotEqual(c_groups['z'], c_groups['x'])
