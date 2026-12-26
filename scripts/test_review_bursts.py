"""Local synthetic cases for opt-in Review suggestions from a single camera."""
import unittest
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
            return bursts.recover_bursts(None, self.built, self.m, self.raw, blocked)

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
        self.assertEqual(self.m['folder_counts']['needs_review'], {'Acme': 1})

    def test_named_and_protected_decisions_survive(self):
        self.m['needs_review'].append(dict(self.target, id='y', file='y', folder='Other',
                                           tier='needs_review', route='sponsor', primary_sponsors=['Other']))
        self.assertEqual(self.run_bursts({'x'})['added'], 0)
        self.assertEqual(self.m['needs_review'][0]['folder'], 'Other')
        for flag in ('vgr_used', 'escalated', 'host_guard_triggered', 'off_list_rejected', 'override_used'):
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
        self.raw['c'] = dict(parsed=c.copy(), raw='sponsor')
        self.assertEqual(self.run_bursts()['added'], 0)
        del c['rep_face_sim']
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
