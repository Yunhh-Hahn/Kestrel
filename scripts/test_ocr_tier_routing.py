"""Weak OCR must retain evidence without authorizing primary review."""
import copy
import unittest

from export_reference_candidates import destinations
from fast_reference_sort import assemble
from ocr_tier_routing import split, weak_only


class TierRoutingTests(unittest.TestCase):
    def assemble(self, proposals, visual=False):
        row = dict(id='one', file='/original.jpg')
        brands = [dict(name='AMD', score=.9, matches=[dict(target_crop=[0,0,1,1],
            reference_file='/logo.jpg', reference_source_id=None)])] if visual else []
        return assemble([row], dict(images=[dict(row, ranking=brands)]),
            dict(images=[dict(row, candidates=proposals)]), dict(sponsors=[dict(name='AMD')]))

    def test_weak_only_is_optional_and_visual_support_survives(self):
        weak = dict(name='AMD', tier='possible_no', sources=[dict(text='AWD')])
        report = self.assemble([weak]); row = report['images'][0]
        self.assertEqual(row['status'], 'unassigned')
        self.assertFalse(row['requires_manual_shared_check'])
        self.assertEqual(destinations(row['final']), [])
        self.assertEqual(row['final']['possible_no_candidates'][0]['sources'][0]['proposal'], weak)
        self.assertEqual(report['backup_summary'], dict(possible_no_photos=1, possible_no_assignments=1))
        supported = self.assemble([weak], visual=True)['images'][0]['final']
        self.assertEqual(len(supported['candidates']), 1)
        self.assertEqual(supported['possible_no_candidates'], [])
        self.assertEqual(supported['candidates'][0]['sources'][-1]['proposal'], weak)

    def test_positive_and_weak_order_legacy_and_invalid_tiers(self):
        weak = dict(name='AMD', tier='possible_no')
        positive = dict(name='AMD', tier='possible_yes')
        self.assertEqual(self.assemble([weak, positive]), self.assemble([positive, weak]))
        for proposal in (dict(name='AMD'), dict(name='AMD', tier=None)):
            self.assertEqual(len(self.assemble([proposal])['images'][0]['final']['candidates']), 1)
        for tier in ('maybe', '', 1, [], {}):
            with self.subTest(tier=tier), self.assertRaises(ValueError):
                split([dict(tier=tier)])

    def test_weak_provenance_requires_all_known_weak_leaves(self):
        weak = dict(name='AMD', match='UNCERTAIN', sources=[dict(kind='ocr_proposal',
            proposal=dict(tier='possible_no'))])
        self.assertTrue(weak_only(weak))
        nested = dict(match='UNCERTAIN', sources=[dict(kind='preserved_candidate', prior_decision=weak)])
        self.assertTrue(weak_only(nested))
        mixed = copy.deepcopy(weak); mixed['sources'].append(dict(kind='reference_retrieval'))
        self.assertFalse(weak_only(mixed))
        self.assertFalse(weak_only(dict(weak, match='YES')))
        self.assertFalse(weak_only(dict(match='UNCERTAIN', sources=[])))
        untiered = copy.deepcopy(weak); untiered['sources'][0]['proposal'].pop('tier')
        self.assertFalse(weak_only(untiered))
        for _ in range(9):
            nested = dict(match='UNCERTAIN', sources=[dict(kind='preserved_candidate', prior_decision=nested)])
        with self.assertRaises(ValueError): weak_only(nested)
        many=dict(match='UNCERTAIN',sources=[dict(kind='other') for _ in range(1001)])
        with self.assertRaises(ValueError):weak_only(many)

    def test_backup_deduplicates_evidence_for_same_owner(self):
        from ocr_tier_routing import add_backup
        parsed={};evidence=dict(kind='ocr_proposal',proposal=dict(name='AMD',tier='possible_no'))
        add_backup(parsed,'AMD',evidence);add_backup(parsed,'AMD',copy.deepcopy(evidence))
        self.assertEqual(len(parsed['possible_no_candidates']),1)
        self.assertEqual(parsed['possible_no_candidates'][0]['sources'],[evidence])

    def test_preservation_retains_backups_without_reviving_no(self):
        from fast_reference_sort import preserve_candidate_report
        context=dict(sponsors=[dict(name='AMD')])
        source=dict(sha256='a'*64)
        weak=dict(name='AMD',match='UNCERTAIN',sources=[dict(kind='ocr_proposal',
            proposal=dict(name='AMD',tier='possible_no'))])
        for prior_candidate,primary in ((weak,False),
                (dict(weak,match='YES'),True),(dict(weak,match='NO'),False),
                (dict(weak,sources=[dict(kind='ocr_proposal',proposal=dict(name='AMD'))]),True),
                (dict(weak,sources=weak['sources']+[dict(kind='reference_retrieval')]),True),
                (dict(name='AMD',match='UNCERTAIN',sources=[dict(kind='preserved_candidate',
                    prior_decision=weak)]),False)):
            with self.subTest(candidate=prior_candidate):
                report=self.assemble([])
                prior={'one':dict(final=dict(candidates=[prior_candidate]))}
                preserve_candidate_report(report,prior,source,context)
                final=report['images'][0]['final']
                self.assertEqual(bool(final['candidates']),primary)
                self.assertEqual(bool(final['possible_no_candidates']),not primary and prior_candidate['match']!='NO')
        backup=dict(name='AMD',match='POSSIBLE_NO',sources=weak['sources'])
        for current_positive in (False,True):
            report=self.assemble([dict(name='AMD',tier='possible_yes')]if current_positive else[])
            prior={'one':dict(final=dict(candidates=[],possible_no_candidates=[backup]))}
            preserve_candidate_report(report,prior,source,context)
            final=report['images'][0]['final']
            self.assertEqual(bool(final['candidates']),current_positive)
            self.assertEqual(bool(final['possible_no_candidates']),not current_positive)
            self.assertEqual(report['backup_summary']['possible_no_assignments'],int(not current_positive))


if __name__ == '__main__': unittest.main()
