"""Review-only follow-up policies, using synthetic signals and local fixtures."""
import argparse
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import review_recovery as rr
from stage3_unified_router import finalize_manifest
import stage2_sponsor_attribution as stage2


def packet(i, name='Acme', **updates):
    return dict(dict(id=i, file=f'{i}.jpg', stage1_rank=i, safety_floor={'eligible': False},
                     visual_top5=[dict(owner=name, z_score=2.7)], crop_source='none',
                     ocr_hits=[], product_hits=[], shared_hits=[], ocr_lines=[]), **updates)


def answer(name='Acme', **updates):
    parsed = dict(route='sponsor', confidence='high', primary_sponsors=[name],
                  secondary_sponsors=[], evidence='A clear logo at a booth')
    return dict(raw='judgment', parsed=dict(parsed, **updates))


class ReviewRecoveryTests(unittest.TestCase):
    def test_flags_default_to_off_and_validate_boundaries(self):
        parser = argparse.ArgumentParser()
        rr.add_options(parser)
        self.assertEqual(vars(parser.parse_args([])), dict(
            sponsor_yield=False, extra_review_fraction=0., max_unresolved_fraction=0.05,
            no_review_bursts=False, product_check=False, reference_recovery=False))
        for fraction in [-1, 1.1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                rr.validate_options(False, False, fraction)
            with self.assertRaises(ValueError):
                rr.validate_options(False, False, 0., fraction)
        with self.assertRaises(ValueError):
            rr.validate_options(True, False, .035)

    def test_max_unresolved_fraction_trims_buffer_by_stage1_rank(self):
        ctx = stage2.compact_context(dict(sponsors=['Acme', 'Other']))
        built = dict(shortlist_packets=[], album_size=100, compact_context=ctx)
        # 25 unjudged buffer rows; cap at 5% (min floor 15) keeps the 15 lowest stage1_rank rows.
        rejected = [dict(id=i, route='stage1_filtered', tier='rejected', stage1_rank=100 - i) for i in range(25)]
        m = dict(auto_attributed=[], needs_review=[], folder_counts={}, rejected=rejected)
        buffer = {i: 'rank' for i in range(25)}
        report = rr.extend_review(None, built, m, {}, buffer, 0.0, False, Mock(), stage2.apply_guardrails,
                                  max_unresolved_fraction=0.05)
        self.assertEqual(report['buffer_added'], 15)
        self.assertEqual(len(m['needs_review']), 15)
        self.assertEqual(sorted(r['stage1_rank'] for r in m['needs_review']), list(range(76, 91)))
        self.assertEqual(len(m['rejected']), 10)

    def test_sponsor_yield_uses_six_matching_leads_and_protects_evidence(self):
        rule = rr.SponsorYield([0])
        for i in range(5):
            rule.observe(packet(i), answer('other')['parsed'])
        self.assertFalse(rule.defer(packet(8)))
        rule.observe(packet(5), answer()['parsed'])
        self.assertTrue(rule.defer(packet(8)))
        for row in [packet(0), packet(9, 'Other'), packet(10, ocr_hits=[{}]),
                    packet(11, product_hits=[{}]), packet(12, shared_hits=[{}]),
                    packet(13, safety_floor={'eligible': True}), packet(14, visual_top5=[])]:
            self.assertFalse(rule.defer(row))
        rule.observe(packet(10), answer()['parsed'])
        self.assertFalse(rule.defer(packet(15)))
        self.assertEqual(rule.omitted, {8})

    def test_exemplars_are_capped_separately(self):
        rule = rr.SponsorYield([])
        rows = [dict(id=i, bank='Acme') for i in range(9)]
        rows += [dict(id=9, bank='Every sponsor'), dict(id=10, bank='Other')]
        buffer = {}
        selected = rule.select_exemplars(rows, buffer)
        self.assertEqual([r['id'] for r in selected], list(range(8))+[10])
        self.assertEqual(buffer, {8: 'cap', 9: 'shared'})

    def test_nearest_detail_uses_event_features_without_exif(self):
        with tempfile.TemporaryDirectory() as root:
            files = {}
            for i, vector in enumerate(([1, 0], [0, 1], [1, 0])):
                files[i] = Path(root) / f'{i}.npz'
                np.savez(files[i], features=[vector]*5)
            built = dict(embedding_by_id=files, file_by_id={i: 'missing' for i in files})
            matches = rr._ready_matches(built, [2], {0: 'Acme', 1: 'Other'})
            self.assertEqual(matches, {2: 'Acme'})
            self.assertEqual(rr._ready_matches(built, [2], {}), {})

    def test_nominations_require_valid_agreement_or_product_and_are_bounded(self):
        built = dict(compact_context=dict(sponsors=['Acme', 'Other', 'Hidden', 'Host'],
                     opt_out_sponsors=['Hidden'], host_names=['Host']), embedding_by_id={})
        rows = {i: packet(i, s) for i, s in enumerate(['Acme', 'Acme', 'Acme', 'Hidden', 'Host'])}
        with (patch('deferred_recheck.product_matches', return_value={2: ('Other', 5.1)}),
              patch.object(rr, '_ready_matches', return_value={0: 'Acme', 1: 'Other', 3: 'Hidden', 4: 'Host'})):
            self.assertEqual(rr.nominate('.', built, rows, [], {}, 1), {2: 'Other'})
            self.assertEqual(rr.nominate('.', built, rows, [], {}, 8), {2: 'Other', 0: 'Acme'})

    def test_weak_conflicting_or_invalid_judgments_do_not_name_photos(self):
        ctx = stage2.compact_context(dict(sponsors=['Acme', 'Other']))
        for r in [answer('Other'), answer(confidence='medium'), answer(route='none'),
                  answer(primary_sponsors=['Acme', 'Other']), {'error': 'bad output'}]:
            self.assertFalse(rr.confirmed(r, packet(0), ctx, 'Acme', stage2.apply_guardrails))
        self.assertFalse(rr.confirmed(answer(primary_sponsors=['Unknown']), packet(0), ctx,
                                      'Acme', stage2.apply_guardrails))
        self.assertTrue(rr.confirmed(answer(primary_sponsors=['Acme', 'Unknown']), packet(0), ctx,
                                     'Acme', stage2.apply_guardrails))
        self.assertTrue(rr.confirmed(answer(), packet(0), ctx, 'Acme', stage2.apply_guardrails))

    def test_review_only_and_targeted_preserve_ready_and_partition(self):
        for targeted in (False, True):
            ctx = stage2.compact_context(dict(sponsors=['Acme', 'Other']))
            built = dict(shortlist_packets=[packet(i) for i in range(7)], album_size=72, compact_context=ctx)
            ready = [{'id': 0, 'folder': 'Acme'}]
            m = dict(auto_attributed=copy.deepcopy(ready), needs_review=[], folder_counts={},
                     rejected=[dict(id=i, route='stage1_filtered', tier='rejected') for i in range(1, 8)])
            raw = {1: answer()}
            def judge(items):
                self.assertEqual([p['id'] for p in items], [6])
                raw[6] = answer()
            with patch.object(rr, 'nominate', return_value={6: 'Acme'} if targeted else {}):
                report = rr.extend_review(None, built, m, raw, {2: 'rank'}, .035, targeted, judge,
                                          stage2.apply_guardrails)
            self.assertEqual(m['auto_attributed'], ready)
            self.assertEqual(report['added'], 3)
            self.assertEqual(report['named'], int(targeted))
            self.assertEqual(report['call_budget'], int(targeted))
            self.assertNotIn('needs_review_unique_stacks', m)
            finalize_manifest(m, None)
            self.assertEqual(m['needs_review_unique_stacks'], 4)
            self.assertEqual(sum(m['folder_counts']['needs_review'].values()), 4)
            self.assertEqual([r['id'] for r in m['needs_review']], [2, 6, 3, 4] if targeted else [2, 3, 4, 5])
            self.assertEqual(sorted(r['id'] for k in ['auto_attributed', 'needs_review', 'rejected']
                                    for r in m[k]), list(range(8)))

    def test_zero_budget_and_exhausted_pool_do_not_invoke_the_model(self):
        for n, expected in [(10, 0), (710, 25), (1320, 46), (5000, 175)]:
            built = dict(shortlist_packets=[], album_size=n)
            m = dict(auto_attributed=[], needs_review=[], rejected=[])
            judge = Mock()
            report = rr.extend_review(None, built, m, {}, {}, .035, True, judge, None)
            judge.assert_not_called()
            self.assertEqual(report['slots'], expected)
            self.assertEqual(report['added'], 0)
            self.assertLessEqual(report['call_budget'], 15)

    def test_recheck_fallback_is_independent_of_buffer_after_named_rescues(self):
        def rejected(i):
            return dict(id=i, tier='rejected', route='none', folder=None, confidence='high',
                        primary_sponsors=[], secondary_sponsors=[], evidence='Unclear mark')

        buffer = {0: 'rank', 1: 'shared', 2: 'cap', 3: 'rank', 4: 'rank'}
        raw = {i: answer(route='none', primary_sponsors=[]) for i in range(6)}
        ctx = dict(sponsors=['Acme', 'Other'])
        rechecked = {i: dict(product=('Acme', 7., 3)) for i in (0, 1, 2, 3, 5)}
        rechecked[1] = dict(repeat=('Other', .87, 3))
        rechecked[2]['repeat'] = ('Other', .82, 4)
        named = dict(id=3, tier='needs_review', route='sponsor', folder='Acme', primary_sponsors=['Acme'])
        m = dict(auto_attributed=[dict(id=6, folder='Other')], needs_review=[copy.deepcopy(named)],
                 rejected=[rejected(i) for i in (0, 1, 2, 4, 5)], folder_counts={})
        for reasons in ({}, {99: 'shared'}, {5: 'cap'}):
            trial = copy.deepcopy(m)
            self.assertEqual(rr.restore_recheck_reviews(trial, raw, reasons, ctx, rechecked), 4)
            row = trial['needs_review'][-1]
            self.assertEqual((row['id'], row['folder'], row['review_reason']), (5, 'Acme', reasons.get(5, 'recheck')))
        self.assertEqual(rr.restore_recheck_reviews(m, raw, buffer, ctx, rechecked), 4)
        finalize_manifest(m, None)
        self.assertEqual(m['auto_attributed'], [dict(id=6, folder='Other')])
        self.assertEqual([r['id'] for r in m['rejected']], [4])
        self.assertEqual(m['needs_review'][0]['folder'], 'Acme')
        self.assertEqual(m['folder_counts']['needs_review'], {'Acme': 4, 'Other': 2})
        self.assertEqual(m['needs_review_unique_stacks'], 5)
        product, repeat, both = m['needs_review'][1:4]
        self.assertEqual(stage2.sponsor_folders(product), ['Acme'])
        self.assertEqual(product['review_evidence']['product'], dict(sponsor='Acme', z_score=7., matching_crops=3))
        self.assertEqual(stage2.sponsor_folders(repeat), ['Other'])
        self.assertEqual(repeat['rep_face_sim'], .87)
        self.assertEqual(stage2.sponsor_folders(both), ['Acme', 'Other'])
        for row in m['needs_review'][1:]:
            self.assertEqual(row['review_reason'], buffer.get(row['id'], 'recheck'))
            self.assertEqual(row['review_evidence']['reason'], 'recheck_fallback')
            self.assertEqual(row['review_evidence']['previous_evidence'], 'Unclear mark')
            for owner in row['primary_sponsors']:
                self.assertIn(owner, row['evidence'])
            self.assertEqual(row['tier'], 'needs_review')
            self.assertEqual(row['route'], 'sponsor')
            self.assertEqual(row['confidence'], 'low')
            self.assertFalse(row['secondary_sponsors'])
        self.assertEqual(rr.restore_recheck_reviews(m, raw, buffer, ctx, rechecked), 0)

    def test_recheck_suggestions_exclude_restricted_names_and_merge_matching_signals(self):
        ctx = dict(sponsors=['Acme', 'Host', 'OptOut', 'Club', 'Every sponsor'],
                   opt_out_sponsors=['OPTOUT'], organizer_names=['Club'], host_names=['host'])
        names = ['OptOut', 'Host', 'Other', 'Club', 'Every sponsor', 'Acme']
        hits = {i: dict(product=(s, 5.3, 3), repeat=(s, .86, 3)) for i, s in enumerate(names)}
        raw = {i: answer(route='none', primary_sponsors=[]) for i in hits}
        m = dict(auto_attributed=[], needs_review=[], folder_counts={},
                 rejected=[dict(id=i, tier='rejected', route='none') for i in hits])
        self.assertEqual(rr.restore_recheck_reviews(m, raw, dict.fromkeys(hits, 'rank'), ctx, hits), 1)
        finalize_manifest(m, None)
        self.assertEqual(m['folder_counts']['needs_review'], {'Acme': 1})
        self.assertEqual(m['needs_review'][0]['primary_sponsors'], ['Acme'])
        self.assertEqual([r['id'] for r in m['rejected']], list(range(5)))

    def test_recheck_support_never_pools_weak_signals_or_sponsors(self):
        ctx = dict(sponsors=['Acme', 'Other'])
        hits = {0: dict(product=('Acme', 7., 2), repeat=('Acme', .97, 2)),
                1: dict(product=('Acme', 7., 2), repeat=('Other', .80, 3)),
                2: dict(product=('Acme', 7., 3), repeat=('Other', .91, 2))}
        raw = {i: answer(route='none', primary_sponsors=[]) for i in hits}
        m = dict(auto_attributed=[], needs_review=[], folder_counts={},
                 rejected=[dict(id=i, tier='rejected', route='none') for i in hits])
        self.assertEqual(rr.restore_recheck_reviews(m, raw, dict.fromkeys(hits, 'rank'), ctx, hits), 2)
        self.assertEqual([r['id'] for r in m['rejected']], [0])
        face, product = m['needs_review']
        self.assertEqual(face['primary_sponsors'], ['Other'])
        self.assertEqual(face['review_evidence']['repeat']['supporting_photos'], 3)
        self.assertNotIn('product', face['review_evidence'])
        self.assertEqual(product['primary_sponsors'], ['Acme'])
        self.assertNotIn('rep_face_sim', product)

    def test_recheck_fallback_cannot_undo_a_guard_or_revive_an_invalid_answer(self):
        none = answer(route='none', primary_sponsors=[])
        for record, updates in [
            ({}, {}), (dict(none, error='generation failed'), {}),
            (dict(parsed=none['parsed']), {}), (answer(), {}), (answer(route='none'), {}),
            (answer(route='none', primary_sponsors=[], secondary_sponsors=['Acme']), {}),
            (none, dict(route='verified_none')), (none, dict(route='stage1_filtered')),
            *[(none, {flag: True}) for flag in ('host_guard_triggered', 'off_list_rejected',
                                               'override_used', 'burst_only', 'collision', 'escalated', 'vgr_used')],
        ]:
            with self.subTest(record=record, updates=updates):
                row = dict(dict(id=1, tier='rejected', route='none'), **updates)
                m = dict(rejected=[row], needs_review=[])
                before = copy.deepcopy(m)
                self.assertEqual(rr.restore_recheck_reviews(m, {1: record}, {1: 'rank'},
                                                           dict(sponsors=['Acme']), {1: dict(product=('Acme', 6., 3))}), 0)
                self.assertEqual(m, before)
