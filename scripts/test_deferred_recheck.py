"""Synthetic tests for bounded reinspection. No photos or model downloads."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import deferred_recheck as recheck
import rep_face_rescue
import stage2_sponsor_attribution as stage2
import stage3_meta_fusion as meta


class DeferredRecheckTests(unittest.TestCase):
    def test_relative_product_outlier_requires_an_event_mapping_and_unchanged_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, feature in [('ref', [1, 0]), ('bg', [0, 1]), ('outlier', [.6, .8])]:
                np.savez(root / f'{name}.npz', features=[feature])
            source = root / 'ref.npz'
            ref = dict(name='Acme', kind='product', product_brand='Snack', visually_verified=True,
                       embedding_file=str(source), embedding_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
            (root / 'product-candidates.json').write_text(json.dumps({'references': [ref]}))
            files = {str(i): root / 'bg.npz' for i in range(70)}
            files['candidate'] = root / 'outlier.npz'
            ctx = dict(sponsors=['Acme'])
            args = root, files, list(files), ctx
            self.assertEqual(recheck.product_matches(*args), {})
            ctx['product_mappings'] = {'Snack': 'Acme'}
            self.assertEqual(set(recheck.product_matches(*args)), {'candidate'})
            # A global match contributes to nomination only. Two matching local tiles are still two.
            self.assertEqual(recheck.product_matches(*args, with_support=True)['candidate'][2], 0)
            np.savez(files['candidate'], features=[[.6, .8], [.6, .8], [0, 1], [.6, .8]])
            self.assertEqual(recheck.product_matches(*args, with_support=True)['candidate'][2], 2)
            ctx['opt_out_sponsors'] = ['Acme']
            self.assertEqual(recheck.product_matches(*args), {})
            ctx['opt_out_sponsors'] = []
            source.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Changed product'):
                recheck.product_matches(*args)

    def test_repeated_review_faces_require_independent_judgments_and_no_conflict(self):
        t = rep_face_rescue.default_face_thresholds('insightface_buffalo_l')
        ctx = stage2.compact_context(dict(sponsors=['Acme', 'Other']))
        faces = {i: np.array([[1., 0.]]) for i in 'abcdx'}

        def scores(inputs):
            packets = [dict(id=i, ocr_hits=[], product_hits=[], visual_top5=[]) for i in inputs]
            return recheck._repeat_matches(['x'], packets, inputs, faces, t, ctx, stage2.apply_guardrails)

        parsed = dict(route='sponsor', primary_sponsors=['Acme'], confidence='high', evidence='Acme booth')
        record = dict(parsed=parsed, raw='judgment')
        self.assertEqual(scores(dict(a=record)), {})
        self.assertEqual(scores(dict(a=record, b=dict(parsed=parsed))), {})
        self.assertEqual(scores(dict(a=record, b=record)), {'x': ('Acme', 1., 2)})
        other = dict(record, parsed=dict(parsed, primary_sponsors=['Other']))
        self.assertEqual(scores(dict(a=record, b=record, c=other)), {})
        ctx['opt_out_sponsors'] = ['Acme']
        self.assertEqual(scores(dict(a=record, b=record)), {})

    def test_regular_rep_matches_do_not_consume_recheck_budget(self):
        t = rep_face_rescue.default_face_thresholds('insightface_buffalo_l')
        faces = {i: np.array([[1., 0.]]) for i in 'abcx'}
        parsed = dict(route='sponsor', primary_sponsors=['Acme'], tier='auto_attributed', confidence='high')
        scores = recheck._repeat_matches(
            ['x'], [{'id': i} for i in 'abc'], {i: dict(raw='judgment', parsed=parsed) for i in 'abc'},
            faces, t, {}, lambda parsed, *_: parsed,
        )
        self.assertEqual(scores, {})

    def test_rechecks_are_bounded_to_pending_shortlist_and_never_enable_faces(self):
        built = dict(shortlist_packets=[dict(id=i) for i in 'abcd'], album_size=140,
                     compact_context={}, embedding_by_id={})
        with (
            patch.object(recheck, 'product_matches', return_value={i: ('Acme', v, 1) for i, v in zip('abcde', [10, 6, 7, 6, 9])}),
            patch.object(recheck, '_repeat_matches') as repeat,
        ):
            selected, counts = recheck.select_rechecks('.', built, [], [dict(id=i) for i in 'bcde'], {}, None)
        repeat.assert_not_called()
        self.assertEqual(list(selected), ['c', 'b'])
        self.assertEqual(selected['c'], dict(product=('Acme', 7, 1)))
        self.assertEqual(counts, dict(budget=2, product=2, repeat=0))

    def test_recheck_preserves_original_packet_and_only_restores_buffered_misses(self):
        ctx = stage2.compact_context(dict(event='Test', sponsors=['Acme']))
        packets = [dict(id=str(i), file=str(i), stage1_rank=i, crop_source='none', evidence_crop=None,
                        safety_floor={'eligible': False}, ocr_lines=[], ocr_hits=[], product_hits=[],
                        visual_top5=[]) for i in range(68)]
        built = dict(shortlist_packets=packets, stage1_deferred=[], album_size=68,
                     compact_context=ctx, embedding_by_id={})
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(stage2, 'build_stage1_packets', return_value=built),
            patch.object(stage2, 'detect_low_power_mode', return_value=False),
            patch.object(stage2, 'cache_key_for', side_effect=lambda p, *a, **kw: p['id']),
            patch.object(recheck, 'product_matches', return_value={'42': ('Acme', 8., 2)}) as products,
            patch.object(rep_face_rescue, 'FaceEmbedder') as embedder,
            patch('builtins.print'),
        ):
            root = Path(folder)
            for p in packets:
                (root / (p['id'] + '.json')).write_text(json.dumps(
                    dict(id=p['id'], raw='judgment', parsed=dict(
                        route='none', primary_sponsors=[], secondary_sponsors=[], evidence='No branding'))))
            summary = stage2.run_stage2(root, root / 'out', root, cache_dir=root, cache_only=True,
                                       prioritize_ready=True, recheck_deferred=True,
                                       enable_rep_face_rescue=False, skip_photo_hash_verify=True)
            embedder.assert_not_called()
            self.assertEqual(summary['cache_hits'], 18)
            self.assertEqual(summary['deferred_recheck']['selected'], 1)
            self.assertEqual(summary['deferred_recheck']['restored_to_review'], 0)
            self.assertEqual(summary['active_count'], 0)
            self.assertEqual(summary['stage1_filtered_count'], 50)
            self.assertFalse(packets[42]['product_hits'])

            # A 17% head protects 11 of 68. Index 13 is outside the head but in the 25% Review buffer.
            products.return_value = {'13': ('Acme', 8., 3)}
            summary = stage2.run_stage2(root, root / 'buffered', root, cache_dir=root, cache_only=True,
                                        prioritize_ready=True, ready_head_percent=17, sponsor_yield=True,
                                        recheck_deferred=True, enable_rep_face_rescue=False, skip_photo_hash_verify=True)
            manifest = stage2.read_json(root / 'buffered/attribution-manifest.json')
            self.assertEqual(summary['cache_hits'], 12)
            self.assertEqual(summary['deferred_recheck']['restored_to_review'], 1)
            self.assertEqual(summary['needs_review_unique_stacks'], 6)
            self.assertEqual(summary['needs_review_count'], 6)
            self.assertEqual(manifest['folder_counts']['needs_review'], {'Company unresolved': 5, 'Acme': 1})
            self.assertEqual({r['id'] for r in manifest['needs_review']}, {str(i) for i in range(11, 17)})
            self.assertEqual([r['id'] for r in manifest['needs_review'] if r.get('review_evidence')], ['13'])
            self.assertEqual(len(manifest['rejected']), 62)

            # Two supporting crops still buy the recheck but cannot undo a model miss.
            products.return_value = {'13': ('Acme', 8., 2)}
            summary = stage2.run_stage2(root, root / 'thin', root, cache_dir=root, cache_only=True,
                                        prioritize_ready=True, ready_head_percent=17, sponsor_yield=True,
                                        recheck_deferred=True, enable_rep_face_rescue=False, skip_photo_hash_verify=True)
            self.assertEqual(summary['cache_hits'], 12)
            self.assertEqual(summary['deferred_recheck']['selected'], 1)
            self.assertEqual(summary['deferred_recheck']['restored_to_review'], 0)
            self.assertEqual(summary['needs_review_count'], 5)

    def test_face_assisted_ready_is_not_a_product_anchor(self):
        packets = [dict(id=i, file=i, stage1_rank=j, crop_source='none') for j, i in enumerate('ab')]
        candidates = []
        for p in packets:
            features = [0.] * len(meta.FEATURE_NAMES)
            features[0] = features[meta.FEATURE_NAMES.index('rep_face_pos')] = 1.
            if p['id'] == 'b':
                features[3] = features[4] = features[5] = 1.
            candidates.append(dict(p, sponsor='Acme', features=features, rep_face_sim=.85, source='vlm_4b',
                                   evidence='Acme booth', confidence='high', can_auto_gate=True))
        aux = dict(every_sponsor_by_id={}, invalid_ids=set(), dec4_by_id={}, dec9_by_id={},
                   orig_auto_ids=set(), rep_face_report=None)
        with (
            patch.object(meta, 'extract_candidate_features', return_value=(candidates, aux)),
            patch.object(meta, 'emeans_rescue_rejected', return_value=([], [], {})) as rescue,
        ):
            for isolated, expected in [(False, ['a', 'b']), (True, ['b'])]:
                manifest, _ = meta.route_album_with_meta_fusion(
                    schema_version='test', album_size=2, packets=packets, deferred_list=[],
                    raw_by_id={}, cctx={}, independent_merch_anchors=isolated, enable_rep_face_fusion=True,
                )
                self.assertEqual([r['id'] for r in manifest['auto_attributed']], ['a', 'b'])
                self.assertEqual([r['id'] for r in rescue.call_args.args[0]], expected)
