"""Stage 2 speed tests. Use --benchmark explicitly to run the local MLX comparison."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage2_sponsor_attribution as s2


class Stage2SpeedTests(unittest.TestCase):
    def setUp(self):
        self.ctx = s2.compact_context({
            'event': 'Campus Hack', 'sponsors': ['Acme', 'Other', 'Campus Club', 'Local Org', 'Opted Out'],
            'host_names': ['Campus Club'], 'company_roles': {'Local Org': 'organizer'},
            'opt_out_sponsors': ['Opted Out'], 'generic_ocr_stop': ['Cloud', 'Soft Ware'],
        })
        self.hit = dict(owner='Acme', term='acme', alnum_len=4, exact_token=True)
        self.visual = dict(owner='Acme', z_score=2.0)
        self.fast = dict(ocr_hits=[self.hit], visual_top5=[self.visual], product_hits=[], shared_hits=[])
        self.rep = dict(id='rep')
        self.positive = dict(route='sponsor', primary_sponsors=['Acme'], secondary_sponsors=[],
                             confidence='high', evidence='Acme booth')

    def test_exact_ocr_and_top_visual_threshold(self):
        self.assertTrue(s2.can_fast_track_positive(self.fast, self.ctx))
        for change in (dict(exact_token=False), dict(alnum_len=3), dict(term='abc'), dict(term=''),
                       dict(term='CLOUD'), dict(term='soft-ware'), dict(term='Campus'),
                       dict(term='campus club'), dict(term='organizer'), dict(term='Labs')):
            with self.subTest(change=change):
                pkt = dict(self.fast, ocr_hits=[dict(self.hit, **change)])
                self.assertFalse(s2.can_fast_track_positive(pkt, self.ctx))
        for visuals in ([], None, [{}], [dict(self.visual, z_score=1.999)], [dict(self.visual, z_score=np.nan)],
                        [dict(owner='Other', z_score=4), self.visual]):
            self.assertFalse(s2.can_fast_track_positive(dict(self.fast, visual_top5=visuals), self.ctx))
        self.assertFalse(s2.can_fast_track_positive({}, self.ctx))
        self.assertFalse(s2.can_fast_track_positive(dict(self.fast, ocr_hits=[]), self.ctx))

    def test_product_requires_same_visual_sponsor_and_no_conflict(self):
        product = dict(owner='Acme', similarity=0.78)
        pkt = dict(self.fast, ocr_hits=[], product_hits=[product])
        self.assertTrue(s2.can_fast_track_positive(pkt, self.ctx))
        for change in (dict(similarity=0.779), dict(owner='Other'), dict(similarity=None)):
            self.assertFalse(s2.can_fast_track_positive(dict(pkt, product_hits=[dict(product, **change)]), self.ctx))
        self.assertFalse(s2.can_fast_track_positive(dict(pkt, visual_top5=[dict(self.visual, z_score=1.99)]), self.ctx))
        for base in (self.fast, pkt):
            for change in (dict(shared_hits=[{}]), dict(burst_only=True), dict(family_counts={'Other': 2}),
                           dict(ocr_hits=[self.hit, dict(self.hit, owner='Other')]),
                           dict(visual_top5=[self.visual, dict(self.visual, owner='Other')]),
                           dict(product_hits=[product, dict(product, owner='Other')])):
                with self.subTest(change=change):
                    self.assertFalse(s2.can_fast_track_positive(dict(base, **change), self.ctx))

    def test_organizer_host_offlist_and_opt_out(self):
        for name in ('Campus Club', 'Local Org', 'Opted Out', 'Unlisted', '', None):
            pkt = dict(self.fast, visual_top5=[dict(self.visual, owner=name)],
                       ocr_hits=[dict(self.hit, owner=name)])
            self.assertFalse(s2.can_fast_track_positive(pkt, self.ctx))
        self.assertFalse(s2.can_fast_track_positive(self.fast, {}))
        self.assertNotIn('organizer_names', s2.build_system_prompt(self.ctx))

    def test_grid_poster_and_incidental_evidence_veto_both_fast_tracks(self):
        product = dict(self.fast, ocr_hits=[], product_hits=[dict(owner='Acme', similarity=0.88)])
        for base in (self.fast, product):
            for evidence in (
                dict(ocr_lines=['Acme', 'SPONSOR GRID']),
                dict(ocr_lines=['Thank you to our sponsors']),
                dict(ocr_lines=['Acme', 'Other']),
                dict(ocr_lines=['Acme event poster']),
                dict(ocr_text='Wall-of-logos'),
                dict(ocr_notes=['Multi-sponsor merchandise']),
                dict(notes='Incidental background mark'),
                dict(notes=['Tiny laptop sticker']),
                dict(notes='Several sponsor logos'),
            ):
                with self.subTest(product=bool(base['product_hits']), evidence=evidence):
                    self.assertFalse(s2.can_fast_track_positive(dict(base, **evidence), self.ctx))
            self.assertTrue(s2.can_fast_track_positive(dict(base, ocr_lines=['Acme booth']), self.ctx))
        noted = dict(self.fast, ocr_hits=[dict(self.hit, note='Faint and distant')])
        self.assertFalse(s2.can_fast_track_positive(noted, self.ctx))

    def test_ocr_beyond_prompt_limit_vetoes_without_changing_cache_key(self):
        items = [{'text': 'Acme'}] + [{'text': f'item {i:02}'} for i in range(30)]
        row = {'rotations': [{'rotation_clockwise': 0, 'text': items}]}
        lines, hits = s2.extract_ocr_evidence(row, s2.build_lexicon(self.ctx), 1000, 1000)
        pkt = dict(self.fast, id='photo', evidence_crop=None, ocr_lines=lines, ocr_hits=hits)
        self.assertTrue(s2.can_fast_track_positive(pkt, self.ctx))
        items.append({'text': 'zz sponsor poster'})
        self.assertEqual(lines, s2.extract_ocr_evidence(row, s2.build_lexicon(self.ctx), 1000, 1000)[0])
        with_extra = dict(pkt, ocr_text=s2._ocr_veto_text(row))
        self.assertFalse(s2.can_fast_track_positive(with_extra, self.ctx))
        self.assertEqual(s2.cache_key_for(pkt, self.ctx, 'rev', {}), s2.cache_key_for(with_extra, self.ctx, 'rev', {}))

    def test_host_garments_use_complete_distinct_sponsor_spans(self):
        ctx = dict(self.ctx, sponsors=['AMD', 'SAP', 'Arc’teryx', 'Acme', 'Acme Labs'])
        for route in ('every_sponsor', 'sponsor'):
            for evidence in (
                "Campus Club shirt with “AMD” and ‘Arc'teryx’ printed on it.",
                "Campus Club t-shirt shows AMD and Arc’teryx.",
                'Campus Club shirts with several sponsor logos.',
            ):
                with self.subTest(route=route, evidence=evidence):
                    parsed = dict(self.positive, route=route, evidence=evidence,
                                  primary_sponsors=['AMD'] if route == 'sponsor' else [])
                    decision = s2.apply_guardrails(parsed, {}, ctx)
                    self.assertEqual(decision['route'], 'every_sponsor')
                    self.assertEqual(decision['primary_sponsors'], [])
                    self.assertTrue(decision['corroborated'])
        for evidence in ('Campus Club shirt has a purple AMD logo.',
                         "Campus Club shirt with AMD and Arc'teryxPlus.",
                         'Campus Club shirt with Acme Labs printed twice, Acme Labs.'):
            parsed = dict(self.positive, evidence=evidence, primary_sponsors=['AMD'])
            self.assertEqual(s2.apply_guardrails(parsed, {}, ctx)['route'], 'sponsor')
            shared = dict(parsed, route='every_sponsor', primary_sponsors=[])
            self.assertEqual(s2.apply_guardrails(shared, {}, ctx)['route'], 'none')
        booth = dict(self.positive, evidence="Acme booth in front of Campus Club shirts showing AMD and Arc'teryx.")
        self.assertEqual(s2.apply_guardrails(booth, {}, ctx)['route'], 'sponsor')

    def test_rule4c_returns_effective_confidence_and_only_vetoes_sponsor_cues(self):
        ctx = dict(self.ctx, partner_display_mappings={'AlphaCloud': 'Acme'})
        pkt = dict(family_counts={'Acme': 3})
        for route in ('none', 'uncertain'):
            parsed = dict(self.positive, route=route, primary_sponsors=[],
                          evidence='Multiple trophies on the AlphaCloud prize table')
            decision = s2.apply_guardrails(parsed, pkt, ctx)
            self.assertEqual(decision['route'], 'sponsor')
            self.assertEqual(decision['primary_sponsors'], ['Acme'])
            self.assertEqual(decision['tier'], 'needs_review')
            self.assertEqual(decision['confidence'], 'medium')
            self.assertEqual(parsed['confidence'], 'high')
        for cue in ('sponsor grid', 'wall of logos', 'multiple company logos', 'sponsor list'):
            parsed = dict(self.positive, route='every_sponsor', primary_sponsors=[],
                          evidence=f'AlphaCloud on a {cue} slide.')
            self.assertEqual(s2.apply_guardrails(parsed, pkt, ctx)['route'], 'every_sponsor')

    def test_positive_burst_limits_and_one_hop(self):
        def allowed(dt=10, sim=0.94, pkt=None, parsed=None, **flags):
            return s2.can_skip_positive_burst_sibling(
                pkt or {}, self.rep, dict(parsed=parsed or self.positive, **flags), dt, sim, self.ctx,
            )
        self.assertTrue(allowed())
        self.assertFalse(allowed(dt=10.001))
        self.assertFalse(allowed(sim=0.9399))
        self.assertFalse(allowed(burst_dedup_skipped=True))
        self.assertFalse(allowed(fast_track_positive=True))
        for change in (dict(route='none'), dict(route='every_sponsor'), dict(confidence='low'),
                       dict(primary_sponsors=[]), dict(primary_sponsors=['Acme', 'Other']),
                       dict(secondary_sponsors=['Other']), dict(evidence='Tiny logo in background')):
            self.assertFalse(allowed(parsed=dict(self.positive, **change)))
        for pkt in (dict(ocr_hits=[dict(owner='Other')]), dict(shared_hits=[{}]),
                    dict(product_hits=[dict(owner='Other')]), dict(visual_top5=[dict(owner='Other', z_score=3)])):
            self.assertFalse(allowed(pkt=pkt))
        self.assertFalse(s2.can_skip_burst_sibling({}, self.rep, dict(parsed={'route': 'none'}, burst_dedup_skipped=True)))

    def test_burst_measurements_are_direct_to_ranked_representative(self):
        # The middle frame is closest in time to both ends. Only a direct link may qualify.
        times = {'first': 0, 'middle': 10, 'last': 20, 'other': 4, 'loose': 6, 'unknown': 2}
        packets = [dict(id=k, file=k) for k in times]
        def exif(k):
            return times[k], {'other': 'camera B', 'unknown': '||'}.get(k, 'camera A')
        with tempfile.TemporaryDirectory() as folder, patch('stage1_signal_fusion._read_exif_meta', side_effect=exif):
            paths = {}
            for pid in times:
                paths[pid] = Path(folder) / f'{pid}.npz'
                vec = [0.92, np.sqrt(1 - 0.92 ** 2)] if pid == 'loose' else [2, 0]
                np.savez(paths[pid], features=[vec])
            self.assertEqual(s2.find_tight_burst_details(packets, paths),
                             {'middle': dict(rep_id='first', dt=10, scene_sim=1.0)})
            loose = s2.find_tight_burst_details(packets, paths, dt_max_seconds=15., sim_min=.90)
            self.assertEqual({pid: row['rep_id'] for pid, row in loose.items()}, {'middle': 'first', 'loose': 'first'})

    def test_loose_cluster_does_not_hide_tight_pair_or_reread_frames(self):
        packets = [dict(id=k, file=k) for k in ('loose', 'rep', 'sib')]
        paths = {p['id']: p['file'] for p in packets}
        frames = {}
        a = np.array([0.92, np.sqrt(1 - 0.92 ** 2)])
        b = np.array([1.0, 0.0])
        with patch.object(s2, '_read_burst_frame', side_effect=[(1, 'C', a), (2, 'C', b), (3, 'C', b)]) as read:
            loose = s2.find_tight_burst_details(packets, paths, 15, 0.9, frame_cache=frames)
            tight = s2.find_tight_burst_details(packets, paths, frame_cache=frames)
        self.assertEqual(read.call_count, 3)
        self.assertEqual(loose['sib']['rep_id'], 'loose')
        self.assertEqual(tight['sib']['rep_id'], 'rep')

    def test_pass2a_fast_tracks_only_cache_misses_and_caps_burst_reviews(self):
        packets = [dict(id=pid, file=pid, stage1_rank=i, crop_source='none', evidence_crop=None,
                        safety_floor={'eligible': False}, ocr_lines=[], ocr_hits=[], product_hits=[], visual_top5=[])
                   for i, pid in enumerate(('fast', 'rep', 'copy', 'negative', 'skip', 'cached'))]
        packets[0].update(self.fast)
        packets[-1].update(self.fast)
        packets[2]['visual_top5'] = [dict(self.visual, z_score=5.0)]
        links = {pid: dict(rep_id=rep, dt=10, scene_sim=0.94)
                 for pid, rep in [('copy', 'rep'), ('skip', 'negative'), ('cached', 'rep')]}
        built = dict(compact_context=self.ctx, shortlist_packets=packets, stage1_deferred=[],
                     album_size=len(packets), embedding_by_id={}, make_packet={p['id']: p for p in packets}.get)
        negative = dict(self.positive, route='none', primary_sponsors=[], evidence='No branding')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache = root / 'cache'
            cache.mkdir()
            for pid in ('rep', 'negative', 'cached'):
                parsed = self.positive if pid == 'rep' else negative
                (cache / f'{pid}.json').write_text(json.dumps(dict(id=pid, cache_key=pid, raw='answer', parsed=parsed)))
            before = {p: p.read_bytes() for p in cache.iterdir()}
            with (
                patch.object(s2, 'build_stage1_packets', return_value=built),
                patch.object(s2, 'find_tight_burst_details', return_value=links),
                patch.object(s2, 'cache_key_for', side_effect=lambda p, *a, **kw: p['id']),
                patch.object(s2, 'can_fast_track_positive', wraps=s2.can_fast_track_positive) as fast,
                patch.object(s2, 'open_rgb', side_effect=AssertionError('unexpected image decode')) as decode,
                patch.object(s2, 'detect_low_power_mode', return_value=False),
                patch('builtins.print'),
            ):
                summary = s2.run_stage2(root, root / 'out', root, cache_dir=cache, skip_photo_hash_verify=True)
            decode.assert_not_called()
            self.assertEqual({call.args[0]['id'] for call in fast.call_args_list}, {'fast', 'copy', 'skip'})
            self.assertEqual(before, {p: p.read_bytes() for p in cache.iterdir()})
            self.assertEqual(summary['fresh_calls'], 0)
            self.assertEqual(summary['cache_hits'], 3)
            for key in ('fast_track_skipped', 'pos_burst_dedup_skipped', 'neg_burst_dedup_skipped'):
                self.assertEqual(summary[key], 1)
            self.assertEqual(summary['burst_dedup_skipped'], 2)
            raw = {r['id']: r for r in map(json.loads, (root / 'out/raw.jsonl').read_text().splitlines())}
            self.assertTrue(all(raw[i]['synthetic'] for i in ('fast', 'copy', 'skip')))
            self.assertEqual([raw[i]['provenance'] for i in ('fast', 'copy', 'skip')],
                             ['fast_track_positive', 'burst_positive', 'burst_negative'])
            self.assertTrue(raw['fast']['fast_track_positive'])
            self.assertEqual(raw['fast']['parsed']['primary_sponsors'], ['Acme'])
            self.assertEqual(raw['copy']['parsed']['confidence'], 'medium')
            self.assertEqual(raw['copy']['burst_rep_id'], 'rep')
            self.assertTrue(raw['cached']['cache_hit'])
            self.assertEqual(raw['cached']['parsed'], negative)
            self.assertNotIn('fast_track_positive', raw['cached'])
            self.assertEqual(raw['skip']['parsed']['route'], 'none')
            manifest = s2.read_json(root / 'out/attribution-manifest.json')
            self.assertIn('copy', [r['id'] for r in manifest['needs_review']])
            self.assertIn('fast', [r['id'] for r in manifest['auto_attributed']])
            self.assertIn('skip', [r['id'] for r in manifest['rejected']])

    def test_cache_only_never_synthesizes_a_fast_track_positive(self):
        pkt = dict(self.fast, id='fast', file='unused', stage1_rank=1, crop_source='none',
                   evidence_crop=None, safety_floor={'eligible': False}, ocr_lines=['Acme'])
        built = dict(compact_context=self.ctx, shortlist_packets=[pkt], stage1_deferred=[], album_size=1,
                     embedding_by_id={}, make_packet=lambda _: pkt)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(s2, 'build_stage1_packets', return_value=built),
            patch.object(s2, 'can_fast_track_positive', side_effect=AssertionError('cache-only evaluated fast-track')),
            patch.object(s2, 'detect_low_power_mode', return_value=False),
            patch('builtins.print'),
        ):
            root = Path(folder)
            with self.assertRaisesRegex(RuntimeError, 'Cache miss under --cache-only for fast'):
                s2.run_stage2(root, root / 'miss', root, cache_only=True, skip_photo_hash_verify=True)
            self.assertEqual((root / 'miss/raw.jsonl').read_text(), '')
            cache = root / 'cache'
            cache.mkdir()
            key = s2.cache_key_for(pkt, self.ctx, root.name, s2.DEFAULT_SETTINGS)
            negative = dict(self.positive, route='none', primary_sponsors=[], evidence='No branding')
            (cache / f'{key}.json').write_text(json.dumps(dict(id=pkt['id'], cache_key=key, parsed=negative)))
            stats = s2.run_stage2(root, root / 'hit', root, cache_dir=cache, cache_only=True, skip_photo_hash_verify=True)
            self.assertEqual(stats['cache_hits'], 1)
            self.assertEqual(stats['fast_track_skipped'], 0)
            self.assertIsNone(stats['product_check'])
            self.assertEqual(s2.read_json(root / 'hit/raw.jsonl')['parsed'], negative)
            self.assertFalse(s2.read_json(root / 'hit/config.json')['positive_fast_track'])

    def test_guarded_mapping_blocks_negative_burst(self):
        for mapping in ('project_mappings', 'partner_display_mappings'):
            ctx = dict(self.ctx, **{mapping: {'Sample Project': 'Acme'}})
            rec = dict(parsed=dict(route='none', evidence='Sample Project booth', confidence='high'))
            self.assertFalse(s2.can_skip_burst_sibling({}, self.rep, rec, ctx))

    def test_explicit_face_opt_out_suppresses_headshots_and_precomputation(self):
        built = dict(compact_context=self.ctx, shortlist_packets=[], stage1_deferred=[],
                     album_size=0, embedding_by_id={})
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(s2, 'build_stage1_packets', return_value=built),
            patch.object(s2, 'detect_low_power_mode', return_value=False),
            patch('stage3_unified_router.route_and_fuse_album') as route,
            patch('rep_face_rescue.FaceEmbedder') as embedder,
            patch('builtins.print'),
        ):
            root = Path(folder)
            route.return_value = (
                dict(auto_attributed=[], needs_review=[], rejected=[], invalid=[]),
                dict(exemplar_promoted_ids=[], rep_face_rescue=None, verifier_9b={'checked': 0},
                     needs_review_unique_stacks=0),
            )
            seeds = root / 'seeds.json'
            seeds.write_text(json.dumps({'headshots': []}))
            argv = ['stage2', '--stage1-dir', folder, '--model-path', folder, '--rep-headshots', str(seeds)]
            for flags, enabled in [(['--no-rep-face-rescue'], False), ([], True)]:
                with patch.object(sys, 'argv', argv + ['--output', str(root / str(enabled))] + flags):
                    s2.main()
                options = route.call_args.kwargs
                self.assertIs(options['enable_rep_face_fusion'], enabled)
                self.assertEqual(options['rep_headshots_path'], seeds if enabled else None)
                if not enabled:
                    embedder.assert_not_called()

    def test_lineup_persists_both_raw_responses_without_printing_them(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from PIL import Image

        mx = Mock()
        vlm = Mock()
        vlm.load.return_value = SimpleNamespace(config={}), object()
        outputs = [json.dumps(dict(crop_marks='private mark', choice=c, distinguishing_feature='detail'))
                   for c in ('A', 'C')]
        vlm.generate.side_effect = [SimpleNamespace(text=text) for text in outputs]
        modules = {'mlx': SimpleNamespace(core=mx), 'mlx.core': mx, 'mlx_vlm': vlm,
                   'mlx_vlm.prompt_utils': Mock(), 'mlx_vlm.structured': Mock()}
        with (tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, modules),
              patch('builtins.print') as log, patch.object(s2, 'detect_low_power_mode', return_value=False),
              patch.object(s2, 'open_rgb', side_effect=lambda _: Image.new('RGB', (16, 16)))):
            root = Path(folder)
            cache = root / 'cache'
            cache.mkdir()
            ctx = s2.compact_context({'sponsors': ['Acme', 'Other', 'Alpha', 'Beta']})
            gallery = []
            for name in ctx['sponsors']:
                path = root / name
                path.write_bytes(name.encode())
                gallery.append(dict(name=name, file=str(path)))
            (root / 'gallery.json').write_text(json.dumps(dict(references=gallery)))
            packet = dict(id='f001', file='unused', stage1_rank=1, size=[16, 16], crop_source='none',
                          evidence_crop=None, ocr_lines=[], ocr_hits=[], shared_hits=[], product_hits=[],
                          visual_top5=[dict(owner='Acme', z_score=2.4, crop_box=[0, 0, 8, 8])],
                          safety_floor={'eligible': False})
            key = s2.cache_key_for(packet, ctx, root.name, s2.DEFAULT_SETTINGS)
            parsed = dict(route='none', evidence='No marks', primary_sponsors=[], secondary_sponsors=[],
                          confidence='high')
            (cache / f'{key}.json').write_text(json.dumps(dict(id=packet['id'], cache_key=key, parsed=parsed)))
            built = dict(shortlist_packets=[packet], stage1_deferred=[], compact_context=ctx, album_size=1,
                         embedding_by_id={}, make_packet=lambda _: packet)
            with patch.object(s2, 'build_stage1_packets', return_value=built):
                stats = s2.run_stage2(root, root / 'out', root, cache_dir=cache, max_photos=1, enable_vgr=True,
                                      skip_pos_burst_dups=False, skip_photo_hash_verify=True)
                self.assertEqual(stats['vgr_upgrades'], 1)
                row = json.loads((root / 'out/raw.jsonl').read_text().splitlines()[-1])
                self.assertEqual(row['raw'], outputs)
                self.assertNotIn('private mark', str(log.call_args_list))
                legacy = dict(row['inputs'])
                del legacy['lora_adapter'], legacy['lora_alpha']
                (cache / (row['cache_key'] + '.json')).unlink()
                row['cache_key'] = s2.sha256_json(legacy)
                (cache / (row['cache_key'] + '.json')).write_text(json.dumps(row))
                replay = s2.run_stage2(root, root / 'replay', root, cache_dir=cache, enable_vgr=True,
                                       cache_only=True, skip_photo_hash_verify=True)
                self.assertEqual(replay['vgr_cache_hits'], 1)
                self.assertEqual(vlm.generate.call_count, 2)

    def test_judgment_identity_and_legacy_lineup_require_base_model_proof(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache = root / 'vlm-cache'
            cache.mkdir()
            path = cache / 'key.json'
            for fields in [dict(id='another'), dict(cache_key='wrong'),
                           dict(parsed=dict(self.positive, primary_sponsors='Acme'))]:
                record = dict(id='p', cache_key='key', parsed=self.positive)
                path.write_text(json.dumps(dict(record, **fields)))
                with self.assertRaises(ValueError):
                    s2._read_judgment(path, 'p', '2a')
            lineup = dict(id='p', cache_key='key', picks=['Acme', 'Acme'],
                          lineup_pick='Acme', crop_marks='a', cache_hit=False)
            path.write_text(json.dumps(lineup))
            self.assertIsNone(s2._legacy_base_lineup(cache, 'key', 'p', 'rev'))
            (root / 'raw.jsonl').write_text(json.dumps(lineup))
            config = root / 'config.json'
            config.write_text(json.dumps(dict(model_revision='rev', settings=dict(lora_adapter='a'))))
            self.assertIsNone(s2._legacy_base_lineup(cache, 'key', 'p', 'rev'))
            config.write_text(json.dumps(dict(model_revision='rev', settings={})))
            self.assertEqual(s2._legacy_base_lineup(cache, 'key', 'p', 'rev'), lineup)

    def test_adapter_scale_and_companion_are_bound_in_config_without_breaking_cache_keys(self):
        built = dict(shortlist_packets=[], stage1_deferred=[], album_size=0, embedding_by_id={},
                     compact_context=self.ctx)
        with (tempfile.TemporaryDirectory() as td, patch.object(s2, 'build_stage1_packets', return_value=built),
              patch.object(s2, 'detect_low_power_mode', return_value=False), patch('builtins.print')):
            root = Path(td)
            adapter = root / 'abc.safetensors'
            adapter.write_bytes(b'adapter')
            keys = set()
            provenances = set()
            for i, (alpha, rank) in enumerate([(.50001, 8), (.50002, 8), (.50002, 16)]):
                adapter.with_suffix('.json').write_text(json.dumps(dict(rank=rank, alpha=32)))
                out = root / str(i)
                s2.run_stage2(root, out, root, cache_only=True, lora_adapter=adapter, lora_alpha=alpha)
                config = s2.read_json(out / 'config.json')
                settings = config['settings']
                self.assertEqual(settings['lora_adapter'], f'{adapter.name}:{s2.sha256_file(adapter)[:12]}')
                self.assertEqual(settings['lora_alpha'], .5)
                self.assertNotIn('lora_provenance', settings)
                self.assertEqual(config['lora_provenance']['effective_scale'], alpha * 32 / rank)
                keys.add(s2.cache_key_for(dict(id='p', ocr_lines=[], evidence_crop=None), self.ctx, 'rev', settings))
                provenances.add(json.dumps(config['lora_provenance'], sort_keys=True))
            self.assertEqual(len(keys), 1)
            self.assertEqual(len(provenances), 3)

    def test_benchmark_sample_optional_gallery_and_reference_exclusion(self):
        packets = [dict(id=f'{source}{i}', crop_source=f'{source}:Acme')
                   for source, count in [('ocr', 4), ('visual_z', 4), ('none', 6)] for i in range(count)]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'gallery.json').write_text(json.dumps({'references': [{'sha256': 'ocr1'}]}))
            sample = _benchmark_sample(root, packets)
            self.assertEqual(len(sample), 12)
            self.assertNotIn('ocr1', [p['id'] for p in sample])
            (root / 'product-gallery.json').write_text(json.dumps({'references': [{'sha256': 'visual_z2'}]}))
            sample = _benchmark_sample(root, packets)
            self.assertEqual(len(sample), 12)
            self.assertNotIn('visual_z2', [p['id'] for p in sample])
            with self.assertRaisesRegex(ValueError, 'none.*6.*5'):
                _benchmark_sample(root, packets[:-1] + [packets[-2]])
            with self.assertRaisesRegex(ValueError, 'ocr.*3.*0'):
                _benchmark_sample(root, [])

    def test_vision_quantization_is_scoped_aligned_and_idempotent(self):
        import mlx.core as mx
        import mlx.nn as nn
        model = nn.Module()
        model.language_model = nn.Linear(64, 8)
        model.vision_tower = nn.Sequential(nn.Linear(64, 8), nn.Linear(63, 8), nn.Embedding(8, 64),
                                           nn.Linear(64, 8).to_quantized(group_size=64, bits=4))
        self.assertEqual(s2.quantize_vision_tower_8bit(model, mx), 1)
        self.assertEqual(s2.quantize_vision_tower_8bit(model, mx), 0)
        layers = model.vision_tower.layers
        self.assertEqual(layers[0].bits, 8)
        self.assertIsInstance(layers[1], nn.Linear)
        self.assertIsInstance(layers[2], nn.Embedding)
        self.assertEqual(layers[3].bits, 4)
        self.assertIsInstance(model.language_model, nn.Linear)

    def test_compiled_step_updates_recurrent_and_kv_state_across_tokens(self):
        from types import SimpleNamespace
        import mlx.core as mx
        from mlx_vlm.models import cache as vlm_cache

        def lm(token, cache, position_ids):
            recurrent, kv = cache
            recurrent[0] = recurrent[0] + token
            x = token.reshape(1, 1, 1, 1)
            keys, _ = kv.update_and_fetch(x, x)
            valid = mx.where(kv.make_mask(1), keys.swapaxes(-1, -2), 0)
            total = valid.sum() + recurrent[0] + position_ids[0]
            return SimpleNamespace(logits=total[..., None])

        lm.model = SimpleNamespace(fa_idx=1)
        recurrent, kv = vlm_cache.ArraysCache(size=1), vlm_cache.KVCache()
        recurrent[0] = mx.array([[0]])
        kv.state = (mx.zeros((1, 1, 1, 1), mx.int32), mx.zeros((1, 1, 1, 1), mx.int32))
        layers = [recurrent, kv]
        step = s2._compile_single_token_decode(lm, mx, vlm_cache, layers)
        self.assertEqual(step(mx.array([[3]]), layers, mx.array([[1]])).item(), 8)
        self.assertEqual(step(mx.array([[5]]), layers, mx.array([[1]])).item(), 19)
        self.assertEqual(kv.offset, 3)
        self.assertEqual(kv.state[0].flatten().tolist(), [0, 3, 5])
        self.assertEqual(recurrent[0].item(), 8)


def _benchmark_sample(stage1_dir, packets):
    """Choose 12 distinct non-reference photos or explain which stratum is short."""
    galleries = [stage1_dir / 'gallery.json']
    products = stage1_dir / 'product-gallery.json'
    if products.is_file():
        galleries.append(products)
    seen = {ref['sha256'] for path in galleries for ref in s2.read_json(path)['references']}
    quotas = {'ocr': 3, 'visual_z': 3, 'none': 6}
    groups = {source: [] for source in quotas}
    for pkt in packets:
        source = (pkt.get('crop_source') or 'none').split(':', 1)[0]
        if source in groups and pkt['id'] not in seen:
            groups[source].append(pkt)
            seen.add(pkt['id'])
    sample = []
    for source, count in quotas.items():
        group = groups[source]
        if len(group) < count:
            raise ValueError(f'{source} stratum requires {count} distinct non-reference photos, found {len(group)}')
        sample.extend(group[(2 * i + 1) * len(group) // (2 * count)] for i in range(count))
    return sample


def benchmark():
    """Interleave the variants on a fixed stratified sample without using the VLM cache."""
    import argparse
    import copy
    import os
    import statistics
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--stage1-dir', required=True, type=Path)
    parser.add_argument('--context', required=True, type=Path)
    parser.add_argument('--model-path', required=True, type=Path)
    parser.add_argument('--lora-adapter', required=True, type=Path)
    parser.add_argument('--lora-alpha', type=float, default=0.5)
    args = parser.parse_args()
    if s2.detect_low_power_mode() is not False:
        raise RuntimeError('Benchmark requires lowpowermode 0')
    built = s2.build_stage1_packets(args.stage1_dir, args.context)
    try:
        sample = _benchmark_sample(args.stage1_dir, built['shortlist_packets'])
    except ValueError as exc:
        parser.error(str(exc))
    s2._verify_photo_hashes(sample)
    os.environ['HF_HUB_OFFLINE'] = '1'
    from PIL import Image
    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.structured import build_json_schema_logits_processor

    settings = s2.DEFAULT_SETTINGS
    print('lowpowermode 0', args, settings, mx.__version__)
    model, processor = load(str(args.model_path), trust_remote_code=False)
    s2.attach_lora_adapter(model, args.lora_adapter, args.lora_alpha, mx)
    baseline = model.vision_tower
    model.vision_tower = copy.deepcopy(baseline)
    converted = s2.quantize_vision_tower_8bit(model, mx)
    print('Converted vision layers', converted)
    assert converted > 0
    quantized = model.vision_tower
    model.vision_tower = baseline
    prefix = s2.StaticSystemPrefixCache.try_build(model, processor, s2.build_system_prompt(built['compact_context']))
    assert prefix is not None
    compiled = s2._compile_single_token_decode(model.language_model, mx, prefix.vlm_cache, prefix.base_cache)
    variants = ['lora_bf16', 'vision_8bit', 'compile']
    results = {name: [] for name in variants}

    def measure(name, images, user_text):
        model.vision_tower = quantized if name == 'vision_8bit' else baseline
        prefix.compiled_decode = compiled if name == 'compile' else None
        mx.synchronize()
        start = time.perf_counter()
        tok = getattr(processor, 'tokenizer', processor)
        out = prefix.generate(
            images, user_text, temperature=settings['temperature'], max_tokens=settings['max_tokens'],
            seed=settings['seed'], logits_processors=[s2.LogProbMarginProbe(tok),
                build_json_schema_logits_processor(tok, s2.JSON_SCHEMA)],
        )
        mx.synchronize()
        elapsed = time.perf_counter() - start
        parsed = json.loads(out.text)
        return dict(seconds=elapsed, raw=out.text, tokens=out.generation_tokens,
                    decision=(parsed['route'], parsed['primary_sponsors']))

    with Image.new('RGB', (512, 512)) as blank:
        for name in variants:
            print('Warmup', name, measure(name, [blank], s2.build_user_prompt([], False))['seconds'])

    with tempfile.TemporaryDirectory() as folder, (Path(folder) / 'raw.jsonl').open('x') as raw:
        for i, pkt in enumerate(sample):
            crop = pkt['evidence_crop']
            edge = settings['overview_max_edge_cropped' if crop else 'overview_max_edge']
            with s2.open_rgb(pkt['file']) as original:
                images = [s2.resize_max(original, edge)]
                if crop:
                    with original.crop(crop) as detail:
                        images.append(s2.resize_max(detail, settings['crop_max_edge']))
            try:
                user_text = s2.build_user_prompt(pkt['ocr_lines'], bool(crop))
                shift = i % len(variants)
                for name in variants[shift:] + variants[:shift]:
                    rec = measure(name, images, user_text)
                    results[name].append(rec)
                    print(pkt['id'][:8], pkt['crop_source'], name, round(rec['seconds'], 4), rec['tokens'], rec['decision'])
                    print(json.dumps(dict(rec, id=pkt['id'], variant=name)), file=raw, flush=True)
            finally:
                for img in images:
                    img.close()
    control = results['lora_bf16']
    base_seconds = statistics.mean(r['seconds'] for r in control)
    for name, rows in results.items():
        seconds = statistics.mean(r['seconds'] for r in rows)
        parity = sum(a['decision'] == b['decision'] for a, b in zip(rows, control))
        print(name, 'seconds/photo', seconds, 'speedup %', 100 * (base_seconds / seconds - 1),
              'wall reduction %', 100 * (1 - seconds / base_seconds), 'parity', parity, '/12')


if __name__ == '__main__':
    if '--benchmark' in sys.argv:
        benchmark()
    else:
        unittest.main()
