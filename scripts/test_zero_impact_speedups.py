"""Equivalence and regression tests for zero-accuracy-impact speed optimizations."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from image_decode import open_rgb, oriented_size
from ocr_reference_candidates import digest as ocr_digest
from reference_retrieval import digest as retrieval_digest, retrieve
from rep_face_rescue import FaceEmbedder
from stage3_meta_fusion import extract_candidate_features
from stage3_unified_router import route_and_fuse_album


class _MockPreparedEncoder:
    """Mock encoder supporting both encode() and prepare_batches()/encode_prepared()."""

    def __init__(self):
        self.cache_signature = {'mock': '1.0'}
        self.prepare_calls = 0

    def prepare_batches(self, images):
        self.prepare_calls += 1
        return [np.asarray(im.resize((8, 8)), dtype=np.float32) for im in images]

    def encode_prepared(self, batches):
        vecs = []
        for arr in batches:
            v = arr.reshape(-1)[:16]
            nrm = float(np.linalg.norm(v))
            vecs.append(v / max(nrm, 1e-6))
        return np.stack(vecs).astype(np.float32)

    def encode(self, images):
        return self.encode_prepared(self.prepare_batches(images))


class _FakeFace:
    def __init__(self, bbox, kps, det_score):
        self.bbox = bbox
        self.kps = kps
        self.det_score = det_score
        self.embedding = None

    @property
    def normed_embedding(self):
        return self.embedding / max(float(np.linalg.norm(self.embedding)), 1e-6)


class _FakeDetModel:
    def __init__(self, bboxes, kpss):
        self._bboxes = bboxes
        self._kpss = kpss

    def detect(self, img, max_num=0, metric='default'):
        return self._bboxes, self._kpss


class _FakeRecModel:
    def __init__(self):
        self.call_count = 0

    def get(self, img, face):
        self.call_count += 1
        # Deterministic embedding derived from bbox coordinates (matches ArcFaceONNX setting face.embedding)
        vec = np.zeros(512, dtype=np.float32)
        vec[:4] = np.asarray(face.bbox, dtype=np.float32)
        vec[4] = float(face.det_score)
        face.embedding = vec


class _FakeFaceApp:
    def __init__(self, bboxes, kpss):
        self.det_model = _FakeDetModel(bboxes, kpss)
        self.rec_model = _FakeRecModel()
        self.models = {'detection': self.det_model, 'recognition': self.rec_model}
        self.addons = {}

    def get(self, img):
        bboxes, kpss = self.det_model.detect(img)
        ret = []
        for i in range(bboxes.shape[0]):
            face = _FakeFace(bboxes[i, 0:4], kpss[i], bboxes[i, 4])
            self.rec_model.get(img, face)
            ret.append(face)
        return ret


class ZeroImpactSpeedupsTests(unittest.TestCase):
    def test_oriented_size_matches_open_rgb_for_exif_rotations(self):
        with tempfile.TemporaryDirectory() as td:
            for orient in (1, 3, 6, 8):
                path = Path(td) / f'rot_{orient}.jpg'
                im = Image.new('RGB', (120, 80), color=(40, 80, 120))
                exif = im.getexif()
                exif[274] = orient
                im.save(path, format='JPEG', exif=exif)
                with open_rgb(path) as decoded:
                    self.assertEqual(oriented_size(path), decoded.size)

    def test_streaming_digest_matches_read_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'blob.bin'
            data = b'surge-speed-test-' * 5000
            path.write_bytes(data)
            expected = hashlib.sha256(data).hexdigest()
            self.assertEqual(retrieval_digest(path), expected)
            self.assertEqual(ocr_digest(path), expected)

    def test_retrieve_warm_cache_skips_open_rgb_and_matches_cold(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref_path = td / 'ref.png'
            tgt_path = td / 'tgt.png'
            Image.new('RGB', (64, 64), color=(200, 10, 10)).save(ref_path)
            Image.new('RGB', (160, 120), color=(10, 180, 20)).save(tgt_path)

            gallery = td / 'gallery.json'
            targets = td / 'targets.json'
            gallery.write_text(json.dumps({'references': [{'name': 'Acme', 'kind': 'logo', 'file': str(ref_path)}]}))
            targets.write_text(json.dumps({'images': [{'id': 't1', 'file': str(tgt_path)}]}))
            cache = td / 'cache'

            enc1 = _MockPreparedEncoder()
            cold = retrieve(gallery, targets, td / 'cold.json', cache, enc1, scales=(0.5,), overlap=0.25)
            self.assertGreaterEqual(enc1.prepare_calls, 1)
            self.assertFalse(cold['images'][0]['embedding_cache_hit'])

            # Warm run must NOT call open_rgb for the cached target and must produce identical rankings.
            enc2 = _MockPreparedEncoder()
            real_open_rgb = open_rgb
            decoded_paths = []

            def spy_open_rgb(path):
                decoded_paths.append(str(Path(path).resolve()))
                return real_open_rgb(path)

            with patch('reference_retrieval.open_rgb', side_effect=spy_open_rgb):
                warm = retrieve(gallery, targets, td / 'warm.json', cache, enc2, scales=(0.5,), overlap=0.25)

            self.assertTrue(warm['images'][0]['embedding_cache_hit'])
            self.assertNotIn(str(tgt_path.resolve()), decoded_paths)
            self.assertEqual(cold['images'][0]['ranking'], warm['images'][0]['ranking'])

    def test_face_embedder_prefilters_before_arcface_bit_identically(self):
        # 4 detections: 1 kept, 1 low prob, 1 too small, 1 kept
        bboxes = np.array([
            [10.0, 10.0, 110.0, 110.0, 0.92],  # kept (area=10000 / 40000 = 0.25)
            [20.0, 20.0, 120.0, 120.0, 0.40],  # dropped: det_score < 0.65
            [5.0, 5.0, 10.0, 10.0, 0.95],      # dropped: area=25 / 40000 < 0.0025
            [90.0, 80.0, 170.0, 160.0, 0.88],  # kept (area=6400 / 40000 = 0.16)
        ], dtype=np.float32)
        kpss = np.zeros((4, 5, 2), dtype=np.float32)

        im = Image.new('RGB', (200, 200), color=(128, 128, 128))
        app = _FakeFaceApp(bboxes, kpss)
        emb = FaceEmbedder(backend='insightface')
        emb.backend = 'insightface_buffalo_l'
        emb._app = app

        vecs_new, boxes_new = emb._embed_pil(im)
        # Only the 2 surviving faces should have invoked ArcFace recognition.
        self.assertEqual(app.rec_model.call_count, 2)

        # Compare against fallback full app.get() path
        app_ref = _FakeFaceApp(bboxes, kpss)
        app_ref.models = {}  # forces fallback to app.get()
        emb_ref = FaceEmbedder(backend='insightface')
        emb_ref.backend = 'insightface_buffalo_l'
        emb_ref._app = app_ref

        vecs_ref, boxes_ref = emb_ref._embed_pil(im)
        self.assertEqual(app_ref.rec_model.call_count, 4)
        self.assertTrue(np.array_equal(vecs_new, vecs_ref))
        self.assertTrue(np.array_equal(boxes_new, boxes_ref))

    def test_face_embedder_warm_cache_skips_model_load(self):
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            emb = FaceEmbedder(backend='auto')
            cfile = emb._cache_file(cdir, 'photo_1')
            expected = np.ones((1, 512), dtype=np.float32)
            emb._save_cache(cfile, expected, np.zeros((1, 4), dtype=np.float32))

            with patch.object(FaceEmbedder, '_ensure_loaded', side_effect=AssertionError('Must not load on cache hit')):
                out = emb.embed_photos_batch([('/nonexistent/photo.jpg', 'photo_1')], cache_dir=cdir)
            self.assertTrue(np.array_equal(out['photo_1'], expected))

    def test_stage3_skips_face_embedding_when_no_sponsor_has_min_anchors(self):
        # Only 2 auto anchors for Acme (< rep_face_min_anchors=3), so zero photos should be embedded.
        packets = [
            {'id': 'p1', 'file': '/tmp/p1.jpg', 'stage1_rank': 1, 'crop_source': 'none', 'ocr_hits': [], 'visual_top5': [], 'product_hits': []},
            {'id': 'p2', 'file': '/tmp/p2.jpg', 'stage1_rank': 2, 'crop_source': 'none', 'ocr_hits': [], 'visual_top5': [], 'product_hits': []},
            {'id': 'p3', 'file': '/tmp/p3.jpg', 'stage1_rank': 3, 'crop_source': 'none', 'ocr_hits': [], 'visual_top5': [], 'product_hits': []},
        ]
        raw_by_id = {
            'p1': {'parsed': {'route': 'sponsor', 'primary_sponsors': ['Acme'], 'secondary_sponsors': [], 'confidence': 'high', 'evidence': 'Acme banner'}},
            'p2': {'parsed': {'route': 'sponsor', 'primary_sponsors': ['Acme'], 'secondary_sponsors': [], 'confidence': 'high', 'evidence': 'Acme booth'}},
            'p3': {'parsed': {'route': 'none', 'primary_sponsors': [], 'secondary_sponsors': [], 'confidence': 'high', 'evidence': 'none'}},
        }
        cctx = {'event': 'Test', 'sponsors': [{'name': 'Acme'}]}

        def fake_guardrails(parsed, pkt, ctx):
            if parsed and parsed['route'] == 'sponsor':
                return {
                    'tier': 'auto_attributed', 'route': 'sponsor',
                    'primary_sponsors': parsed['primary_sponsors'], 'secondary_sponsors': [],
                    'folder': parsed['primary_sponsors'][0], 'corroborated': True,
                    'override_used': False, 'host_guard_triggered': False, 'off_list_rejected': False,
                }
            return {
                'tier': 'rejected', 'route': 'none', 'primary_sponsors': [], 'secondary_sponsors': [],
                'folder': None, 'corroborated': False,
                'override_used': False, 'host_guard_triggered': False, 'off_list_rejected': False,
            }

        with patch.object(FaceEmbedder, 'embed_photos_batch', side_effect=AssertionError('Must not embed when no sponsor has 3 anchors')):
            _, aux = extract_candidate_features(
                packets=packets, deferred_list=[], raw_by_id=raw_by_id, cctx=cctx,
                enable_exemplar_signal=False, enable_rep_face_signal=True, rep_face_min_anchors=3,
                apply_guardrails_fn=fake_guardrails, canon_key_fn=lambda s: s.lower(),
            )
            self.assertEqual(aux['rep_face_report']['status'], 'no_verified_reps')

            _, report = route_and_fuse_album(
                schema_version='test', album_size=3, packets=packets, deferred_list=[],
                raw_by_id=raw_by_id, vgr_by_id={}, esc_by_id={}, cctx=cctx,
                fusion_mode='rules', enable_exemplar_promotion=False,
                enable_rep_face_fusion=True, rep_face_min_anchors=3,
                apply_guardrails_fn=fake_guardrails, canon_key_fn=lambda s: s.lower(),
            )
            self.assertEqual(report['rep_face_rescue']['status'], 'no_verified_reps')

    def test_siglip2_large_boundary_reranker_removed_from_profile_and_ranking(self):
        repo_root = Path(__file__).resolve().parent.parent
        profile = json.loads((repo_root / 'Sponsors/models/album-profile.json').read_text())
        self.assertNotIn('large_model', profile)
        self.assertNotIn('boundary_contract', profile)
        self.assertNotIn('/Users/', json.dumps(profile))
        self.assertFalse((repo_root / 'scripts/portable_candidate_boundary.py').exists())
        import rank_sponsor_candidates
        src = Path(rank_sponsor_candidates.__file__).read_text()
        self.assertNotIn('large_model', src)
        self.assertNotIn('boundary_contract', src)

    def test_run_ocr_uses_single_persistent_daemon_and_skips_python_decode(self):
        import stat, subprocess, sys
        from ocr_reference_candidates import run_ocr

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p1 = td / 'a.jpg'
            p2 = td / 'b.jpg'
            Image.new('RGB', (160, 120), color=(20, 40, 60)).save(p1)
            Image.new('RGB', (200, 100), color=(60, 40, 20)).save(p2)
            spawn_log = td / 'spawns.txt'
            fake_daemon = td / 'fake_ocr.py'
            fake_daemon.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                f"open({str(spawn_log)!r}, 'a').write('spawn\\n')\n"
                "if '--daemon' not in sys.argv:\n"
                "    sys.exit(2)\n"
                "print(json.dumps({'daemon_ready': True}), flush=True)\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line)\n"
                "    rots = [{'rotation_clockwise': a, 'size': [160, 120], 'seconds': 0.01, 'text': []} for a in (0, 90, 180, 270)]\n"
                "    print(json.dumps({'file': req['file'], 'original_exif_oriented_size': [160, 120], 'rotations': rots, 'seconds': 0.04}), flush=True)\n"
            )
            fake_daemon.chmod(fake_daemon.stat().st_mode | stat.S_IEXEC)
            inputs = {
                'images': [
                    {'id': ocr_digest(p1), 'file': str(p1)},
                    {'id': ocr_digest(p2), 'file': str(p2)},
                ]
            }
            with patch('ocr_reference_candidates.open_rgb', side_effect=AssertionError('Daemon mode must not decode in Python')):
                res = run_ocr(inputs, cache=td / 'cache', binary=fake_daemon, workers=1)
            self.assertEqual(len(res['images']), 2)
            self.assertEqual(len(spawn_log.read_text().splitlines()), 1)

            # Compiled native binary must emit daemon_ready handshake and exit cleanly on EOF
            native_bin = Path(__file__).resolve().parent / 'ocr'
            if native_bin.exists():
                proc = subprocess.run(
                    [str(native_bin), '--daemon', '--max-edge', '2400'],
                    input='', capture_output=True, text=True, check=True, timeout=5,
                )
                ready = json.loads(proc.stdout.splitlines()[0])
                self.assertTrue(ready.get('daemon_ready'))

    def test_load_inputs_and_run_ocr_skip_redundant_photo_hashing_when_disabled(self):
        from reference_retrieval import load_inputs

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            ref = td / 'ref.png'
            tgt = td / 'tgt.png'
            Image.new('RGB', (32, 32), color=(10, 20, 30)).save(ref)
            Image.new('RGB', (32, 32), color=(40, 50, 60)).save(tgt)
            ref_sha = retrieval_digest(ref)
            tgt_sha = retrieval_digest(tgt)
            gal = td / 'gallery.json'
            man = td / 'inputs.json'
            gal.write_text(json.dumps({'references': [{'name': 'Acme', 'kind': 'logo', 'file': str(ref), 'sha256': ref_sha}]}))
            man.write_text(json.dumps({'images': [{'id': tgt_sha, 'file': str(tgt)}]}))

            with patch('reference_retrieval.digest', side_effect=AssertionError('Must not re-hash when verify_hashes=False')):
                refs, inc, exc = load_inputs(gal, man, verify_hashes=False)
            self.assertEqual(refs[0]['sha256'], ref_sha)
            self.assertEqual(inc[0]['sha256'], tgt_sha)
            self.assertEqual(exc, [])

    def test_stage3_v7_uses_v4_conf_margin_and_supports_legacy_11f_meta_model(self):
        from stage3_meta_fusion import DEFAULT_META_MODEL, FEATURE_NAMES, route_album_with_meta_fusion

        self.assertEqual(len(FEATURE_NAMES), 12)
        self.assertEqual(FEATURE_NAMES[-1], 'v4_conf_margin')
        self.assertEqual(len(DEFAULT_META_MODEL['weights']), 12)

        packets = [
            {'id': 'hi_m', 'file': '/tmp/a.jpg', 'stage1_rank': 1, 'crop_source': 'none', 'ocr_hits': [], 'visual_top5': [], 'product_hits': []},
            {'id': 'lo_m', 'file': '/tmp/b.jpg', 'stage1_rank': 2, 'crop_source': 'none', 'ocr_hits': [], 'visual_top5': [], 'product_hits': []},
        ]
        raw_by_id = {
            'hi_m': {
                'parsed': {'route': 'sponsor', 'primary_sponsors': ['Acme'], 'secondary_sponsors': [], 'confidence': 'high', 'evidence': 'Acme banner'},
                'logprob_margins': {'route_sponsor_vs_none': 6.0, 'conf_high_vs_medium': 6.0},
            },
            'lo_m': {
                'parsed': {'route': 'sponsor', 'primary_sponsors': ['Acme'], 'secondary_sponsors': [], 'confidence': 'high', 'evidence': 'Acme banner'},
                'logprob_margins': {'route_sponsor_vs_none': 6.0, 'conf_high_vs_medium': 0.5},
            },
        }
        cctx = {'event': 'Test', 'sponsors': [{'name': 'Acme'}]}

        def fake_guardrails(parsed, pkt, ctx):
            return {
                'tier': 'auto_attributed', 'route': 'sponsor',
                'primary_sponsors': ['Acme'], 'secondary_sponsors': [],
                'folder': 'Acme', 'corroborated': True,
                'override_used': False, 'host_guard_triggered': False, 'off_list_rejected': False,
            }

        man, _ = route_album_with_meta_fusion(
            schema_version='test', album_size=2, packets=packets, deferred_list=[],
            raw_by_id=raw_by_id, cctx=cctx, enable_exemplar_promotion=False,
            enable_rep_face_fusion=False, apply_guardrails_fn=fake_guardrails,
            canon_key_fn=lambda s: s.lower(),
        )
        probs = {r['id']: r['meta_prob'] for r in man['auto_attributed'] + man['needs_review'] + man['rejected']}
        self.assertGreater(probs['hi_m'], probs['lo_m'])

        # Legacy 11-feature custom model must still work seamlessly
        legacy_model = {
            'name': 'legacy_11f',
            'feature_names': list(FEATURE_NAMES[:11]),
            'weights': [1.0] * 11,
            'bias': -1.0,
            't_auto': 0.7,
            't_review': 0.2,
        }
        man11, _ = route_album_with_meta_fusion(
            schema_version='test', album_size=2, packets=packets, deferred_list=[],
            raw_by_id=raw_by_id, cctx=cctx, meta_model=legacy_model,
            enable_exemplar_promotion=False, enable_rep_face_fusion=False,
            apply_guardrails_fn=fake_guardrails, canon_key_fn=lambda s: s.lower(),
        )
        self.assertEqual(len(man11['auto_attributed']) + len(man11['needs_review']), 2)

    def test_face_overlap_reuses_complete_batch_and_disabled_mode_never_embeds(self):
        import stage2_sponsor_attribution as s2

        with (tempfile.TemporaryDirectory() as folder, patch('builtins.print'),
              patch.object(s2, 'detect_low_power_mode', return_value=False)):
            root = Path(folder)
            packets = []
            for i in range(4):
                source = root / f'original{i}'
                source.write_bytes(bytes([i]))
                pid = s2.sha256_file(source)
                pkt = dict(id=pid, file=str(source), stage1_rank=i, crop_source='none', ocr_lines=[],
                           evidence_crop=None, safety_floor={'eligible': False}, ocr_hits=[], product_hits=[],
                           family_counts={'Acme': 2}, visual_top5=[], shared_hits=[])
                packets.append(pkt)
                key = s2.cache_key_for(pkt, {'sponsors': ['Acme']}, root.name, s2.DEFAULT_SETTINGS)
                parsed = dict(route='sponsor', primary_sponsors=['Acme'], secondary_sponsors=[],
                              confidence='high', evidence='Acme booth')
                (root / f'{key}.json').write_text(json.dumps(dict(id=pid, cache_key=key, parsed=parsed)))
                np.savez(root / f'{pid}.npz', features=np.eye(4)[[i]])
            vector_paths = {p['id']: str(root / (p['id'] + '.npz')) for p in packets}
            (root / 'rankings.json').write_text(json.dumps(dict(images=[
                dict(id=pid, embedding_file=path) for pid, path in vector_paths.items()])))
            built = dict(shortlist_packets=packets[:3], stage1_deferred=packets[3:], album_size=4,
                         compact_context={'sponsors': ['Acme']}, embedding_by_id=vector_paths,
                         make_packet={p['id']: p for p in packets}.__getitem__)
            faces = {p['id']: np.array([[1., 0.]]) for p in packets}
            results = []
            for enabled, overlap in [(True, True), (True, False), (False, True)]:
                out = root / f'{enabled}-{overlap}'
                with (patch.object(s2, 'build_stage1_packets', return_value=built),
                      patch.object(FaceEmbedder, 'embed_photos_batch', return_value=faces) as embed):
                    s2.run_stage2(root, out, root, cache_dir=root, overlap_rep_face=overlap,
                                  enable_rep_face_rescue=enabled, skip_pos_burst_dups=False, skip_neg_burst_dups=False)
                if enabled:
                    self.assertEqual(embed.call_count, 1)
                    self.assertEqual({i for _, i in embed.call_args.args[0]}, set(faces))
                else:
                    embed.assert_not_called()
                results.append(s2.read_json(out / 'attribution-manifest.json'))
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0]['needs_review'][0]['route'], 'rep_face_match')
            self.assertEqual([r['id'] for r in results[2]['rejected']], [packets[-1]['id']])
            source.write_bytes(b'changed deferred original')
            with (patch.object(s2, 'build_stage1_packets', return_value=built),
                  patch.object(FaceEmbedder, 'embed_photos_batch') as embed,
                  self.assertRaisesRegex(ValueError, 'SHA256 mismatch')):
                s2.run_stage2(root, root / 'changed', root, enable_rep_face_rescue=True)
            embed.assert_not_called()

    def test_enum_escape_schema_and_guardrail_stripping(self):
        import stage2_sponsor_attribution as s2

        cctx = s2.compact_context({'event': 'Test', 'sponsors': ['Huawei', 'AMD']})
        self.assertIs(s2.build_json_schema(cctx, use_enum_escape=False), s2.JSON_SCHEMA)
        esc_schema = s2.build_json_schema(cctx, use_enum_escape=True)
        self.assertEqual(
            esc_schema['properties']['primary_sponsors']['items']['enum'],
            ['Huawei', 'AMD', s2.ENUM_ESCAPE_TOKEN],
        )
        pkt = {'ocr_hits': [], 'product_hits': [], 'visual_top5': [], 'safety_floor': {'eligible': False, 'sponsors': []}}
        # Only OTHER_NON_SPONSOR -> cleanly rejected as off_list_rejected
        dec_off = s2.apply_guardrails(
            {'evidence': 'Apple MacBook logo.', 'route': 'sponsor', 'primary_sponsors': [s2.ENUM_ESCAPE_TOKEN], 'secondary_sponsors': [], 'confidence': 'high'},
            pkt, cctx,
        )
        self.assertEqual(dec_off['tier'], 'rejected')
        self.assertTrue(dec_off['off_list_rejected'])
        # Mixed [Huawei, OTHER_NON_SPONSOR] -> keeps Huawei, strips OTHER_NON_SPONSOR
        dec_mix = s2.apply_guardrails(
            {'evidence': 'Huawei booth next to Apple laptop.', 'route': 'sponsor', 'primary_sponsors': ['Huawei', s2.ENUM_ESCAPE_TOKEN], 'secondary_sponsors': [], 'confidence': 'high'},
            pkt, cctx,
        )
        self.assertEqual(dec_mix['primary_sponsors'], ['Huawei'])
        self.assertEqual(dec_mix['folder'], 'Huawei')

    def test_orpo_v3_normalization_and_zero_2024_leakage(self):
        import stage2_sponsor_attribution as s2
        import train_orpo_v3 as v3

        cctx = s2.compact_context({'event': 'Test', 'sponsors': ["Domino's Pizza", 'Huawei']})
        resolve = s2.make_resolver(cctx)
        # Smart quotes normalized, route=none forced to high confidence & empty sponsors
        norm_none = v3.normalize_target_json(
            {
                'evidence': 'Plain \u201cStormHacks\u201d sign only.',
                'route': 'none',
                'primary_sponsors': ['Huawei'],
                'secondary_sponsors': [],
                'confidence': 'low',
            },
            resolve,
        )
        self.assertEqual(norm_none['evidence'], 'Plain "StormHacks" sign only.')
        self.assertEqual(norm_none['confidence'], 'high')
        self.assertEqual(norm_none['primary_sponsors'], [])

        # Verify 2024 n=40 subset is stratified (20 pos + 20 neg) and 0% overlaps ORPO v3 dataset if present
        if v3.DEFAULT_SOURCES[2024]['labels_path'].exists():
            _, _, gt24, eval_pkts = v3.select_2024_n40_subset()
            self.assertEqual(len(eval_pkts), 40)
            pos_n = sum(1 for p in eval_pkts if gt24[p['id']]['route'] in ('sponsor', 'every_sponsor'))
            neg_n = sum(1 for p in eval_pkts if gt24[p['id']]['route'] == 'none')
            self.assertEqual((pos_n, neg_n), (20, 20))
            pairs_file = v3.DEFAULT_OUT_DIR / 'pairs-2025-2026.jsonl'
            if pairs_file.exists():
                train_ids = {json.loads(l)['id'] for l in pairs_file.read_text().splitlines() if l.strip()}
                self.assertEqual(len(train_ids & set(gt24.keys())), 0)

    def test_orpo_scalar_grads_match_finite_differences(self):
        import train_orpo_v3 as v3

        eps = 1e-6
        for lp_w, lp_l, lam in [(-0.35, -1.20, 0.15), (-0.80, -0.25, 0.25), (-0.05, -2.50, 0.10)]:
            _, _, _, _, gw, gl = v3.orpo_scalar_grads(lp_w, lp_l, orpo_lambda=lam)
            fd_w = (v3.orpo_scalar_grads(lp_w + eps, lp_l, lam)[0] - v3.orpo_scalar_grads(lp_w - eps, lp_l, lam)[0]) / (2 * eps)
            fd_l = (v3.orpo_scalar_grads(lp_w, lp_l + eps, lam)[0] - v3.orpo_scalar_grads(lp_w, lp_l - eps, lam)[0]) / (2 * eps)
            self.assertAlmostEqual(gw, fd_w, places=5)
            self.assertAlmostEqual(gl, fd_l, places=5)

    def test_colab_peft_to_mlx_converter_and_notebook(self):
        from safetensors import safe_open
        from safetensors.numpy import save_file
        import colab_orpo_v3_kit as kit

        self.assertEqual(
            kit.convert_peft_key_to_mlx('base_model.model.model.language_model.layers.24.linear_attn.in_proj_qkv.lora_A.default.weight'),
            'language_model.model.layers.24.linear_attn.in_proj_qkv.lora_a',
        )
        self.assertEqual(
            kit.convert_peft_key_to_mlx('base_model.model.model.visual.merger.linear_fc1.lora_B.weight'),
            'vision_tower.merger.linear_fc1.lora_b',
        )
        self.assertEqual(
            kit.convert_peft_key_to_mlx('base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight'),
            'vision_tower.blocks.0.attn.qkv.lora_a',
        )

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            pdir = td / 'peft'
            pdir.mkdir()
            (pdir / 'adapter_config.json').write_text(json.dumps({'r': 16, 'lora_alpha': 32.0}))
            a_mat = np.arange(16 * 64, dtype=np.float32).reshape(16, 64)
            b_mat = np.arange(128 * 16, dtype=np.float32).reshape(128, 16)
            save_file(
                {
                    'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight': a_mat,
                    'base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight': b_mat,
                    'base_model.model.model.visual.merger.linear_fc1.lora_A.weight': a_mat,
                    'base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight': a_mat,
                },
                str(pdir / 'adapter_model.safetensors'),
            )
            out_st = td / 'mlx_adapter.safetensors'
            meta = kit.convert_peft_adapter_to_mlx(pdir, out_st)
            self.assertTrue(meta['vision_projector'])
            self.assertTrue(meta['vision_blocks'])
            self.assertEqual(meta['layer_start'], 0)
            self.assertEqual(meta['rank'], 16)
            with safe_open(str(out_st), framework='numpy') as f:
                t_a = f.get_tensor('language_model.model.layers.0.self_attn.q_proj.lora_a')
                t_b = f.get_tensor('language_model.model.layers.0.self_attn.q_proj.lora_b')
                self.assertEqual(t_a.shape, (64, 16))
                self.assertEqual(t_b.shape, (16, 128))
                self.assertTrue(np.array_equal(t_a, a_mat.T))
                self.assertTrue(np.array_equal(t_b, b_mat.T))

            nb_path = td / 'test.ipynb'
            kit.build_colab_notebook(nb_path)
            nb = json.loads(nb_path.read_text())
            self.assertEqual(nb['nbformat'], 4)
            self.assertGreaterEqual(len(nb['cells']), 6)


if __name__ == '__main__':
    unittest.main()
