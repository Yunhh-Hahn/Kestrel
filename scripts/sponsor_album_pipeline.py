"""Run the local candidate pipeline from an album, public logos and event context.

Outputs uncertain review manifests, not confirmed company assignments. Original
photos are never copied. Model assets must already be installed locally.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import math
import os
import platform
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from rank_sponsor_candidates import digest, read, write
from fast_reference_sort import canonicalizer, inputs_from
from stage2_inference import write_json_atomic
from logo_score_ranker import SUPPORTED_CROP_SETTINGS, inference_crop_settings, load_model
from presets import DEFAULT_AUTO_RESCUE, DEFAULT_SHORTLIST_FRACTION
from select_context_review_queue import DEFAULT_REVIEW_FRACTION

SCRIPTS = Path(__file__).resolve().parent
DEFAULT_SIGLIP_COREML = SCRIPTS.parent / 'Results/models/siglip2-b1.mlpackage'
TILE_SCALES = {','.join(map(str, crop['scales'])): crop for crop in SUPPORTED_CROP_SETTINGS}
CACHE_DIRS = ('embedding_cache', 'ocr_cache')


def _check_hashes(hashes, description, *, base=None):
    for name, expected in hashes.items():
        path = base / name if base is not None else name
        if digest(path) != expected:
            raise ValueError(f'{description} changed: {name}')


def verify_code(hashes):
    _check_hashes(hashes, 'Code', base=SCRIPTS)


def _cache_counts(config):
    return {k: sum(f.is_file() for f in Path(config[k]).rglob('*')) for k in CACHE_DIRS}


def stage(output, stages, name, command, environment, hashes):
    verify_code(hashes)
    tick = time.perf_counter()
    row = {'stage': name, 'status': 'running'}
    stages.append(row)
    with (output / f'{name}.log').open('x') as log:
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            row['pid'] = process.pid
            write_json_atomic(output / 'stages.json', stages)
            code = process.wait(timeout=8*3600 if name in ('boundary', 'evidence') else None)
            row['returncode'] = code
            if code:
                raise subprocess.CalledProcessError(code, command)
            row['status'] = 'complete'
        except BaseException:
            row['status'] = 'failed_or_interrupted'
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            row['seconds'] = time.perf_counter() - tick
            write_json_atomic(output / 'stages.json', stages)


def evidence_settings(profile, tile_scales, upright_first):
    from reference_retrieval import MODEL, REVISION, PREPROCESS
    fixed = {'model': MODEL, 'revision': REVISION, 'preprocess': PREPROCESS,
             'ocr_max_edge': 2400, 'ocr_candidate_count': 1, 'ocr_language_correction': False}
    if not any(profile['evidence_contract'] == {**fixed, **crop} for crop in SUPPORTED_CROP_SETTINGS):
        raise ValueError('Profile evidence settings differ from this pipeline')
    return {**fixed, **TILE_SCALES[tile_scales], 'ocr_upright_first': upright_first}


def ranking_logo_model(path, output, ranked, settings):
    # The ranking subprocess receives pooled scores and the bound model. Carry
    # the actual inference policy separately from the frozen training settings.
    crop = ranked['crop_settings']
    if crop != {key: settings[key] for key in ('scales', 'overlap')}:
        raise ValueError('Retrieved crops differ from the requested tile settings')
    model = load_model(path)
    if inference_crop_settings(model) == crop:
        return path
    target = output / 'logo-scoring.json'
    write(target, dict(model, inference_crop_settings=crop))
    return target


def _publish_cache_entry(source, destination):
    """Publish a verified embedding or its sidecar without replacing a concurrent hit."""
    try:
        os.link(source, destination)
    except FileExistsError:
        pass  # Another run populated this exact key.


@contextmanager
def _attribution_cache(shared):
    """Expose the shared cache directly so verified judgments survive cancels and failures.

    Stage 2 verifies every consumed original SHA256 before writing cache entries and
    publishes each judgment atomically.
    """
    if shared is None:
        yield None
        return
    shared = shared.resolve()
    shared.mkdir(parents=True, exist_ok=True)
    yield shared


def _verified_retrieve(config, output, encoder):
    """Reuse existing keys, staging new features privately until the originals are rechecked."""
    from image_decode import oriented_size
    from reference_retrieval import crop_boxes, embedding_cache_path, load_inputs, retrieve

    cache = Path(config['embedding_cache']).resolve()
    gallery, inputs = output / 'prepared-logos/gallery.json', output / 'inputs.json'
    scales = tuple(config['settings']['scales'])
    overlap = config['settings']['overlap']
    refs, photos, excluded = load_inputs(gallery, inputs, verify_hashes=True)
    if excluded or any(r['sha256'] != r['id'] for r in photos):
        raise ValueError('Album changed or overlaps reference originals')
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache, prefix='.retrieval-') as tmp:
        pending = Path(tmp)
        # embedding_cache_path resolves links, so warm hits retain their real
        # paths (including the adjacent HEIF metadata) and skip image decode.
        for rows, tile_scales in ((refs, ()), (photos, scales)):
            for row in rows:
                boxes = crop_boxes(*oriented_size(row['file']), tile_scales, overlap)
                path, _ = embedding_cache_path(row, boxes, encoder, cache)
                link = pending / path.name
                if path.is_file() and not link.exists():
                    link.symlink_to(path)
        ranked = retrieve(gallery, inputs, pending / 'rankings.json', pending, encoder,
                          scales=scales, overlap=overlap, verify_hashes=True)
        if ranked['excluded_targets'] or [r['id'] for r in ranked['images']] != [r['id'] for r in photos]:
            raise ValueError('Retrieval changed the bound photo set')
        index = read(pending / 'embedding-index.json')
        for group, originals in (('images', photos), ('references', refs)):
            for row, entry, original in zip(ranked[group], index[group], originals, strict=True):
                path = Path(row['embedding_file'])
                if row['sha256'] != original['sha256']:
                    raise ValueError('Source hash changed before retrieval')
                if path.parent != pending:
                    continue
                if digest(original['file']) != original['sha256']:
                    raise ValueError('Source changed during embedding')
                for item in (path.with_suffix('.json'), path):
                    _publish_cache_entry(item, cache / item.name)
                row['embedding_file'] = entry['embedding_file'] = str(cache / path.name)
        write_json_atomic(output / 'embedding-index.json', index)
        return ranked


def _retrieve_album(config, output, encoder):
    products, shared = None, None
    ranked = _verified_retrieve(config, output, encoder)
    if config.get('product_gallery'):
        from product_reference_candidates import propose
        products = propose(ranked, read(config['product_gallery'])['references'], encoder,
                           Path(config['embedding_cache']), digest(output / 'context.json'),
                           config['product_threshold'])
    if config.get('shared_gallery'):
        from shared_reference_candidates import propose as propose_shared
        shared = propose_shared(ranked, read(config['shared_gallery'])['references'], encoder,
                                Path(config['embedding_cache']), digest(output / 'context.json'),
                                threshold=config['shared_threshold'],
                                z_threshold=config['shared_z_threshold'])
    ranked['runtime'] = encoder.cache_signature
    return ranked, products, shared


def _retrieve_with_fallback(config, output):
    from reference_retrieval import Encoder
    if config.get('siglip_coreml'):
        from siglip_coreml import CoreMLEncoder, CoreMLUnavailable, manifest_path
        package = Path(config['siglip_coreml'])
        manifest_hash = config['bindings'][str(manifest_path(package))]
        try:
            return _retrieve_album(config, output, CoreMLEncoder(package, manifest_hash)), 'coreml'
        except CoreMLUnavailable as error:
            # Never mix embeddings from two backends. Each has its own cache signature.
            print(f'[WARNING] {error}. Recomputing all image retrieval on MPS.', file=sys.stderr, flush=True)
    return _retrieve_album(config, output, Encoder(device='mps', batch_size=64)), 'mps'


def evidence(config, output):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from prepare_reference_logos import prepare
    from reference_retrieval import MODEL, REVISION, save_json
    from ocr_reference_candidates import run_ocr
    from text_backup import encode as encode_text_queries
    from text_backup_features import queries

    _check_hashes(config['code_sha256'], 'Evidence code', base=SCRIPTS)
    inputs_manifest = read(output / 'inputs.json')
    settings = config['settings']
    photo_paths = {r['file'] for r in inputs_manifest['images']}
    _check_hashes({p: sha for p, sha in config['bindings'].items() if p not in photo_paths}, 'Evidence input')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    start = time.perf_counter()

    def _run_ocr_timed():
        tick = time.perf_counter()
        readings = run_ocr(inputs_manifest, cache=Path(config['ocr_cache']),
                           binary=Path(config['ocr_binary']), max_edge=settings['ocr_max_edge'],
                           candidate_count=settings['ocr_candidate_count'],
                           language_correction=settings['ocr_language_correction'],
                           upright_first=settings.get('ocr_upright_first', False),
                           verify_source_hashes=True)
        return readings, time.perf_counter() - tick

    with ThreadPoolExecutor(max_workers=1) as ocr_pool:
        ocr_fut = ocr_pool.submit(_run_ocr_timed)
        prepare(config['gallery'], output / 'prepared-logos')
        (ranked, products, shared), backend = _retrieve_with_fallback(config, output)
        save_json(output / 'rankings.json', ranked)
        if products is not None:
            write(output / 'product-candidates.json', products)
        if shared is not None:
            write(output / 'shared-candidates.json', shared)
        torch.mps.empty_cache()
        encoding_seconds = time.perf_counter() - start
        readings, ocr_seconds = ocr_fut.result()
    write(output / 'ocr-readings.json', readings)
    overlap_wall_seconds = time.perf_counter() - start
    query_rows = queries(read(output / 'context.json'))
    texts = sorted({q['text'] for q in query_rows})
    model = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    text_timing = {}
    vectors, tokens = encode_text_queries(texts, Path(model), text_timing)
    with (output / 'text-vectors.npz').open('xb') as stream:
        np.savez_compressed(stream, vectors=vectors)
    write(output / 'queries.json', {'queries': query_rows, 'texts': texts})
    write(output / 'tokens.json', tokens)
    write(output / 'evidence-timing.json', {'seconds': time.perf_counter() - start,
          'image_backend': backend, 'image_encoding_seconds': encoding_seconds, 'ocr_seconds': ocr_seconds,
          'overlap_wall_seconds': overlap_wall_seconds, 'text': text_timing})


def _source_ids(row):
    return {row.get(k) for k in ('sha256', 'source_id', 'source_sha256')} - {None}


def _validated_headshots(path, album_ids):
    path = path.resolve(strict=True)
    data = path.read_bytes()
    manifest = json.loads(data)
    if not isinstance(manifest, dict) or not isinstance(manifest.get('headshots'), list):
        raise ValueError('Invalid headshot manifest')
    bindings = {str(path): hashlib.sha256(data).hexdigest()}
    for row in manifest['headshots']:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k].strip() for k in ('name', 'file')):
            raise ValueError('Headshots need a name and file')
        asset = (path.parent / row['file']).resolve(strict=True)
        actual = digest(asset)
        if actual in album_ids or _source_ids(row) & album_ids:
            raise ValueError('Album contains rep-headshot sources')
        if row.get('sha256', actual) != actual:
            raise ValueError('Headshot hash differs from declared original')
        row.update(file=str(asset), sha256=actual)
        bindings[str(asset)] = actual
    return manifest, bindings


def _final_queue(baseline, album_ids, boundary=None):
    orders = baseline if boundary is None else boundary
    review, deferred = orders['review_order'], orders['deferred_order']
    if len(review) + len(deferred) != len(album_ids) or set(review + deferred) != set(album_ids):
        raise ValueError('Queue does not partition the original album')
    limits = baseline['limits'] + (boundary['limits'] if boundary is not None else [])
    return dict(baseline, review_order=review, deferred_order=deferred, review_count=len(review),
                review_ids=sorted(review), deferred_ids=sorted(deferred), limits=limits)


def _verify_run(config):
    verify_code(config['code_sha256'])
    bindings = config['bindings']
    with ThreadPoolExecutor(max_workers=8) as pool:
        for path, actual in zip(bindings, pool.map(digest, bindings)):
            if actual != bindings[path]:
                raise ValueError(f'Input changed during run: {path}')


def pipeline(args):
    start = time.perf_counter()
    output = args.output.resolve()
    rows, _ = inputs_from(args.album, output)
    by_id = {r['id']: r for r in rows}
    album_ids = by_id.keys()
    profile = read(args.profile)
    settings = evidence_settings(profile, args.tile_scales, not args.full_ocr_rotations)
    # Refuse reference-source originals before any model inference.
    gallery_path = args.gallery.resolve()
    gallery = read(gallery_path)
    context = read(args.context)
    canonical = canonicalizer(context)
    references = []
    for source in gallery['references']:
        row = dict(source)
        row['name'] = canonical(row['name'])
        if not row['name']:
            raise ValueError('Reference owner missing from event context')
        row['file'] = str((gallery_path.parent / row['file']).resolve(strict=True))
        actual = digest(row['file'])
        if row.get('sha256', actual) != actual:
            raise ValueError('Reference hash differs from declared original')
        row['sha256'] = actual
        references.append(row)
    if any(_source_ids(r) & album_ids for r in references):
        raise ValueError('Album contains reference-source originals')
    headshot_bindings = {}
    if args.rep_headshots:
        headshots, headshot_bindings = _validated_headshots(args.rep_headshots, album_ids)
    output.mkdir(exist_ok=False)
    if args.rep_headshots:
        headshot_path = output / 'rep-headshots.json'
        write(headshot_path, headshots)
        headshot_bindings[str(headshot_path)] = digest(headshot_path)
    write(output / 'inputs.json', {'images': rows})
    write(output / 'context.json', context)
    write(output / 'gallery.json', {'references': references})
    product_inputs = []
    if args.product_gallery:
        product_path = args.product_gallery.resolve()
        active_products, excluded_products = [], []
        for source in read(product_path)['references']:
            row = dict(source)
            if row.get('kind') != 'product':
                raise ValueError('Product gallery accepts product references only')
            owner = canonical(row.get('name', ''))
            if owner is None:
                excluded_products.append(dict(row, reason='owner_not_in_event_context'))
                continue
            row['name'] = owner
            row['file'] = str((product_path.parent / row['file']).resolve(strict=True))
            actual = digest(row['file'])
            if row.get('sha256') != actual:
                raise ValueError('Product reference hash differs')
            if _source_ids(row) & album_ids:
                raise ValueError('Album contains product-reference sources')
            active_products.append(row)
        write(output / 'product-gallery.json', {'references': active_products, 'excluded': excluded_products})
        product_inputs = [product_path, output / 'product-gallery.json'] + [Path(r['file']) for r in active_products]
    shared_inputs = []
    if args.shared_gallery:
        shared_path = args.shared_gallery.resolve()
        active_shared = []
        for idx, source in enumerate(read(shared_path)['references']):
            row = dict(source)
            row['file'] = str((shared_path.parent / row['file']).resolve(strict=True))
            actual = digest(row['file'])
            if row.get('sha256') and row['sha256'] != actual:
                raise ValueError('Shared reference hash differs')
            row['sha256'] = actual
            if _source_ids(row) & album_ids:
                raise ValueError('Album contains shared-reference sources')
            row['variant'] = row.get('variant') or f'shared_{idx + 1}'
            active_shared.append(row)
        write(output / 'shared-gallery.json', {'references': active_shared})
        shared_inputs = [shared_path, output / 'shared-gallery.json'] + [Path(r['file']) for r in active_shared]
    inputs = [args.profile.resolve(), args.context.resolve(), args.ocr_binary.resolve(),
              output / 'inputs.json', output / 'context.json', output / 'gallery.json']
    inputs += [Path(r['file']) for r in rows + references]
    inputs += product_inputs + shared_inputs
    inputs += [(args.profile.resolve().parent / profile[k]).resolve(strict=True) for k in ['ridge', 'logo_model']]
    from huggingface_hub import snapshot_download
    from reference_retrieval import MODEL, REVISION
    base_model = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    inputs += [f for f in base_model.rglob('*') if f.is_file()]
    known_hashes = {str(Path(r['file'])): r['id'] for r in rows}
    known_hashes.update({str(Path(r['file'])): r['sha256'] for r in references if r.get('sha256')})
    config = {'gallery': str(output / 'gallery.json'),
              'ocr_binary': str(args.ocr_binary.resolve()),
              'embedding_cache': str((args.embedding_cache or output / 'embedding-cache').resolve()),
              'ocr_cache': str((args.ocr_cache or output / 'ocr-cache').resolve()),
              'bindings': {str(p): known_hashes.get(str(p)) or digest(p) for p in inputs},
              'code_sha256': {p.name: digest(p) for p in SCRIPTS.glob('*.py')}}
    if args.siglip_coreml:
        from siglip_coreml import bind_package
        package = args.siglip_coreml.resolve(strict=True)
        config['siglip_coreml'] = str(package)
        config['bindings'].update(bind_package(package))
    config['bindings'].update(headshot_bindings)
    if args.attribution_cache:
        config['attribution_cache'] = str(args.attribution_cache.resolve())
    if args.product_gallery:
        config.update(product_gallery=str(output / 'product-gallery.json'), product_threshold=args.product_threshold)
    if args.shared_gallery:
        config.update(shared_gallery=str(output / 'shared-gallery.json'),
                      shared_threshold=args.shared_threshold,
                      shared_z_threshold=args.shared_z_threshold)
    from stage2_sponsor_attribution import detect_low_power_mode
    low_power_mode = detect_low_power_mode()
    if low_power_mode is True:
        print(
            '[WARNING] macOS Low Power Mode is enabled; GPU/VLM inference will be ~2.6x slower. '
            'Disable Low Power Mode in System Settings -> Battery for full speed.',
            file=sys.stderr,
            flush=True,
        )
    config['runtime'] = {'macos': platform.mac_ver()[0], 'python': sys.version,
                         'low_power_mode': low_power_mode,
                         **{k: version(k) for k in ['torch', 'transformers', 'numpy', 'Pillow']}}
    config['settings'] = settings
    config['cache_state_before'] = {k: {'path': config[k], 'files': count}
                                    for k, count in _cache_counts(config).items()}
    write(output / 'evidence-config.json', config)
    stages = []
    environment = dict(os.environ, HF_HUB_OFFLINE='1', PYTORCH_ENABLE_MPS_FALLBACK='0')
    stage(output, stages, 'evidence', [sys.executable, str(Path(__file__).resolve()), '--evidence-worker', str(output)], environment, config['code_sha256'])
    rank_inputs = {k: str(output / filename) for k, filename in {
        'rankings': 'rankings.json', 'context': 'context.json', 'ocr': 'ocr-readings.json',
        'queries': 'queries.json', 'text_vectors': 'text-vectors.npz'}.items()}
    for key in ['ridge', 'logo_model']:
        rank_inputs[key] = str((args.profile.resolve().parent / profile[key]).resolve(strict=True))
    if args.product_gallery:
        rank_inputs['products'] = str(output / 'product-candidates.json')
    ranked = read(output / 'rankings.json')
    rank_inputs['logo_model'] = str(ranking_logo_model(rank_inputs['logo_model'], output, ranked, settings))
    bindings = {p: digest(p) for p in rank_inputs.values()}
    for row in ranked['images'] + ranked['references']:
        bindings[row['embedding_file']] = digest(row['embedding_file'])
    if args.product_gallery:
        for ref in read(output / 'product-candidates.json')['references']:
            bindings[ref['embedding_file']] = digest(ref['embedding_file'])
    rank_config = {'inputs': rank_inputs, 'bindings': bindings,
                   'ridge_selection': profile.get('ridge_selection', {}),
                   'code_sha256': config['code_sha256']}
    write(output / 'rank-config.json', rank_config)
    stage(output, stages, 'ranking', [sys.executable, str(SCRIPTS / 'rank_sponsor_candidates.py'),
                    '--config', str(output / 'rank-config.json'), '--output', str(output / 'ranking')],
                   environment, config['code_sha256'])
    stage(output, stages, 'queue', [sys.executable, str(SCRIPTS / 'select_context_review_queue.py'),
                    '--ranking', str(output / 'ranking/predictions.json'),
                    '--context', str(output / 'context.json'), '--context-sha256', digest(output / 'context.json'),
                    '--ocr', str(output / 'ocr-readings.json'), '--review-fraction', str(args.review_fraction),
                    '--output', str(output / 'review-queue.json')], environment, config['code_sha256'])
    baseline = read(output / 'review-queue.json')
    boundary = None
    if args.boundary_model:
        boundary_inputs = {
            'inputs': str(output / 'inputs.json'), 'queue': str(output / 'review-queue.json'),
            'ranking': str(output / 'ranking/predictions.json'), 'context': str(output / 'context.json'),
            'contract': str(SCRIPTS.parent / 'Sponsors/minicpm-boundary-contract.json')}
        boundary_config = dict(boundary_inputs,
            bindings={p: digest(p) for p in boundary_inputs.values()},
            model_path=str(args.boundary_model.resolve()),
            cache=str((args.boundary_cache or output / 'boundary-cache').resolve()))
        write(output / 'boundary-config.json', boundary_config)
        command = [sys.executable, str(SCRIPTS / 'run_vlm_boundary.py'),
                   '--config', str(output / 'boundary-config.json'), '--output', str(output / 'boundary')]
        if args.boundary_cache_only:
            command.append('--cache-only')
        stage(output, stages, 'boundary', command, environment, config['code_sha256'])
        boundary = read(output / 'boundary/decisions.json')
    queue = _final_queue(baseline, album_ids, boundary)
    write(output / 'final-review-queue.json', queue)
    names = read(output / 'ranking/predictions.json')['candidate_names']
    product_evidence = ({r['id']: r['candidates'] for r in read(output / 'product-candidates.json')['images']}
                        if args.product_gallery else {})
    manifest = {'status': 'human_review_required',
                'review': [dict(by_id[i], candidate_names=names[i]['names'],
                               context_name_hints=queue['candidate_name_hints'].get(i, []),
                               product_evidence=product_evidence.get(i, []))
                           for i in queue['review_order']],
                'deferred': [dict(by_id[i], product_evidence=product_evidence.get(i, [])) for i in queue['deferred_order']],
                'limits': queue['limits'] + ['Shared merchandise is unresolved; no confirmed sponsor folders']}
    write(output / 'review-manifest.json', manifest)
    stage2_summary = None
    if args.attribution_model:
        stage2_cmd = [
            sys.executable, str(SCRIPTS / 'stage2_sponsor_attribution.py'),
            '--stage1-dir', str(output),
            '--output', str(output / 'stage2-attribution'),
            '--model-path', str(args.attribution_model.resolve()),
            '--ocr-binary', str(args.ocr_binary.resolve()),
            '--shortlist-fraction', str(args.shortlist_fraction),
        ]
        if args.export_links:
            stage2_cmd += ['--export-links', str(args.export_links.resolve())]
        if args.attribution_cache_only:
            stage2_cmd.append('--cache-only')
        if args.prioritize_ready:
            stage2_cmd.append('--prioritize-ready')
            if args.ready_head_percent is not None:
                stage2_cmd += ['--ready-head-percent', str(args.ready_head_percent)]
        if args.recheck_deferred:
            stage2_cmd.append('--recheck-deferred')
        if args.sponsor_yield:
            stage2_cmd.append('--sponsor-yield')
        if args.extra_review_fraction:
            stage2_cmd += ['--extra-review-fraction', str(args.extra_review_fraction)]
        if args.max_unresolved_fraction is not None:
            stage2_cmd += ['--max-unresolved-fraction', str(args.max_unresolved_fraction)]
        if args.no_review_bursts:
            stage2_cmd.append('--no-review-bursts')
        if args.no_product_z_review:
            stage2_cmd.append('--no-product-z-review')
        if args.product_check:
            stage2_cmd.append('--product-check')
        if args.reference_recovery:
            stage2_cmd.append('--reference-recovery')
        if args.no_adaptive_stop:
            stage2_cmd.append('--no-adaptive-stop')
        elif args.adaptive_stop_confidence:
            stage2_cmd += ['--adaptive-stop-confidence', args.adaptive_stop_confidence]
        if args.auto_rescue_fraction > 0:
            stage2_cmd += ['--auto-rescue-fraction', str(args.auto_rescue_fraction)]
        if args.enable_vgr:
            stage2_cmd.append('--enable-vgr')
        if args.escalation_model:
            stage2_cmd += ['--escalation-model', str(args.escalation_model.resolve())]
            stage2_cmd += ['--escalation-budget-seconds', str(args.escalation_budget_seconds)]
        if args.enable_rep_face_rescue:
            stage2_cmd.append('--enable-rep-face-rescue')
        if args.rep_headshots:
            _check_hashes(headshot_bindings, 'Headshot input')
            stage2_cmd += ['--rep-headshots', str(headshot_path)]
        if args.named_only:
            stage2_cmd.append('--named-only')
        if args.fusion_mode:
            stage2_cmd += ['--fusion-mode', args.fusion_mode]
        if args.meta_model:
            stage2_cmd += ['--meta-model', str(args.meta_model.resolve())]
        if args.lora_adapter:
            stage2_cmd += ['--lora-adapter', str(args.lora_adapter.resolve()), '--lora-alpha', str(args.lora_alpha)]
        if args.enum_escape:
            stage2_cmd.append('--enum-escape')
        with _attribution_cache(args.attribution_cache) as cache_dir:
            if cache_dir is not None:
                stage2_cmd += ['--cache-dir', str(cache_dir)]
            stage(output, stages, 'stage2_attribution', stage2_cmd, environment, config['code_sha256'])
            stage2_summary = read(output / 'stage2-attribution/summary.json')
    _verify_run(config)
    elapsed = time.perf_counter() - start
    write(output / 'completion.json', {'seconds': elapsed,
          'minutes_per_1000': elapsed * 1000 / (60 * len(rows)),
          'image_backend': read(output / 'evidence-timing.json')['image_backend'],
          'photos': len(rows), 'review_photos': len(manifest['review']),
          'review_manifest_sha256': digest(output / 'review-manifest.json'),
          'context_preparation': 'User supplied; time not measured',
          'review_fraction': args.review_fraction,
          'shortlist_fraction': args.shortlist_fraction if args.attribution_model else None,
          'cache_state_before': config['cache_state_before'],
          'cache_files_after': _cache_counts(config),
          'ranking_sha256': digest(output / 'ranking/predictions.json'),
          'queue_sha256': digest(output / 'final-review-queue.json'),
          'baseline_queue_sha256': digest(output / 'review-queue.json'),
          'boundary': read(output / 'boundary/completion.json') if args.boundary_model else None,
          'attribution_cache': config.get('attribution_cache'),
          'stage2_attribution': stage2_summary})


def _validate_cli(parser, args):
    from review_recovery import validate_options
    try:
        validate_options(args.sponsor_yield, args.prioritize_ready, args.extra_review_fraction,
                         args.max_unresolved_fraction if args.max_unresolved_fraction is not None else 0.05)
    except ValueError as exc:
        parser.error(str(exc))
    if not 0 < args.review_fraction <= 1:
        parser.error('Review fraction must be in (0, 1]')
    if args.ready_head_percent is not None:
        if not args.prioritize_ready or not 0 <= args.ready_head_percent <= 100:
            parser.error('--ready-head-percent requires --prioritize-ready and a value from 0 to 100')
    if not 0 < args.shortlist_fraction <= 1:
        parser.error('Shortlist fraction must be in (0, 1]')
    if not -1 <= args.product_threshold <= 1:
        parser.error('Product threshold must be a finite cosine value in [-1, 1]')
    if not -1 <= args.shared_threshold <= 1:
        parser.error('Shared threshold must be a finite cosine value in [-1, 1]')
    if not math.isfinite(args.shared_z_threshold) or args.shared_z_threshold <= 0:
        parser.error('Shared z-threshold must be finite and positive')
    if not math.isfinite(args.auto_rescue_fraction) or args.auto_rescue_fraction < 0:
        parser.error('--auto-rescue-fraction must be finite and non-negative')
    if (args.boundary_cache_only or args.boundary_cache) and not args.boundary_model:
        parser.error('Boundary cache options require --boundary-model')
    if args.boundary_cache_only and not args.boundary_cache:
        parser.error('--boundary-cache-only requires --boundary-cache')
    if (
        args.attribution_cache_only
        or args.attribution_cache
        or args.no_adaptive_stop
        or args.prioritize_ready
        or args.recheck_deferred
        or args.max_unresolved_fraction is not None
        or args.extra_review_fraction
        or args.no_review_bursts
        or args.no_product_z_review
        or args.product_check
        or args.reference_recovery
        or args.adaptive_stop_confidence
        or args.export_links
        or args.enable_vgr
        or args.escalation_model
        or args.enable_rep_face_rescue
        or args.rep_headshots
        or args.named_only
        or args.meta_model
        or args.lora_adapter
        or args.enum_escape
    ) and not args.attribution_model:
        parser.error('Stage 2 attribution options require --attribution-model')
    if args.attribution_cache_only and not args.attribution_cache:
        parser.error('--attribution-cache-only requires --attribution-cache')


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--evidence-worker':
        output = Path(sys.argv[2])
        evidence(read(output / 'evidence-config.json'), output)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('album', type=Path)
    for name in ['gallery', 'context', 'profile', 'ocr-binary', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--embedding-cache', type=Path)
    encoder = parser.add_mutually_exclusive_group()
    encoder.add_argument('--siglip-coreml', type=Path, metavar='PACKAGE',
                         help='Override the default Results/models/siglip2-b1.mlpackage export')
    encoder.add_argument('--siglip-mps', action='store_true',
                         help='Force MPS for image retrieval instead of trying Core ML first')
    parser.add_argument('--tile-scales', choices=TILE_SCALES, default='0.25', metavar='SCALES',
                        help='SigLIP2 tiles plus the full image: 0.25 (default) or 0.5,0.25')
    parser.add_argument('--ocr-cache', type=Path)
    parser.add_argument('--full-ocr-rotations', action='store_true',
                        help='Always run all four OCR rotations (default: upright first with fallback)')
    parser.add_argument('--product-gallery', type=Path, help='Optional event-scoped public product references')
    parser.add_argument('--product-threshold', type=float, default=.70)
    parser.add_argument('--shared-gallery', type=Path, help='Optional event-scoped shared multi-sponsor merchandise references (shirt back, tote, lanyard, sponsor wall)')
    parser.add_argument('--shared-threshold', type=float, default=.68)
    parser.add_argument('--shared-z-threshold', type=float, default=2.2)
    parser.add_argument('--review-fraction', type=float, default=DEFAULT_REVIEW_FRACTION)
    parser.add_argument('--boundary-model', type=Path, help='Optional local MiniCPM revision directory')
    parser.add_argument('--boundary-cache', type=Path)
    parser.add_argument('--boundary-cache-only', action='store_true')
    parser.add_argument('--attribution-model', type=Path, help='Optional local Qwen3.5 VLM directory for Stage 2 auto-attribution')
    parser.add_argument('--shortlist-fraction', type=float, default=DEFAULT_SHORTLIST_FRACTION,
                        help='First-pass ceiling for Stage 2 (default %(default)s, subject to yield-based stopping)')
    parser.add_argument('--prioritize-ready', action='store_true',
                        help='Defer weak candidates after the guaranteed portion of the shortlist')
    parser.add_argument('--ready-head-percent', type=int, metavar='PERCENT',
                        help='With --prioritize-ready, keep this percentage of the album before filtering (0–100, default 25)')
    parser.add_argument('--recheck-deferred', action='store_true',
                        help='Reinspect skipped shortlist photos using product outliers and, with explicit rep-face rescue, repeat appearances (up to 1.5%% of album)')
    stopping = parser.add_mutually_exclusive_group()
    stopping.add_argument('--no-adaptive-stop', action='store_true',
                          help='Process the entire requested shortlist without the yield-based exit')
    stopping.add_argument('--adaptive-stop-confidence', choices=('high', 'any'),
                          help='Which sponsor hits count toward yield (default high)')
    parser.add_argument('--auto-rescue-fraction', type=float, default=DEFAULT_AUTO_RESCUE,
                        help='Stage 2.5 in-album exemplar rescue fraction (0 disables)')
    parser.add_argument('--enable-vgr', action='store_true', help='Enable Pass 2B Logo-VGR side-by-side visual reference verification')
    parser.add_argument('--escalation-model', type=Path, help='Optional larger local VLM (e.g. Qwen3.5-9B) for time-bounded review verification & selective escalation')
    parser.add_argument('--escalation-budget-seconds', type=float, default=3300.0, help='Escalation/verifier time budget per 1,000 photos (seconds)')
    parser.add_argument('--enable-rep-face-rescue', action='store_true', help='Enable scoped representative face matching to recover workshop/booth shots into needs_review')
    parser.add_argument('--rep-headshots', type=Path, default=None, help='Optional rep-headshots.json seeding sponsor rep/speaker faces (face-only matches stay in needs_review)')
    parser.add_argument('--named-only', action='store_true', help='Omit Every sponsor shared-merchandise outputs and optimize strictly for named sponsors')
    parser.add_argument('--fusion-mode', choices=['meta', 'rules'], default='meta', help='Stage 3 late-fusion decision engine (default: meta)')
    parser.add_argument('--meta-model', type=Path, help='Optional JSON file overriding Stage 3 meta-classifier weights & thresholds')
    parser.add_argument('--lora-adapter', type=Path, help='Optional top-layer LoRA adapter (.safetensors with companion .json) for Stage 2 Pass 2A 4B')
    parser.add_argument('--lora-alpha', type=float, default=0.5, help='WiSE-FT LoRA scaling factor (default: 0.5)')
    parser.add_argument('--enum-escape', action='store_true', help='Constrain Stage 2 sponsor names to Event Context sponsors + OTHER_NON_SPONSOR escape token')
    parser.add_argument('--attribution-cache', type=Path, help='Optional exact-key cache dir for Stage 2 auto-attribution')
    parser.add_argument('--attribution-cache-only', action='store_true')
    parser.add_argument('--export-links', type=Path, help='Optional new directory for APFS clone/symlink sponsor folders (no extra disk blocks)')
    parser.add_argument('--no-product-z-review', action='store_true',
                        help='Disable Stage 3 Review-only product z-score routing and also_check suggestions')
    from review_recovery import add_options
    add_options(parser)
    parser.set_defaults(max_unresolved_fraction=None)
    args = parser.parse_args()
    _validate_cli(parser, args)
    if not args.siglip_mps and args.siglip_coreml is None:
        if DEFAULT_SIGLIP_COREML.exists():
            args.siglip_coreml = DEFAULT_SIGLIP_COREML
        else:
            print(f'[WARNING] Missing {DEFAULT_SIGLIP_COREML}. Using MPS for image retrieval.',
                  file=sys.stderr, flush=True)
    existed = args.output.exists()
    try:
        pipeline(args)
    except BaseException as error:
        if not existed and args.output.is_dir():
            write(args.output / 'failure.json', {'error': repr(error)})
        raise


if __name__ == '__main__':
    main()
