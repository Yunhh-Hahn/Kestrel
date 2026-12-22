"""Run the local candidate pipeline from an album, public logos and event context.

Outputs uncertain review manifests, not confirmed company assignments. Original
photos are never copied. Model assets must already be installed locally.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import time

from rank_sponsor_candidates import digest, read, write
from fast_reference_sort import inputs_from

SCRIPTS = Path(__file__).resolve().parent


def verify_code(hashes):
    for name, expected in hashes.items():
        if digest(SCRIPTS / name) != expected:
            raise ValueError(f'Code changed: {name}')


def stage(output, stages, name, command, environment, hashes):
    verify_code(hashes)
    tick = time.perf_counter()
    row = {'stage': name, 'status': 'running'}
    stages.append(row)
    with (output / f'{name}.log').open('x') as log:
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        row['pid'] = process.pid
        (output / 'stages.json').write_text(json.dumps(stages, indent=2))
        try:
            code = process.wait(timeout=8*3600 if name == 'boundary' else None)
            row['returncode'] = code
            if code:
                raise subprocess.CalledProcessError(code, command)
            row['status'] = 'complete'
        except BaseException:
            row['status'] = 'failed_or_interrupted'
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
        finally:
            row['seconds'] = time.perf_counter() - tick
            (output / 'stages.json').write_text(json.dumps(stages, indent=2))


def evidence(config, output):
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from prepare_reference_logos import prepare
    from reference_retrieval import Encoder, retrieve, MODEL, REVISION, save_json
    from ocr_reference_candidates import run_ocr
    from text_backup import encode as encode_text_queries
    from text_backup_features import queries

    for name, expected in config['code_sha256'].items():
        if digest(SCRIPTS / name) != expected:
            raise ValueError(f'Evidence code changed: {name}')
    inputs_manifest = read(output / 'inputs.json')
    photo_paths = {r['file'] for r in inputs_manifest['images']}
    for path, expected in config['bindings'].items():
        if path in photo_paths:
            continue
        if digest(path) != expected:
            raise ValueError(f'Evidence input changed: {path}')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    start = time.perf_counter()

    def _run_ocr_timed():
        tick = time.perf_counter()
        readings = run_ocr(inputs_manifest, cache=Path(config['ocr_cache']),
                           binary=Path(config['ocr_binary']), max_edge=2400,
                           candidate_count=1, language_correction=False,
                           verify_source_hashes=False)
        return readings, time.perf_counter() - tick

    with ThreadPoolExecutor(max_workers=1) as ocr_pool:
        ocr_fut = ocr_pool.submit(_run_ocr_timed)
        prepare(config['gallery'], output / 'prepared-logos')
        encoder = Encoder(device='mps', batch_size=64)
        ranked = retrieve(output / 'prepared-logos/gallery.json', output / 'inputs.json',
                          output / 'rankings.json', Path(config['embedding_cache']), encoder,
                          scales=(.5, .25), overlap=.25, verify_hashes=False)
        ranked['runtime'] = encoder.cache_signature
        save_json(output / 'rankings.json', ranked)
        if config.get('product_gallery'):
            from product_reference_candidates import propose
            products = propose(ranked, read(config['product_gallery'])['references'], encoder,
                               Path(config['embedding_cache']), digest(output / 'context.json'),
                               config['product_threshold'])
            write(output / 'product-candidates.json', products)
        if config.get('shared_gallery'):
            from shared_reference_candidates import propose as propose_shared
            shared = propose_shared(ranked, read(config['shared_gallery'])['references'], encoder,
                                    Path(config['embedding_cache']), digest(output / 'context.json'),
                                    threshold=config['shared_threshold'],
                                    z_threshold=config['shared_z_threshold'])
            write(output / 'shared-candidates.json', shared)
        del encoder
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
          'image_encoding_seconds': encoding_seconds, 'ocr_seconds': ocr_seconds,
          'overlap_wall_seconds': overlap_wall_seconds, 'text': text_timing})


def pipeline(args):
    start = time.perf_counter()
    output = args.output.resolve()
    rows, _ = inputs_from(args.album, output)
    profile = read(args.profile)
    from reference_retrieval import MODEL, REVISION, PREPROCESS
    expected = {'model': MODEL, 'revision': REVISION, 'preprocess': PREPROCESS,
                'scales': [.5, .25], 'overlap': .25, 'ocr_max_edge': 2400,
                'ocr_candidate_count': 1, 'ocr_language_correction': False}
    if profile['evidence_contract'] != expected:
        raise ValueError('Profile evidence settings differ from this pipeline')
    # Refuse reference-source originals before any model inference.
    gallery_path = args.gallery.resolve()
    gallery = read(gallery_path)
    references = []
    for source in gallery['references']:
        row = dict(source)
        row['file'] = str((gallery_path.parent / row['file']).resolve(strict=True))
        actual = digest(row['file'])
        if row.get('sha256', actual) != actual:
            raise ValueError('Reference hash differs from declared original')
        row['sha256'] = actual
        references.append(row)
    excluded = {r.get(k) for r in references for k in ['sha256', 'source_id', 'source_sha256']} - {None}
    if excluded & {r['id'] for r in rows}:
        raise ValueError('Album contains reference-source originals')
    output.mkdir(exist_ok=False)
    write(output / 'inputs.json', {'images': rows})
    write(output / 'context.json', read(args.context))
    write(output / 'gallery.json', {'references': references})
    product_inputs = []
    if args.product_gallery:
        from fast_reference_sort import canonicalizer
        canonical = canonicalizer(read(args.context))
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
            if {row.get(k) for k in ['sha256', 'source_id', 'source_sha256']} & {r['id'] for r in rows}:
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
            if {row.get(k) for k in ['sha256', 'source_id', 'source_sha256']} & {r['id'] for r in rows}:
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
    config['settings'] = expected
    config['cache_state_before'] = {k: {'path': config[k], 'files': sum(f.is_file() for f in Path(config[k]).rglob('*'))} for k in ['embedding_cache', 'ocr_cache']}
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
    bindings = {p: digest(p) for p in rank_inputs.values()}
    ranked = read(output / 'rankings.json')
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
    queue = read(output / 'review-queue.json')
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
        queue = dict(queue, review_order=boundary['review_order'], deferred_order=boundary['deferred_order'],
                     limits=queue['limits'] + boundary['limits'])
    write(output / 'final-review-queue.json', queue)
    by_id = {r['id']: r for r in rows}
    selected_ids = queue['review_order'] + queue['deferred_order']
    if len(selected_ids) != len(rows) or set(selected_ids) != set(by_id):
        raise ValueError('Queue does not partition the original album')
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
            '--shortlist-fraction', str(args.shortlist_fraction),
            '--skip-photo-hash-verify',
        ]
        if args.attribution_cache:
            stage2_cmd += ['--cache-dir', str(args.attribution_cache.resolve())]
        if args.export_links:
            stage2_cmd += ['--export-links', str(args.export_links.resolve())]
        if args.attribution_cache_only:
            stage2_cmd.append('--cache-only')
        if args.auto_rescue_fraction > 0:
            stage2_cmd += ['--auto-rescue-fraction', str(args.auto_rescue_fraction)]
        if args.enable_vgr:
            stage2_cmd.append('--enable-vgr')
        if args.escalation_model:
            stage2_cmd += ['--escalation-model', str(args.escalation_model.resolve())]
            stage2_cmd += ['--escalation-budget-seconds', str(args.escalation_budget_seconds)]
        if args.enable_rep_face_rescue:
            stage2_cmd.append('--enable-rep-face-rescue')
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
        stage(output, stages, 'stage2_attribution', stage2_cmd, environment, config['code_sha256'])
        stage2_summary = read(output / 'stage2-attribution/summary.json')
    verify_code(config['code_sha256'])
    binding_items = list(config['bindings'].items())
    if len(binding_items) > 8:
        with ThreadPoolExecutor(max_workers=8) as pool:
            actual_hashes = list(pool.map(lambda item: digest(item[0]), binding_items))
        for (path, expected_hash), actual_hash in zip(binding_items, actual_hashes):
            if actual_hash != expected_hash:
                raise ValueError(f'Input changed during run: {path}')
    else:
        for path, expected_hash in binding_items:
            if digest(path) != expected_hash:
                raise ValueError(f'Input changed during run: {path}')
    write(output / 'completion.json', {'seconds': time.perf_counter() - start,
          'photos': len(rows), 'review_photos': len(manifest['review']),
          'review_manifest_sha256': digest(output / 'review-manifest.json'),
          'context_preparation': 'User supplied; time not measured',
          'review_fraction': args.review_fraction,
          'shortlist_fraction': args.shortlist_fraction if args.attribution_model else None,
          'cache_state_before': config['cache_state_before'],
          'cache_files_after': {k: sum(f.is_file() for f in Path(config[k]).rglob('*')) for k in ['embedding_cache', 'ocr_cache']},
          'ranking_sha256': digest(output / 'ranking/predictions.json'),
          'queue_sha256': digest(output / 'final-review-queue.json'),
          'baseline_queue_sha256': digest(output / 'review-queue.json'),
          'boundary': read(output / 'boundary/completion.json') if args.boundary_model else None,
          'stage2_attribution': stage2_summary})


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
    parser.add_argument('--ocr-cache', type=Path)
    parser.add_argument('--product-gallery', type=Path, help='Optional event-scoped public product references')
    parser.add_argument('--product-threshold', type=float, default=.70)
    parser.add_argument('--shared-gallery', type=Path, help='Optional event-scoped shared multi-sponsor merchandise references (shirt back, tote, lanyard, sponsor wall)')
    parser.add_argument('--shared-threshold', type=float, default=.68)
    parser.add_argument('--shared-z-threshold', type=float, default=2.2)
    parser.add_argument('--review-fraction', type=float, default=.35)
    parser.add_argument('--boundary-model', type=Path, help='Optional local MiniCPM revision directory')
    parser.add_argument('--boundary-cache', type=Path)
    parser.add_argument('--boundary-cache-only', action='store_true')
    parser.add_argument('--attribution-model', type=Path, help='Optional local Qwen3.5 VLM directory for Stage 2 auto-attribution')
    parser.add_argument('--shortlist-fraction', type=float, default=.52, help='Stage 1 shortlist fraction passed to Stage 2 auto-attribution')
    parser.add_argument('--auto-rescue-fraction', type=float, default=.03, help='Stage 2.5 in-album exemplar rescue fraction (0 disables)')
    parser.add_argument('--enable-vgr', action='store_true', help='Enable Pass 2B Logo-VGR side-by-side visual reference verification')
    parser.add_argument('--escalation-model', type=Path, help='Optional larger local VLM (e.g. Qwen3.5-9B) for time-bounded review verification & selective escalation')
    parser.add_argument('--escalation-budget-seconds', type=float, default=3300.0, help='Escalation/verifier time budget per 1,000 photos (seconds)')
    parser.add_argument('--enable-rep-face-rescue', action='store_true', help='Enable scoped representative face matching to recover workshop/booth shots into needs_review')
    parser.add_argument('--named-only', action='store_true', help='Omit Every sponsor shared-merchandise outputs and optimize strictly for named sponsors')
    parser.add_argument('--fusion-mode', choices=['meta', 'rules'], default='meta', help='Stage 3 late-fusion decision engine (default: meta)')
    parser.add_argument('--meta-model', type=Path, help='Optional JSON file overriding Stage 3 meta-classifier weights & thresholds')
    parser.add_argument('--lora-adapter', type=Path, help='Optional top-layer LoRA adapter (.safetensors with companion .json) for Stage 2 Pass 2A 4B')
    parser.add_argument('--lora-alpha', type=float, default=0.5, help='WiSE-FT LoRA scaling factor (default: 0.5)')
    parser.add_argument('--enum-escape', action='store_true', help='Constrain Stage 2 sponsor names to Event Context sponsors + OTHER_NON_SPONSOR escape token')
    parser.add_argument('--attribution-cache', type=Path, help='Optional exact-key cache dir for Stage 2 auto-attribution')
    parser.add_argument('--attribution-cache-only', action='store_true')
    parser.add_argument('--export-links', type=Path, help='Optional new directory for APFS clone/symlink sponsor folders (no extra disk blocks)')
    args = parser.parse_args()
    if not 0 < args.review_fraction <= 1:
        parser.error('Review fraction must be in (0, 1]')
    if not 0 < args.shortlist_fraction <= 1:
        parser.error('Shortlist fraction must be in (0, 1]')
    if not -1 <= args.product_threshold <= 1:
        parser.error('Product threshold must be a finite cosine value in [-1, 1]')
    if not -1 <= args.shared_threshold <= 1:
        parser.error('Shared threshold must be a finite cosine value in [-1, 1]')
    if args.shared_z_threshold < 0:
        parser.error('Shared z-threshold must be non-negative')
    if (args.boundary_cache_only or args.boundary_cache) and not args.boundary_model:
        parser.error('Boundary cache options require --boundary-model')
    if args.boundary_cache_only and not args.boundary_cache:
        parser.error('--boundary-cache-only requires --boundary-cache')
    if (
        args.attribution_cache_only
        or args.attribution_cache
        or args.export_links
        or args.enable_vgr
        or args.escalation_model
        or args.enable_rep_face_rescue
        or args.named_only
        or args.meta_model
        or args.lora_adapter
        or args.enum_escape
    ) and not args.attribution_model:
        parser.error('Stage 2 attribution options require --attribution-model')
    if args.attribution_cache_only and not args.attribution_cache:
        parser.error('--attribution-cache-only requires --attribution-cache')
    existed = args.output.exists()
    try:
        pipeline(args)
    except BaseException as error:
        if not existed and args.output.is_dir():
            write(args.output / 'failure.json', {'error': repr(error)})
        raise


if __name__ == '__main__':
    main()
