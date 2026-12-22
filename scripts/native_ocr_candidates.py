"""Optional native scene OCR evidence. No roles, exports or learned references."""
import copy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import ocr_reference_candidates as ocr
from export_reference_candidates import destinations
from image_decode import open_rgb, decoder_identity
from ocr_tier_routing import add_backup, backup_summary

POLICY = 'native-scene-fifths4-max2400-independent-view-consensus-v1'
PNG_COMPRESSION = 0
HERE = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def save(path, value):
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    path = Path(path); temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(payload); temporary.replace(path)


def save_checkpoint(path, value):
    save(path, value); save(str(path)+'.sha256', dict(sha256=sha(path)))


def load_checkpoint(path, signature):
    if sha(path) != json.loads(Path(str(path)+'.sha256').read_text())['sha256']:
        raise ValueError('Native checkpoint content changed.')
    value = json.loads(Path(path).read_text())
    if value['binding_sha256'] != signature: raise ValueError('Native checkpoint binding differs.')
    return value


def verify_saved(output):
    output = Path(output); seal = json.loads((output/'seal.json').read_text())
    if seal['status'] != 'COMPLETE_NATIVE_OCR_EVIDENCE': raise ValueError('Incomplete native evidence.')
    for name, expected in seal['artifacts'].items():
        if Path(name).name != name or sha(output/name) != expected: raise ValueError('Saved native evidence changed.')
    return json.loads((output/'raw-and-mapping.json').read_text())


def tile_boxes(width, height):
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError('Positive oriented dimensions required.')
    return [[x*width//5, y*height//5, min(width, ((x+3)*width+4)//5), min(height, ((y+3)*height+4)//5)]
            for y in (0, 2) for x in (0, 2)]


def map_bbox(local, pixel_box, dimensions):
    if (not isinstance(local, list) or len(local) != 4 or
        any(type(v) not in (int, float) or not math.isfinite(v) for v in local)):
        return None
    x0, y0, x1, y1 = local
    if not 0 <= x0 < x1 <= 1 or not 0 <= y0 < y1 <= 1:
        return None
    left, top, right, bottom = pixel_box
    width, height = dimensions
    return [(left+x0*(right-left))/width, (top+y0*(bottom-top))/height,
            (left+x1*(right-left))/width, (top+y1*(bottom-top))/height]


def map_views(photo, views, context, prior_every=False):
    """Map raw readings only. Per-view consensus precedes photo-owner union."""
    mapped = []
    for view in views:
        proposal = ocr.proposals(view['raw_ocr']['images'][0], context)
        for candidate in proposal['candidates']:
            for source in candidate.get('sources', []):
                local = source.get('bbox_xyxy')
                source.update(bbox_xyxy_local=copy.deepcopy(local),
                    bbox_xyxy_in_original=map_bbox(local, view['pixel_box'], photo['oriented_dimensions']),
                    view_id=view['id'], original_photo_sha256=photo.get('photo_sha256', photo['id']), pixel_box=view['pixel_box'])
                source['edge_touch_diagnostic'] = bool(local is not None and any(v <= 1e-6 for v in local[:2]) or local is not None and any(v >= 1-1e-6 for v in local[2:]))
                source['geometry_unresolved'] = source['bbox_xyxy_in_original'] is None
        mapped.append(dict(view, mapped_proposal=proposal))

    def arm(selected):
        yes = set(); names = set(); hosts = []
        for view in selected:
            for candidate in view['mapped_proposal']['candidates']:
                names.add(candidate['name'])
                if candidate.get('tier', 'possible_yes') == 'possible_yes':
                    yes.add(candidate['name'])
            for rotation in view['raw_ocr']['images'][0]['rotations']:
                for index, line in enumerate(rotation['text']):
                    for host in context.get('host_names', []):
                        if ocr.complete_project_alias(line['text'], host):
                            hosts.append(dict(host=host, view_id=view['id'], rotation=rotation['rotation_clockwise'], line=index))
        return dict(yes_names=sorted(yes), all_tier_names=sorted(names), queued=prior_every or bool(yes),
            uncertain_company_hints=[] if prior_every else sorted(names), host_mentions=hosts,
            multibrand=len(names) >= 2, role_uncertain=bool(names or hosts), prior_every_preserved=prior_every,
            automatic_routes=[], export_enabled=False, memory_updates=0)
    return dict(id=photo['id'], file=photo['file'], prior_every=prior_every,
                arms=dict(full2400=arm([v for v in mapped if v['id'] == 'full2400']), full_plus_tiles=arm(mapped)),
                mapped_views=mapped)


def map_contexts(photos, contexts, prior_every_by_context=None):
    """Reuse identical raw photos under any explicitly supplied contexts."""
    prior_every_by_context = prior_every_by_context or {}
    return dict(status='complete', contexts={key: dict(photos=[map_views(p, p['views'], context,
        p['id'] in prior_every_by_context.get(key, set())) for p in photos]) for key, context in contexts.items()},
        export_enabled=False, memory_updates=0)


def configuration(binary=None):
    binary = Path(binary) if binary else HERE/'ocr'
    return dict(policy=POLICY, settings=ocr.ocr_settings(2400, False, None), candidate_count=1,
        png_compress_level=PNG_COMPRESSION,
        recognizer=dict(path=str(binary.resolve()), sha256=sha(binary)),
        runtime=dict(python=sys.version, Pillow=importlib.metadata.version('Pillow'), platform=platform.platform(),
                     OS_build=subprocess.check_output(['/usr/bin/sw_vers', '-buildVersion'], text=True).strip()),
        sources={name: sha(HERE/name) for name in ('native_ocr_candidates.py', 'ocr_reference_candidates.py',
                  'ocr_url_evidence.py', 'ocr_tier_routing.py', 'image_decode.py', 'ocr.swift')})


def merge_photo(row, prediction, provenance):
    """Keep independent OCR uncertain, including conflicts with older machine NO."""
    arm = prediction['arms']['full_plus_tiles']
    evidence = {name: [] for name in arm['all_tier_names']}
    for view in prediction['mapped_views']:
        for candidate in view['mapped_proposal']['candidates']:
            evidence[candidate['name']].append(dict(kind='native_ocr_proposal', proposal=copy.deepcopy(candidate),
                view_id=view['id'], native_binding_sha256=provenance))
    conflicts = []
    parsed = row['final']
    # Prior shared routes stay intact; printed brand names are raw metadata only.
    if parsed.get('shared_event_branding') is not True:
        for name in arm['all_tier_names']:
            if name not in arm['yes_names']:
                for source in evidence[name]: add_backup(parsed, name, source)
                continue
            if any(c.get('name') == name and c.get('match') == 'NO' for c in parsed.get('discoveries', [])): conflicts.append(name)
            existing = next((c for c in parsed['candidates'] if c.get('name') == name), None)
            if existing is not None and existing.get('match') == 'NO':
                conflicts.append(name)
                prior = copy.deepcopy(existing)
                existing.setdefault('sources', []).append(dict(kind='prior_machine_decision_conflict', decision=prior))
                existing.setdefault('sources', []).extend(copy.deepcopy(evidence[name]))
                existing['match'] = 'UNCERTAIN'
            elif existing is None:
                parsed['candidates'].append(dict(name=name, match='UNCERTAIN', sources=copy.deepcopy(evidence[name])))
            else:
                existing.setdefault('sources', []).extend(copy.deepcopy(evidence[name]))
        parsed['candidates'].sort(key=lambda c: c['name'])
    row['native_ocr_evidence'] = dict(prediction=prediction, prior_NO_conflicts=sorted(set(conflicts)),
        role_uncertain=arm['role_uncertain'], host_mentions=arm['host_mentions'], multibrand=arm['multibrand'])
    row['review_destinations'] = destinations(row['final'])
    row['status'] = 'candidate_review' if row['review_destinations'] else 'unassigned'
    row['requires_manual_shared_check'] = bool(row['review_destinations'])



def load_bound_import(receipt_path, config):
    """Read old raw views only through an explicit approved source-equivalence receipt."""
    receipt = json.loads(Path(receipt_path).read_text())
    def bound(key):
        item = receipt[key]
        if sha(item['path']) != item['sha256']: raise ValueError('Native import artifact changed: '+key)
        return json.loads(Path(item['path']).read_text())
    if receipt.get('schema') != 'surge-native-ocr-import-v1': raise ValueError('Explicit native import receipt required.')
    protocol = bound('protocol'); seal = bound('seal'); raw = bound('raw'); equivalence = bound('equivalence')
    if (equivalence.get('status') != 'APPROVED' or equivalence.get('producer_protocol_sha256') != receipt['protocol']['sha256']
        or equivalence.get('consumer_configuration_sha256') != identity(config) or equivalence.get('policy') != POLICY):
        raise ValueError('Approved exact producer/consumer policy equivalence required.')
    for path, expected in protocol['source_sha256'].items():
        snapshot = receipt.get('historical_sources', {}).get(path)
        candidate = Path(path) if Path(path).exists() and sha(path) == expected else Path(snapshot['path']) if snapshot else None
        if candidate is None or sha(candidate) != expected or snapshot and snapshot['sha256'] != expected:
            raise ValueError('Exact historical producer source unavailable.')
    if (protocol['runtime'] != config['runtime'] or protocol['settings'] != config['settings']
        or protocol['candidate_count'] != 1 or protocol['recognizer'] != config['recognizer']):
        raise ValueError('Historical native OCR runtime/settings do not match.')
    if (not seal['status'].startswith('ALL') or not seal['status'].endswith('SEALED_BEFORE_PRIVATE_SCORER')
        or equivalence.get('producer_seal_sha256') != receipt['seal']['sha256']
        or seal['protocol_sha256'] != receipt['protocol']['sha256']):
        raise ValueError('Complete class-free producer seal required.')
    if seal['artifacts'].get(Path(receipt['raw']['path']).name) != receipt['raw']['sha256']:
        raise ValueError('Raw import is not in producer seal.')
    for name, expected in seal['artifacts'].items():
        if Path(name).name != name or sha(Path(receipt['seal']['path']).parent/name) != expected:
            raise ValueError('Producer sealed artifact differs.')
    ids = [p['id'] for p in protocol['photos']]
    if (raw.get('status') != 'complete' or raw.get('private_scorer_read') is not False
        or raw['protocol_sha256'] != receipt['protocol']['sha256'] or [p['id'] for p in raw['photos']] != ids
        or len(set(ids)) != len(ids) or seal['photos'] != len(ids) or seal['logical_views'] != 5*len(ids)):
        raise ValueError('Complete original native import ledger required.')
    result = {}
    for expected, photo in zip(protocol['photos'], raw['photos']):
        if any(photo[k] != expected[k] for k in ('id', 'file', 'photo_sha256', 'oriented_dimensions')):
            raise ValueError('Native imported original metadata differs.')
        if [v['id'] for v in photo['views']] != ['full2400','tile0','tile1','tile2','tile3']:
            raise ValueError('All historical views required.')
        for index, view in enumerate(photo['views']):
            box = [0,0,*photo['oriented_dimensions']] if index == 0 else tile_boxes(*photo['oriented_dimensions'])[index-1]
            source = photo['id'] if index == 0 else view['derived_png_sha256']
            image = view['raw_ocr']['images'][0]
            if len(view['raw_ocr']['images']) != 1: raise ValueError('One native OCR view required.')
            if (view['status'] != 'complete' or view.get('photo_sha256') != photo['id'] or view.get('protocol_sha256') != receipt['protocol']['sha256'] or view['pixel_box'] != box or image['source_sha256'] != source
                or image['original_exif_oriented_size'] != [box[2]-box[0],box[3]-box[1]]
                or view['raw_ocr']['executable_sha256'] != config['recognizer']['sha256']):
                raise ValueError('Imported native view byte identity/geometry differs.')
            ocr.validate_ocr_settings(view['raw_ocr'], 2400, candidate_count=1, language_correction=False, custom_words=None)
            ocr.validate_readings(image['rotations'], 1)
        result[photo['id']] = copy.deepcopy(photo)
    return result


def run_stage(report, context, output, config=None, cache=None, import_receipts=()):
    """Recognize four native tiles only for the final cheap-stage unqueued set."""
    started = time.perf_counter(); output = Path(output); output.mkdir(parents=True, exist_ok=True)
    current_config = configuration((config or {}).get('recognizer', {}).get('path'))
    if config is not None and config != current_config: raise ValueError('Native runtime/source identity changed.')
    config = current_config
    selected = sorted((r for r in report['images'] if not r.get('review_destinations') and not destinations(r['final']) and r.get('reviewed') is False), key=lambda r: r['id'])
    imported_photos = {}; imports = []
    for path in import_receipts:
        imported = load_bound_import(path, config); imports.append(dict(path=str(Path(path).resolve()), sha256=sha(path)))
        for key, photo in imported.items():
            if key in imported_photos and imported_photos[key] != photo: raise ValueError('Conflicting native imports.')
            imported_photos[key] = photo
    binding = dict(configuration=config, context_sha256=identity(context), imports=imports, inputs=[dict(id=r['id'], file=r['file'], decoder=decoder_identity(r['file'])) for r in selected])
    signature = identity(binding); bound = output/'binding.json'
    if bound.exists() and json.loads(bound.read_text()) != binding:
        raise ValueError('Native OCR source/context/selection changed; use a new output.')
    save(bound, binding)
    raw_config = dict(config); raw_config.pop('context_sha256', None)
    cache = (Path(cache) if cache else output/'ocr-cache')/identity(raw_config)
    if (output/'seal.json').exists():
        saved = verify_saved(output)
        for row in selected:
            photo = next(p for p in saved['photos'] if p['id'] == row['id'])
            if sha(row['file']) != row['id']: raise ValueError('Native original changed.')
            merge_photo(row, map_views(photo, photo['views'], context), signature)
        update_summary(report)
        return dict(binding_sha256=signature, artifact_reused=True, saved_counts=saved['counts'], current_helper_calls=0, current_subprocesses=0, wall_seconds=time.perf_counter()-started)
    counts = dict(logical_native_views=4*len(selected), logical_full_views=0, helper_calls=0, helper_cache_hits=0,
                  checkpoint_reuses=0, imported_views=0, subprocesses=0, completed_subprocesses=0, failed_subprocesses=0, Vision_successful_requests=0, Vision_request_upper_bound=0)
    photos = []; per_photo = {}; errors = []
    try:
        for row in selected:
            tick = time.perf_counter()
            if sha(row['file']) != row['id']: raise ValueError('Native original SHA changed.')
            checkpoint = output/(row['id']+'.json')
            if checkpoint.exists():
                photo = load_checkpoint(checkpoint, signature)
                counts['checkpoint_reuses'] += 4
            elif row['id'] in imported_photos:
                photo = copy.deepcopy(imported_photos[row['id']]); photo['views'] = [v for v in photo['views'] if v['id'] != 'full2400']
                if photo['file'] != row['file'] or len(photo['views']) != 4: raise ValueError('Imported native original/views differ.')
                counts['imported_views'] += 4; photo['binding_sha256'] = signature; save_checkpoint(checkpoint, photo)
            else:
                photo = dict(id=row['id'], file=row['file'], photo_sha256=row['id'], views=[], binding_sha256=signature)
                with open_rgb(row['file']) as original:
                    photo['oriented_dimensions'] = list(original.size)
                    for index, box in enumerate(tile_boxes(*original.size)):
                        attempt = output/(row['id']+'-tile'+str(index)+'-attempt.json')
                        view_checkpoint = output/(row['id']+'-tile'+str(index)+'.json')
                        if view_checkpoint.exists():
                            view = load_checkpoint(view_checkpoint, signature)
                            photo['views'].append(view); counts['checkpoint_reuses'] += 1; continue
                        if attempt.exists(): raise ValueError('Unfinished OCR attempt requires explicit resolution, never an implicit retry.')
                        prep = time.perf_counter()
                        with original.crop(tuple(box)) as crop, tempfile.TemporaryDirectory(prefix='surge-native-ocr-') as temp:
                            path = Path(temp)/'tile.png'; crop.info.clear()
                            crop.save(path, format='PNG', exif=b'', compress_level=config['png_compress_level'])
                            view = dict(id='tile'+str(index), photo_sha256=row['id'], pixel_box=box, native_crop_size=list(crop.size),
                                png_compress_level=config['png_compress_level'],
                                derived_png_sha256=sha(path), rgb_pixel_sha256=hashlib.sha256(crop.tobytes()).hexdigest(), preparation_seconds=time.perf_counter()-prep)
                            counts['helper_calls'] += 1; save(attempt, dict(status='started', native_binding_sha256=signature))
                            def observe(event, receipt):
                                if event == 'recognizer_started':
                                    counts['subprocesses'] += 1; counts['Vision_request_upper_bound'] += 4; view['rotation_JPEG_inputs'] = receipt['inputs']
                                elif event == 'recognizer_completed': counts['completed_subprocesses'] += 1
                                elif event == 'recognizer_failed': counts['failed_subprocesses'] += 1
                            call = time.perf_counter()
                            view['raw_ocr'] = ocr.run_ocr(dict(images=[dict(id=view['derived_png_sha256'], file=str(path))]), cache=cache,
                                binary=config['recognizer']['path'], max_edge=2400, candidate_count=1, language_correction=False, custom_words=None, observer=observe)
                            ocr.validate_ocr_settings(view['raw_ocr'], 2400, candidate_count=1, language_correction=False, custom_words=None)
                            if view['raw_ocr']['executable_sha256'] != config['recognizer']['sha256'] or view['raw_ocr']['images'][0]['source_sha256'] != view['derived_png_sha256'] or view['raw_ocr']['images'][0]['original_exif_oriented_size'] != view['native_crop_size']:
                                raise ValueError('Native view byte/dimension/recognizer receipt differs.')
                            view['OCR_seconds'] = time.perf_counter()-call
                            hit = view['raw_ocr']['images'][0]['cache_hit']; counts['helper_cache_hits'] += int(hit)
                            counts['Vision_successful_requests'] += 4*int(not hit)
                            view['temporary_pixels_deleted'] = True; view['binding_sha256'] = signature; photo['views'].append(view)
                            save_checkpoint(view_checkpoint, view)
                            save(attempt, dict(status='completed', native_binding_sha256=signature, raw_sha256=identity(view['raw_ocr'])))
                save_checkpoint(checkpoint, photo)
            if sha(row['file']) != row['id']: raise ValueError('Native original changed during recognition.')
            mapping = time.perf_counter(); prediction = map_views(photo, photo['views'], context, row['final'].get('shared_event_branding') is True)
            mapping_seconds = time.perf_counter()-mapping
            merge_photo(row, prediction, signature); photos.append(photo)
            per_photo[row['id']] = dict(elapsed_seconds=time.perf_counter()-tick, mapping_seconds=mapping_seconds)
    except BaseException as error:
        errors.append(dict(type=type(error).__name__, message=str(error), outcome='unresolved_not_negative'))
        save(output/'partial.json', dict(status='incomplete', counts=counts, photos=photos, errors=errors, elapsed_seconds=time.perf_counter()-started))
        raise
    if counts['helper_calls'] + counts['checkpoint_reuses'] + counts['imported_views'] != counts['logical_native_views']:
        raise ValueError('Native view accounting incomplete.')
    if configuration(config['recognizer']['path']) != config: raise ValueError('Native runtime/source changed during stage.')
    update_summary(report)
    result = dict(status='complete', binding_sha256=signature, selected_ids=[r['id'] for r in selected], photos=photos,
        counts=counts, per_photo=per_photo, wall_seconds=time.perf_counter()-started)
    save(output/'raw-and-mapping.json', result)
    save(output/'seal.json', dict(status='COMPLETE_NATIVE_OCR_EVIDENCE', binding_sha256=signature,
        artifacts={name:sha(output/name) for name in ('binding.json','raw-and-mapping.json')}))
    return {key: value for key, value in result.items() if key != 'photos'}


def update_summary(report):
    queued = sum(bool(r['review_destinations']) for r in report['images'])
    report['summary'].update(candidate_review_photos=queued, unassigned_photos=len(report['images'])-queued,
        possible_named_assignments=sum(len(r['final']['candidates']) for r in report['images']))
    if 'company_plus_shared_assignments' in report['summary']:
        report['summary']['company_plus_shared_assignments'] = report['summary']['possible_named_assignments'] + report['summary'].get('possible_shared_assignments', 0)
    report['summary']['native_ocr_review_photos'] = sum(bool(r.get('native_ocr_evidence')) and bool(r['review_destinations']) for r in report['images'])
    report['backup_summary'] = backup_summary(report['images'])
