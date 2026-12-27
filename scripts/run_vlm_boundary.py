"""Optional local MiniCPM review-boundary stage, with exact per-photo caches."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import tempfile
import platform
from pathlib import Path
import sys
import time

from image_decode import open_rgb
from rank_sponsor_candidates import digest, read, write
from vlm_boundary_review import rerank_boundary

BOUNDARY_FRACTION = .07
GENERATION_SETTINGS = {'temperature': 0.0, 'max_tokens': 128, 'max_slice_nums': 9}
ENABLE_THINKING = False


def _verify_inputs(bindings, message):
    for path, expected in bindings.items():
        if digest(path) != expected:
            raise ValueError(f'{message}: {path}')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def select_band(queue, protected):
    order = queue['review_order'] + queue['deferred_order']
    core = set(protected)
    tail = [i for i in order if i not in core]
    cut = len(queue['review_order']) - len(core)
    if not core <= set(queue['review_order']):
        raise ValueError('Queue lost protected IDs')
    width = round(BOUNDARY_FRACTION * len(order))
    before = width // 2
    if not 0 < cut < len(tail) or not before:
        return tail, []
    return tail, tail[max(0, cut-before):cut+width-before]


def publish_cache(path, record):
    # Exclusive atomic publication preserves completed entries on interruption.
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.pending-')
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(record, stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            existing = read(path)
            if existing.get('cache_key') != record['cache_key'] or existing.get('raw') != record.get('raw'):
                raise ValueError('Conflicting completed cache entry')
    finally:
        os.unlink(temporary)


def parse_output(text, schema):
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != {'category', 'names', 'evidence'}:
        raise ValueError('Invalid output fields')
    if value['category'] not in schema['properties']['category']['enum']:
        raise ValueError('Invalid category')
    names, evidence = value['names'], value['evidence']
    if not isinstance(names, list) or len(names) > 4 or not all(isinstance(n, str) and n.strip() and len(n) <= 80 for n in names):
        raise ValueError('Invalid names')
    if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 160:
        raise ValueError('Invalid evidence')
    if value['category'] == 'company' and not names:
        raise ValueError('Company without name')
    return value


def run(args):
    start = time.monotonic()
    config = read(args.config)
    _verify_inputs(config['bindings'], 'Input changed')
    for name in ('inputs', 'queue', 'ranking', 'context', 'contract'):
        if config[name] not in config['bindings']:
            raise ValueError(f'Unbound input: {name}')
    rows = read(config['inputs'])['images']
    queue, ranking = read(config['queue']), read(config['ranking'])
    context, contract = read(config['context']), read(config['contract'])
    if (contract['boundary_fraction'] != BOUNDARY_FRACTION
            or contract['settings'] != dict(GENERATION_SETTINGS, enable_thinking=ENABLE_THINKING)):
        raise ValueError('Unsupported boundary contract')
    by_id = {r['id']: r for r in rows}
    ordered = queue['review_order'] + queue['deferred_order']
    if len(by_id) != len(rows) or len(set(ordered)) != len(ordered) or set(ordered) != set(by_id):
        raise ValueError('Queue must partition original inputs')
    tail, band = select_band(queue, ranking['protected'])
    if not band:
        args.output.mkdir(exist_ok=False)
        result = rerank_boundary(ranking['protected'], tail, len(queue['review_order']), [], context, {})
        write(args.output / 'protocol.json', dict(config=config, band=[], cache_hits=[], missing=[]))
        write(args.output / 'outputs.json', {})
        write(args.output / 'decisions.json', result)
        write(args.output / 'completion.json', dict(
            status='complete', stop_reason='no_swappable_band', inference_calls=0, selected=0,
            cache_hits=0, invalid_or_missing=0, seconds=time.monotonic()-start, load_seconds=0,
            decisions_sha256=digest(args.output / 'decisions.json')))
        return result
    prompt = contract['prompt_prefix'] + json.dumps({k: context[k] for k in contract['context_fields'] if k in context}, ensure_ascii=False)
    model_path = Path(config['model_path'])
    if model_path.name != contract['model_revision']:
        raise ValueError('Model revision directory mismatch')
    model_hashes = {str(f.relative_to(model_path)): digest(f) for f in model_path.rglob('*') if f.is_file() and not any(part.startswith('.') for part in f.relative_to(model_path).parts)}
    if not model_hashes or model_hashes != contract['model_hashes']:
        raise ValueError('Model files differ from frozen revision hashes')
    identity = {'contract': contract, 'prompt': prompt, 'context': context, 'model': model_hashes,
                'packages': {k: importlib.metadata.version(k) for k in ['mlx', 'mlx-vlm', 'transformers', 'llguidance', 'Pillow', 'pillow-heif', 'tokenizers', 'numpy']},
                'platform': platform.platform(), 'python': sys.version,
                'decoder_sha256': digest(Path(__file__).with_name('image_decode.py')),
                'executor_sha256': digest(__file__), 'transport': 'canonical_PIL_RGB'}
    cache = Path(config['cache']); cache.mkdir(parents=True, exist_ok=True)
    outputs, keys, missing = {}, {}, []
    for image_id in band:
        if digest(by_id[image_id]['file']) != image_id:
            raise ValueError('Photo differs from original SHA256')
        keys[image_id] = fingerprint({'identity': identity, 'source_sha256': image_id})
        path = cache / (keys[image_id] + '.json')
        if path.exists():
            entry = read(path)
            if entry.get('cache_key') != keys[image_id] or entry.get('id') != image_id:
                raise ValueError('Cache identity mismatch')
            try:
                entry['parsed'] = parse_output(entry['raw'], contract['schema'])
                entry.pop('error', None)
            except (ValueError, TypeError) as error:
                entry.pop('parsed', None)
                entry['error'] = repr(error)
            outputs[image_id] = entry
        else:
            missing.append(image_id)
    args.output.mkdir(exist_ok=False)
    write(args.output / 'protocol.json', {'config': config, 'identity': identity, 'band': band,
          'cache_hits': sorted(outputs), 'missing': missing, 'code_sha256': {
          n: digest(Path(__file__).with_name(n)) for n in ['run_vlm_boundary.py', 'vlm_boundary_review.py', 'select_context_review_queue.py']}})
    if args.cache_only and missing:
        write(args.output / 'completion.json', {'status': 'cache_miss', 'missing': missing, 'inference_calls': 0})
        raise ValueError(f'{len(missing)} exact cache entries missing; no inference started')
    stop_reason = None
    inference_calls = 0
    load_seconds = 0
    if missing:
        from mlx_vlm import load, generate
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.structured import build_json_schema_logits_processor
        import mlx.core as mx
        tick = time.monotonic()
        try:
            model, processor = load(str(model_path), trust_remote_code=False)
        except Exception as error:
            write(args.output / 'completion.json', {'status': 'model_load_failed', 'error': repr(error)})
            raise
        load_seconds = time.monotonic() - tick
        rendered = apply_chat_template(processor, model.config, prompt, num_images=1, enable_thinking=ENABLE_THINKING)
        write(args.output / 'effective.json', {'rendered_prompt': rendered, 'load_seconds': load_seconds})
        failures = 0
        with (args.output / 'raw.jsonl').open('x') as stream:
            for image_id in missing:
                tick = time.monotonic()
                mx.reset_peak_memory()
                record = {'id': image_id, 'cache_key': keys[image_id]}
                try:
                    with open_rgb(by_id[image_id]['file']) as image:
                        processor_logits = build_json_schema_logits_processor(processor.tokenizer, contract['schema'])
                        result = generate(model, processor, rendered, image=[image],
                                          logits_processors=[processor_logits], verbose=False, **GENERATION_SETTINGS)
                    record['tokens'] = {k: getattr(result, k, None) for k in ['prompt_tokens', 'generation_tokens']}
                    record['raw'] = result.text
                    record['parsed'] = parse_output(result.text, contract['schema'])
                    failures = 0
                except Exception as error:
                    record['error'] = repr(error)
                    failures += 1
                record['seconds'] = time.monotonic() - tick
                record['peak_memory_bytes'] = mx.get_peak_memory()
                if digest(by_id[image_id]['file']) != image_id:
                    raise ValueError('Photo changed during inference')
                outputs[image_id] = record
                stream.write(json.dumps(record) + '\n'); stream.flush()
                if 'raw' in record:
                    publish_cache(cache / (keys[image_id] + '.json'), record)
                inference_calls += 1
                print(json.dumps({'completed': inference_calls, 'expected': len(missing), 'seconds': record['seconds'], 'error': record.get('error')}), flush=True)
                mx.clear_cache()
                if failures >= 3:
                    stop_reason = 'consecutive_errors'
                elif record['peak_memory_bytes'] > 12 * 1024**3:
                    stop_reason = 'memory_cap'
                elif time.monotonic() - start > 8 * 3600:
                    stop_reason = 'wall_cap'
                if stop_reason:
                    break
    _verify_inputs(config['bindings'], 'Input changed during execution')
    result = rerank_boundary(ranking['protected'], tail, len(queue['review_order']), band, context, outputs)
    if stop_reason:
        result['review_order'] = queue['review_order']
        result['deferred_order'] = queue['deferred_order']
        result['promoted'] = []
        result['displaced'] = []
        result['fallback'] = 'baseline_due_to_operational_stop'
    result['limits'].append('Context names can prime unsupported evidence mentions.')
    write(args.output / 'decisions.json', result)
    write(args.output / 'outputs.json', outputs)
    write(args.output / 'completion.json', {'status': 'stopped_baseline_fallback' if stop_reason else 'complete' if not result['invalid_or_missing'] else 'partial_or_invalid',
        'stop_reason': stop_reason,
        'inference_calls': inference_calls, 'cache_hits': len(band)-len(missing), 'selected': len(band),
        'invalid_or_missing': len(result['invalid_or_missing']), 'seconds': time.monotonic()-start,
        'load_seconds': load_seconds, 'decisions_sha256': digest(args.output / 'decisions.json')})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-only', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
