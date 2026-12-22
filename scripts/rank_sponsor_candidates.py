"""Build sponsor candidate rankings from cached evidence and source-trained artifacts.

The input config binds all files by SHA256. No evaluation labels are consumed.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits
import portable_candidate_ranking as ranking
from portable_candidate_evidence import build
from logo_score_ranker import load_model
from product_reference_candidates import merge_core


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2)


def resolve_ridge(artifact, selection, context_sha256=None):
    """Select frozen coefficients explicitly; never refit from evaluation labels."""
    path = selection.get('coefficient_path', ['pooled_coefficients'])
    if not isinstance(path, list) or not path or not all(isinstance(k, str) for k in path):
        raise ValueError('Ridge coefficient_path must be a nonempty list of keys')
    value = artifact
    for key in path:
        value = value[key]
    coefficients = np.asarray(value, dtype=float)
    if coefficients.shape != (5,) or not np.isfinite(coefficients).all():
        raise ValueError('Ridge must contain five finite coefficients')
    training = selection.get('training_events')
    if training is not None and (not isinstance(training, list) or not training or not all(isinstance(e, str) for e in training)):
        raise ValueError('training_events must be a nonempty list of event names')
    if training is not None and artifact.get('fit_scopes', {}).get('/'.join(path)) != training:
        raise ValueError('Declared training scope differs from saved fit provenance')
    evaluation = selection.get('evaluation_event')
    if evaluation is not None and (training is None or not isinstance(evaluation, str)):
        raise ValueError('Evaluation requires an explicit event and training scope')
    if evaluation is not None and (context_sha256 is None or artifact.get('evaluation_context_fingerprints', {}).get(evaluation) != context_sha256):
        raise ValueError('Evaluation event does not match the bound context')
    overlap = evaluation in training if evaluation is not None else None
    if overlap and selection.get('allow_resubstitution') is not True:
        raise ValueError('Evaluation event appears in ridge training; explicitly declare resubstitution or choose source-only weights')
    return coefficients, {'coefficient_path': path, 'training_events': training,
        'evaluation_event': evaluation, 'evaluation_training_overlap': overlap,
        'scope': 'declared training provenance; separate from global benchmark exposure',
        'coefficients': coefficients.tolist()}


def run(config, output):
    start = time.perf_counter()
    if not __debug__:
        raise ValueError('Frozen helpers require Python without -O')
    root = Path(__file__).resolve().parent
    loaded = {Path(m.__file__).resolve() for m in list(sys.modules.values())
              if getattr(m, '__file__', None) and Path(m.__file__).resolve().parent == root}
    for path in loaded:
        if config['code_sha256'].get(path.name) != digest(path):
            raise ValueError(f'Code binding mismatch: {path.name}')
    paths = config['inputs']
    bindings = config['bindings']
    for path, expected in bindings.items():
        if digest(path) != expected:
            raise ValueError(f'Input binding mismatch: {path}')
    for path in paths.values():
        if path not in bindings:
            raise ValueError(f'Unbound input: {path}')
    ranked = read(paths['rankings'])
    photo_ids = {r['sha256'] for r in ranked['images']}
    reference_ids = {r.get(k) for r in ranked['references'] for k in ['sha256', 'source_id', 'source_sha256']} - {None}
    if photo_ids & reference_ids:
        raise ValueError('Reference-source originals overlap target photos')
    # Every feature array read by the evidence adapter is bound too.
    for row in ranked['images'] + ranked['references']:
        if row['embedding_file'] not in bindings:
            raise ValueError('Unbound embedding file')
    queries = read(paths['queries'])
    context = read(paths['context'])
    readings = read(paths['ocr'])
    with np.load(paths['text_vectors'], allow_pickle=False) as archive:
        vectors = archive['vectors']
    output.mkdir(exist_ok=False)
    write(output / 'config.json', config)
    write(output / 'started.json', {'pid': os.getpid(), 'unix': time.time(),
          'code_sha256': {str(p): digest(p) for p in loaded}})
    coefficients, ridge_scope = resolve_ridge(read(paths['ridge']), config.get('ridge_selection', {}), hashlib.sha256(json.dumps(context, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
    ridge_scope['artifact_sha256'] = bindings[paths['ridge']]
    write(output / 'ridge-scope.json', ridge_scope)
    with threadpool_limits(limits=2):
        data, pooled, core = build(ranked, readings, context, queries['queries'], queries['texts'], vectors)
        if 'products' in paths:
            merge_core(data, read(paths['products']), bindings[paths['context']])
            core['product_channel'] = {'source': paths['products'],
                'sha256': bindings[paths['products']],
                'scope': 'Logo/OCR fields retain their source evidence; combined membership and product evidence are recorded per image.'}
            for row in core['images']:
                combined = data['core'][row['id']]
                row['combined_core_queued'] = combined['queued']
                row['product_evidence'] = combined['product_evidence']
        initial = ranking.initial_order(**data, logo_model=load_model(paths['logo_model']),
                    ridge=coefficients)
        order = initial['order']
        timing = {'seconds': 0, 'forwards': 0, 'mode': 'disabled'}
        graph, info = ranking.graph_order(initial['ids'], initial['protected'], order, pooled, data['ocr_ids'])
        if graph is None and info['status'] != 'unavailable_no_OCR_anchors':
            raise ValueError(f"Graph failed: {info['status']}")
        # Explicit fallback permits events with no OCR anchors; it is not a measured graph result.
        result = {'ids': initial['ids'], 'protected': initial['protected'],
                  'baseline_order': order, 'graph_order': graph if graph is not None else order,
                  'graph_status': info['status'], 'fallback_used': graph is None,
                  'candidate_names': initial['candidates'],
                  'ridge_scope': ridge_scope,
                  'context_sha256': bindings[paths['context']],
                  'ocr_sha256': bindings[paths['ocr']],
                  'limits': ['Candidate names are uncertain', 'Source-trained artifacts are not zero-shot',
                             'Shared-merchandise role is unresolved', 'Evaluated events are exposed development data']}
    write(output / 'predictions.json', result)
    write(output / 'core-manifest.json', core)
    write(output / 'core-observations.json', data['core'])
    write(output / 'rank-evidence.json', {'graph': info, 'large_scores': {}})
    write(output / 'timing.json', {'seconds': time.perf_counter() - start, 'boundary': timing,
                                  'scope': 'Verification, loading and ranking; excludes upstream evidence generation'})
    write(output / 'completion.json', {'artifacts': {str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    existed = args.output.exists()
    try:
        result = run(read(args.config), args.output)
    except Exception as error:
        if not existed and args.output.is_dir() and not (args.output / 'failure.json').exists():
            write(args.output / 'failure.json', {'error': repr(error), 'seconds': time.perf_counter() - started})
        raise
    print(json.dumps({'photos': len(result['ids']), 'graph_status': result['graph_status']}))


if __name__ == '__main__':
    main()
