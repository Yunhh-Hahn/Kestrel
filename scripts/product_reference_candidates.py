"""Public product evidence, separate from the fitted single-logo score domain."""
import hashlib
from pathlib import Path

import numpy as np
from image_decode import open_rgb
from reference_retrieval import embeddings, embedding_cache_path, MODEL, REVISION, PREPROCESS


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def propose(rankings, references, encoder, cache, context_sha256, threshold=.70):
    if not np.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError('Product threshold must be a finite cosine value')
    ids = [r['id'] for r in rankings['images']]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate product target IDs')
    vectors, bound_refs = [], []
    for original in references:
        ref = dict(original)
        if ref.get('kind') != 'product' or not ref.get('name'):
            raise ValueError('Product references require a named owner and product kind')
        if digest(ref['file']) != ref['sha256']:
            raise ValueError('Product reference bytes changed')
        if {ref.get(k) for k in ('sha256', 'source_id', 'source_sha256')} & set(ids):
            raise ValueError('Product source overlaps album')
        with open_rgb(ref['file']) as im:
            width, height = im.size
        boxes = [[0, 0, width, height]]
        array, hit = embeddings(ref, boxes, encoder, cache)
        path, _ = embedding_cache_path(ref, boxes, encoder, cache)
        if array.shape != (1, 768) or not np.isfinite(array).all():
            raise ValueError('Invalid product embedding')
        vectors.append(array[0])
        bound_refs.append(dict(ref, embedding_file=str(path), embedding_sha256=digest(path),
                               cache_hit=hit, boxes=boxes))
    matrix = np.stack(vectors) if vectors else None
    images = []
    for row in rankings['images']:
        candidates = []
        if matrix is not None:
            with np.load(row['embedding_file'], allow_pickle=False) as archive:
                features = archive['features']
            if features.shape != (len(row['boxes']), 768) or not np.isfinite(features).all():
                raise ValueError('Invalid product target features')
            scores = features @ matrix.T
            for j, ref in enumerate(bound_refs):
                crop = int(np.argmax(scores[:, j]))
                value = float(scores[crop, j])
                if value >= threshold:
                    candidates.append({'name': ref['name'], 'match': 'UNCERTAIN',
                        'similarity': value, 'target_crop': row['boxes'][crop],
                        'reference_file': ref['file'], 'reference_sha256': ref['sha256'],
                        'variant': ref.get('variant'), 'kind': 'public_product_reference'})
        images.append({'id': row['id'], 'candidates': candidates})
    return {'format': 'surge-product-candidates/v1', 'context_sha256': context_sha256,
            'model': MODEL, 'model_revision': REVISION, 'preprocess': PREPROCESS,
            'threshold': threshold, 'references': bound_refs, 'images': images,
            'limits': ['Cosine scores are not probabilities',
                       'Product suggestions are uncertain and do not establish primary subject',
                       'Package variants and reference count can affect retrieval']}


def merge_core(data, report, context_sha256):
    rows = report['images']
    if report.get('format') != 'surge-product-candidates/v1' or report['context_sha256'] != context_sha256:
        raise ValueError('Product evidence context or format differs')
    if len(rows) != len(data['ids']) or {r['id'] for r in rows} != set(data['ids']):
        raise ValueError('Product evidence does not cover the same album')
    allowed = set(data['owners'])
    for row in rows:
        candidates = row['candidates']
        if any(c.get('match') != 'UNCERTAIN' or c['name'] not in allowed for c in candidates):
            raise ValueError('Invalid product owner or certainty')
        item = data['core'][row['id']]
        item['product_evidence'] = candidates
        item['names'] = sorted(set(item['names']) | {c['name'] for c in candidates})
        item['queued'] = item['queued'] or bool(candidates)
    # Product similarity never creates an OCR anchor or a fitted logo feature.
