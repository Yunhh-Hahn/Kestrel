"""Shared multi-sponsor merchandise visual reference matching (Every sponsor).

Scores cached Stage 1 SigLIP2 album crop embeddings against user-supplied
shared-merchandise reference images (e.g., event t-shirt back, tote bag,
lanyard, sponsor wall) without re-encoding the album.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from image_decode import open_rgb
from reference_retrieval import Encoder, embeddings, embedding_cache_path, MODEL, REVISION, PREPROCESS


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def _score_row(row, matrix_T):
    with np.load(row['embedding_file'], allow_pickle=False) as archive:
        features = archive['features']
    if features.shape != (len(row['boxes']), 768) or not np.isfinite(features).all():
        raise ValueError('Invalid target features for shared-reference scoring')
    scores = features @ matrix_T
    crop_idxs = np.argmax(scores, axis=0)
    vals = scores[crop_idxs, np.arange(scores.shape[1])]
    crops = [row['boxes'][int(c)] for c in crop_idxs]
    return vals, crops


def propose(rankings, references, encoder, cache, context_sha256, threshold=0.68, z_threshold=2.2, z_sim_floor=0.55):
    """Score all album photos against shared-merchandise reference images."""
    if not np.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError('Shared threshold must be a finite cosine value in [-1, 1]')
    if not np.isfinite(z_threshold) or z_threshold <= 0:
        raise ValueError('Shared z_threshold must be positive')
    if not np.isfinite(z_sim_floor) or not -1 <= z_sim_floor <= 1:
        raise ValueError('Shared z_sim_floor must be a finite cosine value in [-1, 1]')
    eff_z_sim_floor = min(float(threshold), float(z_sim_floor))
    ids = [r['id'] for r in rankings['images']]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate target IDs in rankings')
    id_set = set(ids)

    vectors, bound_refs = [], []
    for idx, original in enumerate(references):
        ref = dict(original)
        if not ref.get('file'):
            raise ValueError('Shared reference requires a file path')
        actual_sha = digest(ref['file'])
        if ref.get('sha256') and ref['sha256'] != actual_sha:
            raise ValueError('Shared reference bytes changed')
        ref['sha256'] = actual_sha
        if {ref.get(k) for k in ('sha256', 'source_id', 'source_sha256')} & id_set:
            raise ValueError('Shared reference source overlaps album')
        with open_rgb(ref['file']) as im:
            width, height = im.size
        boxes = [[0, 0, width, height]]
        array, hit = embeddings(ref, boxes, encoder, cache)
        path, _ = embedding_cache_path(ref, boxes, encoder, cache)
        if array.shape != (1, 768) or not np.isfinite(array).all():
            raise ValueError('Invalid shared reference embedding')
        vectors.append(array[0])
        bound_refs.append(dict(
            ref,
            variant=ref.get('variant') or f'shared_{idx + 1}',
            embedding_file=str(path),
            embedding_sha256=digest(path),
            cache_hit=hit,
            boxes=boxes,
        ))

    if not vectors:
        return {
            'format': 'surge-shared-candidates/v1',
            'context_sha256': context_sha256,
            'model': MODEL,
            'model_revision': REVISION,
            'preprocess': PREPROCESS,
            'threshold': threshold,
            'z_threshold': z_threshold,
            'references': [],
            'images': [{'id': r['id'], 'candidates': []} for r in rankings['images']],
            'limits': ['No shared-merchandise references supplied'],
        }

    matrix_T = np.stack(vectors).T  # (768, R)
    rows = rankings['images']
    with ThreadPoolExecutor(max_workers=8) as pool:
        scored = list(pool.map(lambda r: _score_row(r, matrix_T), rows))

    best_scores = np.stack([s[0] for s in scored]).astype(np.float64)
    best_crops = [s[1] for s in scored]

    means = best_scores.mean(axis=0)
    stds = np.maximum(best_scores.std(axis=0), 1e-6)
    z_scores = (best_scores - means) / stds

    images = []
    for i, row in enumerate(rows):
        candidates = []
        for j, ref in enumerate(bound_refs):
            sim = float(best_scores[i, j])
            z = float(z_scores[i, j])
            if sim >= threshold or (z >= z_threshold and sim >= eff_z_sim_floor):
                candidates.append({
                    'name': 'Every sponsor',
                    'match': 'UNCERTAIN',
                    'similarity': round(sim, 4),
                    'z_score': round(z, 3),
                    'target_crop': best_crops[i][j],
                    'reference_file': ref['file'],
                    'reference_sha256': ref['sha256'],
                    'variant': ref['variant'],
                    'kind': 'shared_merch_reference',
                })
        candidates.sort(key=lambda c: (-c['z_score'], -c['similarity']))
        images.append({'id': row['id'], 'candidates': candidates})

    return {
        'format': 'surge-shared-candidates/v1',
        'context_sha256': context_sha256,
        'model': MODEL,
        'model_revision': REVISION,
        'preprocess': PREPROCESS,
        'threshold': threshold,
        'z_threshold': z_threshold,
        'z_sim_floor': eff_z_sim_floor,
        'references': bound_refs,
        'images': images,
        'limits': [
            'Cosine and z-scores are visual retrieval candidates, not confirmed Every sponsor labels',
            'Stage 2 VLM must verify that a multi-sponsor grid is visible and no primary sponsor booth takes precedence',
        ],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage1-dir', type=Path, required=True)
    ap.add_argument('--shared-gallery', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--embedding-cache', type=Path)
    ap.add_argument('--threshold', type=float, default=0.68)
    ap.add_argument('--z-threshold', type=float, default=2.2)
    args = ap.parse_args()

    s1 = args.stage1_dir.resolve()
    sg_path = args.shared_gallery.resolve()
    sg = read_json(sg_path)
    refs = []
    for src in sg.get('references', []):
        row = dict(src)
        row['file'] = str((sg_path.parent / row['file']).resolve(strict=True))
        refs.append(row)

    rankings = read_json(s1 / 'rankings.json')
    cache = (args.embedding_cache or (s1 / 'embedding-cache')).resolve()
    encoder = Encoder(device='mps', batch_size=16)
    report = propose(
        rankings,
        refs,
        encoder,
        cache,
        digest(s1 / 'context.json'),
        threshold=args.threshold,
        z_threshold=args.z_threshold,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as f:
        f.write(json.dumps(report, indent=2) + '\n')
    matched = sum(1 for im in report['images'] if im['candidates'])
    print(json.dumps({'status': 'complete', 'references': len(refs), 'matched_photos': matched, 'total_photos': len(report['images'])}))


if __name__ == '__main__':
    main()
