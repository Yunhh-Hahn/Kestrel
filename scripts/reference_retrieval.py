#!/usr/bin/env python3
"""Retrieve logo/booth reference candidates with pinned SigLIP2 image features.

Gallery references must contain non-person logo or booth crops. Retrieval scores
are candidate evidence, not YES labels. Expected labels never enter this module.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

from image_decode import decoder_identity, open_rgb, oriented_size

MODEL = 'google/siglip2-base-patch16-224'
REVISION = '75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'
PREPROCESS = 'exif-rgb-siglip2-224-v1'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def crop_boxes(width, height, scales=(0.5, 0.25), overlap=0.25):
    """Include the full image and overlapping square windows at two sizes."""
    if not 0 <= overlap < 1 or any(not 0 < s <= 1 for s in scales):
        raise ValueError('Invalid crop scales or overlap')
    boxes = [(0, 0, width, height)]
    for scale in scales:
        side = max(1, round(min(width, height) * scale))
        step = max(1, round(side * (1 - overlap)))
        axes = []
        for length in (width, height):
            axes.append(sorted(set([*range(0, length - side + 1, step), length - side])))
        boxes.extend((x, y, x + side, y + side) for y in axes[1] for x in axes[0])
    return list(dict.fromkeys(boxes))


def load_inputs(gallery_path, target_path, verify_hashes=True):
    gallery_path, target_path = Path(gallery_path).resolve(), Path(target_path).resolve()
    references = json.loads(gallery_path.read_text())['references']
    targets = json.loads(target_path.read_text())['images']
    for rows, base in ((references, gallery_path.parent), (targets, target_path.parent)):
        for row in rows:
            row['file'] = str((base / row['file']).resolve(strict=True))
            existing = row.get('sha256') or (row.get('id') if isinstance(row.get('id'), str) and len(row['id']) == 64 else None)
            if verify_hashes or not existing:
                row['sha256'] = digest(row['file'])
            else:
                row['sha256'] = existing
    if not references:
        raise ValueError('Gallery has no references')
    for ref in references:
        if ref.get('kind') not in {'logo', 'booth'} or not ref.get('name'):
            raise ValueError('References need name and kind logo or booth')
    ids = [str(row['id']) for row in targets]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate target IDs')
    source_ids = {str(r['source_id']) for r in references if r.get('source_id') is not None}
    hashes = {r['sha256'] for r in references}
    excluded, included = [], []
    for target in targets:
        target['id'] = str(target['id'])
        if target['id'] in source_ids or target['sha256'] in hashes:
            excluded.append(dict(id=target['id'], reason='reference_source_or_same_hash'))
        else:
            included.append(target)
    return references, included, excluded


class Encoder:
    def __init__(self, model_path=None, device='auto', batch_size=64, dtype='auto'):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.device = ('mps' if torch.backends.mps.is_available() else 'cpu') if device == 'auto' else device
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        if model_path:
            for filename in ('config.json', 'model.safetensors'):
                metadata = Path(model_path) / '.cache/huggingface/download' / (filename + '.metadata')
                if not metadata.exists() or metadata.read_text().splitlines()[0] != REVISION:
                    raise ValueError(f'Local model lacks pinned download metadata: {filename}')
        from importlib.metadata import version
        self.dtype = (torch.float16 if self.device == 'mps' else torch.float32) if dtype == 'auto' else dtype
        self.cache_signature = {name: version(name) for name in ('transformers', 'Pillow', 'torch', 'torchvision')}
        if self.dtype == torch.float16:
            self.cache_signature['dtype'] = 'float16'
        source = model_path or MODEL
        options = {'revision': REVISION} if not model_path else {'local_files_only': True}
        self.processor = AutoProcessor.from_pretrained(source, **options)
        self.model = AutoModel.from_pretrained(source, **options).eval().to(device=self.device, dtype=self.dtype)
        self.batch_size = batch_size

    def prepare_batches(self, images):
        import numpy as np
        from PIL import Image
        arrs = [
            np.asarray(
                im.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
                if im.mode != 'RGB'
                else im.resize((224, 224), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            for im in images
        ]
        batches = []
        for start in range(0, len(arrs), self.batch_size):
            batches.append({'_fast_uint8_nhwc': np.stack(arrs[start:start + self.batch_size])})
        return batches

    def encode_prepared(self, batches):
        import numpy as np
        vectors = []
        with self.torch.inference_mode():
            for raw in batches:
                if '_fast_uint8_nhwc' in raw:
                    x = self.torch.from_numpy(raw['_fast_uint8_nhwc']).to(self.device, non_blocking=True)
                    x = x.permute(0, 3, 1, 2).to(self.dtype)
                    x = x * (2.0 / 255.0) - 1.0
                    inputs = {'pixel_values': x}
                else:
                    inputs = {
                        k: v.to(device=self.device, dtype=self.dtype) if v.is_floating_point() else v.to(self.device)
                        for k, v in raw.items()
                    }
                features = self.model.get_image_features(**inputs)
                # Transformers versions may return a model output wrapper.
                if not isinstance(features, self.torch.Tensor):
                    features = features.pooler_output
                features = self.torch.nn.functional.normalize(features.float(), dim=-1)
                vectors.append(features.cpu().numpy())
        return np.concatenate(vectors)

    def encode(self, images):
        return self.encode_prepared(self.prepare_batches(images))


def embedding_cache_path(row, boxes, encoder, cache):
    settings = dict(sha256=row['sha256'], model=MODEL, revision=REVISION,
                    preprocess=PREPROCESS, boxes=boxes, runtime=getattr(encoder, 'cache_signature', {}))
    decoder = decoder_identity(row['file'])
    if decoder is not None:
        settings['decoder'] = decoder
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return (Path(cache) / (key + '.npz')).resolve(), settings


def embeddings(row, boxes, encoder, cache, image=None, prepared_batches=None):
    import numpy as np
    path, settings = embedding_cache_path(row, boxes, encoder, cache)
    if path.exists():
        if 'decoder' in settings:
            metadata = json.loads(path.with_suffix('.json').read_text())
            if metadata != json.loads(json.dumps(settings)):
                raise ValueError('HEIF feature cache source, settings, or decoder differs')
        with np.load(path, allow_pickle=False) as archive:
            return archive['features'], True
    if prepared_batches is not None:
        features = encoder.encode_prepared(prepared_batches)
    elif image is not None:
        crops = [image.crop(box) for box in boxes]
        features = encoder.encode(crops)
    else:
        with open_rgb(row['file']) as decoded:
            crops = [decoded.crop(box) for box in boxes]
        features = encoder.encode(crops)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp.npz')
    np.savez_compressed(temporary, features=features)
    temporary.replace(path)
    save_json(path.with_suffix('.json'), settings)
    return features, False


def rank_matches(features, boxes, references, reference_features):
    import numpy as np
    scores = features @ reference_features.T
    by_brand = {}
    for index, reference in enumerate(references):
        crop_index = int(np.argmax(scores[:, index]))
        score = float(scores[crop_index, index])
        match = dict(score=score, target_crop=list(boxes[crop_index]), reference_file=reference['file'],
                     reference_source_id=reference.get('source_id'), kind=reference['kind'])
        by_brand.setdefault(reference['name'], []).append(match)
    ranking = []
    for name, matches in by_brand.items():
        matches.sort(key=lambda m: (-m['score'], m['reference_file']))
        ranking.append(dict(name=name, score=matches[0]['score'], matches=matches))
    return sorted(ranking, key=lambda r: (-r['score'], r['name']))


def shortlist(result, top_k=None, threshold=None):
    """Apply both filters when supplied. No score is a calibrated probability."""
    if top_k is not None and top_k < 1:
        raise ValueError('top_k must be positive')
    jobs = []
    for row in result['images']:
        candidates = []
        for rank, brand in enumerate(row['ranking']):
            if top_k is not None and rank >= top_k:
                continue
            if threshold is not None and brand['score'] < threshold:
                continue
            matches = brand['matches'][:2]
            candidates.append(dict(name=brand['name'], target_crop=matches[0]['target_crop'], reference_images=[m['reference_file'] for m in matches],
                                   reference_source_ids=list(dict.fromkeys(str(m['reference_source_id']) for m in matches
                                                                          if m['reference_source_id'] is not None))))
        if candidates:
            jobs.append(dict(id=row['id'], file=row['file'], candidates=candidates))
    return dict(jobs=jobs, retrieval_model=result.get('model'), retrieval_revision=result.get('model_revision'),
                selection=dict(top_k=top_k, threshold=threshold))


def retrieve(gallery, targets, output, cache, encoder, scales=(0.5, 0.25), overlap=0.25, save_every=50, verify_hashes=True):
    import numpy as np
    started = time.monotonic()
    targets_path = targets
    references, targets, excluded = load_inputs(gallery, targets, verify_hashes=verify_hashes)
    ref_vectors = []
    for ref in references:
        with open_rgb(ref['file']) as source:
            width, height = source.size
            boxes = [(0, 0, width, height)]
            vectors, _ = embeddings(ref, boxes, encoder, cache, image=source)
        decoder = decoder_identity(ref['file'])
        if decoder is not None:
            ref['decoder'] = decoder
        ref.update(embedding_file=str(embedding_cache_path(ref, boxes, encoder, cache)[0]),
                   boxes=[list(b) for b in boxes], width=width, height=height)
        ref_vectors.append(vectors[0])
    ref_vectors = np.stack(ref_vectors)
    result = dict(model=MODEL, model_revision=REVISION, preprocess=PREPROCESS,
                  crop_settings=dict(scales=list(scales), overlap=overlap), references=references,
                  gallery_sha256=digest(gallery), target_manifest_sha256=digest(targets_path),
                  excluded_targets=excluded, images=[])
    index_path = Path(output).with_name('embedding-index.json')
    index = dict(model=MODEL, model_revision=REVISION, preprocess=PREPROCESS,
                 references=references, images=[], excluded_targets=excluded)

    can_prepare = hasattr(encoder, 'prepare_batches') and hasattr(encoder, 'encode_prepared')

    def _prep_target(target):
        width, height = oriented_size(target['file'])
        boxes = crop_boxes(width, height, scales, overlap)
        cache_path, _ = embedding_cache_path(target, boxes, encoder, cache)
        if cache_path.exists():
            return None, None, (width, height), boxes, str(cache_path)
        with open_rgb(target['file']) as decoded:
            actual_size = decoded.size
            if actual_size != (width, height):
                width, height = actual_size
                boxes = crop_boxes(width, height, scales, overlap)
                cache_path, _ = embedding_cache_path(target, boxes, encoder, cache)
                if cache_path.exists():
                    return None, None, (width, height), boxes, str(cache_path)
            if can_prepare:
                crops = [decoded.crop(box) for box in boxes]
                prepared = encoder.prepare_batches(crops)
                for c in crops:
                    c.close()
                return None, prepared, (width, height), boxes, str(cache_path)
            im = decoded.copy()
        return im, None, (width, height), boxes, str(cache_path)

    max_in_flight = 4
    with ThreadPoolExecutor(max_workers=4) as prefetch_pool:
        pending = deque()
        for init_idx in range(min(max_in_flight, len(targets))):
            pending.append(prefetch_pool.submit(_prep_target, targets[init_idx]))
        next_submit = min(max_in_flight, len(targets))
        try:
            for idx, target in enumerate(targets, 1):
                tick = time.monotonic()
                source, prepared, (width, height), boxes, emb_file = pending.popleft().result()
                if next_submit < len(targets):
                    pending.append(prefetch_pool.submit(_prep_target, targets[next_submit]))
                    next_submit += 1
                try:
                    vectors, hit = embeddings(
                        target, boxes, encoder, cache,
                        image=source, prepared_batches=prepared,
                    )
                finally:
                    if source is not None:
                        source.close()
                decoder = decoder_identity(target['file'])
                if decoder is not None:
                    target['decoder'] = decoder
                entry = dict(**target, embedding_file=emb_file,
                             boxes=[list(b) for b in boxes], width=width, height=height)
                index['images'].append(entry)
                result['images'].append(dict(id=target['id'], file=target['file'], sha256=target['sha256'],
                                             seconds=time.monotonic() - tick, embedding_cache_hit=hit, crop_count=len(boxes),
                                             embedding_file=entry['embedding_file'], boxes=entry['boxes'], width=width, height=height,
                                             **({'decoder': decoder} if decoder is not None else {}),
                                             ranking=rank_matches(vectors, boxes, references, ref_vectors)))
                if save_every and idx % save_every == 0:
                    result['seconds'] = time.monotonic() - started
                    save_json(index_path, index)
                    save_json(output, result)
                print(f"{idx}/{len(targets)} {target['id']} {time.monotonic() - tick:.2f}s", flush=True)
        finally:
            while pending:
                try:
                    im, _, _, _, _ = pending.popleft().result()
                    if im is not None:
                        im.close()
                except Exception:
                    pass
    result['seconds'] = time.monotonic() - started
    save_json(output, result)
    save_json(index_path, index)
    return result


def rerank_index(index, references=None):
    """Rerank saved crop vectors on CPU, blocking each target's own references."""
    import numpy as np
    references = index['references'] if references is None else references
    vectors = []
    for reference in references:
        with np.load(reference['embedding_file'], allow_pickle=False) as archive:
            vectors.append(archive['features'][reference.get('feature_index', 0)])
    result = dict(model=index['model'], model_revision=index['model_revision'],
                  preprocess=index['preprocess'], references=references, images=[])
    for target in index['images']:
        valid = [i for i, ref in enumerate(references)
                 if str(ref.get('source_id')) != str(target['id'])
                 and ref.get('sha256') != target.get('sha256')]
        with np.load(target['embedding_file'], allow_pickle=False) as archive:
            features = archive['features']
        ranking = rank_matches(features, target['boxes'], [references[i] for i in valid],
                               np.stack([vectors[i] for i in valid])) if valid else []
        result['images'].append(dict(**target, ranking=ranking))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('retrieve')
    for name in ('gallery', 'targets', 'output'):
        run.add_argument('--' + name, required=True)
    run.add_argument('--cache', default='Results/reference-matching/embeddings')
    run.add_argument('--model-path')
    run.add_argument('--device', default='auto', choices=['auto', 'cpu', 'mps'])
    run.add_argument('--batch-size', type=int, default=32)
    run.add_argument('--scales', type=float, nargs='+', default=[0.5, 0.25])
    run.add_argument('--overlap', type=float, default=0.25)
    rerank = commands.add_parser('rerank')
    rerank.add_argument('--index', required=True)
    rerank.add_argument('--reference-index', help='Optional JSON containing replacement references with cached vectors')
    rerank.add_argument('--output', required=True)
    pick = commands.add_parser('shortlist')
    pick.add_argument('--rankings', required=True)
    pick.add_argument('--output', required=True)
    pick.add_argument('--top-k', type=int)
    pick.add_argument('--threshold', type=float)
    args = parser.parse_args()
    if args.command == 'shortlist':
        save_json(args.output, shortlist(json.loads(Path(args.rankings).read_text()), args.top_k, args.threshold))
    elif args.command == 'rerank':
        index = json.loads(Path(args.index).read_text())
        references = json.loads(Path(args.reference_index).read_text())['references'] if args.reference_index else None
        save_json(args.output, rerank_index(index, references))
    else:
        encoder = Encoder(args.model_path, args.device, args.batch_size)
        retrieve(args.gallery, args.targets, args.output, args.cache, encoder, args.scales, args.overlap)


if __name__ == '__main__':
    main()
