"""Optional rank-only owner hints from existing image crops and supplied text."""
import copy
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import sys
import time

POLICY = 'owner-max-raw-crop-query/population-z-ddof0/std>1e-8/score-ID-owner/floor-cohort-v1'
ENCODE_TIMEOUT_SECONDS = 900
ARTIFACTS = ('binding.json', 'queries.json', 'text-vectors.npz', 'tokens.json',
             'text-cache.json', 'owner-statistics.json', 'selected-hints.json', 'timing.json')


def budget_percent(value):
    if isinstance(value, bool):
        raise ValueError('Text owner budget must be finite, from zero through 100.')
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError('Text owner budget must be finite, from zero through 100.')
    return value


def configuration(context, percent):
    """Bind only runtime company names and supplied product ownership."""
    from text_backup_features import queries
    return dict(budget_percent=budget_percent(percent), queries=queries(context), policy=POLICY)


def owner_scores(cosine, query_rows):
    """Max raw cosine per owner first, then normalize across the full cohort."""
    import numpy as np
    values = np.asarray(cosine, dtype=np.float64)
    if values.ndim != 2 or not len(values) or values.shape[1] != len(query_rows) or not np.isfinite(values).all():
        raise ValueError('Text owner cosine matrix is invalid.')
    owners = sorted({query['owner'] for query in query_rows})
    if not owners:
        raise ValueError('Text owner queries are empty.')
    raw = np.stack([values[:, [i for i, query in enumerate(query_rows) if query['owner'] == owner]].max(1)
                    for owner in owners], axis=1)
    means, stds = raw.mean(0), raw.std(0, ddof=0)
    active = stds > 1e-8
    stats = [dict(owner=owner, mean=float(means[i]), std=float(stds[i]), active=bool(active[i]))
             for i, owner in enumerate(owners)]
    if not active.any():
        raise ValueError('All text owners are inactive. No ranked owner hint can be produced.')
    z = np.full_like(raw, -np.inf)
    z[:, active] = (raw[:, active] - means[active]) / stds[active]
    scores = [dict(owner=owners[j], score=float(z[i, j]), raw_cos=float(raw[i, j]))
              for i, j in enumerate(np.argmax(z, axis=1))]
    return scores, stats


def select_hints(rows, scores, percent):
    """Choose one owner per unqueued photo, with a floor quota over all rows."""
    from export_reference_candidates import destinations
    percent = budget_percent(percent)
    if len(rows) != len(scores) or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Text owner score coverage differs from the cohort.')
    eligible = []
    for row, score in zip(rows, scores):
        if row['review_destinations'] != destinations(row['final']):
            raise ValueError('Text owner source routes differ from canonical routes.')
        rejected = any(candidate.get('name') == score['owner'] and candidate.get('match') == 'NO'
                       for collection in ('candidates', 'discoveries') for candidate in row['final'].get(collection, []))
        if row.get('reviewed') is False and not row['review_destinations'] and not rejected:
            eligible.append(dict(id=row['id'], **score))
    eligible.sort(key=lambda hint: (-hint['score'], hint['id'], hint['owner']))
    quota = math.floor(len(rows) * percent / 100)
    selected = eligible[:quota]
    return selected, dict(budget_percent=percent, cohort_size=len(rows), quota=quota,
                         available_unassigned=len(eligible), selected=len(selected))


def apply_hints(report, selected, provenance):
    """Keep baseline observations and metadata. Add final UNCERTAIN hints only."""
    from export_reference_candidates import destinations
    from ocr_tier_routing import backup_summary
    by_id = {row['id']: row for row in report['images']}
    for hint in selected:
        row = by_id[hint['id']]
        if row.get('reviewed') is not False or row['review_destinations'] or destinations(row['final']):
            raise ValueError('Text owner hint overlaps an existing review route.')
        if any(candidate.get('name') == hint['owner'] for collection in ('candidates', 'discoveries')
               for candidate in row['final'].get(collection, [])):
            raise ValueError('Text owner hint duplicates an existing company decision.')
        evidence = dict(kind='text_owner_rank_hint', rank_only=True, probability=False,
                        **copy.deepcopy(hint), binding_sha256=provenance['binding_sha256'])
        row['final'].setdefault('candidates', []).append(dict(name=hint['owner'], match='UNCERTAIN', sources=[evidence]))
        row.update(status='candidate_review', requires_manual_shared_check=True, text_owner_hint=evidence)
        row['review_destinations'] = destinations(row['final'])
    rows = report['images']
    queued = sum(bool(row['review_destinations']) for row in rows)
    summary = report['summary']
    summary.update(candidate_review_photos=queued, unassigned_photos=len(rows) - queued,
                   possible_named_assignments=summary['possible_named_assignments'] + len(selected),
                   text_owner_review_photos=len(selected))
    if 'company_plus_shared_assignments' in summary:
        summary['company_plus_shared_assignments'] += len(selected)
    report['backup_summary'] = backup_summary(rows)
    report['policy'] += ' Text owner hints are rank-only UNCERTAIN proposals for manual review. Z scores are not probabilities.'


def validate_saved(folder):
    """Check sealed artifacts, source assets, and runtime without model imports."""
    from text_backup_features import read, sha
    folder = Path(folder)
    seal = read(folder / 'seal.json')
    if set(seal['artifacts']) != set(ARTIFACTS) or any(sha(folder / name) != value for name, value in seal['artifacts'].items()):
        raise ValueError('Text owner sealed artifacts changed. Use a new output.')
    binding = read(folder / 'binding.json')
    if any(sha(path) != value for path, value in binding['source_hashes'].items()):
        raise ValueError('Text owner source binding changed. Use a new output.')
    if {name: importlib.metadata.version(name) for name in binding['runtime']} != binding['runtime']:
        raise ValueError('Text owner runtime changed. Use a new output.')
    return read(folder / 'selected-hints.json')


def encode_queries(texts, model_path, timing):
    """Keep the CPU text runtime separate from the preceding image runtime."""
    import numpy as np
    code = ('import json,sys\nfrom pathlib import Path\nfrom text_backup import encode\n'
            'request=json.load(sys.stdin)\ntiming={}\n'
            'vectors,tokens=encode(request["texts"],Path(request["model_path"]),timing)\n'
            'json.dump(dict(vectors=vectors.tolist(),tokens=tokens,timing=timing),sys.stdout,allow_nan=False)\n')
    result = subprocess.run([sys.executable, '-c', code], cwd=Path(__file__).resolve().parent,
                            input=json.dumps(dict(texts=texts, model_path=str(model_path))),
                            text=True, capture_output=True, check=True, timeout=ENCODE_TIMEOUT_SECONDS)
    encoded = json.loads(result.stdout)
    timing.update(encoded['timing'])
    return np.asarray(encoded['vectors'], dtype=np.float32), encoded['tokens']


def run(report, ranked, context, feature_path, folder, model_path, percent):
    """Internal fast-sort stage. The caller holds stage and output locks."""
    import numpy as np
    from text_backup import model_identity, save
    from text_backup_features import MODEL, REVISION, PREPROCESS, load_cache, read, sha
    started = time.perf_counter()
    folder, feature_path, model_path = map(lambda p: Path(p).resolve(), (folder, feature_path, model_path))
    config = configuration(context, percent)
    rows, source = report['images'], {row['id']: row for row in ranked['images']}
    if len(source) != len(ranked['images']) or set(source) != {row['id'] for row in rows}:
        raise ValueError('Text owner feature cohort differs.')
    cache, hashes = [], {str(feature_path): sha(feature_path)}
    hashes.update(model_identity(model_path))
    hashes[str(Path(__file__).resolve())] = sha(__file__)
    for row in rows:
        cached = source[row['id']]
        if Path(cached['file']).resolve() != Path(row['file']).resolve():
            raise ValueError('Text owner original path differs from the feature source.')
        _, record = load_cache(cached, ranked, feature_path.parent)
        cache.append(record)
        hashes.update(record['hashes'])
    runtime, policy = cache[0]['runtime'], cache[0]['crop_settings']
    if any(record['runtime'] != runtime or record['crop_settings'] != policy for record in cache):
        raise ValueError('Text owner cohort crop or runtime settings differ.')
    if {name: importlib.metadata.version(name) for name in runtime} != runtime:
        raise ValueError('Text owner installed runtime differs from cached image features.')
    baseline_sha = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    binding = dict(schema=1, configuration=config, source_hashes=hashes, cache=cache,
                   baseline_images_sha256=baseline_sha, model=MODEL, revision=REVISION, preprocess=PREPROCESS,
                   runtime={name: importlib.metadata.version(name) for name in (*runtime, 'numpy', 'tokenizers', 'safetensors')},
                   text_batch_size=65, CPU_threads=8, interop_threads=1, seed=0)
    binding['encode_timeout_seconds'] = ENCODE_TIMEOUT_SECONDS
    folder.mkdir(parents=True, exist_ok=True)
    bound = folder / 'binding.json'
    if bound.exists():
        if read(bound) != binding:
            raise ValueError('Text owner output binding changed. Use a new output.')
    else:
        if any(folder.iterdir()):
            raise ValueError('Text owner output lacks its binding. Use a new output.')
        save(bound, binding)
    if (folder / 'seal.json').exists():
        result = validate_saved(folder)
    else:
        timing = dict(preflight_seconds=time.perf_counter() - started)
        texts = sorted({query['text'] for query in config['queries']})
        text_cache = folder / 'text-cache.json'
        if text_cache.exists():
            cached = read(text_cache)
            if cached['binding_sha256'] != sha(bound) or set(cached['artifacts']) != {'text-vectors.npz', 'tokens.json'} or any(sha(folder / name) != value for name, value in cached['artifacts'].items()):
                raise ValueError('Text owner query cache changed.')
            with np.load(folder / 'text-vectors.npz', allow_pickle=False) as archive:
                vectors = archive['vectors']
            timing['query_cache_hit'] = True
        else:
            if any((folder / name).exists() for name in ('text-vectors.npz', 'tokens.json')):
                raise ValueError('Query vectors/tokens exist without text-cache.json. Use a new output.')
            vectors, tokens = encode_queries(texts, model_path, timing)
            with (folder / 'text-vectors.npz').open('xb') as stream:
                np.savez_compressed(stream, vectors=vectors)
            save(folder / 'tokens.json', tokens)
            save(text_cache, dict(binding_sha256=sha(bound), artifacts={name: sha(folder / name) for name in ('text-vectors.npz', 'tokens.json')}))
            timing['query_cache_hit'] = False
        if vectors.shape != (len(texts), 768) or vectors.dtype != np.float32 or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4, rtol=0):
            raise ValueError('Text owner query vectors are invalid.')
        query_vectors = vectors[[texts.index(query['text']) for query in config['queries']]]
        tick = time.perf_counter()
        cosine = []
        for row in rows:
            array, _ = load_cache(source[row['id']], ranked, feature_path.parent)
            cosine.append((array @ query_vectors.T).max(0))
        scores, statistics = owner_scores(cosine, config['queries'])
        selected, quota = select_hints(rows, scores, percent)
        timing['cache_math_seconds'] = time.perf_counter() - tick
        if any(sha(path) != value for path, value in hashes.items()):
            raise ValueError('Text owner bound input changed during processing.')
        result = dict(hints=selected, quota=quota, binding_sha256=sha(bound),
                      query_cache_sha256=sha(text_cache))
        records = {'queries.json': dict(texts=texts, queries=config['queries']),
                   'owner-statistics.json': dict(cohort_size=len(rows), owners=statistics,
                       warning='Owner z scores rank hints. More aliases give more chances for a raw maximum.'),
                   'selected-hints.json': result}
        timing['wall_seconds'] = time.perf_counter() - started
        records['timing.json'] = timing
        for name, value in records.items():
            path = folder / name
            if path.exists():
                # A partial run can reuse only deterministic completed records.
                if name != 'timing.json' and read(path) != value:
                    raise ValueError('Text owner partial artifact changed. Use a new output.')
            else:
                save(path, value)
        save(folder / 'seal.json', dict(artifacts={name: sha(folder / name) for name in ARTIFACTS}))
    apply_hints(report, result['hints'], result)
    return dict(result, seal_sha256=sha(folder / 'seal.json'), folder=str(folder))
