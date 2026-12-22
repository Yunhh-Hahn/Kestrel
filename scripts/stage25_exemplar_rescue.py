"""Stage 2.5: rescue photos Stage 1 deferred, using this event's own verified exemplars.

Stage 2 auto_attributed photos (named sponsor or Every sponsor) are verified evidence of how
THIS event's booths, products and shared merchandise look in real photos. Deferred photos are
scored by per-bank z-normalized mean-centered crop-to-crop cosine against that exemplar bank
using the cached SigLIP2 crop embeddings, so this stage needs no image encoding and no model
download. Uses parallel .npz loading and vectorized batch matmuls for sub-second execution.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

SHARED_KEY = 'Every sponsor'


def _read(path):
    return json.loads(Path(path).read_text())


def load_crop_features(embedding_file, max_crops=None):
    with np.load(embedding_file, allow_pickle=False) as archive:
        feats = archive['features'].astype(np.float32, copy=False)
    if max_crops is not None:
        feats = feats[:max_crops]
    norms = np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-6)
    return feats / norms


def _load_features_parallel(ids, embedding_by_id, max_workers=8):
    id_list = list(ids)
    if len(id_list) <= 16:
        return {i: load_crop_features(embedding_by_id[i]) for i in id_list}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = pool.map(lambda i: load_crop_features(embedding_by_id[i]), id_list)
        return dict(zip(id_list, results))


def _select_exemplar_crops(feats, max_exemplar_crops=None):
    """Keep all crops by default; when capped, sample evenly across all scales (full/half/quarter)."""
    if max_exemplar_crops is None or len(feats) <= max_exemplar_crops:
        return feats
    indices = np.linspace(0, len(feats) - 1, int(max_exemplar_crops), dtype=int)
    return feats[indices]


def build_exemplar_bank(manifest, features_by_id, max_exemplar_crops=None):
    """Return {bank_name: (n, d) matrix}. Bank names are sponsors plus 'Every sponsor'."""
    bank = {}
    for row in manifest['auto_attributed']:
        if row['id'] not in features_by_id:
            continue
        if row['route'] == 'sponsor' and row['primary_sponsors']:
            name = row['primary_sponsors'][0]
        elif row['route'] == 'every_sponsor':
            name = SHARED_KEY
        else:
            continue
        bank.setdefault(name, []).append(_select_exemplar_crops(features_by_id[row['id']], max_exemplar_crops))
    return {name: np.concatenate(parts, axis=0) for name, parts in bank.items()}


def rank_deferred(
    deferred_ids,
    features_by_id,
    bank,
    album_mean=None,
    boxes_by_id=None,
    budget=None,
    shared_reserve_fraction=0.35,
):
    """Score deferred photos with vectorized per-bank z-scoring and dedicated Every sponsor reserve.

    Returns a ranked list of dicts: {id, score, raw_cosine, bank, crop_box}.
    """
    if not bank or not deferred_ids:
        return []

    # Stack all deferred crop vectors into one contiguous matrix for a single BLAS matmul per bank
    parts = []
    offsets = np.empty(len(deferred_ids), dtype=np.int64)
    lengths = np.empty(len(deferred_ids), dtype=np.int64)
    cursor = 0
    for k, image_id in enumerate(deferred_ids):
        crops = features_by_id[image_id]
        parts.append(crops)
        offsets[k] = cursor
        lengths[k] = crops.shape[0]
        cursor += crops.shape[0]

    all_crops = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
    if album_mean is not None:
        mean_f32 = np.asarray(album_mean, dtype=np.float32)
        all_crops = all_crops - mean_f32
        all_crops = all_crops / np.maximum(np.linalg.norm(all_crops, axis=1, keepdims=True), 1e-6)
    else:
        mean_f32 = None

    per_bank_ranked = {}
    best_overall = {}
    for name, matrix in bank.items():
        m = matrix.astype(np.float32, copy=False)
        if mean_f32 is not None:
            m = m - mean_f32
            m = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)

        # (total_crops, bank_crops) -> max per crop -> max per image via reduceat
        crop_max = (all_crops @ m.T).max(axis=1)
        raw_vals = np.maximum.reduceat(crop_max, offsets).astype(np.float64)

        mu = float(raw_vals.mean())
        sd = max(float(raw_vals.std()), 1e-4)
        z_vals = (raw_vals - mu) / sd

        bank_rows = []
        for k, image_id in enumerate(deferred_ids):
            crop_box = None
            if boxes_by_id and image_id in boxes_by_id:
                boxes = boxes_by_id[image_id]
                start = int(offsets[k])
                local_crop_idx = int(np.argmax(crop_max[start:start + int(lengths[k])]))
                if 0 <= local_crop_idx < len(boxes):
                    crop_box = boxes[local_crop_idx]
            row = {
                'id': image_id,
                'score': round(float(z_vals[k]), 4),
                'raw_cosine': round(float(raw_vals[k]), 4),
                'bank': name,
                'crop_box': crop_box,
            }
            bank_rows.append(row)
            prev = best_overall.get(image_id)
            if prev is None or (row['score'], row['raw_cosine']) > (prev['score'], prev['raw_cosine']):
                best_overall[image_id] = row
        bank_rows.sort(key=lambda r: (-r['score'], -r['raw_cosine'], r['id']))
        per_bank_ranked[name] = bank_rows

    overall = sorted(best_overall.values(), key=lambda r: (-r['score'], -r['raw_cosine'], r['id']))
    if budget is None:
        return overall

    limit = max(1, int(budget))
    selected = []
    seen = set()
    # Reserve a dedicated slice for Every sponsor when shared-merch exemplars exist
    if SHARED_KEY in per_bank_ranked and shared_reserve_fraction > 0:
        shared_quota = max(1, int(round(limit * shared_reserve_fraction)))
        for row in per_bank_ranked[SHARED_KEY]:
            if len(selected) >= shared_quota:
                break
            if row['id'] not in seen:
                seen.add(row['id'])
                selected.append(row)
    for row in overall:
        if len(selected) >= limit:
            break
        if row['id'] not in seen:
            seen.add(row['id'])
            selected.append(row)
    return selected


def select_rescue_candidates(
    stage1_dir,
    stage2_manifest,
    rescue_fraction=0.05,
    max_exemplar_crops=None,
    shared_reserve_fraction=0.35,
):
    """Pick the top rescue_fraction of the album from Stage 1 deferred photos.

    stage2_manifest may be a path to a Stage 2 output directory, a path to an
    attribution-manifest.json file, or an in-memory manifest dict.
    """
    stage1_dir = Path(stage1_dir)
    if isinstance(stage2_manifest, dict):
        manifest = stage2_manifest
    else:
        p = Path(stage2_manifest)
        manifest = _read(p / 'attribution-manifest.json' if p.is_dir() else p)
    rankings = _read(stage1_dir / 'rankings.json')
    embedding_by_id = {r['id']: r['embedding_file'] for r in rankings['images']}
    boxes_by_id = {r['id']: r.get('boxes', []) for r in rankings['images']}
    deferred_ids = [r['id'] for r in manifest['rejected'] if r['route'] == 'stage1_filtered']
    exemplar_ids = [r['id'] for r in manifest['auto_attributed']]
    needed = set(deferred_ids) | set(exemplar_ids)
    features = _load_features_parallel(needed, embedding_by_id)
    if not features:
        return {'exemplar_counts': {}, 'candidates': [], 'deferred_scored': 0, 'rescue_budget': 0}
    album_mean = np.mean(np.stack([f[0] for f in features.values()]), axis=0)
    bank = build_exemplar_bank(manifest, features, max_exemplar_crops)
    limit = max(1, int(round(manifest['album_size'] * rescue_fraction)))
    candidates = rank_deferred(
        deferred_ids,
        features,
        bank,
        album_mean=album_mean,
        boxes_by_id=boxes_by_id,
        budget=limit,
        shared_reserve_fraction=shared_reserve_fraction,
    )
    return {
        'exemplar_counts': {name: int(matrix.shape[0]) for name, matrix in bank.items()},
        'candidates': candidates,
        'deferred_scored': len(deferred_ids),
        'rescue_budget': limit,
    }


def compute_exemplar_zscores(
    anchor_rows,
    target_ids,
    bg_ids,
    stage1_dir,
    min_anchors=2,
    max_exemplar_crops=None,
    max_bg=None,
    fallback_bg_ids=None,
):
    """Compute 1-hop mean-centered regional exemplar z-scores for target_ids.

    Builds per-sponsor anchor banks strictly from sponsors with >= min_anchors distinct
    anchor_rows, normalizes against bg_ids, and returns {photo_id: {sponsor: z_score}}.
    """
    rankings_path = Path(stage1_dir) / 'rankings.json'
    if not rankings_path.exists():
        return {}
    rankings = _read(rankings_path)
    embedding_by_id = {r['id']: r['embedding_file'] for r in rankings['images']}

    valid_targets = [i for i in target_ids if i in embedding_by_id]
    valid_bg = [i for i in bg_ids if i in embedding_by_id]
    if max_bg is not None:
        valid_bg = valid_bg[:max_bg]
    if not valid_bg and fallback_bg_ids:
        valid_bg = [i for i in fallback_bg_ids if i in embedding_by_id]
    if not valid_targets or not valid_bg:
        return {}

    anchor_ids = {r['id'] for r in anchor_rows if r['id'] in embedding_by_id}
    feats = _load_features_parallel(anchor_ids | set(valid_targets) | set(valid_bg), embedding_by_id)
    album_mean = np.mean(np.stack([f[0] for f in feats.values()]), axis=0).astype(np.float32)

    def _center(x):
        c = x - album_mean
        return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-6)

    cfeats = {i: _center(f) for i, f in feats.items()}
    anchors_by_sp = defaultdict(list)
    for r in anchor_rows:
        if r['id'] in cfeats:
            anchors_by_sp[r['primary_sponsors'][0]].append(_select_exemplar_crops(cfeats[r['id']], max_exemplar_crops))
    bank = {sp: np.concatenate(parts, axis=0) for sp, parts in anchors_by_sp.items() if len(parts) >= min_anchors}
    if not bank:
        return {}

    def _stack(ids):
        parts, offsets, cur = [], [], 0
        for i in ids:
            parts.append(cfeats[i])
            offsets.append(cur)
            cur += cfeats[i].shape[0]
        return np.concatenate(parts, axis=0), np.asarray(offsets, dtype=np.int64)

    bg_all, bg_offsets_arr = _stack(valid_bg)
    tgt_all, tgt_offsets_arr = _stack(valid_targets)

    z_by_id = defaultdict(dict)
    for sp, mat in bank.items():
        bg_vals = np.maximum.reduceat((bg_all @ mat.T).max(axis=1), bg_offsets_arr).astype(np.float64)
        mu, sd = float(bg_vals.mean()), max(float(bg_vals.std()), 1e-4)
        vals = np.maximum.reduceat((tgt_all @ mat.T).max(axis=1), tgt_offsets_arr).astype(np.float64)
        zs = (vals - mu) / sd
        for idx_t, pid in enumerate(valid_targets):
            z_by_id[pid][sp] = float(zs[idx_t])
    return dict(z_by_id)


def compute_exemplar_promotion_ids(
    auto_rows,
    review_rows,
    rejected_rows,
    stage1_dir,
    tau_z=2.2,
    delta=0.8,
    min_anchors=2,
    max_exemplar_crops=None,
):
    """Compute pure-CPU 1-hop exemplar promotions (needs_review -> auto_attributed).

    Promotes a high-confidence, non-background, single-primary needs_review photo naming sponsor S
    ONLY when S has >= min_anchors (default 2) original auto_attributed anchors AND this photo's
    mean-centered crop-to-anchor z-score >= tau_z (default 2.2) with margin >= delta (default 0.8)
    over every other sponsor's anchors (1-hop only; no 0-anchor cluster voting).

    Returns sorted list of promoted photo IDs.
    """
    from stage2_sponsor_attribution import INCIDENTAL_CUES

    cand_rev = [
        r for r in review_rows
        if r.get('route') == 'sponsor'
        and r.get('primary_sponsors')
        and len(r['primary_sponsors']) == 1
        and r.get('confidence') == 'high'
        and not r.get('override_used')
        and not r.get('vgr_used')
        and not r.get('burst_only')
        and not r.get('collision')
        and not any(b in str(r.get('evidence') or '').lower() for b in INCIDENTAL_CUES)
    ]
    if not cand_rev:
        return []

    anchor_rows = [r for r in auto_rows if r.get('route') == 'sponsor' and r.get('primary_sponsors')]
    bg_ids = [r['id'] for r in rejected_rows[:150]]
    z_by_id = compute_exemplar_zscores(
        anchor_rows,
        [r['id'] for r in cand_rev],
        bg_ids,
        stage1_dir,
        min_anchors=min_anchors,
        max_exemplar_crops=max_exemplar_crops,
    )

    promoted_ids = set()
    for r in cand_rev:
        sp = r['primary_sponsors'][0]
        z_by_sp = z_by_id.get(r['id'])
        if not z_by_sp or sp not in z_by_sp:
            continue
        z_sp = z_by_sp[sp]
        best_other = max((v for k, v in z_by_sp.items() if k != sp), default=0.0)
        if z_sp >= tau_z and (z_sp - best_other) >= delta:
            promoted_ids.add(r['id'])

    return sorted(promoted_ids)
