"""Nominate skipped photos for independent inspection and keep the trigger for Review."""
import hashlib
import json
from pathlib import Path

import numpy as np


def verified_products(stage1_dir, embeddings, context):
    """Return the verified reference vectors and owners shared by both Review checks."""
    path = Path(stage1_dir) / 'product-candidates.json'
    if not path.is_file():
        return [], []
    from stage25_exemplar_rescue import load_crop_features

    mappings = context.get('product_mappings') or {}
    allowed = set(context['sponsors']) - set(context.get('opt_out_sponsors', []))
    refs, owners = [], []
    for ref in json.loads(path.read_text()).get('references', []):
        brand = ref.get('product_brand')
        if (ref.get('kind') != 'product' or not ref.get('visually_verified')
                or ref.get('name') not in allowed
                or (brand and mappings.get(brand) != ref['name'])):
            continue
        if any(ref.get(key) in embeddings for key in ('sha256', 'source_id', 'source_sha256')):
            raise ValueError('Product reference overlaps album')
        source = Path(ref['embedding_file'])
        if hashlib.sha256(source.read_bytes()).hexdigest() != ref['embedding_sha256']:
            raise ValueError('Changed product reference embedding')
        refs.append(load_crop_features(source)[0])
        owners.append(ref['name'])
    return refs, owners


def product_matches(stage1_dir, embeddings, deferred_ids, context, *, with_support=False):
    """Return owner and z-score, optionally followed by the winning reference's local crop count."""
    if len(deferred_ids) < 50:
        return {}
    from stage25_exemplar_rescue import load_crop_features

    refs, owners = verified_products(stage1_dir, embeddings, context)
    if not refs:
        return {}
    gallery = np.stack(refs).T
    # The full photo can nominate a recheck but cannot count as a supporting crop.
    support = {}

    def maxima(i):
        tiles = load_crop_features(embeddings[i]) @ gallery
        if with_support:
            support[i] = np.count_nonzero(tiles[1:] >= .50, axis=0)
        return tiles.max(axis=0)

    scores = np.stack([maxima(i) for i in deferred_ids])
    z = (scores - scores.mean(axis=0)) / np.maximum(scores.std(axis=0), 1e-4)
    eligible = np.where(scores >= 0.50, z, -np.inf)
    matches = {}
    for i, row in zip(deferred_ids, eligible):
        j = int(row.argmax())
        if row[j] >= 5.0:
            matches[i] = owners[j], float(row[j])
            if with_support:
                matches[i] += (int(support[i][j]),)
    return matches


def _repeat_matches(eligible, packets, raw, faces, thresholds, context, guard):
    """Find repeat appearances for rechecks and low-confidence Review suggestions.

    This temporary index can include high-confidence Review photos. It must never
    enter Stage 3, which builds its own stricter bank from automatic anchors.
    """
    from rep_face_rescue import build_rep_face_bank, flatten_rep_bank, score_face_against_rep_bank

    anchors, others, negatives = [], [], []
    auto, review = [], []
    excluded = {n for k in ('host_names', 'organizer_names', 'opt_out_sponsors')
                for n in context.get(k, [])}
    for p in packets:
        pid = p['id']
        rec = raw[pid]
        parsed = rec.get('parsed') or {}
        if parsed.get('route') == 'none':
            negatives.append(pid)
            continue
        dec = guard(parsed, p, context)
        if dec['route'] != 'sponsor' or not dec.get('primary_sponsors'):
            continue
        row = dict(dec, id=pid)
        (auto if dec['tier'] == 'auto_attributed' else review).append(row)
        if ('raw' in rec and parsed.get('route') == 'sponsor' and parsed.get('confidence') == 'high'
                and len(dec['primary_sponsors']) == 1 and not dec.get('collision')
                and dec['primary_sponsors'][0] not in excluded):
            anchors.append(row)
        else:
            others.append(row)
    bank = build_rep_face_bank(
        anchors, faces, min_anchor_appearances=2,
        rep_cluster_sim=max(.55, thresholds['rep_cluster_sim']),
        cross_sponsor_reject_sim=thresholds['cross_sponsor_reject_sim'],
        extra_cross_sponsor_rows=others, negative_face_ids=negatives,
    )
    if not bank:
        return {}
    # Don't spend the VLM budget on faces the regular three-anchor pass can already route.
    regular = build_rep_face_bank(
        auto, faces, min_anchor_appearances=3, rep_cluster_sim=thresholds['rep_cluster_sim'],
        cross_sponsor_reject_sim=thresholds['cross_sponsor_reject_sim'],
        extra_cross_sponsor_rows=review, negative_face_ids=negatives,
    )
    verified = flatten_rep_bank(regular) if regular else None
    flat = flatten_rep_bank(bank)
    scores = {}
    for pid in eligible:
        hit = score_face_against_rep_bank(faces.get(pid), *flat, max(.75, thresholds['match_sim']),
                                          thresholds['margin_min'])
        if not hit or not hit[4]:
            continue
        if verified:
            current = score_face_against_rep_bank(faces.get(pid), *verified, thresholds['match_sim'],
                                                  thresholds['margin_min'])
            if current and current[4]:
                continue
        scores[pid] = hit[0], hit[1], int(hit[3])
    return scores


def select_rechecks(stage1_dir, built, packets, deferred, raw, guard, faces=None, thresholds=None):
    """Keep nominations in selection order, separate from prompts and fusion inputs."""
    deferred_ids = [r['id'] for r in deferred]
    pending = set(deferred_ids)
    eligible = [p['id'] for p in built['shortlist_packets'] if p['id'] in pending]
    budget = int(built['album_size'] * .015)
    if not eligible or not budget:
        return {}, {'budget': budget, 'product': 0, 'repeat': 0}
    ctx = built['compact_context']
    products = product_matches(stage1_dir, built['embedding_by_id'], deferred_ids, ctx, with_support=True)
    repeats = (_repeat_matches(eligible, packets, raw, faces, thresholds, ctx, guard)
               if faces else {})
    # Support only matters after an unsuccessful recheck. Preserve the original order and budget.
    ids = sorted((i for i in eligible if i in products or i in repeats),
                 key=lambda i: (products[i][1] if i in products else 0,
                                repeats[i][1] if i in repeats else 0), reverse=True)[:budget]
    signals = {'product': products, 'repeat': repeats}
    nominations = {i: {kind: hits[i] for kind, hits in signals.items() if i in hits} for i in ids}
    counts = {kind: sum(i in hits for i in ids) for kind, hits in signals.items()}
    return nominations, dict(budget=budget, **counts)
