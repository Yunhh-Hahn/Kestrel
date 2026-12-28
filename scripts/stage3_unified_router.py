"""Unified Stage 3 fusion & routing layer for Surge sponsor attribution.

Consolidates all post-VLM decision logic into ONE single-pass router with ONE
set of guardrails (eliminating sequential manifest-mutation bugs):
  1) Best VLM judgment per photo (Pass 2C recall escalation > Pass 2A 4B; Pass 2B Lineup
     VGR applied only when not escalated, not opted-out, and never letting Every sponsor
     override a photo with named-sponsor OCR or visual z >= 1.5 evidence).
  2) Optional 9B independent cascade verifier on uncorroborated (f==0) needs_review rows
     (FrugalGPT / SCoOP): prunes 4B hallucinations when 9B outputs none, re-routes when 9B
     confidently identifies a different sponsor, and auto-promotes non-product-hallucination
     4B+9B consensus into auto_attributed.
  3) 1-hop exemplar promotion (needs_review -> auto_attributed) strictly against >= 2
     original verified auto_attributed anchors (tau_z >= 2.2, delta >= 0.8; no burst-only,
     no collision, no 0-anchor cluster voting).
  4) Independent scoped rep-face fusion (when enabled, min_anchor_appearances=3):
     - Builds verified rep face centroids from original auto_attributed anchors only,
       auto-excluding cross-sponsor organizers across auto_attributed + needs_review,
       and never learning from Every sponsor.
     - On needs_review rows with visible branding AND matching rep face (non-background,
       non-collision, non-burst-only): auto-promotes to auto_attributed (two independent
       modalities agreeing; face-only NEVER auto-attributes, respecting AGENTS.md).
     - On rejected/deferred rows with zero visible sponsor evidence: routes verified rep
       face matches strictly into needs_review/<S>/.
  5) Same-camera burst & near-duplicate stack collapsing inside needs_review
     (review_stack_id + review_stack_representative) to cut redundant human clicks.
"""
from collections import Counter
from pathlib import Path
import time

import numpy as np

from stage1_signal_fusion import _load_global_vec, _read_exif_meta
from stage2_inference import read_json
from attribution_policy import (
    GUARD_FLAGS, allowed_sponsor_names, apply_guardrails, can_promote_visible, canon_key,
    direct_owners, folder_counts, has_guard_flags, has_incidental_cue, make_resolver,
    needs_verification, product_target_keys, sponsor_folders, verifier_evidence,
)


PRODUCT_Z_THRESHOLD = 3.0
PRODUCT_SECONDARY_Z_THRESHOLD = 2.5
PRODUCT_COS_FLOOR = 0.65
PRODUCT_MAX_PER_REF = 25


def finalize_manifest(manifest, stage1_dir):
    """Derive export counts and review stacks once, after all routing and warning passes."""
    manifest['folder_counts'] = {
        tier: folder_counts(manifest[tier]) for tier in ('auto_attributed', 'needs_review')
    }
    manifest['needs_review_unique_stacks'] = _assign_review_burst_stacks(manifest['needs_review'], stage1_dir)
    return manifest


def _group_tight_review_bursts(
    ids,
    metadata,
    *,
    destinations,
    stems,
    max_burst_seconds=5.0,
    burst_sim=0.93,
    near_dup_sim=0.96,
):
    """Complete-linkage grouping for near-identical review bursts (no transitive chaining)."""
    def matches(left, right):
        if destinations[left] != destinations[right]:
            return False
        first = metadata.get(left)
        second = metadata.get(right)
        if first is None or second is None:
            return False
        (ti, ci), vi = first
        (tj, cj), vj = second
        sim = float(vi @ vj)
        same_cam = bool(ci and ci == cj and ci != '||')
        close_time = ti is not None and tj is not None and abs(ti - tj) <= max_burst_seconds
        if same_cam and close_time and sim >= burst_sim:
            return True
        if sim >= near_dup_sim:
            if same_cam and ti is not None and tj is not None:
                return close_time or stems[left] == stems[right]
            return True
        return False

    stacks = []
    group_of = {}
    for pid in ids:
        placed = False
        for members in stacks:
            if all(matches(pid, other) for other in members):
                members.append(pid)
                group_of[pid] = members[0]
                placed = True
                break
        if not placed:
            stacks.append([pid])
            group_of[pid] = pid
    return group_of


def _assign_review_burst_stacks(review_rows, stage1_dir):
    """Group same-folder tight burst / near-duplicate photos inside needs_review.

    Assigns `review_stack_id` and `review_stack_representative` to each row in-place.
    Returns count of unique review stacks.
    """
    if not review_rows:
        return 0

    rankings_path = Path(stage1_dir) / 'rankings.json' if stage1_dir else None
    if not rankings_path or not rankings_path.exists():
        for idx, r in enumerate(review_rows, 1):
            r['review_stack_id'] = f'stack_{idx:04d}'
            r['review_stack_representative'] = True
        return len(review_rows)

    rankings = read_json(rankings_path)
    emb_by_id = {x['id']: x['embedding_file'] for x in rankings['images']}

    destinations = {r['id']: frozenset(sponsor_folders(r)) for r in review_rows}
    stems = {r['id']: Path(r['file']).stem.lower() for r in review_rows}
    meta = {}
    for r in review_rows:
        pid = r['id']
        if pid in emb_by_id and not r.get('product_warning'):
            try:
                meta[pid] = (_read_exif_meta(r['file']), _load_global_vec(emb_by_id[pid]))
            except Exception:
                pass

    groups = _group_tight_review_bursts([r['id'] for r in review_rows], meta,
                                        destinations=destinations, stems=stems)
    root_to_name = {}
    for r in review_rows:
        root = groups[r['id']]
        r['review_stack_representative'] = root not in root_to_name
        if root not in root_to_name:
            root_to_name[root] = f'stack_{len(root_to_name) + 1:04d}'
        r['review_stack_id'] = root_to_name[root]
    return len(root_to_name)


def _burst_eligible(built, manifest, raw, blocked):
    ctx = built['compact_context']
    allowed = allowed_sponsor_names(ctx)
    anchors, targets = {}, {}
    for row in manifest['auto_attributed'] + manifest['needs_review'] + manifest['rejected']:
        i, owner = row['id'], row.get('folder')
        rec = raw.get(i, {})
        v = rec.get('parsed') or {}
        if (i in blocked or row.get('named_only_excluded') or row.get('route') == 'stage2_skipped' or rec.get('error') or row.get('review_evidence')
                or has_guard_flags(row, 'collision', 'burst_only', 'rep_face_sim', 'product_warning',
                                   'vgr_used', 'escalated', 'secondary_sponsors')):
            continue
        if row['tier'] == 'rejected' or owner == 'Company unresolved':
            if row.get('primary_sponsors'):
                continue
            unjudged = not rec and (row['route'] == 'stage1_filtered' or
                                    row.get('meta_source') == 'deferred_unassigned')
            missed = (row['tier'] == 'rejected' and row['route'] == 'none' and 'raw' in rec
                      and v.get('route') == 'none' and not v.get('primary_sponsors')
                      and not v.get('secondary_sponsors'))
            if not unjudged and not missed:
                continue
            packet = built['make_packet'](i)
            if not packet.get('shared_hits'):
                targets[i] = row, packet, 2 if missed else 1
            continue
        if (row['route'] != 'sponsor' or owner not in allowed or row['primary_sponsors'] != [owner]):
            continue
        fast = row.get('meta_source') == 'fast_track_positive' and row['tier'] == 'auto_attributed'
        judged = (row.get('meta_source') == 'vlm_4b' and 'raw' in rec and v.get('route') == 'sponsor'
                  and v.get('confidence') == 'high' and v.get('primary_sponsors') == [owner])
        if not (fast or judged):
            continue
        packet = built['make_packet'](i)
        direct = direct_owners(packet)
        if not direct - {owner} and (not fast or owner in direct):
            anchors[i] = owner
    return anchors, targets


def _burst_proposals(built, anchors, targets):
    # Require both a global lead over rival sponsors and local support from the same camera.
    ids = sorted(anchors)
    if not targets or len(set(anchors.values())) < 2:
        return
    stamps = {i: _read_exif_meta(built['file_by_id'][i]) for i in ids}
    paths = built['embedding_by_id']
    vectors = np.stack([_load_global_vec(paths[i]) for i in ids])
    for i, (row, packet, minimum) in targets.items():
        ts, camera = _read_exif_meta(row['file'])
        if ts is None or not camera or camera == '||':
            continue
        local = [k for k, j in enumerate(ids) if stamps[j][1] == camera and stamps[j][0] is not None
                 and abs(ts - stamps[j][0]) <= 45]
        if len(local) < minimum:
            continue
        scores = vectors @ _load_global_vec(paths[i])
        owner = anchors[ids[int(scores.argmax())]]
        if direct_owners(packet) - {owner}:
            continue
        rival = max(s for j, s in zip(ids, scores) if anchors[j] != owner)
        if scores.max() - rival < .05:
            continue
        refs = [k for k in local if scores[k] >= .80]
        if len(refs) < minimum or any(anchors[ids[k]] != owner for k in refs):
            continue
        refs.sort(key=lambda k: -scores[k])
        yield dict(id=i, owner=owner, anchors=[ids[k] for k in refs],
                   similarity=float(scores[refs[0]]), margin=float(scores.max() - rival),
                   seconds_apart=abs(ts - stamps[ids[refs[0]]][0]))


def recover_bursts(built, manifest, raw, blocked):
    """Single-hop same-camera burst suggestions (built into Stage 3, Review-only)."""
    start = time.monotonic()
    anchors, targets = _burst_eligible(built, manifest, raw, blocked)
    proposals = list(_burst_proposals(built, anchors, targets))
    used, added = set(), set()
    named = 0
    review = manifest['needs_review']
    # Limit each source photo to one suggestion. Never learn from newly suggested photos.
    for hit in sorted(proposals, key=lambda h: (-h['similarity'], h['id'])):
        i, owner = hit['id'], hit['owner']
        row = targets[i][0]
        if used.intersection(hit['anchors']):
            continue
        used.update(hit['anchors'])
        trace = dict(hit, reason='same_camera_burst', previous_route=row['route'],
                     previous_tier=row['tier'], previous_evidence=row.get('evidence'))
        if row['tier'] == 'rejected':
            review.append(row)
            added.add(i)
        else:
            named += 1
        row.update(tier='needs_review', route='sponsor', folder=owner, primary_sponsors=[owner],
                   confidence='low', meta_source='burst_review', review_evidence=trace,
                   evidence=f'A similar {owner} photo was taken on the same camera within 45 seconds. '
                            'Check that this photo also shows the sponsor.')
    if added:
        manifest['rejected'] = [r for r in manifest['rejected'] if r['id'] not in added]
    return dict(anchors=len(anchors), eligible=len(targets), proposed=len(proposals), added=len(added),
                named=named, seconds=time.monotonic() - start)


def score_verified_product_z(
    stage1_dir,
    built,
    cctx,
    *,
    z_threshold=PRODUCT_Z_THRESHOLD,
    cos_floor=PRODUCT_COS_FLOOR,
    secondary_z_threshold=PRODUCT_SECONDARY_Z_THRESHOLD,
    max_per_ref=PRODUCT_MAX_PER_REF,
):
    """Compute plain per-reference album z-scores against verified product references.

    Returns (hits_by_id, meta) where hits_by_id maps photo_id to a list of dicts:
    {'sponsor', 'z', 'cos', 'crop', 'variant'}. Never mutates Stage 1 rankings or Stage 3 fusion.
    """
    from deferred_recheck import verified_products

    start = time.monotonic()
    s1 = Path(stage1_dir)
    pc_path = s1 / 'product-candidates.json'
    rk_path = s1 / 'rankings.json'
    embeddings = built['embedding_by_id']
    if not pc_path.is_file() or not rk_path.is_file() or len(embeddings) < 30:
        return {}, {'refs': 0, 'candidates': 0, 'cap_per_ref': None, 'seconds': time.monotonic() - start}

    from stage25_exemplar_rescue import load_crop_features
    refs, owners, variants = verified_products(s1, embeddings, cctx)
    if not refs:
        return {}, {'refs': 0, 'candidates': 0, 'cap_per_ref': None, 'seconds': time.monotonic() - start}
    rankings = read_json(rk_path)
    boxes_by_id = {r['id']: r.get('boxes', []) for r in rankings.get('images', [])}
    ids = list(embeddings)
    gallery = np.stack(refs).astype(np.float32, copy=False).T  # (d, R)

    n_photos = len(ids)
    n_refs = len(refs)
    scores = np.zeros((n_photos, n_refs), dtype=np.float32)
    best_crop_idx = np.zeros((n_photos, n_refs), dtype=np.int32)
    for i, pid in enumerate(ids):
        tiles = load_crop_features(embeddings[pid]).astype(np.float32, copy=False) @ gallery
        cidx = np.argmax(tiles, axis=0)
        best_crop_idx[i] = cidx
        scores[i] = tiles[cidx, np.arange(n_refs)]

    means = scores.mean(axis=0)
    stds = np.maximum(scores.std(axis=0), 1e-4)
    z_mat = (scores - means) / stds
    cap = min(int(max_per_ref), max(10, int(n_photos * 0.03)))
    min_z_keep = min(float(z_threshold), float(secondary_z_threshold))

    hits_by_id = {}
    for j in range(n_refs):
        owner = owners[j]
        variant = variants[j]
        z_col = z_mat[:, j]
        s_col = scores[:, j]
        # Strong tail capped at `cap` per ref; secondary hints (below z_threshold) also capped at `cap`.
        eligible = np.where((z_col >= min_z_keep) & (s_col >= cos_floor))[0]
        ranked_idx = sorted(eligible.tolist(), key=lambda i: (-float(z_col[i]), -float(s_col[i]), ids[i]))
        kept = Counter()
        for i in ranked_idx:
            zv = float(z_col[i])
            sv = float(s_col[i])
            band = 'strong' if zv >= z_threshold else 'secondary'
            if kept[band] >= cap:
                continue
            kept[band] += 1
            pid = ids[i]
            boxes = boxes_by_id.get(pid) or []
            c_idx = int(best_crop_idx[i, j])
            crop = boxes[c_idx] if 0 <= c_idx < len(boxes) else None
            hits_by_id.setdefault(pid, []).append({
                'sponsor': owner,
                'z': zv,
                'cos': sv,
                'crop': crop,
                'variant': variant,
            })

    # Dedupe per photo+sponsor keeping highest (z, cos)
    deduped = {}
    for pid, rows in hits_by_id.items():
        best_by_sp = {}
        for item in rows:
            prev = best_by_sp.get(item['sponsor'])
            if prev is None or (item['z'], item['cos']) > (prev['z'], prev['cos']):
                best_by_sp[item['sponsor']] = item
        deduped[pid] = sorted(best_by_sp.values(), key=lambda x: (-x['z'], -x['cos'], x['sponsor']))

    strong_count = sum(1 for rows in deduped.values() if rows[0]['z'] >= z_threshold)
    return deduped, {
        'refs': n_refs,
        'candidates': strong_count,
        'cap_per_ref': cap,
        'z_threshold': z_threshold,
        'cos_floor': cos_floor,
        'seconds': time.monotonic() - start,
    }


def recover_product_z_review(
    stage1_dir,
    built,
    manifest,
    cctx,
    *,
    hits_by_id=None,
    scorer_meta=None,
    blocked=None,
    z_threshold=PRODUCT_Z_THRESHOLD,
    cos_floor=PRODUCT_COS_FLOOR,
    max_per_ref=PRODUCT_MAX_PER_REF,
):
    """Promote strong verified-product z-score hits strictly into Needs Review.

    Never touches any auto_attributed (Ready) row, any already-named needs_review row,
    or any row in `blocked` (verifier/VGR/failed-recheck rejections).
    """
    blocked_ids = set(blocked or ())
    if hits_by_id is None:
        hits_by_id, meta = score_verified_product_z(
            stage1_dir, built, cctx,
            z_threshold=z_threshold, cos_floor=cos_floor, max_per_ref=max_per_ref,
        )
    else:
        meta = dict(scorer_meta or {})
    start = time.monotonic()
    scoring_seconds = meta.pop('seconds', 0.0)
    allowed = allowed_sponsor_names(cctx)

    review = manifest['needs_review']
    rejected = manifest['rejected']
    added = set()
    named = 0

    for row in review + rejected:
        pid = row['id']
        if (pid in blocked_ids or row.get('named_only_excluded')
                or row.get('route') in ('stage2_skipped', 'verified_none')
                or row.get('folder') not in (None, 'Company unresolved')):
            continue
        hit = next((h for h in hits_by_id.get(pid, ())
                    if h['z'] >= z_threshold and h['cos'] >= cos_floor
                    and h['sponsor'] in allowed and h['sponsor'] not in row.get('model_secondaries', ())), None)
        if not hit:
            continue
        owner = hit['sponsor']
        label = hit.get('variant') or owner
        previous = row['tier']
        row.update(
            tier='needs_review', route='sponsor', folder=owner, primary_sponsors=[owner],
            confidence='low', meta_source='product_z_review', product_match_z=round(hit['z'], 2),
            review_evidence={
                'reason': 'verified_product',
                'z_score': round(hit['z'], 2),
                'cosine': round(hit['cos'], 3),
                'owner': owner,
                'crop': hit['crop'],
                'previous_tier': previous,
                'previous_folder': row.get('folder'),
            },
            evidence=f"Product reference match ({label}, z={hit['z']:.2f}, cos={hit['cos']:.2f}). Confirm this photo shows {owner}.",
        )
        if previous == 'rejected':
            review.append(row)
            added.add(pid)
        else:
            named += 1

    if added:
        manifest['rejected'] = [r for r in rejected if r['id'] not in added]
    recovery_seconds = time.monotonic() - start
    return dict(meta, added=len(added), named=named, scoring_seconds=scoring_seconds,
                recovery_seconds=recovery_seconds, seconds=scoring_seconds + recovery_seconds)


def attach_also_check_suggestions(
    manifest,
    product_z_hits_by_id,
    raw_by_id,
    cctx,
    *,
    canon_key_fn=None,
    z_threshold=PRODUCT_Z_THRESHOLD,
    secondary_z_threshold=PRODUCT_SECONDARY_Z_THRESHOLD,
    cos_floor=PRODUCT_COS_FLOOR,
):
    """Attach non-destructive `also_check` suggestions on named Ready/Review photos.

    Never modifies `tier`, `folder`, `primary_sponsors`, or `secondary_sponsors`.
    """
    if not product_z_hits_by_id:
        return {'annotated': 0, 'suggestions': 0}
    canon_key_fn = canon_key_fn or canon_key
    allowed = allowed_sponsor_names(cctx)

    annotated = 0
    total_suggestions = 0
    for bucket in ('auto_attributed', 'needs_review'):
        for row in manifest.get(bucket, []):
            folder = row.get('folder')
            if folder in (None, 'Company unresolved'):
                continue
            hits = product_z_hits_by_id.get(row['id']) or []
            if not hits:
                continue
            existing = {canon_key_fn(s) for s in (row.get('primary_sponsors') or []) if s}
            existing.add(canon_key_fn(folder))
            # Fused runners-up are not necessarily secondary mentions by the model.
            secondaries = row.get('model_secondaries')
            if secondaries is None:
                parsed = raw_by_id.get(row['id'], {}).get('parsed')
                secondaries = apply_guardrails(parsed, {}, cctx)['secondary_sponsors']
            vlm_secs = {canon_key_fn(s) for s in secondaries}
            suggestions = []
            for h in hits:
                sp_key = canon_key_fn(h['sponsor'])
                if sp_key in existing or h['sponsor'] not in allowed:
                    continue
                if h['cos'] < cos_floor:
                    continue
                if h['z'] >= z_threshold or (sp_key in vlm_secs and h['z'] >= secondary_z_threshold):
                    suggestions.append({
                        'sponsor': h['sponsor'],
                        'z': round(h['z'], 2),
                        'cos': round(h['cos'], 3),
                        'crop': h['crop'],
                        'reason': 'product_reference',
                    })
            if suggestions:
                row['also_check'] = suggestions
                annotated += 1
                total_suggestions += len(suggestions)
    return {'annotated': annotated, 'suggestions': total_suggestions}


def face_photos(packets, deferred_list):
    """Include deferred photos in face matching but respect limited-run exclusions."""
    return {p['id']: p for p in packets + deferred_list if p.get('route') != 'stage2_skipped'}


def face_rescue_report(report, corroborated, promoted, rescued):
    if report is None:
        return None
    return dict(report, corroborated_needs_review=corroborated, promoted_visible_plus_face=promoted,
                rescued_count=sum(rescued.values()), rescued_by_sponsor=dict(rescued))


def verifier_stats(checked=0):
    return dict(checked=checked, pruned=0, promoted=0, rerouted=0, kept=0)


def lineup_pick(record, packet, resolve):
    pick = record.get('lineup_pick')
    if pick == 'Every sponsor':
        if packet.get('ocr_hits') or any(float(v.get('z_score', 0)) >= 1.5
                                         for v in packet.get('visual_top5', [])[:2]):
            return None
        return pick
    return resolve(pick) if pick else None


def shared_route(decision, packet, named_only):
    """Shared merchandise is terminal, including when named-only suppresses it."""
    if named_only:
        return dict(decision, tier='rejected', route='none', folder=None, named_only_excluded=True,
                    primary_sponsors=[], secondary_sponsors=[], corroborated=False)
    if packet.get('burst_only') or not packet.get('shared_hits'):
        return dict(decision, tier='needs_review')
    return decision


def routing_provenance(packet, *decisions):
    guarded = [d for d in decisions if d]
    flags = {k: any(d.get(k) for d in guarded)
             for k in (*GUARD_FLAGS, 'burst_only')}
    flags['burst_only'] |= bool(packet.get('burst_only'))
    # The guard caps deliberate co-primaries too. Only rival evidence is a conflict.
    flags['collision'] = any(
        d.get('collision') and (len(d['primary_sponsors']) <= 1 or any(
            sp not in d['primary_sponsors'] and int(n) >= 2
            for sp, n in (packet.get('family_counts') or {}).items()))
        for d in guarded
    )
    flags['model_secondaries'] = list(dict.fromkeys(
        sp for d in guarded for sp in d.get('secondary_sponsors', [])))
    return flags


def route_and_fuse_album(
    *,
    schema_version,
    album_size,
    packets,
    deferred_list,
    raw_by_id,
    vgr_by_id,
    esc_by_id,
    cctx,
    verify_by_id=None,
    stage1_dir=None,
    named_only=False,
    fusion_mode='meta',
    meta_model=None,
    review_threshold_override=None,
    enable_exemplar_promotion=True,
    exemplar_tau_z=2.2,
    exemplar_delta=0.8,
    exemplar_min_anchors=2,
    enable_rep_face_fusion=False,
    independent_merch_anchors=False,
    rep_face_min_anchors=3,
    face_embs_by_id=None,
    face_backend=None,
    face_thresholds=None,
    face_cache_dir=None,
    rep_headshots_path=None,
    apply_guardrails_fn=None,
    canon_key_fn=None,
):
    """Single-pass Stage 3 fusion & routing over all Stage 1 + Stage 2 independent signals.

    When fusion_mode == 'meta' (default), uses the single Level-2 L2-regularized
    late-fusion meta-classifier + Conformal Risk Control thresholds (stage3_meta_fusion.py).
    When fusion_mode == 'rules', runs the deterministic rule-based fallback.
    Returns (manifest_dict, stage3_report_dict). Call finalize_manifest after recovery.
    """
    if fusion_mode == 'meta':
        from stage3_meta_fusion import route_album_with_meta_fusion
        return route_album_with_meta_fusion(
            schema_version=schema_version,
            album_size=album_size,
            packets=packets,
            deferred_list=deferred_list,
            raw_by_id=raw_by_id,
            vgr_by_id=vgr_by_id,
            esc_by_id=esc_by_id,
            verify_by_id=verify_by_id,
            cctx=cctx,
            stage1_dir=stage1_dir,
            named_only=named_only,
            enable_exemplar_promotion=enable_exemplar_promotion,
            enable_rep_face_fusion=enable_rep_face_fusion,
            independent_merch_anchors=independent_merch_anchors,
            rep_face_min_anchors=rep_face_min_anchors,
            face_embs_by_id=face_embs_by_id,
            face_backend=face_backend,
            face_thresholds=face_thresholds,
            face_cache_dir=face_cache_dir,
            rep_headshots_path=rep_headshots_path,
            meta_model=meta_model,
            review_threshold_override=review_threshold_override,
            apply_guardrails_fn=apply_guardrails_fn,
            canon_key_fn=canon_key_fn,
        )

    t0 = time.monotonic()
    apply_guardrails_fn = apply_guardrails_fn or apply_guardrails
    canon_key_fn = canon_key_fn or canon_key
    prod_targets = product_target_keys(cctx, canon_key_fn)
    resolve = make_resolver(cctx)
    esc_by_id = esc_by_id or {}
    verify_by_id = verify_by_id or {}
    pkt_by_id = {p['id']: p for p in packets}

    auto_rows, review_rows, rejected_rows, invalid_rows = [], [], [], []
    for pkt in packets:
        pid = pkt['id']
        rec = esc_by_id[pid] if pid in esc_by_id else raw_by_id[pid]
        dec = apply_guardrails_fn(rec.get('parsed'), pkt, cctx)
        evidence = (rec.get('parsed') or {}).get('evidence')
        source = 'vlm_9b' if pid in esc_by_id else rec.get('provenance') or 'vlm_4b'
        if rec.get('fast_track_positive'):
            source = 'fast_track_positive'
        vpick = None
        if pid in vgr_by_id and pid not in esc_by_id and dec['route'] in ('none', 'uncertain'):
            vpick = lineup_pick(vgr_by_id[pid], pkt, resolve)
            if vpick:
                shared = vpick == 'Every sponsor'
                dec = dict(dec, tier='needs_review', route='every_sponsor' if shared else 'sponsor',
                           confidence='medium', primary_sponsors=[] if shared else [vpick],
                           folder=vpick, corroborated=True)
                evidence = vgr_by_id[pid].get('crop_marks')
                source = 'vgr'
        if dec['route'] == 'every_sponsor':
            dec = shared_route(dec, pkt, named_only)

        entry = {
            'id': pid,
            'file': pkt['file'],
            'stage1_rank': pkt['stage1_rank'],
            'crop_source': pkt['crop_source'],
            'tier': dec['tier'],
            'route': dec['route'],
            'folder': dec['folder'] or ('Company unresolved' if dec['tier'] == 'needs_review' else None),
            'primary_sponsors': dec['primary_sponsors'],
            'secondary_sponsors': dec['secondary_sponsors'],
            'evidence': evidence,
            'confidence': dec.get('confidence', (rec.get('parsed') or {}).get('confidence')),
            'corroborated': dec['corroborated'],
            'family_count': dec.get('family_count', 0),
            **routing_provenance(pkt, dec),
            'meta_source': source,
            'vgr_used': bool(vpick),
            'vgr_candidate': vpick,
            'named_only_excluded': dec.get('named_only_excluded', False),
            'escalated': pid in esc_by_id,
        }
        if dec['tier'] == 'auto_attributed':
            auto_rows.append(entry)
        elif dec['tier'] == 'needs_review':
            review_rows.append(entry)
        elif dec['tier'] == 'rejected':
            rejected_rows.append(entry)
        else:
            invalid_rows.append(entry)

    for d in deferred_list:
        rejected_rows.append({
            'id': d['id'],
            'file': d['file'],
            'stage1_rank': d['stage1_rank'],
            'crop_source': 'none',
            'tier': 'rejected',
            'route': d.get('route', 'stage1_filtered'),
            'meta_source': d.get('route', 'stage1_filtered'),
            'folder': None,
            'primary_sponsors': [],
            'secondary_sponsors': [],
            'evidence': None,
            'confidence': None,
            'corroborated': False,
            'family_count': 0,
            'collision': False,
            'burst_only': False,
            'override_used': False,
            'host_guard_triggered': False,
            'off_list_rejected': False,
            'vgr_used': False,
            'vgr_candidate': None,
            'escalated': False,
        })

    # Snapshot original verified auto_attributed anchors BEFORE downstream promotions
    orig_auto_sponsor_rows = [
        r for r in auto_rows
        if r.get('route') == 'sponsor' and r.get('primary_sponsors')
        and not has_guard_flags(r)
    ]

    # Signal 1b: Independent 9B Cascade Verifier on uncorroborated (f==0) needs_review slice
    verify_stats = verifier_stats()
    if verify_by_id and review_rows:
        next_rev = []
        for r in review_rows:
            pid = r['id']
            if pid in verify_by_id and needs_verification(r):
                vrec = verify_by_id[pid]
                pkt = pkt_by_id.get(pid, {})
                vparsed = vrec.get('parsed')
                if isinstance(vparsed, dict):
                    verify_stats['checked'] += 1
                    vdec = apply_guardrails_fn(vparsed, pkt, cctx)
                    v_route = vdec['route']
                    v_prim = vdec.get('primary_sponsors') or []
                    v_conf = vdec.get('confidence', vparsed.get('confidence', 'low'))
                    r.update(routing_provenance(pkt, r, vdec))
                    v_ev = str(vparsed.get('evidence') or '')
                    orig_sp = r['primary_sponsors'][0]
                    orig_sp_k = canon_key_fn(orig_sp)
                    has_s1_ocr, orig_vis_z = verifier_evidence(pkt, orig_sp_k, canon_key_fn)
                    if v_route == 'every_sponsor':
                        shared = shared_route(vdec, pkt, named_only)
                        row = dict(r, **shared, evidence=v_ev, meta_source='vlm_9b', verified_rerouted=True)
                        (rejected_rows if named_only else auto_rows if shared['tier'] == 'auto_attributed'
                         else next_rev).append(row)
                        verify_stats['rerouted'] += 1
                        continue
                    if v_route == 'none':
                        if has_s1_ocr or orig_vis_z >= 1.5:
                            next_rev.append(dict(r, verified_kept=True, verifier_evidence=v_ev))
                            verify_stats['kept'] += 1
                            continue
                        rejected_rows.append(dict(
                            r,
                            tier='rejected',
                            route='verified_none',
                            folder=None,
                            primary_sponsors=[],
                            secondary_sponsors=[],
                            verified_pruned=True, meta_source='vlm_9b',
                            verifier_evidence=v_ev,
                        ))
                        verify_stats['pruned'] += 1
                        continue
                    if v_route == 'sponsor' and v_prim:
                        v_sp = v_prim[0]
                        is_bg = has_incidental_cue(v_ev) or has_incidental_cue(r.get('evidence'))
                        if canon_key_fn(v_sp) == orig_sp_k:
                            # Check product-mapping hallucination guard before auto-promoting 4B+9B consensus
                            is_prod_target = orig_sp_k in prod_targets
                            vis_z = next(
                                (float(v.get('z_score', 0.0)) for v in pkt.get('visual_top5', []) if v['owner'] == orig_sp),
                                -9.0,
                            )
                            prod_sim = max(
                                (float(p.get('similarity', 0.0)) for p in pkt.get('product_hits', []) if p['owner'] == orig_sp),
                                default=0.0,
                            )
                            safe_prod = (not is_prod_target) or (prod_sim >= 0.55) or (vis_z >= 1.5)
                            if (
                                v_conf == 'high'
                                and r.get('confidence') == 'high'
                                and len(r['primary_sponsors']) == 1
                                and len(v_prim) == 1
                                and not is_bg
                                and not r.get('collision')
                                and not r.get('burst_only')
                                and safe_prod
                            ):
                                auto_rows.append(dict(
                                    r,
                                    tier='auto_attributed',
                                    corroborated=True,
                                    verified_promoted=True, meta_source='vlm_consensus',
                                    verifier_evidence=v_ev,
                                ))
                                verify_stats['promoted'] += 1
                                continue
                            next_rev.append(dict(r, verified_kept=True, verifier_evidence=v_ev))
                            verify_stats['kept'] += 1
                            continue
                        if v_conf == 'high':
                            next_rev.append(dict(
                                r,
                                folder=v_sp,
                                primary_sponsors=v_prim,
                                secondary_sponsors=vdec.get('secondary_sponsors', []),
                                evidence=v_ev,
                                confidence=v_conf,
                                verified_rerouted=True, meta_source='vlm_9b',
                            ))
                            verify_stats['rerouted'] += 1
                            continue
            next_rev.append(r)
        review_rows = next_rev

    # Signal 2: 1-hop exemplar promotion (strictly against >= min_anchors original anchors)
    exemplar_promoted_ids = []
    if enable_exemplar_promotion and stage1_dir is not None and review_rows and orig_auto_sponsor_rows:
        from stage25_exemplar_rescue import compute_exemplar_promotion_ids
        exemplar_promoted_ids = compute_exemplar_promotion_ids(
            orig_auto_sponsor_rows,
            review_rows,
            rejected_rows,
            stage1_dir,
            tau_z=exemplar_tau_z,
            delta=exemplar_delta,
            min_anchors=exemplar_min_anchors,
        )
        if exemplar_promoted_ids:
            pset = set(exemplar_promoted_ids)
            next_rev = []
            for r in review_rows:
                if r['id'] in pset:
                    auto_rows.append(dict(r, tier='auto_attributed', exemplar_promoted=True))
                else:
                    next_rev.append(r)
            review_rows = next_rev

    # Signal 3: Independent scoped rep-face fusion (never feeds VLM prompt; face-only never auto-attributes)
    rep_face_report = None
    if enable_rep_face_fusion:
        from rep_face_rescue import representative_matches
        reviews = [r for r in review_rows if r['route'] == 'sponsor' and r['primary_sponsors']]
        photos = face_photos(packets, deferred_list)
        hits, rep_face_report = representative_matches(
            orig_auto_sponsor_rows, reviews, photos, raw_by_id, cctx, stage1_dir, rep_face_min_anchors,
            face_embs_by_id, face_backend, face_thresholds, face_cache_dir, rep_headshots_path,
        )
        corroborated = promoted = 0
        next_rev = []
        for row in review_rows:
            hit = hits.get(row['id'])
            if (hit and row['route'] in ('sponsor', 'safety_floor_override')
                    and row['primary_sponsors'] and hit[0] == row['primary_sponsors'][0]):
                corroborated += 1
                row.update(rep_face_corroborated=True, rep_face_sim=round(hit[1], 4), rep_face_anchors=hit[2])
                if can_promote_visible(row):
                    row.update(tier='auto_attributed', corroborated=True, rep_face_promoted=True)
                    auto_rows.append(row)
                    promoted += 1
                    continue
            next_rev.append(row)
        review_rows = next_rev

        rescued = Counter()
        remaining = []
        for row in rejected_rows:
            hit = hits.get(row['id'])
            if (not hit or row.get('verified_pruned') or row.get('named_only_excluded')
                    or row['route'] == 'stage2_skipped' or hit[0] in row.get('model_secondaries', ())):
                remaining.append(row)
                continue
            owner, sim, count = hit
            rescued[owner] += 1
            row.update(tier='needs_review', route='rep_face_match', meta_source='rep_face_match',
                       folder=owner, primary_sponsors=[owner], secondary_sponsors=[],
                       evidence=f"Matched verified {owner} representative face ({rep_face_report['backend']}, cosine={sim:.2f}, anchors={count}).",
                       confidence='medium', corroborated=False, rep_face_sim=round(sim, 4), rep_face_anchors=count)
            review_rows.append(row)
        rejected_rows = remaining
        rep_face_report = face_rescue_report(rep_face_report, corroborated, promoted, rescued)

    manifest = {
        'fusion_mode': 'rules',
        'schema': schema_version,
        'event': cctx.get('event', 'Event'),
        'album_size': album_size,
        'shortlist_count': len(packets),
        'auto_attributed': auto_rows,
        'needs_review': review_rows,
        'rejected': rejected_rows,
        'invalid': invalid_rows,
    }
    report = {
        'verifier_9b': verify_stats,
        'exemplar_promoted_ids': exemplar_promoted_ids,
        'exemplar_promoted_count': len(exemplar_promoted_ids),
        'rep_face_rescue': rep_face_report,
        'seconds': round(time.monotonic() - t0, 2),
    }
    return manifest, report
