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
from stage2_sponsor_attribution import INCIDENTAL_CUES, folder_counts


def _assign_review_burst_stacks(review_rows, stage1_dir):
    """Group same-folder burst / near-duplicate photos inside needs_review.

    Assigns `review_stack_id` and `review_stack_representative` to each row in-place.
    Returns count of unique review stacks.
    """
    if not review_rows:
        return 0
    if stage1_dir is None:
        for idx, r in enumerate(review_rows, 1):
            r['review_stack_id'] = f'stack_{idx:04d}'
            r['review_stack_representative'] = True
        return len(review_rows)

    import json
    from stage1_signal_fusion import _load_global_vec, _read_exif_meta

    rankings_path = Path(stage1_dir) / 'rankings.json'
    if not rankings_path.exists():
        for idx, r in enumerate(review_rows, 1):
            r['review_stack_id'] = f'stack_{idx:04d}'
            r['review_stack_representative'] = True
        return len(review_rows)

    rankings = json.loads(rankings_path.read_text())
    emb_by_id = {x['id']: x['embedding_file'] for x in rankings['images']}

    meta = {}
    for r in review_rows:
        pid = r['id']
        if pid in emb_by_id:
            try:
                meta[pid] = (_read_exif_meta(r['file']), _load_global_vec(emb_by_id[pid]))
            except Exception:
                pass

    parent = {r['id']: r['id'] for r in review_rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(review_rows)):
        ri = review_rows[i]
        mi = meta.get(ri['id'])
        if mi is None:
            continue
        (ti, ci), vi = mi
        for j in range(i + 1, len(review_rows)):
            rj = review_rows[j]
            if ri['folder'] != rj['folder']:
                continue
            mj = meta.get(rj['id'])
            if mj is None:
                continue
            (tj, cj), vj = mj
            sim = float(vi @ vj)
            same_burst = (
                ci and ci == cj and ci != '||'
                and ti is not None and tj is not None
                and abs(ti - tj) <= 45.0 and sim >= 0.80
            )
            near_dup = sim >= 0.88
            if same_burst or near_dup:
                parent[find(ri['id'])] = find(rj['id'])

    root_to_name = {}
    seen_roots = set()
    for r in review_rows:
        root = find(r['id'])
        if root not in root_to_name:
            root_to_name[root] = f'stack_{len(root_to_name) + 1:04d}'
        r['review_stack_id'] = root_to_name[root]
        r['review_stack_representative'] = root not in seen_roots
        seen_roots.add(root)
    return len(root_to_name)


def _burst_direct(packet):
    return {hit['owner'] for k in ('ocr_hits', 'product_hits') for hit in packet[k]}


def _burst_eligible(built, manifest, raw, blocked):
    ctx = built['compact_context']
    banned = {s.casefold() for k in ('host_names', 'organizer_names', 'opt_out_sponsors')
              for s in ctx.get(k, []) if isinstance(s, str)}
    allowed = {s for s in ctx['sponsors'] if s.casefold() not in banned and s != 'Every sponsor'}
    anchors, targets = {}, {}
    for row in manifest['auto_attributed'] + manifest['needs_review'] + manifest['rejected']:
        i, owner = row['id'], row.get('folder')
        rec = raw.get(i, {})
        v = rec.get('parsed') or {}
        if (i in blocked or rec.get('error') or row.get('review_evidence')
                or any(row.get(k) for k in ('override_used', 'host_guard_triggered', 'off_list_rejected',
                                            'collision', 'burst_only', 'rep_face_sim', 'product_warning',
                                            'vgr_used', 'escalated', 'secondary_sponsors'))):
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
        direct = _burst_direct(packet)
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
        if _burst_direct(packet) - {owner}:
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


def recover_bursts(stage1_dir, built, manifest, raw, blocked):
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
    if added or named:
        manifest['rejected'] = [r for r in manifest['rejected'] if r['id'] not in added]
        manifest['folder_counts']['needs_review'] = folder_counts(review)
        manifest['needs_review_unique_stacks'] = _assign_review_burst_stacks(review, stage1_dir)
    return dict(anchors=len(anchors), eligible=len(targets), proposed=len(proposals), added=len(added),
                named=named, seconds=time.monotonic() - start)


def score_verified_product_z(
    stage1_dir,
    built,
    cctx,
    *,
    z_threshold=3.0,
    cos_floor=0.65,
    secondary_z_threshold=2.5,
    max_per_ref=25,
):
    """Compute plain per-reference album z-scores against verified product references.

    Returns (hits_by_id, meta) where hits_by_id maps photo_id to a list of dicts:
    {'sponsor', 'z', 'cos', 'crop', 'variant'}. Never mutates Stage 1 rankings or Stage 3 fusion.
    """
    import hashlib
    import json
    from stage25_exemplar_rescue import load_crop_features

    start = time.monotonic()
    s1 = Path(stage1_dir)
    pc_path = s1 / 'product-candidates.json'
    rk_path = s1 / 'rankings.json'
    embeddings = built.get('embedding_by_id') or {}
    if not pc_path.is_file() or not rk_path.is_file() or len(embeddings) < 30:
        return {}, {'refs': 0, 'candidates': 0, 'seconds': time.monotonic() - start}

    mappings = cctx.get('product_mappings') or {}
    allowed = set(cctx.get('sponsors') or []) - set(cctx.get('opt_out_sponsors') or [])
    refs, owners, variants = [], [], []
    for ref in json.loads(pc_path.read_text()).get('references', []):
        brand = ref.get('product_brand')
        if (ref.get('kind') != 'product' or not ref.get('visually_verified')
                or ref.get('name') not in allowed
                or (brand and mappings.get(brand) != ref['name'])):
            continue
        if any(ref.get(k) in embeddings for k in ('sha256', 'source_id', 'source_sha256')):
            raise ValueError('Product reference overlaps album')
        source = Path(ref['embedding_file'])
        if hashlib.sha256(source.read_bytes()).hexdigest() != ref['embedding_sha256']:
            raise ValueError('Changed product reference embedding')
        refs.append(load_crop_features(source)[0])
        owners.append(ref['name'])
        variants.append(ref.get('variant') or '')

    if not refs:
        return {}, {'refs': 0, 'candidates': 0, 'seconds': time.monotonic() - start}

    rankings = json.loads(rk_path.read_text())
    boxes_by_id = {r['id']: r.get('boxes', []) for r in rankings.get('images', [])}
    ids = [pid for pid in embeddings if pid in boxes_by_id or pid in embeddings]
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
        strong_kept = 0
        for i in ranked_idx:
            zv = float(z_col[i])
            sv = float(s_col[i])
            if zv >= z_threshold:
                if strong_kept >= cap:
                    continue
                strong_kept += 1
            elif strong_kept >= cap:
                continue
            pid = ids[i]
            boxes = boxes_by_id.get(pid) or []
            c_idx = int(best_crop_idx[i, j])
            crop = boxes[c_idx] if 0 <= c_idx < len(boxes) else None
            hits_by_id.setdefault(pid, []).append({
                'sponsor': owner,
                'z': round(zv, 2),
                'cos': round(sv, 3),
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
    raw,
    cctx,
    *,
    hits_by_id=None,
    z_threshold=3.0,
    cos_floor=0.65,
    max_per_ref=25,
):
    """Promote strong verified-product z-score hits strictly into Needs Review.

    Never touches any auto_attributed (Ready) row or any already-named needs_review row.
    """
    start = time.monotonic()
    if hits_by_id is None:
        hits_by_id, meta = score_verified_product_z(
            stage1_dir, built, cctx,
            z_threshold=z_threshold, cos_floor=cos_floor, max_per_ref=max_per_ref,
        )
    else:
        meta = {
            'refs': len({h.get('variant') or h['sponsor'] for rows in hits_by_id.values() for h in rows}),
            'candidates': sum(1 for rows in hits_by_id.values() if rows and rows[0]['z'] >= z_threshold),
        }

    review = manifest['needs_review']
    rejected = manifest['rejected']
    added = set()
    named = 0

    def _top_hit(pid):
        rows = hits_by_id.get(pid) or []
        for h in rows:
            if h['z'] >= z_threshold and h['cos'] >= cos_floor:
                return h
        return None

    for row in review:
        if row.get('folder') not in (None, 'Company unresolved'):
            continue
        hit = _top_hit(row['id'])
        if not hit:
            continue
        owner = hit['sponsor']
        label = hit['variant'] or owner
        row.update(
            tier='needs_review',
            route='sponsor',
            folder=owner,
            primary_sponsors=[owner],
            confidence='low',
            meta_source='product_z_review',
            product_match_z=hit['z'],
            review_evidence={
                'reason': 'verified_product',
                'z_score': hit['z'],
                'cosine': hit['cos'],
                'owner': owner,
                'crop': hit['crop'],
                'previous_folder': row.get('folder'),
            },
            evidence=f"Product reference match ({label}, z={hit['z']:.2f}, cos={hit['cos']:.2f}). Confirm this photo shows {owner}.",
        )
        named += 1

    for row in rejected:
        hit = _top_hit(row['id'])
        if not hit:
            continue
        owner = hit['sponsor']
        label = hit['variant'] or owner
        row.update(
            tier='needs_review',
            route='sponsor',
            folder=owner,
            primary_sponsors=[owner],
            confidence='low',
            meta_source='product_z_review',
            product_match_z=hit['z'],
            review_evidence={
                'reason': 'verified_product',
                'z_score': hit['z'],
                'cosine': hit['cos'],
                'owner': owner,
                'crop': hit['crop'],
                'previous_tier': 'rejected',
            },
            evidence=f"Product reference match ({label}, z={hit['z']:.2f}, cos={hit['cos']:.2f}). Confirm this photo shows {owner}.",
        )
        review.append(row)
        added.add(row['id'])

    if added or named:
        if added:
            manifest['rejected'] = [r for r in rejected if r['id'] not in added]
        manifest['folder_counts']['needs_review'] = folder_counts(review)
        manifest['needs_review_unique_stacks'] = _assign_review_burst_stacks(review, stage1_dir)

    return dict(meta, added=len(added), named=named, seconds=time.monotonic() - start)


def attach_also_check_suggestions(
    manifest,
    product_z_hits_by_id,
    raw_by_id,
    cctx,
    *,
    canon_key_fn=None,
    z_threshold=3.0,
    secondary_z_threshold=2.5,
    cos_floor=0.65,
):
    """Attach non-destructive `also_check` suggestions on named Ready/Review photos.

    Never modifies `tier`, `folder`, `primary_sponsors`, or `secondary_sponsors`.
    """
    if not product_z_hits_by_id:
        return {'annotated': 0, 'suggestions': 0}
    if canon_key_fn is None:
        from stage2_sponsor_attribution import canon_key
        canon_key_fn = canon_key

    annotated = 0
    total_suggestions = 0
    for bucket in ('auto_attributed', 'needs_review'):
        for row in manifest.get(bucket, []):
            folder = row.get('folder')
            if folder in (None, 'Company unresolved', 'Every sponsor'):
                continue
            hits = product_z_hits_by_id.get(row['id']) or []
            if not hits:
                continue
            existing = {canon_key_fn(s) for s in (row.get('primary_sponsors') or []) if s}
            existing.add(canon_key_fn(folder))
            vlm_secs = {canon_key_fn(s) for s in (row.get('secondary_sponsors') or []) if s}
            suggestions = []
            for h in hits:
                sp_key = canon_key_fn(h['sponsor'])
                if sp_key in existing:
                    continue
                if h['cos'] < cos_floor:
                    continue
                if h['z'] >= z_threshold or (sp_key in vlm_secs and h['z'] >= secondary_z_threshold):
                    suggestions.append({
                        'sponsor': h['sponsor'],
                        'z': h['z'],
                        'cos': h['cos'],
                        'crop': h['crop'],
                        'reason': 'product_reference',
                    })
            if suggestions:
                row['also_check'] = suggestions
                annotated += 1
                total_suggestions += len(suggestions)
    return {'annotated': annotated, 'suggestions': total_suggestions}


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
    Returns (manifest_dict, stage3_report_dict).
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
    if apply_guardrails_fn is None or canon_key_fn is None:
        from stage2_sponsor_attribution import apply_guardrails, canon_key
        apply_guardrails_fn = apply_guardrails_fn or apply_guardrails
        canon_key_fn = canon_key_fn or canon_key

    opt_out = {canon_key_fn(x) for x in cctx.get('opt_out_sponsors', [])}
    prod_targets = {canon_key_fn(v) for v in (cctx.get('product_mappings') or {}).values()}
    esc_set = set(esc_by_id.keys()) if esc_by_id else set()
    verify_by_id = verify_by_id or {}
    pkt_by_id = {p['id']: p for p in packets}

    auto_rows, review_rows, rejected_rows, invalid_rows = [], [], [], []
    for pkt in packets:
        pid = pkt['id']
        rec = esc_by_id[pid] if pid in esc_set else raw_by_id[pid]
        dec = apply_guardrails_fn(rec.get('parsed'), pkt, cctx)
        used_rec = rec
        vgr_used = False
        vgr_cand_name = None

        if pid in vgr_by_id and pid not in esc_set:
            vrec = vgr_by_id[pid]
            vpick = vrec.get('lineup_pick')
            has_named_s1 = bool(pkt.get('ocr_hits')) or any(
                float(v.get('z_score', 0.0)) >= 1.5 for v in pkt.get('visual_top5', [])[:2]
            )
            allow_vgr = bool(vpick) and (
                (vpick == 'Every sponsor' and not named_only and not has_named_s1)
                or (vpick != 'Every sponsor' and canon_key_fn(vpick) not in opt_out)
            )
            if allow_vgr:
                if vpick == 'Every sponsor':
                    dec = {
                        'tier': 'needs_review',
                        'route': 'every_sponsor',
                        'primary_sponsors': [],
                        'secondary_sponsors': [],
                        'folder': 'Every sponsor',
                        'override_used': False,
                        'host_guard_triggered': False,
                        'off_list_rejected': False,
                        'corroborated': True,
                    }
                else:
                    dec = {
                        'tier': 'needs_review',
                        'route': 'sponsor',
                        'primary_sponsors': [vpick],
                        'secondary_sponsors': [],
                        'folder': vpick,
                        'override_used': False,
                        'host_guard_triggered': False,
                        'off_list_rejected': False,
                        'corroborated': True,
                    }
                used_rec = {
                    'parsed': {
                        'evidence': vrec.get('crop_marks'),
                        'confidence': 'medium',
                    }
                }
                vgr_used = True
                vgr_cand_name = vpick

        # Optional named-only mode: drop Every sponsor items so review contains only named sponsors
        if named_only and dec.get('route') == 'every_sponsor':
            dec = {
                'tier': 'rejected',
                'route': 'none',
                'primary_sponsors': [],
                'secondary_sponsors': [],
                'folder': None,
                'override_used': False,
                'host_guard_triggered': False,
                'off_list_rejected': False,
                'corroborated': False,
            }

        entry = {
            'id': pid,
            'file': pkt['file'],
            'stage1_rank': pkt['stage1_rank'],
            'crop_source': pkt['crop_source'],
            'tier': dec['tier'],
            'route': dec['route'],
            'folder': dec['folder'],
            'primary_sponsors': dec['primary_sponsors'],
            'secondary_sponsors': dec['secondary_sponsors'],
            'evidence': (used_rec.get('parsed') or {}).get('evidence'),
            'confidence': (used_rec.get('parsed') or {}).get('confidence'),
            'corroborated': dec['corroborated'],
            'family_count': dec.get('family_count', 0),
            'collision': dec.get('collision', False),
            'burst_only': dec.get('burst_only', False),
            'override_used': dec['override_used'],
            'host_guard_triggered': dec['host_guard_triggered'],
            'off_list_rejected': dec['off_list_rejected'],
            'vgr_used': vgr_used,
            'vgr_candidate': vgr_cand_name,
            'escalated': pid in esc_set,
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
    ]

    # Signal 1b: Independent 9B Cascade Verifier on uncorroborated (f==0) needs_review slice
    verify_stats = {'checked': 0, 'pruned': 0, 'promoted': 0, 'rerouted': 0, 'kept': 0}
    if verify_by_id and review_rows:
        next_rev = []
        for r in review_rows:
            pid = r['id']
            if (
                pid in verify_by_id
                and r.get('route') == 'sponsor'
                and r.get('primary_sponsors')
                and r.get('family_count', 0) == 0
                and not r.get('vgr_used')
                and not r.get('override_used')
            ):
                vrec = verify_by_id[pid]
                pkt = pkt_by_id.get(pid, {})
                vparsed = vrec.get('parsed')
                if isinstance(vparsed, dict):
                    verify_stats['checked'] += 1
                    vdec = apply_guardrails_fn(vparsed, pkt, cctx)
                    v_route = vdec['route']
                    v_prim = vdec.get('primary_sponsors') or []
                    v_conf = vparsed.get('confidence', 'low')
                    v_ev = str(vparsed.get('evidence') or '')
                    orig_sp = r['primary_sponsors'][0]
                    orig_sp_k = canon_key_fn(orig_sp)
                    has_s1_ocr = any(canon_key_fn(h['owner']) == orig_sp_k for h in pkt.get('ocr_hits', []))
                    orig_vis_z = next(
                        (float(v.get('z_score', 0.0)) for v in pkt.get('visual_top5', []) if canon_key_fn(v['owner']) == orig_sp_k),
                        -9.0,
                    )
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
                            verified_pruned=True,
                            verifier_evidence=v_ev,
                        ))
                        verify_stats['pruned'] += 1
                        continue
                    if v_route == 'sponsor' and v_prim:
                        v_sp = v_prim[0]
                        is_bg = any(b in v_ev.lower() for b in INCIDENTAL_CUES) or any(
                            b in str(r.get('evidence') or '').lower() for b in INCIDENTAL_CUES
                        )
                        if canon_key_fn(v_sp) == canon_key_fn(orig_sp):
                            # Check product-mapping hallucination guard before auto-promoting 4B+9B consensus
                            is_prod_target = canon_key_fn(orig_sp) in prod_targets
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
                                    verified_promoted=True,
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
                                verified_rerouted=True,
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
    has_headshot_seeds = False
    if enable_rep_face_fusion and rep_headshots_path:
        from rep_face_rescue import load_headshot_entries
        has_headshot_seeds = bool(load_headshot_entries(rep_headshots_path))
    if enable_rep_face_fusion and (orig_auto_sponsor_rows or has_headshot_seeds):
        ft0 = time.monotonic()
        from rep_face_rescue import (
            FaceEmbedder,
            build_rep_face_bank,
            default_face_thresholds,
            filter_roaming_reps,
            flatten_rep_bank,
            merge_headshot_seeds,
            score_face_against_rep_bank,
        )

        rev_named_rows = [
            r for r in review_rows
            if r.get('route') == 'sponsor' and r.get('primary_sponsors')
        ]
        auto_sp_counts = Counter(
            r['primary_sponsors'][0]
            for r in orig_auto_sponsor_rows
            if canon_key_fn(r['primary_sponsors'][0]) not in opt_out
        )
        has_eligible_sponsor = any(cnt >= rep_face_min_anchors for cnt in auto_sp_counts.values())

        embedder = None
        if face_embs_by_id is None:
            embedder = FaceEmbedder(backend=face_backend or 'auto')
            defs = embedder.default_thresholds
            backend_name = embedder._resolve_backend()
            if has_eligible_sponsor:
                anchor_items = [(r['file'], r['id']) for r in (orig_auto_sponsor_rows + rev_named_rows)]
                face_embs_by_id = embedder.embed_photos_batch(anchor_items, cache_dir=face_cache_dir)
                if embedder.backend is not None:
                    backend_name = embedder.backend
                    defs = default_face_thresholds(backend_name)
            else:
                face_embs_by_id = {}
        else:
            backend_name = face_backend or 'insightface_buffalo_l'
            defs = face_thresholds or default_face_thresholds(backend_name)

        neg_face_ids = [
            pid for pid, rec in raw_by_id.items()
            if isinstance(rec.get('parsed'), dict) and rec['parsed'].get('route') == 'none'
        ]
        rep_bank = (
            build_rep_face_bank(
                orig_auto_sponsor_rows,
                face_embs_by_id,
                min_anchor_appearances=rep_face_min_anchors,
                rep_cluster_sim=defs['rep_cluster_sim'],
                cross_sponsor_reject_sim=defs['cross_sponsor_reject_sim'],
                extra_cross_sponsor_rows=rev_named_rows,
                negative_face_ids=neg_face_ids,
            )
            if has_eligible_sponsor
            else {}
        )
        if has_headshot_seeds:
            if embedder is None:
                embedder = FaceEmbedder(backend=face_backend or 'auto')
            rep_bank, _ = merge_headshot_seeds(
                rep_bank, rep_headshots_path, embedder, cache_dir=face_cache_dir,
            )
            if embedder.backend is not None:
                backend_name = embedder.backend
                defs = default_face_thresholds(backend_name)
        rep_bank = {sp: reps for sp, reps in rep_bank.items() if canon_key_fn(sp) not in opt_out}

        if not rep_bank:
            rep_face_report = {
                'status': 'no_verified_reps',
                'backend': backend_name,
                'rep_sponsors': 0,
                'corroborated_needs_review': 0,
                'promoted_visible_plus_face': 0,
                'rescued_count': 0,
                'seconds': round(time.monotonic() - ft0, 2),
            }
        else:
            if embedder is not None:
                remaining_items = [
                    (r['file'], r['id'])
                    for r in (orig_auto_sponsor_rows + review_rows + rejected_rows)
                    if r['id'] not in face_embs_by_id
                ]
                if remaining_items:
                    face_embs_by_id.update(embedder.embed_photos_batch(remaining_items, cache_dir=face_cache_dir))
            rep_bank = filter_roaming_reps(
                rep_bank,
                face_embs_by_id,
                neg_face_ids,
                cross_sponsor_reject_sim=defs['cross_sponsor_reject_sim'],
            )
            if not rep_bank:
                rep_face_report = {
                    'status': 'no_verified_reps',
                    'backend': backend_name,
                    'rep_sponsors': 0,
                    'corroborated_needs_review': 0,
                    'promoted_visible_plus_face': 0,
                    'rescued_count': 0,
                    'seconds': round(time.monotonic() - ft0, 2),
                }
            if rep_bank:
                rep_sponsors, rep_counts, rep_mat = flatten_rep_bank(rep_bank)

            # 3a. Visible branding + matching rep face -> corroborate and safely auto-promote high-conf clean rows
            if not rep_bank:
                corroborated_rev = 0
                promoted_vis_face = 0
                rescued_rows = []
            else:
                corroborated_rev = 0
                promoted_vis_face = 0
                next_rev = []
                for r in review_rows:
                    if r.get('route') in ('sponsor', 'safety_floor_override') and r.get('primary_sponsors'):
                        hit = score_face_against_rep_bank(
                            face_embs_by_id.get(r['id']),
                            rep_sponsors, rep_counts, rep_mat,
                            defs['match_sim'], defs['margin_min'],
                        )
                        if hit is not None:
                            top_sp, top_sim, _, anc_cnt, passed = hit
                            if passed and top_sp == r['primary_sponsors'][0]:
                                corroborated_rev += 1
                                ev_low = str(r.get('evidence') or '').lower()
                                is_bg = any(b in ev_low for b in INCIDENTAL_CUES)
                                can_promote = (
                                    r.get('route') == 'sponsor'
                                    and r.get('confidence') == 'high'
                                    and len(r['primary_sponsors']) == 1
                                    and not is_bg
                                    and not r.get('collision')
                                    and not r.get('burst_only')
                                    and not r.get('override_used')
                                    and not r.get('vgr_used')
                                )
                                enriched = dict(
                                    r,
                                    rep_face_corroborated=True,
                                    rep_face_sim=round(top_sim, 4),
                                    rep_face_anchors=anc_cnt,
                                )
                                if can_promote:
                                    auto_rows.append(dict(
                                        enriched,
                                        tier='auto_attributed',
                                        corroborated=True,
                                        rep_face_promoted=True,
                                    ))
                                    promoted_vis_face += 1
                                    continue
                                next_rev.append(enriched)
                                continue
                    next_rev.append(r)
                review_rows = next_rev

                # 3b. Route face-only rejected/deferred matches into needs_review/<S>/ (NEVER auto_attributed)
                rescued_rows, still_rejected = [], []
                for r in rejected_rows:
                    if r.get('verified_pruned'):
                        still_rejected.append(r)
                        continue
                    hit = score_face_against_rep_bank(
                        face_embs_by_id.get(r['id']),
                        rep_sponsors, rep_counts, rep_mat,
                        defs['match_sim'], defs['margin_min'],
                    )
                    if hit is not None:
                        top_sp, top_sim, _, anc_cnt, passed = hit
                        if passed:
                            rescued_rows.append(dict(
                                r,
                                tier='needs_review',
                                route='rep_face_match',
                                folder=top_sp,
                                primary_sponsors=[top_sp],
                                secondary_sponsors=[],
                                evidence=f"Matched verified {top_sp} representative face ({backend_name}, cosine={top_sim:.2f}, anchors={anc_cnt}).",
                                confidence='medium',
                                corroborated=False,
                                rep_face_sim=round(top_sim, 4),
                                rep_face_anchors=anc_cnt,
                            ))
                            continue
                    still_rejected.append(r)

                review_rows.extend(rescued_rows)
                rejected_rows = still_rejected
                rep_face_report = {
                    'status': 'complete',
                    'backend': backend_name,
                    'rep_sponsors': len(rep_bank),
                    'rep_centroids_by_sponsor': {sp: len(reps) for sp, reps in rep_bank.items()},
                    'corroborated_needs_review': corroborated_rev,
                    'promoted_visible_plus_face': promoted_vis_face,
                    'rescued_count': len(rescued_rows),
                    'rescued_by_sponsor': dict(Counter(r['folder'] for r in rescued_rows)),
                    'seconds': round(time.monotonic() - ft0, 2),
                }

    # Signal 4: Collapse same-camera bursts / near-duplicates inside needs_review into review stacks
    unique_review_stacks = _assign_review_burst_stacks(review_rows, stage1_dir)

    manifest = {
        'schema': schema_version,
        'event': cctx.get('event', 'Event'),
        'album_size': album_size,
        'shortlist_count': len(packets),
        'auto_attributed': auto_rows,
        'needs_review': review_rows,
        'rejected': rejected_rows,
        'invalid': invalid_rows,
        'folder_counts': {
            'auto_attributed': folder_counts(auto_rows),
            'needs_review': folder_counts(review_rows),
        },
        'needs_review_unique_stacks': unique_review_stacks,
    }
    report = {
        'verifier_9b': verify_stats,
        'exemplar_promoted_ids': exemplar_promoted_ids,
        'exemplar_promoted_count': len(exemplar_promoted_ids),
        'rep_face_rescue': rep_face_report,
        'needs_review_unique_stacks': unique_review_stacks,
        'seconds': round(time.monotonic() - t0, 2),
    }
    return manifest, report
