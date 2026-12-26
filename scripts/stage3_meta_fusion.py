"""Level-2 Late-Fusion Meta-Classifier for Stage 3 sponsor routing.

Replaces stacked post-hoc correction cascades (Sculley et al., NeurIPS 2015) with a
single regularized late-fusion scorer (Snoek et al., ACM MM 2005; Wolpert, 1992)
producing one calibrated score p(sponsor | evidence) with two Conformal Risk Control
thresholds (t_auto, t_review) (Geifman & El-Yaniv, NeurIPS 2017; Angelopoulos et al.,
ICLR 2024).

Hard policy invariants from AGENTS.md are enforced strictly OUTSIDE the classifier:
  1) Face-only / non-visible matches (no VLM visible confirmation) are ALWAYS capped
     at needs_review and NEVER auto_attributed.
  2) Background/tiny/blurry/sticker incidental mentions, multi-brand collisions, and
     burst-only rows are ALWAYS capped at needs_review.
  3) Opt-out sponsors and host/shared-prefix false attributions are filtered before scoring.
  4) Shared multi-sponsor event merchandise routes to Every sponsor only when no named
     sponsor passes t_review (unless named_only=True).
  5) All 11 features are universal, event-agnostic numeric signals derived strictly from
     the current album and user-supplied context.json (zero hardcoded event facts).
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

from stage2_sponsor_attribution import INCIDENTAL_CUES, folder_counts


FEATURE_NAMES = (
    'v4_score',            # monotonic: 1.0 4B high primary, 0.65 med/low/override, 0.45 secondary, 0.0 none
    'v9_agree',            # 1.0 if 9B high primary == S, 0.5 if med/low, 0.0 else
    'v9_uncorrob_reject',  # 1.0 if 9B rejected S AND Stage 1 has ocr==0, vis_z<1.5, prod_sim<0.55
    'ocr_hit_norm',        # min(alnum_len, 8) / 8.0 for exact OCR hit on S (incl. 3-char acronyms)
    'vis_z_pos',           # max(0, min(6, vis_z)) / 6.0
    'vis_margin_pos',      # max(0, min(4, vis_z - second_vis_z)) / 4.0
    'prod_sim_pos',        # max(0, (prod_sim - 0.50) / 0.35)
    'ex_z_pos',            # max(0, min(6, ex_z)) / 6.0 (1-hop vs >=2 original verified anchors)
    'ex_margin_pos',       # max(0, min(4, ex_margin)) / 4.0
    'rep_face_pos',        # max(0, (face_sim - 0.35) / 0.50) when verified rep face matches S
    'is_prod_uncorrob',    # 1.0 if S is a product_mappings target with ocr==0, prod_sim<0.55, vis_z<1.5
    'v4_conf_margin',      # clip(conf_high_vs_medium, 0, 8) / 8.0 when v4_score > 0 (legacy fallback: 0.5 if v4_score>=1 else 0)
)

# Universal L2-regularized (lambda=2.0) production model calibrated jointly with PU-masking
# across 2024+2025+2026 (base 4B+9B + ORPO v2) on fixed deferred-background, all-crop
# exemplar features plus continuous LogProbMarginProbe conf_high_vs_medium (12/12
# sign-consistent across all 3 strict LOYO folds; v4_conf_margin: +1.0508 / +1.4789 / +1.0992).
DEFAULT_META_MODEL = {
    'name': 'l2_logreg_12f_v7_pooled',
    'feature_names': list(FEATURE_NAMES),
    'weights': [
        1.5458,   # v4_score
        0.3919,   # v9_agree
        -1.3108,  # v9_uncorrob_reject
        1.2470,   # ocr_hit_norm
        0.9107,   # vis_z_pos
        0.7202,   # vis_margin_pos
        1.5939,   # prod_sim_pos
        1.1328,   # ex_z_pos
        0.5489,   # ex_margin_pos
        2.0660,   # rep_face_pos
        -0.4045,  # is_prod_uncorrob
        1.2790,   # v4_conf_margin
    ],
    'bias': -2.2149,
    't_auto': 0.7300,
    't_review': 0.2200,
}


def _sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_l2_logreg(X, y, l2_reg=2.0, max_iter=50, tol=1e-7):
    """Fit L2-regularized binary logistic regression via damped Newton-IRLS (pure NumPy).

    Regularizes weights w (not intercept b). Returns (w [D,], b float).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    Xa = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.eye(d + 1, dtype=np.float64) * float(l2_reg)
    reg[d, d] = 1e-6  # unpenalized intercept

    for _ in range(max_iter):
        p = _sigmoid(Xa @ theta)
        g = Xa.T @ (p - y) + reg @ theta
        w_diag = np.maximum(p * (1.0 - p), 1e-6)
        H = (Xa.T * w_diag) @ Xa + reg
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        theta -= step
        if float(np.linalg.norm(step)) < tol:
            break
    return theta[:d].astype(np.float64), float(theta[d])


def predict_proba(X, w, b):
    X = np.asarray(X, dtype=np.float64)
    return _sigmoid(X @ np.asarray(w, dtype=np.float64) + float(b))


def calibrate_conformal_thresholds(
    probs,
    y_true,
    can_auto_gate,
    target_auto_precision=0.94,
    min_auto_count=10,
    target_review_precision=0.30,
):
    """Choose (t_auto, t_review) on calibration data (Conformal Risk Control style).

    - t_auto: lowest threshold on auto-eligible candidates whose conservative finite-sample
      precision (+1 pseudo-FP Laplace correction) meets target_auto_precision.
    - t_review: recall-prioritized threshold below t_auto maximizing F2 score while keeping
      marginal review-band precision above target_review_precision * 0.5.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    can_auto_gate = np.asarray(can_auto_gate, dtype=bool)

    vis_idx = np.where(can_auto_gate)[0]
    t_auto = 1.01
    if len(vis_idx) > 0:
        order = vis_idx[np.argsort(-probs[vis_idx])]
        tp = 0
        best_t = None
        for rank, idx in enumerate(order, 1):
            tp += int(y_true[idx])
            cons_prec = tp / float(rank + 1)
            if rank >= min_auto_count and cons_prec >= target_auto_precision:
                best_t = float(probs[idx])
        if best_t is not None:
            t_auto = min(0.95, max(0.55, best_t))

    best_rev_t = 1.01
    best_score = -1.0
    total_pos = max(1, int(y_true.sum()))
    upper_rev = min(0.55, t_auto - 0.05) if t_auto <= 1.0 else 0.55
    for cand_t in np.linspace(0.10, upper_rev, 46):
        pred = probs >= cand_t
        tp = int((pred & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        if tp == 0:
            continue
        prec = tp / float(tp + fp)
        rec = tp / float(total_pos)
        f2 = (5.0 * prec * rec) / max(1e-9, 4.0 * prec + rec)
        in_rev = pred & (~(can_auto_gate & (probs >= t_auto)))
        rev_n = int(in_rev.sum())
        rev_tp = int((in_rev & (y_true == 1)).sum())
        rev_prec = (rev_tp / float(rev_n)) if rev_n > 0 else 1.0
        if rev_prec >= target_review_precision * 0.5 and f2 > best_score:
            best_score = f2
            best_rev_t = float(cand_t)

    return round(t_auto, 4), round(best_rev_t, 4)


def extract_candidate_features(
    *,
    packets,
    deferred_list,
    raw_by_id,
    vgr_by_id=None,
    esc_by_id=None,
    verify_by_id=None,
    cctx,
    stage1_dir=None,
    named_only=False,
    enable_exemplar_signal=True,
    enable_rep_face_signal=True,
    rep_face_min_anchors=3,
    face_embs_by_id=None,
    face_backend=None,
    face_thresholds=None,
    face_cache_dir=None,
    rep_headshots_path=None,
    apply_guardrails_fn=None,
    canon_key_fn=None,
):
    """Extract universal 11-dim feature rows for every plausible (photo_id, sponsor) candidate.

    Returns (candidates_list, aux_dict) where aux_dict contains rep_face_report,
    every_sponsor_by_id, invalid_rows, dec4_by_id, dec9_by_id, and verifier_stats.
    """
    if apply_guardrails_fn is None or canon_key_fn is None:
        from stage2_sponsor_attribution import apply_guardrails, canon_key
        apply_guardrails_fn = apply_guardrails_fn or apply_guardrails
        canon_key_fn = canon_key_fn or canon_key

    opt_out = {canon_key_fn(x) for x in cctx.get('opt_out_sponsors', [])}
    prod_targets = {canon_key_fn(v) for v in (cctx.get('product_mappings') or {}).values()}
    vgr_by_id = vgr_by_id or {}
    esc_by_id = esc_by_id or {}
    verify_by_id = verify_by_id or {}
    pkt_by_id = {p['id']: p for p in packets}
    def_by_id = {d['id']: d for d in deferred_list}
    all_ids = [p['id'] for p in packets] + [d['id'] for d in deferred_list]

    # Step 1: Collect guardrail-checked 4B, 9B, and optional VGR outputs per shortlisted photo
    dec4_by_id, dec9_by_id = {}, {}
    vgr_pick_by_id = {}
    every_sponsor_by_id = {}
    invalid_ids = set()
    orig_auto_rows, orig_rev_rows = [], []

    for pkt in packets:
        pid = pkt['id']
        r4 = raw_by_id.get(pid)
        if r4 is not None:
            d4 = apply_guardrails_fn(r4.get('parsed'), pkt, cctx)
            dec4_by_id[pid] = (d4, r4.get('parsed') or {})
            if d4['tier'] == 'invalid':
                invalid_ids.add(pid)
            if d4['tier'] == 'auto_attributed' and d4['route'] == 'sponsor' and d4['primary_sponsors']:
                orig_auto_rows.append({
                    'id': pid,
                    'file': pkt['file'],
                    'route': 'sponsor',
                    'primary_sponsors': d4['primary_sponsors'],
                    'evidence': (r4.get('parsed') or {}).get('evidence'),
                })
            elif d4['tier'] == 'needs_review' and d4['route'] == 'sponsor' and d4['primary_sponsors']:
                orig_rev_rows.append({
                    'id': pid,
                    'file': pkt['file'],
                    'route': 'sponsor',
                    'primary_sponsors': d4['primary_sponsors'],
                })
            if d4['route'] == 'every_sponsor' and not named_only:
                every_sponsor_by_id[pid] = (d4, r4.get('parsed') or {})

        r9 = esc_by_id.get(pid) or verify_by_id.get(pid)
        if r9 is not None and isinstance(r9.get('parsed'), dict):
            d9 = apply_guardrails_fn(r9.get('parsed'), pkt, cctx)
            dec9_by_id[pid] = (d9, r9.get('parsed') or {})
            if pid in esc_by_id and d9['route'] == 'every_sponsor' and not named_only:
                every_sponsor_by_id[pid] = (d9, r9.get('parsed') or {})

        if pid in vgr_by_id and pid not in esc_by_id:
            vrec = vgr_by_id[pid]
            vpick = vrec.get('lineup_pick')
            has_named_s1 = bool(pkt.get('ocr_hits')) or any(
                float(v.get('z_score', 0.0)) >= 1.5 for v in pkt.get('visual_top5', [])[:2]
            )
            if vpick == 'Every sponsor' and not named_only and not has_named_s1:
                every_sponsor_by_id[pid] = (
                    {
                        'tier': 'needs_review',
                        'route': 'every_sponsor',
                        'primary_sponsors': [],
                        'secondary_sponsors': [],
                        'folder': 'Every sponsor',
                        'corroborated': True,
                        'override_used': False,
                        'host_guard_triggered': False,
                        'off_list_rejected': False,
                    },
                    {'evidence': vrec.get('crop_marks'), 'confidence': 'medium'},
                )
            elif vpick and vpick != 'Every sponsor' and canon_key_fn(vpick) not in opt_out:
                vgr_pick_by_id[pid] = (vpick, vrec.get('crop_marks'))

    # Step 2: 1-hop regional exemplar z-scores strictly against >=2 original auto anchors
    ex_z_by_id = {}
    if enable_exemplar_signal and stage1_dir is not None and len(orig_auto_rows) >= 2:
        from stage25_exemplar_rescue import compute_exemplar_zscores
        auto_set = {r['id'] for r in orig_auto_rows}
        # Use low-ranked deferred (typical non-sponsor) photos as the background distribution
        # rather than top-ranked shortlist photos (which deflate z-scores).
        bg_pool = [d['id'] for d in deferred_list if d['id'] not in auto_set]
        if len(bg_pool) < 50:
            bg_pool.extend(i for i in reversed(all_ids) if i not in auto_set and i not in set(bg_pool))
        ex_z_by_id = compute_exemplar_zscores(
            orig_auto_rows,
            all_ids,
            bg_pool,
            stage1_dir,
            min_anchors=2,
            max_exemplar_crops=None,
            max_bg=250,
            fallback_bg_ids=list(reversed(all_ids))[:150],
        )

    # Step 3: Scoped rep-face similarity signal (independent modality; never feeds VLM prompt)
    face_hit_by_id = {}
    rep_face_report = None
    has_headshot_seeds = False
    if enable_rep_face_signal and rep_headshots_path:
        from rep_face_rescue import load_headshot_entries
        has_headshot_seeds = bool(load_headshot_entries(rep_headshots_path))
    if enable_rep_face_signal and (orig_auto_rows or has_headshot_seeds):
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

        # Fast-path: if no non-opt-out sponsor has >= rep_face_min_anchors auto photos,
        # build_rep_face_bank is guaranteed empty without embedding any photo.
        auto_sp_counts = Counter(
            r['primary_sponsors'][0]
            for r in orig_auto_rows
            if r.get('route') == 'sponsor'
            and r.get('primary_sponsors')
            and canon_key_fn(r['primary_sponsors'][0]) not in opt_out
        )
        has_eligible_sponsor = any(cnt >= rep_face_min_anchors for cnt in auto_sp_counts.values())

        embedder = None
        if face_embs_by_id is None:
            embedder = FaceEmbedder(backend=face_backend or 'auto')
            defs = embedder.default_thresholds
            backend_name = embedder._resolve_backend()
            if has_eligible_sponsor:
                anchor_ids = {r['id'] for r in orig_auto_rows} | {r['id'] for r in orig_rev_rows}
                anchor_items = [
                    (pkt_by_id[i]['file'] if i in pkt_by_id else def_by_id[i]['file'], i)
                    for i in all_ids
                    if i in anchor_ids
                ]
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
        anchor_meta_by_id = None
        if has_eligible_sponsor and stage1_dir is not None:
            rankings_path = Path(stage1_dir) / 'rankings.json'
            if rankings_path.exists():
                try:
                    import json as _json
                    from stage1_signal_fusion import _load_global_vec, _read_exif_meta
                    _rankings = _json.loads(rankings_path.read_text())
                    _emb_map = {x['id']: x['embedding_file'] for x in _rankings.get('images', [])}
                    anchor_meta_by_id = {}
                    for _r in orig_auto_rows:
                        _pid = _r['id']
                        if _pid in _emb_map and _r.get('file'):
                            try:
                                anchor_meta_by_id[_pid] = (
                                    _read_exif_meta(_r['file']),
                                    _load_global_vec(_emb_map[_pid]),
                                )
                            except Exception:
                                pass
                except Exception:
                    anchor_meta_by_id = None
        rep_bank = (
            build_rep_face_bank(
                orig_auto_rows,
                face_embs_by_id,
                min_anchor_appearances=rep_face_min_anchors,
                rep_cluster_sim=defs['rep_cluster_sim'],
                cross_sponsor_reject_sim=defs['cross_sponsor_reject_sim'],
                extra_cross_sponsor_rows=orig_rev_rows,
                negative_face_ids=neg_face_ids,
                anchor_meta_by_id=anchor_meta_by_id,
            )
            if has_eligible_sponsor
            else {}
        )
        headshot_seeds_added = 0
        if has_headshot_seeds:
            if embedder is None:
                embedder = FaceEmbedder(backend=face_backend or 'auto')
            rep_bank, headshot_seeds_added = merge_headshot_seeds(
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
                'rep_centroids_by_sponsor': {},
                'seconds': round(time.monotonic() - ft0, 2),
            }
        else:
            if embedder is not None:
                remaining_items = [
                    (pkt_by_id[i]['file'] if i in pkt_by_id else def_by_id[i]['file'], i)
                    for i in all_ids
                    if i not in face_embs_by_id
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
                    'rep_centroids_by_sponsor': {},
                    'seconds': round(time.monotonic() - ft0, 2),
                }
            else:
                rs, rc, rmat = flatten_rep_bank(rep_bank)
                for pid in all_ids:
                    hit = score_face_against_rep_bank(face_embs_by_id.get(pid), rs, rc, rmat, defs['match_sim'], defs['margin_min'])
                    if hit is not None and hit[4]:
                        face_hit_by_id[pid] = (hit[0], hit[1], hit[3])
                rep_face_report = {
                    'status': 'complete',
                    'backend': backend_name,
                    'rep_sponsors': len(rep_bank),
                    'rep_centroids_by_sponsor': {sp: len(reps) for sp, reps in rep_bank.items()},
                    'face_hits_total': len(face_hit_by_id),
                    'seconds': round(time.monotonic() - ft0, 2),
                }

    # Step 4: Assemble candidate (photo_id, sponsor) 11-dim feature rows
    candidates = []
    for pid in all_ids:
        pkt = pkt_by_id.get(pid)
        is_def = pkt is None
        fpath = pkt['file'] if pkt else def_by_id[pid]['file']
        s1_rank = pkt['stage1_rank'] if pkt else def_by_id[pid]['stage1_rank']
        d4, p4 = dec4_by_id.get(pid, (None, {}))
        d9, p9 = dec9_by_id.get(pid, (None, {}))
        zmap = ex_z_by_id.get(pid, {})

        # A single logo or face on shared merchandise cannot establish sponsor ownership.
        is_shared_merch = (
            (d9 is not None and d9['route'] == 'every_sponsor')
            or (d9 is None and d4 is not None and d4['route'] == 'every_sponsor')
        )
        cand_sponsors = set()
        primary_backed = set()
        if d4 and d4['route'] in ('sponsor', 'sponsor_incidental', 'safety_floor_override', 'uncertain'):
            p4_sp = d4.get('primary_sponsors', [])
            cand_sponsors.update(p4_sp)
            primary_backed.update(canon_key_fn(s) for s in p4_sp if s)
            cand_sponsors.update(d4.get('secondary_sponsors', []))
            if d4['route'] == 'uncertain':
                primary_backed.update(canon_key_fn(s) for s in d4.get('secondary_sponsors', []) if s)
        if d9 and d9['route'] in ('sponsor', 'sponsor_incidental', 'safety_floor_override', 'uncertain'):
            p9_sp = d9.get('primary_sponsors', [])
            cand_sponsors.update(p9_sp)
            primary_backed.update(canon_key_fn(s) for s in p9_sp if s)
            cand_sponsors.update(d9.get('secondary_sponsors', []))
            if d9['route'] == 'uncertain':
                primary_backed.update(canon_key_fn(s) for s in d9.get('secondary_sponsors', []) if s)
        if pid in vgr_pick_by_id:
            cand_sponsors.add(vgr_pick_by_id[pid][0])
            primary_backed.add(canon_key_fn(vgr_pick_by_id[pid][0]))
        if not is_shared_merch:
            if pid in face_hit_by_id:
                cand_sponsors.add(face_hit_by_id[pid][0])
                primary_backed.add(canon_key_fn(face_hit_by_id[pid][0]))
            if pkt and pkt.get('safety_floor', {}).get('eligible'):
                sf_sp = pkt['safety_floor'].get('sponsors', [])
                cand_sponsors.update(sf_sp)
                primary_backed.update(canon_key_fn(s) for s in sf_sp if s)
            # High-signal 1-hop exemplar candidate (transductive booth/merch recovery)
            if zmap:
                ranked_ex = sorted(zmap.items(), key=lambda x: -x[1])
                sec_ex = ranked_ex[1][1] if len(ranked_ex) > 1 else 0.0
                if ranked_ex[0][1] >= 3.0 and (ranked_ex[0][1] - sec_ex) >= 1.2:
                    cand_sponsors.add(ranked_ex[0][0])
                    primary_backed.add(canon_key_fn(ranked_ex[0][0]))
            # Very high visual-logo candidate (catches graphic-only icons like Arc'teryx/CDM)
            if pkt:
                vtop = pkt.get('visual_top5', [])
                if vtop and float(vtop[0].get('z_score', 0.0)) >= 4.0:
                    v2 = float(vtop[1].get('z_score', 0.0)) if len(vtop) > 1 else 0.0
                    if float(vtop[0]['z_score']) - v2 >= 1.5:
                        cand_sponsors.add(vtop[0]['owner'])
                        primary_backed.add(canon_key_fn(vtop[0]['owner']))

        cand_sponsors = [sp for sp in sorted(cand_sponsors) if sp and canon_key_fn(sp) not in opt_out]
        if not cand_sponsors:
            continue

        for sp in cand_sponsors:
            sp_k = canon_key_fn(sp)

            # Feature 1: monotonic v4_score
            v4_sc = 0.0
            if d4:
                p4_list = [canon_key_fn(x) for x in d4.get('primary_sponsors', [])]
                s4_list = [canon_key_fn(x) for x in d4.get('secondary_sponsors', [])]
                if d4['route'] == 'sponsor' and sp_k in p4_list:
                    eff_c4 = d4.get('confidence') or p4.get('confidence')
                    v4_sc = 1.0 if eff_c4 == 'high' else 0.65
                elif d4['route'] == 'safety_floor_override' and sp_k in p4_list:
                    v4_sc = 0.65
                elif d4['route'] == 'uncertain' and (sp_k in p4_list or sp_k in s4_list):
                    v4_sc = 0.45
                elif sp_k in s4_list:
                    v4_sc = 0.45
            if v4_sc == 0.0 and pid in vgr_pick_by_id and canon_key_fn(vgr_pick_by_id[pid][0]) == sp_k:
                v4_sc = 0.65

            # Stage 1 OCR, visual z & margin, product similarity
            ocr_len = 0
            vis_z = -2.0
            vis_margin = 0.0
            prod_sim = 0.0
            if pkt:
                ocr_len = max((int(h.get('alnum_len', 0)) for h in pkt.get('ocr_hits', []) if canon_key_fn(h['owner']) == sp_k), default=0)
                vtop = pkt.get('visual_top5', [])
                for idx_v, v in enumerate(vtop):
                    if canon_key_fn(v['owner']) == sp_k:
                        vis_z = float(v.get('z_score', -2.0))
                        other_v = max((float(ov.get('z_score', 0.0)) for jv, ov in enumerate(vtop) if jv != idx_v), default=0.0)
                        vis_margin = vis_z - other_v
                        break
                prod_sim = max((float(p.get('similarity', 0.0)) for p in pkt.get('product_hits', []) if canon_key_fn(p['owner']) == sp_k), default=0.0)

            # Features 2-3: v9_agree & v9_uncorrob_reject (never penalize corroborated OCR/vis>=1.5!)
            v9_ag = 0.0
            v9_uncorr_rej = 0.0
            if d9:
                p9_list = [canon_key_fn(x) for x in d9.get('primary_sponsors', [])]
                if d9['route'] == 'sponsor' and sp_k in p9_list:
                    eff_c9 = d9.get('confidence') or p9.get('confidence')
                    v9_ag = 1.0 if eff_c9 == 'high' else 0.5
                elif d9['route'] == 'none' or (d9['route'] == 'sponsor' and p9_list and sp_k not in p9_list):
                    if ocr_len == 0 and vis_z < 1.5 and prod_sim < 0.55:
                        v9_uncorr_rej = 1.0

            # Features 8-9: 1-hop exemplar z-score & margin
            ez = zmap.get(sp, 0.0)
            emargin = ez - max((v for k, v in zmap.items() if k != sp), default=0.0) if sp in zmap else 0.0

            # Feature 10: verified rep face similarity
            fsim = 0.0
            fanc = 0
            if pid in face_hit_by_id and canon_key_fn(face_hit_by_id[pid][0]) == sp_k:
                fsim = face_hit_by_id[pid][1]
                fanc = face_hit_by_id[pid][2]

            # Feature 11: uncorroborated product-mapping target penalty
            prod_uncorrob = 1.0 if (sp_k in prod_targets and ocr_len == 0 and prod_sim < 0.55 and vis_z < 1.5) else 0.0

            # Evidence text & hard AGENTS.md guardrail flags
            if d9 and v9_ag > 0:
                ev_txt = str(p9.get('evidence') or '')
                conf_txt = d9.get('confidence') or p9.get('confidence') or 'medium'
            elif d4 and v4_sc > 0:
                ev_txt = str(p4.get('evidence') or '')
                conf_txt = d4.get('confidence') or p4.get('confidence') or 'medium'
            elif pid in vgr_pick_by_id and canon_key_fn(vgr_pick_by_id[pid][0]) == sp_k:
                ev_txt = str(vgr_pick_by_id[pid][1] or '')
                conf_txt = 'medium'
            elif fsim > 0:
                ev_txt = f"Matched verified {sp} representative face ({rep_face_report['backend'] if rep_face_report else 'face'}, cosine={fsim:.2f}, anchors={fanc})."
                conf_txt = 'medium'
            elif ez >= 3.0:
                ev_txt = f"Matched verified {sp} booth/merch exemplar (1-hop z={ez:.2f}, margin={emargin:.2f})."
                conf_txt = 'medium'
            elif vis_z >= 4.0:
                ev_txt = f"High-confidence Stage 1 visual logo match for {sp} (z={vis_z:.2f}, margin={vis_margin:.2f})."
                conf_txt = 'medium'
            else:
                ev_txt = str(p4.get('evidence') or '')
                conf_txt = 'low'

            ev_low = ev_txt.lower()
            is_bg = any(b in ev_low for b in INCIDENTAL_CUES)
            is_coll = bool((d4 and d4.get('collision')) or (d9 and d9.get('collision')))
            is_burst_only = bool(pkt and pkt.get('burst_only'))

            lp_margins_4b = (raw_by_id.get(pid) or {}).get('logprob_margins') or {}
            cm_raw = lp_margins_4b.get('conf_high_vs_medium')
            if v4_sc > 0.0:
                if cm_raw is not None:
                    v4_conf_margin = max(0.0, min(8.0, float(cm_raw))) / 8.0
                else:
                    # Legacy cache fallback without LogProbMarginProbe
                    v4_conf_margin = 0.5 if v4_sc >= 1.0 else 0.0
            else:
                v4_conf_margin = 0.0

            feat_vec = [
                v4_sc,
                v9_ag,
                v9_uncorr_rej,
                min(ocr_len, 8) / 8.0,
                max(0.0, min(6.0, vis_z)) / 6.0,
                max(0.0, min(4.0, vis_margin)) / 4.0,
                max(0.0, (prod_sim - 0.50) / 0.35),
                max(0.0, min(6.0, ez)) / 6.0,
                max(0.0, min(4.0, emargin)) / 4.0,
                max(0.0, (fsim - 0.35) / 0.50),
                prod_uncorrob,
                v4_conf_margin,
            ]
            # Strict AGENTS.md visible-evidence & auto-attribution gates
            has_visible = (v4_sc > 0.0) or (v9_ag > 0.0) or (ocr_len >= 4) or (prod_sim >= 0.70)
            can_auto_gate = (
                has_visible
                and (v4_sc >= 1.0 or v9_ag >= 1.0)
                and (not is_bg)
                and (not is_coll)
                and (not is_burst_only)
            )
            raw_4b_rec = raw_by_id.get(pid) or {}
            source_tag = (
                'vlm_consensus' if (v4_sc > 0 and v9_ag > 0)
                else 'vlm_9b' if v9_ag > 0
                else 'fast_track_positive' if (v4_sc > 0 and raw_4b_rec.get('fast_track_positive'))
                else 'vlm_4b' if v4_sc > 0
                else 'rep_face_match' if fsim > 0
                else 'exemplar_match' if ez >= 3.0
                else 'visual_logo_match' if vis_z >= 4.0
                else 'safety_floor'
            )
            candidates.append({
                'id': pid,
                'file': fpath,
                'sponsor': sp,
                'features': feat_vec,
                'has_visible': has_visible,
                'can_auto_gate': can_auto_gate,
                'evidence': ev_txt,
                'confidence': conf_txt,
                'stage1_rank': s1_rank,
                'is_deferred': is_def,
                'source': source_tag,
                'rep_face_sim': round(fsim, 4) if fsim > 0 else None,
                'rep_face_anchors': fanc if fanc > 0 else None,
                'exemplar_z': round(ez, 3) if ez > 0 else None,
                'v9_uncorrob_reject': bool(v9_uncorr_rej > 0),
                'v9_agree': bool(v9_ag > 0),
                'v4_score': v4_sc,
                'is_secondary_only': sp_k not in primary_backed,
            })

    aux = {
        'rep_face_report': rep_face_report,
        'every_sponsor_by_id': every_sponsor_by_id,
        'invalid_ids': invalid_ids,
        'dec4_by_id': dec4_by_id,
        'dec9_by_id': dec9_by_id,
        'orig_auto_ids': {r['id'] for r in orig_auto_rows},
    }
    return candidates, aux


def _emeans_cosine(X, k=6, epochs=3, seed=42):
    """Spherical e-means (Meta FAIR, arXiv:2611.09501): mini-batch EMA centroid updates."""
    n, d = X.shape
    if n == 0:
        return np.zeros((0, d), dtype=np.float32)
    k = min(k, n)
    rng = np.random.default_rng(seed)
    C = X[rng.choice(n, size=k, replace=False)].astype(np.float32).copy()
    C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)
    bs = max(k * 4, min(n, 64))
    gamma = float(np.exp(-bs / max(float(n), 1.0)))
    counts = np.ones(k, dtype=np.float32)
    sums = C.copy()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, bs):
            xb = X[perm[start : start + bs]]
            assign = (xb @ C.T).argmax(axis=1)
            counts *= gamma
            sums *= gamma
            for j in np.unique(assign):
                m = assign == j
                counts[j] += float(m.sum())
                sums[j] += xb[m].sum(axis=0)
            valid = counts > 1e-6
            C[valid] = sums[valid] / counts[valid, None]
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)
    return C


def _load_norm_tiles(npz_path):
    with np.load(npz_path) as z:
        for k in z.files:
            arr = z[k]
            if arr.ndim == 2 and arr.shape[1] >= 256:
                arr = arr.astype(np.float32)
                return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    return None


def emeans_rescue_rejected(
    auto_rows,
    rejected_rows,
    stage1_dir,
    *,
    k_per_sponsor=6,
    epochs=3,
    z_min=4.0,
    sim_min=0.85,
    max_rescues=5,
):
    """Pure-CPU spherical e-means + z-score hubness rescue of unbranded booth/merch shots into needs_review.

    Uses only Pass-1 auto_attributed tile embeddings from stage1_dir/embedding-index.json.
    Rescued items are ALWAYS capped at needs_review (never auto_attributed).
    """
    if not auto_rows or not rejected_rows or not stage1_dir:
        return [], rejected_rows, {'rescued_count': 0, 'seconds': 0.0}
    idx_path = Path(stage1_dir) / 'embedding-index.json'
    if not idx_path.exists():
        return [], rejected_rows, {'rescued_count': 0, 'seconds': 0.0}
    t0 = time.monotonic()
    emb_by_id = {x['id']: x.get('embedding_file') for x in json.loads(idx_path.read_text()).get('images', [])}

    tiles_by_sp = defaultdict(list)
    for row in auto_rows:
        if row.get('route') != 'sponsor':
            continue
        ep = emb_by_id.get(row['id'])
        if not ep or not Path(ep).exists():
            continue
        vecs = _load_norm_tiles(ep)
        if vecs is None:
            continue
        for sp in row.get('primary_sponsors') or []:
            tiles_by_sp[sp].append(vecs)
    if not tiles_by_sp:
        return [], rejected_rows, {'rescued_count': 0, 'seconds': round(time.monotonic() - t0, 3)}

    sp_centroids = {
        sp: _emeans_cosine(np.concatenate(vlist, axis=0), k=k_per_sponsor, epochs=epochs, seed=42)
        for sp, vlist in sorted(tiles_by_sp.items())
    }
    sp_list = list(sp_centroids.keys())
    C_mat = np.concatenate([sp_centroids[sp] for sp in sp_list], axis=0)
    c_owners = [sp for sp in sp_list for _ in range(sp_centroids[sp].shape[0])]

    valid_idx = []
    raw_rows = []
    for i, row in enumerate(rejected_rows):
        if row.get('route') == 'verified_none':
            continue
        ep = emb_by_id.get(row['id'])
        if not ep or not Path(ep).exists():
            continue
        vecs = _load_norm_tiles(ep)
        if vecs is None:
            continue
        valid_idx.append(i)
        raw_rows.append((vecs @ C_mat.T).max(axis=0))
    if len(raw_rows) < 5:
        return [], rejected_rows, {'rescued_count': 0, 'seconds': round(time.monotonic() - t0, 3)}

    raw_mat = np.stack(raw_rows, axis=0)
    z_mat = (raw_mat - raw_mat.mean(axis=0, keepdims=True)) / np.maximum(raw_mat.std(axis=0, keepdims=True), 1e-4)

    candidates = []
    for r_i, orig_i in enumerate(valid_idx):
        j = int(z_mat[r_i].argmax())
        zv = float(z_mat[r_i, j])
        sv = float(raw_mat[r_i, j])
        if zv >= z_min and sv >= sim_min:
            candidates.append((zv, sv, c_owners[j], orig_i))
    candidates.sort(key=lambda x: (-x[0], -x[1]))
    picked = candidates[:max_rescues]
    picked_idx = {orig_i for _, _, _, orig_i in picked}

    rescued_review = []
    rescued_by_sp = Counter()
    for zv, sv, sp, orig_i in picked:
        base = rejected_rows[orig_i]
        rescued_by_sp[sp] += 1
        rescued_review.append({
            'id': base['id'],
            'file': base['file'],
            'stage1_rank': base['stage1_rank'],
            'crop_source': base['crop_source'],
            'tier': 'needs_review',
            'route': 'emeans_merch_rescue',
            'folder': sp,
            'primary_sponsors': [sp],
            'secondary_sponsors': [],
            'evidence': f'Visual e-means booth/merch similarity to {sp} (z={zv:.2f}, sim={sv:.3f})',
            'confidence': 'low',
            'corroborated': False,
            'meta_prob': base.get('meta_prob', 0.0),
            'meta_source': 'emeans_merch_rescue',
            'emeans_z': round(zv, 3),
            'emeans_sim': round(sv, 4),
            'override_used': False,
            'host_guard_triggered': False,
            'off_list_rejected': False,
            'vgr_used': False,
            'vgr_candidate': None,
            'escalated': bool(base.get('escalated')),
        })
    remaining_rejected = [r for i, r in enumerate(rejected_rows) if i not in picked_idx]
    report = {
        'rescued_count': len(rescued_review),
        'rescued_by_sponsor': dict(rescued_by_sp),
        'sponsors_indexed': len(sp_list),
        'z_min': z_min,
        'sim_min': sim_min,
        'seconds': round(time.monotonic() - t0, 3),
    }
    return rescued_review, remaining_rejected, report


def route_album_with_meta_fusion(
    *,
    schema_version,
    album_size,
    packets,
    deferred_list,
    raw_by_id,
    vgr_by_id=None,
    esc_by_id=None,
    verify_by_id=None,
    cctx,
    stage1_dir=None,
    named_only=False,
    enable_exemplar_promotion=True,
    enable_rep_face_fusion=False,
    independent_merch_anchors=False,
    rep_face_min_anchors=3,
    face_embs_by_id=None,
    face_backend=None,
    face_thresholds=None,
    face_cache_dir=None,
    rep_headshots_path=None,
    meta_model=None,
    review_threshold_override=None,
    apply_guardrails_fn=None,
    canon_key_fn=None,
):
    """Single-pass Level-2 Late-Fusion router with Conformal Risk Control thresholds.

    Replaces sequential Stage 3 rule cascades with ONE calibrated score + hard AGENTS.md
    invariants. Returns (manifest_dict, report_dict).
    """
    t0 = time.monotonic()
    from stage3_unified_router import _assign_review_burst_stacks
    if canon_key_fn is None:
        from stage2_sponsor_attribution import canon_key
        canon_key_fn = canon_key

    model = dict(DEFAULT_META_MODEL, **(meta_model or {}))
    model_feats = list(model['feature_names']) if model.get('feature_names') else list(FEATURE_NAMES[: len(model['weights'])])
    legacy_11f = (model_feats == list(FEATURE_NAMES[:11]))
    if model_feats != list(FEATURE_NAMES) and not legacy_11f:
        raise ValueError(f"Meta model feature_names mismatch: {model_feats} vs {list(FEATURE_NAMES)}")
    w = np.asarray(model['weights'], dtype=np.float64)
    b = float(model['bias'])
    t_auto = float(model['t_auto'])
    t_review = float(review_threshold_override) if review_threshold_override is not None else float(model['t_review'])

    candidates, aux = extract_candidate_features(
        packets=packets,
        deferred_list=deferred_list,
        raw_by_id=raw_by_id,
        vgr_by_id=vgr_by_id,
        esc_by_id=esc_by_id,
        verify_by_id=verify_by_id,
        cctx=cctx,
        stage1_dir=stage1_dir,
        named_only=named_only,
        enable_exemplar_signal=enable_exemplar_promotion,
        enable_rep_face_signal=enable_rep_face_fusion,
        rep_face_min_anchors=rep_face_min_anchors,
        face_embs_by_id=face_embs_by_id,
        face_backend=face_backend,
        face_thresholds=face_thresholds,
        face_cache_dir=face_cache_dir,
        rep_headshots_path=rep_headshots_path,
        apply_guardrails_fn=apply_guardrails_fn,
        canon_key_fn=canon_key_fn,
    )

    by_photo = defaultdict(list)
    face_dependent = set()
    if candidates:
        X = np.asarray([c['features'] for c in candidates], dtype=np.float64)
        if legacy_11f:
            X = X[:, :11]
        probs = predict_proba(X, w, b)
        if independent_merch_anchors and enable_rep_face_fusion:
            # A face can corroborate a visible mark without making the whole scene
            # a good example of the product. Test each primary without the face term.
            visual = X.copy()
            visual[:, model_feats.index('rep_face_pos')] = 0
            face_dependent = {
                (c['id'], c['sponsor'])
                for c, p, visual_p in zip(candidates, probs, predict_proba(visual, w, b))
                if visual_p < t_auto <= p
            }
        for c, p in zip(candidates, probs):
            by_photo[c['id']].append((float(p), c))

    pkt_by_id = {p['id']: p for p in packets}
    def_by_id = {d['id']: d for d in deferred_list}
    all_ids = [p['id'] for p in packets] + [d['id'] for d in deferred_list]
    every_by_id = aux['every_sponsor_by_id']
    invalid_ids = aux['invalid_ids']
    dec4_by_id = aux['dec4_by_id']
    dec9_by_id = aux['dec9_by_id']
    orig_auto_ids = aux['orig_auto_ids']
    esc_by_id = esc_by_id or {}
    verify_by_id = verify_by_id or {}

    auto_rows, review_rows, rejected_rows, invalid_rows = [], [], [], []
    verify_stats = {'checked': len(verify_by_id), 'pruned': 0, 'promoted': 0, 'rerouted': 0, 'kept': 0}
    exemplar_promoted_ids = []
    logprob_auto_capped = 0
    face_rescued_by_sp = Counter()
    face_corroborated = 0
    face_promoted = 0

    for pid in all_ids:
        pkt = pkt_by_id.get(pid)
        is_def = pkt is None
        fpath = pkt['file'] if pkt else def_by_id[pid]['file']
        s1_rank = pkt['stage1_rank'] if pkt else def_by_id[pid]['stage1_rank']
        crop_src = pkt['crop_source'] if pkt else 'none'
        d4, p4 = dec4_by_id.get(pid, (None, {}))
        scored = sorted(by_photo.get(pid, []), key=lambda x: -x[0])

        if pid in invalid_ids and not scored:
            invalid_rows.append({
                'id': pid,
                'file': fpath,
                'stage1_rank': s1_rank,
                'crop_source': crop_src,
                'tier': 'invalid',
                'route': 'invalid',
                'folder': None,
                'primary_sponsors': [],
                'secondary_sponsors': [],
                'evidence': None,
                'confidence': None,
                'corroborated': False,
                'override_used': False,
                'host_guard_triggered': False,
                'off_list_rejected': False,
                'vgr_used': False,
                'vgr_candidate': None,
                'escalated': pid in esc_by_id,
            })
            continue

        if scored:
            primary_eligible = [(p, c) for p, c in scored if not c.get('is_secondary_only')]
            if not primary_eligible:
                primary_eligible = []
            top_p, top_c = primary_eligible[0] if primary_eligible else (0.0, None)
            lp_margins = (raw_by_id.get(pid) or {}).get('logprob_margins') or {}
            lp_route_margin = lp_margins.get('route_sponsor_vs_none')
            lp_low_margin = (lp_route_margin is not None and float(lp_route_margin) < 3.0)
            if top_c is not None and top_c['can_auto_gate'] and top_p >= t_auto and not lp_low_margin:
                vlm_prim_k = {
                    canon_key_fn(x)
                    for d_src in (d4, dec9_by_id.get(pid, (None, {}))[0])
                    if d_src
                    for x in (d_src.get('primary_sponsors') or [])
                }
                prims = [top_c['sponsor']] + [
                    c['sponsor'] for p, c in scored[1:]
                    if c['can_auto_gate'] and p >= t_auto and canon_key_fn(c['sponsor']) in vlm_prim_k
                ]
                secs = [c['sponsor'] for p, c in scored if c['sponsor'] not in prims and p >= t_review]
                was_promoted = pid not in orig_auto_ids
                if was_promoted and top_c.get('exemplar_z') and top_c['exemplar_z'] >= 2.2:
                    exemplar_promoted_ids.append(pid)
                if pid in verify_by_id:
                    verify_stats['promoted' if was_promoted else 'kept'] += 1
                if top_c.get('rep_face_sim'):
                    face_corroborated += 1
                    if was_promoted:
                        face_promoted += 1
                auto_rows.append({
                    'id': pid,
                    'file': fpath,
                    'stage1_rank': s1_rank,
                    'crop_source': crop_src,
                    'tier': 'auto_attributed',
                    'route': 'sponsor',
                    'folder': prims[0],
                    'primary_sponsors': prims,
                    'primary_scores': {c['sponsor']: round(p, 4) for p, c in scored if c['sponsor'] in prims},
                    'secondary_sponsors': secs,
                    'evidence': top_c['evidence'],
                    'confidence': top_c['confidence'],
                    'corroborated': True,
                    'meta_prob': round(top_p, 4),
                    'meta_source': top_c['source'],
                    'exemplar_promoted': pid in exemplar_promoted_ids,
                    'rep_face_sim': top_c['rep_face_sim'],
                    'override_used': bool(d4 and d4.get('override_used')),
                    'host_guard_triggered': bool(d4 and d4.get('host_guard_triggered')),
                    'off_list_rejected': bool(d4 and d4.get('off_list_rejected')),
                    'vgr_used': bool(vgr_by_id and pid in vgr_by_id),
                    'vgr_candidate': vgr_by_id[pid].get('lineup_pick') if (vgr_by_id and pid in vgr_by_id) else None,
                    'escalated': pid in esc_by_id,
                })
                continue

            if top_c is not None and top_p >= t_review:
                if top_c['can_auto_gate'] and top_p >= t_auto and lp_low_margin:
                    logprob_auto_capped += 1
                vlm_prim_k = {
                    canon_key_fn(x)
                    for d_src in (d4, dec9_by_id.get(pid, (None, {}))[0])
                    if d_src
                    for x in (d_src.get('primary_sponsors') or [])
                }
                prims = [top_c['sponsor']] + [
                    c['sponsor'] for p, c in primary_eligible[1:]
                    if p >= t_review and canon_key_fn(c['sponsor']) in vlm_prim_k
                ]
                secs = [c['sponsor'] for p, c in scored if c['sponsor'] not in prims and p >= t_review]
                route_name = 'rep_face_match' if top_c['source'] == 'rep_face_match' else 'sponsor'
                if route_name == 'rep_face_match':
                    face_rescued_by_sp[prims[0]] += 1
                elif top_c.get('rep_face_sim'):
                    face_corroborated += 1
                if pid in verify_by_id:
                    if d4 and d4.get('primary_sponsors') and d4['primary_sponsors'][0] != prims[0]:
                        verify_stats['rerouted'] += 1
                    else:
                        verify_stats['kept'] += 1
                review_rows.append({
                    'id': pid,
                    'file': fpath,
                    'stage1_rank': s1_rank,
                    'crop_source': crop_src,
                    'tier': 'needs_review',
                    'route': route_name,
                    'folder': prims[0],
                    'primary_sponsors': prims,
                    'primary_scores': {c['sponsor']: round(p, 4) for p, c in scored if c['sponsor'] in prims},
                    'secondary_sponsors': secs,
                    'evidence': top_c['evidence'],
                    'confidence': top_c['confidence'],
                    'corroborated': False,
                    'meta_prob': round(top_p, 4),
                    'meta_source': top_c['source'],
                    'rep_face_sim': top_c['rep_face_sim'],
                    'rep_face_anchors': top_c['rep_face_anchors'],
                    'override_used': bool(d4 and d4.get('override_used')),
                    'host_guard_triggered': bool(d4 and d4.get('host_guard_triggered')),
                    'off_list_rejected': bool(d4 and d4.get('off_list_rejected')),
                    'vgr_used': bool(vgr_by_id and pid in vgr_by_id),
                    'vgr_candidate': vgr_by_id[pid].get('lineup_pick') if (vgr_by_id and pid in vgr_by_id) else None,
                    'escalated': pid in esc_by_id,
                })
                continue

            if top_c is not None and pid in verify_by_id and top_c.get('v9_uncorrob_reject'):
                verify_stats['pruned'] += 1

        # Shared multi-sponsor merchandise fallback (only when no named sponsor passed t_review)
        if pid in every_by_id and not named_only:
            edec, eparsed = every_by_id[pid]
            every_tier = edec['tier']
            # Require Stage 1 shared-merch evidence before allowing Every sponsor into Ready.
            if every_tier == 'auto_attributed' and not (pkt and pkt.get('shared_hits')):
                every_tier = 'needs_review'
            row = {
                'id': pid,
                'file': fpath,
                'stage1_rank': s1_rank,
                'crop_source': crop_src,
                'tier': every_tier,
                'route': 'every_sponsor',
                'folder': 'Every sponsor',
                'primary_sponsors': [],
                'secondary_sponsors': [],
                'evidence': eparsed.get('evidence'),
                'confidence': eparsed.get('confidence'),
                'corroborated': bool(edec.get('corroborated')),
                'override_used': False,
                'host_guard_triggered': False,
                'off_list_rejected': False,
                'vgr_used': bool(vgr_by_id and pid in vgr_by_id),
                'vgr_candidate': vgr_by_id[pid].get('lineup_pick') if (vgr_by_id and pid in vgr_by_id) else None,
                'escalated': pid in esc_by_id,
            }
            if every_tier == 'auto_attributed':
                auto_rows.append(row)
            else:
                review_rows.append(row)
            continue

        # Preserve sponsorless uncertain VLM judgments in needs_review instead of silently rejecting
        if (
            not is_def
            and d4
            and d4.get('route') == 'uncertain'
            and not (pid in verify_by_id and scored and scored[0][1].get('v9_uncorrob_reject'))
        ):
            review_rows.append({
                'id': pid,
                'file': fpath,
                'stage1_rank': s1_rank,
                'crop_source': crop_src,
                'tier': 'needs_review',
                'route': 'uncertain',
                'folder': 'Company unresolved',
                'primary_sponsors': [],
                'secondary_sponsors': [],
                'evidence': p4.get('evidence') if p4 else None,
                'confidence': p4.get('confidence') if p4 else 'low',
                'corroborated': False,
                'meta_prob': round(scored[0][0], 4) if scored else 0.0,
                'meta_source': 'vlm_uncertain',
                'override_used': False,
                'host_guard_triggered': bool(d4.get('host_guard_triggered')),
                'off_list_rejected': bool(d4.get('off_list_rejected')),
                'vgr_used': bool(vgr_by_id and pid in vgr_by_id),
                'vgr_candidate': vgr_by_id[pid].get('lineup_pick') if (vgr_by_id and pid in vgr_by_id) else None,
                'escalated': pid in esc_by_id,
            })
            continue

        # Rejected / deferred
        rej_route = (
            'stage1_filtered' if is_def
            else 'verified_none' if (pid in verify_by_id and scored and scored[0][1].get('v9_uncorrob_reject'))
            else (d4['route'] if d4 else 'none')
        )
        rejected_rows.append({
            'id': pid,
            'file': fpath,
            'stage1_rank': s1_rank,
            'crop_source': crop_src,
            'tier': 'rejected',
            'route': rej_route,
            'folder': None,
            'primary_sponsors': [],
            'secondary_sponsors': [],
            'evidence': p4.get('evidence') if p4 else None,
            'confidence': p4.get('confidence') if p4 else None,
            'corroborated': False,
            'meta_prob': round(scored[0][0], 4) if scored else 0.0,
            'override_used': False,
            'host_guard_triggered': bool(d4 and d4.get('host_guard_triggered')),
            'off_list_rejected': bool(d4 and d4.get('off_list_rejected')),
            'vgr_used': False,
            'vgr_candidate': None,
            'escalated': pid in esc_by_id,
        })

    merch_anchors = auto_rows
    if face_dependent:
        merch_anchors = []
        for row in auto_rows:
            owners = [sp for sp in row['primary_sponsors'] if (row['id'], sp) not in face_dependent]
            if owners:
                merch_anchors.append(dict(row, primary_sponsors=owners))
    emeans_rescued, rejected_rows, emeans_report = emeans_rescue_rejected(
        merch_anchors, rejected_rows, stage1_dir,
    )
    if emeans_rescued:
        review_rows.extend(emeans_rescued)

    unique_review_stacks = _assign_review_burst_stacks(review_rows, stage1_dir)
    rep_face_report = aux['rep_face_report']
    if rep_face_report is not None:
        rep_face_report = dict(
            rep_face_report,
            corroborated_needs_review=face_corroborated,
            promoted_visible_plus_face=face_promoted,
            rescued_count=sum(face_rescued_by_sp.values()),
            rescued_by_sponsor=dict(face_rescued_by_sp),
        )

    manifest = {
        'schema': schema_version,
        'event': cctx.get('event', 'Event'),
        'album_size': album_size,
        'shortlist_count': len(packets),
        'fusion_mode': 'meta',
        'meta_model_name': model.get('name', 'custom'),
        'meta_thresholds': {'t_auto': t_auto, 't_review': t_review},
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
        'fusion_mode': 'meta',
        'meta_model_name': model.get('name', 'custom'),
        'meta_thresholds': {'t_auto': t_auto, 't_review': t_review},
        'verifier_9b': verify_stats,
        'exemplar_promoted_ids': exemplar_promoted_ids,
        'exemplar_promoted_count': len(exemplar_promoted_ids),
        'logprob_auto_capped': logprob_auto_capped,
        'emeans_rescue': emeans_report,
        'rep_face_rescue': rep_face_report,
        'needs_review_unique_stacks': unique_review_stacks,
        'seconds': round(time.monotonic() - t0, 2),
    }
    return manifest, report
