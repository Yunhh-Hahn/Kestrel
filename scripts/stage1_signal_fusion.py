"""Part 1: Parameter-free per-sponsor RRF/CombMNZ signal fusion & same-camera EXIF burst graph.

Combines independent truncated signal families per (photo, sponsor):
  - visual_logo:  SigLIP2 per-owner z-score >= visual_z_floor (1 vote)
  - product:      public product reference cosine >= 0.70 (1 vote)
  - ocr_exact:    exact context lexicon match len >= 4, non-generic (2 votes)
  - shared_merch: shared-gallery reference match or >= 2 distinct OCR sponsors

Also extracts same-camera EXIF timestamps (Make|Model|Serial + DateTimeOriginal) and global
SigLIP2 scene embeddings to identify safe near-duplicates and same-camera burst escalation links.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import math

import numpy as np
from PIL import Image

from image_decode import _heif_module, is_heif

RRF_K = 8


def compute_family_evidence(
    ids,
    owners,
    M_z,
    ocr_hits_by_id,
    prod_hits_by_id,
    shared_hits_by_id,
    visual_z_floor=2.0,
    rrf_k=RRF_K,
    generic_ocr_stop=None,
):
    """Compute per-(photo, sponsor) CombMNZ family counts F(i, c) and fused RRF scores.

    Returns dict with:
      - family_counts: {(id, sponsor): int}  (visual>=z_floor: +1, product: +1, exact OCR>=4: +2)
      - per_sponsor_ranked: {sponsor: [(fused_score, fam_count, id), ...]}
      - fused_top1_by_id: {id: (sponsor, fused_score, fam_count) or None}
      - multi_ocr_ids: set of ids with >=2 distinct strong OCR sponsors
      - shared_ids: set of ids matching shared-merch references
    """
    stop_terms = frozenset(generic_ocr_stop) if generic_ocr_stop else frozenset()
    vis_lists = defaultdict(list)
    prod_lists = defaultdict(list)
    ocr_lists = defaultdict(list)
    family_counts = defaultdict(int)
    multi_ocr_ids = set()
    shared_ids = set()

    for ri, i in enumerate(ids):
        for j, o in enumerate(owners):
            z = float(M_z[ri, j])
            if z >= visual_z_floor:
                vis_lists[o].append((z, i))
                family_counts[(i, o)] += 1

        seen_prod = set()
        for ph in prod_hits_by_id.get(i, []):
            o = ph['owner']
            if o not in seen_prod:
                seen_prod.add(o)
                prod_lists[o].append((float(ph['similarity']), i))
                family_counts[(i, o)] += 1

        distinct_strong_ocr = set()
        for oh in ocr_hits_by_id.get(i, []):
            term = oh['term']
            if term in stop_terms:
                continue
            is_short_exact = bool(oh.get('exact_token', False) and oh['alnum_len'] >= 2)
            if oh['alnum_len'] >= 4 or is_short_exact:
                o = oh['owner']
                if o not in distinct_strong_ocr:
                    distinct_strong_ocr.add(o)
                    ocr_lists[o].append((float(oh['alnum_len']) + float(oh.get('height', 0.0)), i))
                    family_counts[(i, o)] += 2
        if len(distinct_strong_ocr) >= 2:
            multi_ocr_ids.add(i)

        if shared_hits_by_id.get(i):
            shared_ids.add(i)

    all_sponsors = sorted(set(owners) | set(prod_lists) | set(ocr_lists))
    per_sponsor_ranked = {}
    best_for_id = {}

    for o in all_sponsors:
        scores = defaultdict(float)
        fired = defaultdict(int)
        for lst in (vis_lists[o], prod_lists[o], ocr_lists[o]):
            if not lst:
                continue
            lst_sorted = sorted(lst, key=lambda x: (-x[0], x[1]))
            for rank, (_, img_id) in enumerate(lst_sorted, 1):
                scores[img_id] += 1.0 / (rrf_k + rank)
                fired[img_id] += 1
        ranked = sorted(
            [(scores[img_id] * fired[img_id], family_counts[(img_id, o)], img_id) for img_id in scores],
            key=lambda x: (-x[0], -x[1], x[2]),
        )
        per_sponsor_ranked[o] = ranked
        for sc, fcnt, img_id in ranked:
            prev = best_for_id.get(img_id)
            if prev is None or (sc, fcnt) > (prev[1], prev[2]):
                best_for_id[img_id] = (o, sc, fcnt)

    return {
        'family_counts': dict(family_counts),
        'per_sponsor_ranked': per_sponsor_ranked,
        'fused_top1_by_id': {i: (owner, round(score, 6), count)
                             for i, (owner, score, count) in best_for_id.items()},
        'multi_ocr_ids': multi_ocr_ids,
        'shared_ids': shared_ids,
    }


def build_fused_shortlist(order, fusion, shortlist_fraction=0.45, per_sponsor_quota=8, extra_ids=None):
    """Prioritize multi-OCR and sponsor quotas, then capped shared matches and Ridge fill.

    Sponsors with zero evidence-backed candidates receive zero quota slots so they never crowd out
    real sponsors. Any explicit extra_ids are appended after the base shortlist.
    """
    N = len(order)
    k_short = max(1, math.floor(N * shortlist_fraction)) if shortlist_fraction < 1.0 else N
    rank_of = {i: idx + 1 for idx, i in enumerate(order)}

    selected = []
    seen = set()

    def _add(img_id):
        if len(selected) < k_short and img_id in rank_of and img_id not in seen:
            seen.add(img_id)
            selected.append(img_id)

    def add_ranked(ids, limit):
        for i in sorted(ids, key=lambda x: rank_of.get(x, N + 1)):
            if len(selected) >= limit:
                break
            _add(i)

    # 1. Multi-sponsor OCR photos and evidence-backed per-sponsor quotas first
    add_ranked(fusion['multi_ocr_ids'], k_short)
    if per_sponsor_quota > 0:
        sorted_owners = sorted(fusion['per_sponsor_ranked'])
        for slot in range(per_sponsor_quota):
            if len(selected) >= k_short:
                break
            for o in sorted_owners:
                if len(selected) >= k_short:
                    break
                items = fusion['per_sponsor_ranked'][o]
                if slot < len(items):
                    _add(items[slot][2])

    # 2. Shared-merch photos fill up to 25% of the shortlist ceiling without starving sponsors
    shared_cap = max(1, k_short // 4)
    add_ranked(fusion['shared_ids'], min(k_short, len(selected) + shared_cap))

    # 3. Fill remaining budget up to k_short from Stage 1's calibrated Ridge order
    for i in order:
        if len(selected) >= k_short:
            break
        _add(i)

    # 4. Append any explicit extra_ids beyond base budget
    rescued = []
    for i in (extra_ids or []):
        if i in rank_of and i not in seen:
            seen.add(i)
            selected.append(i)
            rescued.append(i)

    deferred = [i for i in order if i not in seen]
    return selected, deferred, rescued


def _read_exif_meta(fpath):
    try:
        if is_heif(fpath):
            exif_bytes = _heif_module().open_heif(fpath).info.get('exif')
            if not exif_bytes:
                return None, ''
            ex = Image.Exif()
            ex.load(exif_bytes)
        else:
            with Image.open(fpath) as im:
                ex = im.getexif()
        make = str(ex.get(271) or '').strip()
        model = str(ex.get(272) or '').strip()
        sub = ex.get_ifd(0x8769) if hasattr(ex, 'get_ifd') else {}
        dt = sub.get(36867) or ex.get(36867) or ex.get(306)
        serial = str(sub.get(42033) or '').strip()
        ts = datetime.strptime(str(dt).strip()[:19], '%Y:%m:%d %H:%M:%S').timestamp() if dt else None
        cam = f"{make}|{model}|{serial}" if (make or model or serial) else ''
        return ts, cam
    except Exception:
        return None, ''


def _load_global_vec(emb_file):
    with np.load(emb_file, allow_pickle=False) as archive:
        v = archive['features'][0].astype(np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-6)


def find_same_camera_burst_links(
    anchor_ids,
    candidate_ids,
    file_by_id,
    embedding_by_id,
    dt_max_seconds=60.0,
    sim_min=0.75,
    top_k_per_anchor=3,
    max_window_fanout=8,
):
    """Find safe 1-hop same-camera EXIF burst links from verified anchors to candidate photos.

    Safety rules:
      - Exact EXIF camera match (Make|Model|Serial) to eliminate cross-camera clock skew.
      - Never propagates across unverified hops (caller supplies only F>=2 non-slide anchors).
      - Fan-out cap: if an anchor has > max_window_fanout candidates in window, cap to top-2.
    Returns {candidate_id: {'anchor_id': str, 'dt': float, 'scene_sim': float}}.
    """
    needed = sorted(set(anchor_ids) | set(candidate_ids))
    if not anchor_ids or not candidate_ids:
        return {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        exif_list = list(pool.map(lambda i: _read_exif_meta(file_by_id[i]), needed))
        vec_list = list(pool.map(lambda i: _load_global_vec(embedding_by_id[i]), needed))

    meta = dict(zip(needed, exif_list))
    vecs = dict(zip(needed, vec_list))

    # Group candidates by camera for fast lookup
    cands_by_cam = defaultdict(list)
    for cid in candidate_ids:
        ts_c, cam_c = meta[cid]
        if ts_c is not None and cam_c:
            cands_by_cam[cam_c].append((ts_c, cid))

    links = {}
    for aid in anchor_ids:
        ts_a, cam_a = meta[aid]
        if ts_a is None or not cam_a or cam_a not in cands_by_cam:
            continue
        va = vecs[aid]
        eff_dt = dt_max_seconds if not cam_a.endswith('|') else min(dt_max_seconds, 10.0)
        eff_sim = sim_min if not cam_a.endswith('|') else max(sim_min, 0.85)
        in_window = []
        for ts_c, cid in cands_by_cam[cam_a]:
            dt = abs(ts_c - ts_a)
            if dt <= eff_dt:
                sim = float(va @ vecs[cid])
                if sim >= eff_sim:
                    in_window.append((sim, dt, cid))
        if not in_window:
            continue
        in_window.sort(key=lambda x: (-x[0], x[1], x[2]))
        cap = 2 if len(in_window) > max_window_fanout else top_k_per_anchor
        for sim, dt, cid in in_window[:cap]:
            prev = links.get(cid)
            if prev is None or sim > prev['scene_sim']:
                links[cid] = {'anchor_id': aid, 'dt': round(dt, 2), 'scene_sim': round(sim, 4)}
    return links
