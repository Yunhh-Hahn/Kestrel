"""Scoped representative face matching for recovering workshop & booth shots.

Uses InsightFace buffalo_l (SCRFD detector + ArcFace w600k_r50 ONNX) with graceful
fallback to facenet-pytorch (MTCNN + InceptionResnetV1) to:
  1) Discover verified sponsor representatives automatically from Stage 2's
     auto_attributed anchor photos: a face qualifies as a rep for sponsor S
     ONLY when it appears in >= min_anchor_appearances (default 2) distinct
     auto_attributed photos of S AND does NOT appear in any other sponsor's
     auto_attributed or needs_review photos (auto-excluding event organizers
     and cross-booth visitors).
  2) Match rejected photos against the verified rep face bank and route
     high-similarity matches (cosine >= match_sim, margin >= margin_min)
     into needs_review/<Sponsor>/ (never auto_attributed, protecting
     auto_attributed precision).

Per-photo face embeddings are cached by original photo SHA256 + backend name.
"""
from collections import Counter, defaultdict, deque
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from image_decode import is_heif, open_rgb
from attribution_policy import allowed_sponsors, canon_key, has_guard_flags, make_resolver
from stage2_inference import read_json, sha256_file


def default_face_thresholds(backend):
    """Return canonical cosine thresholds for a face embedding backend."""
    if backend == 'insightface_buffalo_l':
        # ArcFace w600k_r50 L2-normalized cosine thresholds (tighter separation than VGGFace2)
        return {'rep_cluster_sim': 0.48, 'cross_sponsor_reject_sim': 0.40, 'match_sim': 0.45, 'margin_min': 0.08}
    return {'rep_cluster_sim': 0.72, 'cross_sponsor_reject_sim': 0.70, 'match_sim': 0.74, 'margin_min': 0.08}


def flatten_rep_bank(rep_bank):
    """Flatten {sponsor: [{'anchor_count', 'centroid'}, ...]} into parallel lists + matrix."""
    rep_sponsors, rep_counts, rep_vecs, sources = [], [], [], []
    for sp, reps in rep_bank.items():
        for rep in reps:
            rep_sponsors.append(sp)
            rep_counts.append(rep['anchor_count'])
            sources.append(rep.get('source'))
            rep_vecs.append(rep['centroid'])
    return rep_sponsors, rep_counts, np.stack(rep_vecs), sources


def score_face_against_rep_bank(vecs, rep_sponsors, rep_counts, rep_mat, sources, match_sim, margin_min):
    """Return (top_sp, top_sim, second_sim, anchor_count, passed) or None if no faces."""
    if vecs is None or len(vecs) == 0:
        return None
    sims = vecs @ rep_mat.T
    sp_best, sp_cnt, trusted = {}, {}, {}
    for j, sp in enumerate(rep_sponsors):
        val = float(sims[:, j].max())
        if val > sp_best.get(sp, -1.0):
            sp_best[sp] = val
            sp_cnt[sp] = rep_counts[j]
            trusted[sp] = sources[j] == 'user_headshot'
    ranked_sp = sorted(sp_best.items(), key=lambda x: -x[1])
    top_sp, top_sim = ranked_sp[0]
    second_sim = ranked_sp[1][1] if len(ranked_sp) > 1 else 0.0
    eff_match_sim = max(match_sim, 0.65) if sp_cnt[top_sp] < 3 and not trusted[top_sp] else match_sim
    passed = (top_sim >= eff_match_sim) and ((top_sim - second_sim) >= margin_min)
    return top_sp, top_sim, second_sim, sp_cnt[top_sp], passed


def _resize_max(im, max_edge=800):
    w, h = im.size
    m = max(w, h)
    if m <= max_edge:
        return im.copy()
    scale = max_edge / float(m)
    return im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)


def _load_resized_rgb(photo_path, max_edge=800):
    """Fast EXIF-oriented RGB decode+downscale using libjpeg DCT draft for JPEGs."""
    if is_heif(photo_path):
        with open_rgb(photo_path) as raw:
            return _resize_max(raw, max_edge)
    with Image.open(photo_path) as raw:
        if raw.format == 'JPEG':
            raw.draft('RGB', (max_edge, max_edge))
        oriented = ImageOps.exif_transpose(raw)
        try:
            rgb = oriented if oriented.mode == 'RGB' else oriented.convert('RGB')
            try:
                return _resize_max(rgb, max_edge)
            finally:
                if rgb is not oriented:
                    rgb.close()
        finally:
            if oriented is not raw:
                oriented.close()


class FaceEmbedder:
    """Lazy-loaded InsightFace buffalo_l (ArcFace ONNX) face detector/embedder with facenet fallback."""

    def __init__(self, backend='auto', max_edge=800, min_prob=0.65, min_area_frac=0.0025):
        self.requested_backend = backend
        self.backend = None
        self.max_edge = max_edge
        self.min_prob = min_prob
        self.min_area_frac = min_area_frac
        self._app = None
        self._mtcnn = None
        self._resnet = None
        self._device = 'cpu'

    def _resolve_backend(self):
        """Determine which face backend will be used without loading/compiling models."""
        if self.backend is not None:
            return self.backend
        if self.requested_backend in ('auto', 'insightface', 'insightface_buffalo_l'):
            import importlib.util
            if (
                importlib.util.find_spec('onnxruntime') is not None
                and importlib.util.find_spec('insightface') is not None
            ):
                return 'insightface_buffalo_l'
            if self.requested_backend in ('insightface', 'insightface_buffalo_l'):
                return 'insightface_buffalo_l'
        return 'facenet_vggface2'

    def _ensure_loaded(self):
        if self._app is not None or self._resnet is not None:
            return
        if self.requested_backend in ('auto', 'insightface', 'insightface_buffalo_l'):
            try:
                import os
                import onnxruntime as ort
                from insightface.app import FaceAnalysis
                avail = ort.get_available_providers()
                providers = []
                if 'CoreMLExecutionProvider' in avail:
                    coreml_cache = Path(
                        os.environ.get(
                            'SURGE_COREML_CACHE_DIR',
                            str(Path.home() / '.cache' / 'surge' / 'ort-coreml-cache'),
                        )
                    )
                    coreml_cache.mkdir(parents=True, exist_ok=True)
                    providers.append(('CoreMLExecutionProvider', {'ModelCacheDirectory': str(coreml_cache)}))
                if 'CPUExecutionProvider' in avail or not providers:
                    providers.append('CPUExecutionProvider')
                app = FaceAnalysis(name='buffalo_l', providers=providers, allowed_modules=['detection', 'recognition'])
                app.prepare(ctx_id=0, det_size=(640, 640))
                self._app = app
                self.backend = 'insightface_buffalo_l'
                return
            except Exception:
                if self.requested_backend != 'auto':
                    raise
        import torch
        from facenet_pytorch import InceptionResnetV1, MTCNN
        self._device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        self._mtcnn = MTCNN(keep_all=True, min_face_size=36, device='cpu')
        self._resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self._device)
        self.backend = 'facenet_vggface2'

    def _embed_pil(self, im):
        embs = np.zeros((0, 512), dtype=np.float32)
        out_boxes = np.zeros((0, 4), dtype=np.float32)
        w, h = im.size
        img_area = float(w * h)
        if self.backend == 'insightface_buffalo_l':
            bgr = np.asarray(im, dtype=np.uint8)[:, :, ::-1].copy()
            det_model = getattr(self._app, 'det_model', None)
            models_dict = getattr(self._app, 'models', None)
            rec_model = models_dict.get('recognition') if isinstance(models_dict, dict) else None
            liveness = getattr(self._app, 'addons', {}).get('liveness') if isinstance(getattr(self._app, 'addons', None), dict) else None
            if det_model is not None and rec_model is not None and liveness is None:
                from insightface.app.common import Face
                bboxes, kpss = det_model.detect(bgr, max_num=0, metric='default')
                kept_vecs, kept_boxes = [], []
                for i in range(bboxes.shape[0]):
                    score = float(bboxes[i, 4])
                    if score < self.min_prob:
                        continue
                    x0, y0, x1, y1 = [float(v) for v in bboxes[i, 0:4]]
                    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
                    if area / max(1.0, img_area) < self.min_area_frac:
                        continue
                    kps = kpss[i] if kpss is not None else None
                    face = Face(bbox=bboxes[i, 0:4], kps=kps, det_score=bboxes[i, 4])
                    rec_model.get(bgr, face)
                    v = np.asarray(face.normed_embedding, dtype=np.float32)
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-6:
                        kept_vecs.append(v / nrm)
                        kept_boxes.append([max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)])
            else:
                faces = self._app.get(bgr)
                kept_vecs, kept_boxes = [], []
                for f in faces:
                    score = float(getattr(f, 'det_score', 0.0))
                    if score < self.min_prob:
                        continue
                    x0, y0, x1, y1 = [float(v) for v in f.bbox]
                    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
                    if area / max(1.0, img_area) < self.min_area_frac:
                        continue
                    v = np.asarray(f.normed_embedding, dtype=np.float32)
                    nrm = float(np.linalg.norm(v))
                    if nrm > 1e-6:
                        kept_vecs.append(v / nrm)
                        kept_boxes.append([max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)])
            if kept_vecs:
                embs = np.stack(kept_vecs).astype(np.float32)
                out_boxes = np.asarray(kept_boxes, dtype=np.float32)
        else:
            import torch
            boxes, probs = self._mtcnn.detect(im)
            if boxes is not None and probs is not None:
                keep_boxes = []
                for box, prob in zip(boxes, probs):
                    if prob is None or float(prob) < 0.95:
                        continue
                    x0, y0, x1, y1 = [float(v) for v in box]
                    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
                    if area / max(1.0, img_area) < self.min_area_frac:
                        continue
                    keep_boxes.append([max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1)])
                if keep_boxes:
                    crops = []
                    for x0, y0, x1, y1 in keep_boxes:
                        bw, bh = x1 - x0, y1 - y0
                        px, py = bw * 0.15, bh * 0.15
                        cx0, cy0 = max(0, int(x0 - px)), max(0, int(y0 - py))
                        cx1, cy1 = min(w, int(x1 + px)), min(h, int(y1 + py))
                        face_im = im.crop((cx0, cy0, cx1, cy1)).resize((160, 160), Image.Resampling.BILINEAR)
                        arr = (np.asarray(face_im, dtype=np.float32) - 127.5) / 128.0
                        crops.append(np.transpose(arr, (2, 0, 1)))
                        face_im.close()
                    batch = torch.from_numpy(np.stack(crops)).to(self._device)
                    with torch.no_grad():
                        vecs = self._resnet(batch).detach().cpu().numpy().astype(np.float32)
                    norms = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-6)
                    embs = vecs / norms
                    out_boxes = np.asarray(keep_boxes, dtype=np.float32)
        return embs, out_boxes

    def _cache_file(self, cache_dir, photo_id):
        if cache_dir is None:
            return None
        cdir = Path(cache_dir) / f'face-cache-{self._resolve_backend()}'
        cdir.mkdir(parents=True, exist_ok=True)
        return cdir / f'{photo_id}.npz'

    def _save_cache(self, cfile, embs, out_boxes):
        if cfile is not None:
            tmp = cfile.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, embeddings=embs, boxes=out_boxes)
            tmp.replace(cfile)

    def embed_photo(self, photo_path, photo_id, cache_dir=None):
        """Return (embeddings [K, 512] float32, boxes [K, 4] float32) for prominent faces."""
        cfile = self._cache_file(cache_dir, photo_id)
        if cfile is not None and cfile.exists():
            with np.load(cfile, allow_pickle=False) as z:
                return z['embeddings'].astype(np.float32), z['boxes'].astype(np.float32)

        self._ensure_loaded()
        cfile = self._cache_file(cache_dir, photo_id)
        if cfile is not None and cfile.exists():
            with np.load(cfile, allow_pickle=False) as z:
                return z['embeddings'].astype(np.float32), z['boxes'].astype(np.float32)

        embs = np.zeros((0, 512), dtype=np.float32)
        out_boxes = np.zeros((0, 4), dtype=np.float32)
        ok = False
        try:
            im = _load_resized_rgb(photo_path, self.max_edge)
            try:
                embs, out_boxes = self._embed_pil(im)
                ok = True
            finally:
                im.close()
        except Exception:
            pass

        if ok:
            self._save_cache(cfile, embs, out_boxes)
        return embs, out_boxes

    def embed_photos_batch(self, items, cache_dir=None, max_workers=4):
        """Embed a sequence of (photo_path, photo_id) with background decode prefetch.

        Returns {photo_id: embeddings [K, 512] float32}.
        """
        items = list(items)
        results = {}
        uncached = []
        seen = set()
        for photo_path, photo_id in items:
            if photo_id in seen:
                continue
            seen.add(photo_id)
            cfile = self._cache_file(cache_dir, photo_id)
            if cfile is not None and cfile.exists():
                with np.load(cfile, allow_pickle=False) as z:
                    results[photo_id] = z['embeddings'].astype(np.float32)
            else:
                uncached.append((photo_path, photo_id, cfile))

        if not uncached:
            return results

        prev_backend = self._resolve_backend()
        self._ensure_loaded()
        if self.backend != prev_backend:
            # A cache-only hit from the speculative backend cannot join the fallback batch.
            return self.embed_photos_batch(items, cache_dir=cache_dir, max_workers=max_workers)

        def _decode(arg):
            path, pid, cfile = arg
            try:
                return pid, cfile, _load_resized_rgb(path, self.max_edge)
            except Exception:
                return pid, cfile, None

        workers = max(1, min(max_workers, len(uncached)))
        max_in_flight = workers * 2
        with ThreadPoolExecutor(max_workers=workers) as pool:
            it = iter(uncached)
            pending = deque()
            for _ in range(min(max_in_flight, len(uncached))):
                pending.append(pool.submit(_decode, next(it)))
            while pending:
                pid, cfile, im = pending.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    pending.append(pool.submit(_decode, nxt))
                embs = np.zeros((0, 512), dtype=np.float32)
                out_boxes = np.zeros((0, 4), dtype=np.float32)
                ok = False
                if im is not None:
                    try:
                        embs, out_boxes = self._embed_pil(im)
                        ok = True
                    except Exception:
                        pass
                    finally:
                        im.close()
                if ok:
                    self._save_cache(cfile, embs, out_boxes)
                results[pid] = embs
        return results


def _count_distinct_anchor_captures(
    anchor_ids,
    anchor_meta_by_id,
    max_burst_seconds=15.0,
    burst_sim=0.70,
    near_dup_sim=0.90,
):
    """Collapse rapid same-camera bursts and near-duplicate re-exports into distinct captures."""
    # Missing vectors cannot establish independent captures.
    ids = [i for i in anchor_ids if i in anchor_meta_by_id]
    groups = capture_groups(ids, anchor_meta_by_id, max_burst_seconds=max_burst_seconds,
                            burst_sim=burst_sim, near_dup_sim=near_dup_sim)
    return len(set(groups.values()))


def capture_groups(ids, metadata, *, max_burst_seconds, burst_sim, near_dup_sim, destinations=None):
    """Group near-duplicates and same-camera bursts, optionally within identical folder sets."""
    parent = {pid: pid for pid in ids}

    def find(pid):
        while parent[pid] != pid:
            parent[pid] = parent[parent[pid]]
            pid = parent[pid]
        return pid

    for i, left in enumerate(ids):
        first = metadata.get(left)
        if first is None:
            continue
        (ti, ci), vi = first
        for j in range(i + 1, len(ids)):
            right = ids[j]
            if destinations is not None and destinations[left] != destinations[right]:
                continue
            second = metadata.get(right)
            if second is None:
                continue
            (tj, cj), vj = second
            sim = float(vi @ vj)
            same_burst = (
                ci and ci == cj and ci != '||'
                and ti is not None and tj is not None
                and abs(ti - tj) <= max_burst_seconds and sim >= burst_sim
            )
            if same_burst or sim >= near_dup_sim:
                parent[find(left)] = find(right)
    return {pid: find(pid) for pid in ids}


def build_rep_face_bank(
    auto_rows,
    embs_by_id,
    min_anchor_appearances=3,
    rep_cluster_sim=0.48,
    cross_sponsor_reject_sim=0.40,
    extra_cross_sponsor_rows=None,
    negative_face_ids=None,
    max_negative_appearances=3,
    anchor_meta_by_id=None,
    min_distinct_anchors=2,
):
    """Discover verified sponsor representative face centroids from auto_attributed anchors.

    A face cluster is accepted as a verified rep for sponsor S iff:
      1) It appears in >= min_anchor_appearances distinct auto_attributed photos of S.
      2) Its centroid does NOT match (>= cross_sponsor_reject_sim) any face in another
         sponsor's auto_attributed (or extra_cross_sponsor_rows) photos (auto-excludes
         event organizers/execs and cross-booth participants).
    Returns {sponsor: [{'centroid': np.ndarray(512,), 'anchor_count': int, 'anchor_ids': list}]}.
    """
    faces_by_sp = defaultdict(list)
    for r in auto_rows:
        if r.get('route') != 'sponsor' or not r.get('primary_sponsors'):
            continue
        sp = r['primary_sponsors'][0]
        vecs = embs_by_id.get(r['id'])
        if vecs is None or len(vecs) == 0:
            continue
        for v in vecs:
            faces_by_sp[sp].append((r['id'], v))

    # Build cross-sponsor exclusion banks:
    # - auto_attributed faces from another sponsor reject on >= 1 match (high-precision anchor)
    # - unverified extra_cross_sponsor_rows (needs_review) reject on >= 2 distinct photos of
    #   another sponsor so a single VLM needs_review hallucination cannot wipe out a verified rep.
    auto_mats = {
        sp: np.stack([v for _, v in items])
        for sp, items in faces_by_sp.items()
        if items
    }
    extra_by_sp = defaultdict(list)
    for r in (extra_cross_sponsor_rows or []):
        if r.get('route') != 'sponsor' or not r.get('primary_sponsors'):
            continue
        sp = r['primary_sponsors'][0]
        vecs = embs_by_id.get(r['id'])
        if vecs is not None and len(vecs):
            extra_by_sp[sp].append((r['id'], vecs))

    rep_bank = {}
    for sp, items in faces_by_sp.items():
        if len(items) < min_anchor_appearances:
            continue
        clusters = []
        for pid, vec in items:
            best_ci, best_sim = -1, -1.0
            for ci, cl in enumerate(clusters):
                sim = float(vec @ cl['centroid'])
                if sim > best_sim:
                    best_sim, best_ci = sim, ci
            if best_sim >= rep_cluster_sim:
                cl = clusters[best_ci]
                cl['ids'].add(pid)
                cl['vecs'].append(vec)
                c = np.mean(np.stack(cl['vecs']), axis=0)
                cl['centroid'] = c / max(float(np.linalg.norm(c)), 1e-6)
            else:
                clusters.append({'ids': {pid}, 'vecs': [vec], 'centroid': vec.copy()})

        verified = []
        for cl in clusters:
            if len(cl['ids']) < min_anchor_appearances:
                continue
            distinct_count = (
                _count_distinct_anchor_captures(sorted(cl['ids']), anchor_meta_by_id)
                if anchor_meta_by_id is not None
                else len(cl['ids'])
            )
            min_required_distinct = min(min_distinct_anchors, min_anchor_appearances)
            if distinct_count < min_required_distinct:
                continue
            centroid = cl['centroid']
            is_cross_sponsor = False
            for other_sp, other_mat in auto_mats.items():
                if other_sp == sp:
                    continue
                if float((other_mat @ centroid).max()) >= cross_sponsor_reject_sim:
                    is_cross_sponsor = True
                    break
            if not is_cross_sponsor and extra_by_sp:
                other_extra_ids = set()
                for other_sp, rows_vecs in extra_by_sp.items():
                    if other_sp == sp:
                        continue
                    for rpid, rvecs in rows_vecs:
                        if float((rvecs @ centroid).max()) >= cross_sponsor_reject_sim:
                            other_extra_ids.add(rpid)
                            if len(other_extra_ids) >= 2:
                                is_cross_sponsor = True
                                break
                    if is_cross_sponsor:
                        break
            if not is_cross_sponsor:
                verified.append({
                    'centroid': centroid,
                    'anchor_count': len(cl['ids']),
                    'distinct_anchor_count': distinct_count,
                    'anchor_ids': sorted(cl['ids']),
                })
        if verified:
            rep_bank[sp] = verified
    return filter_roaming_reps(rep_bank, embs_by_id, negative_face_ids,
                               cross_sponsor_reject_sim, max_negative_appearances)


def filter_roaming_reps(
    rep_bank,
    embs_by_id,
    negative_face_ids,
    cross_sponsor_reject_sim=0.40,
    max_negative_appearances=3,
):
    """Drop auto-discovered rep centroids appearing in >= max_negative_appearances VLM-negative photos.

    Preserves explicit user-supplied headshot seeds (source == 'user_headshot').
    """
    if not rep_bank or not negative_face_ids:
        return rep_bank
    neg_ids = [nid for nid in dict.fromkeys(negative_face_ids) if embs_by_id.get(nid) is not None and len(embs_by_id.get(nid))]
    if not neg_ids:
        return rep_bank
    filtered = {}
    for sp, reps in rep_bank.items():
        kept = []
        for rep in reps:
            if rep.get('source') == 'user_headshot':
                kept.append(rep)
                continue
            centroid = rep['centroid']
            neg_hits = 0
            for nid in neg_ids:
                if float((embs_by_id[nid] @ centroid).max()) >= cross_sponsor_reject_sim:
                    neg_hits += 1
                    if neg_hits >= max_negative_appearances:
                        break
            if neg_hits < max_negative_appearances:
                kept.append(rep)
        if kept:
            filtered[sp] = kept
    return filtered


def load_headshot_entries(rep_headshots_path, *, context, album_ids):
    """Validate every eligible source before any cache lookup or embedding."""
    p = Path(rep_headshots_path)
    data = read_json(p)
    if not isinstance(data, dict) or not isinstance(data.get('headshots'), list):
        raise ValueError('Invalid headshot manifest')
    resolve = make_resolver(context)
    album = set(album_ids)
    out = []
    for entry in data['headshots']:
        if not isinstance(entry, dict) or not all(
                isinstance(entry.get(k), str) and entry[k].strip() for k in ('name', 'file')):
            raise ValueError('Headshots need a name and file')
        name = resolve(entry['name'])
        if not name:
            continue
        fp = (p.parent / entry['file']).resolve(strict=True)
        sha = sha256_file(fp)
        if entry.get('sha256', sha) != sha:
            raise ValueError('Headshot SHA256 mismatch')
        if sha in album or any(entry.get(k) in album for k in ('source_sha256', 'source_id')):
            raise ValueError('Album contains rep-headshot sources')
        out.append({'name': name, 'file': str(fp), 'sha256': sha})
    return out


def merge_headshot_seeds(rep_bank, rep_headshots_path, embedder, cache_dir=None, *, context, album_ids):
    """Only use the largest detected face per verified, eligible headshot."""
    entries = load_headshot_entries(rep_headshots_path, context=context, album_ids=album_ids)
    return _merge_entries(rep_bank, entries, embedder, cache_dir)


def _merge_entries(rep_bank, entries, embedder, cache_dir):
    added = 0
    for entry in entries:
        seed_id = f"headshot-{entry['sha256']}"
        embs, boxes = embedder.embed_photo(entry['file'], seed_id, cache_dir=cache_dir)
        if embs is None or len(embs) == 0:
            continue
        if boxes is not None and len(boxes) == len(embs):
            areas = [(float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])) for b in boxes]
            best_idx = int(np.argmax(areas))
        else:
            best_idx = 0
        vec = embs[best_idx].astype(np.float32)
        vec = vec / max(float(np.linalg.norm(vec)), 1e-6)
        rep_bank.setdefault(entry['name'], []).append({
            'centroid': vec,
            'anchor_count': 1,
            'anchor_ids': [f"headshot:{entry['sha256'][:12]}"],
            'source': 'user_headshot',
        })
        added += 1
    return rep_bank, added


def judged_negative_ids(raw):
    """One vote per independently judged photo, never its synthetic burst copies."""
    return {pid for pid, rec in raw.items()
            if (rec.get('parsed') or {}).get('route') == 'none'
            and not rec.get('burst_dedup_skipped') and not rec.get('synthetic')
            and not rec.get('burst_rep_id') and not rec.get('review_only') and not rec.get('error')}


def capture_metadata(rows, embeddings):
    from stage1_signal_fusion import _load_global_vec, _read_exif_meta

    meta = {}
    for row in rows:
        pid = row['id']
        if pid in embeddings and row.get('file'):
            try:
                meta[pid] = _read_exif_meta(row['file']), _load_global_vec(embeddings[pid])
            except (OSError, ValueError, KeyError, IndexError):
                continue
    return meta


def build_scoped_bank(anchors, others, faces, thresholds, raw, metadata, minimum, *, nomination=False):
    """Share capture and roaming checks while keeping nomination thresholds separate."""
    cluster = thresholds['rep_cluster_sim']
    bank = build_rep_face_bank(
        anchors, faces, min_anchor_appearances=minimum,
        rep_cluster_sim=max(.55, cluster) if nomination else cluster,
        cross_sponsor_reject_sim=thresholds['cross_sponsor_reject_sim'],
        extra_cross_sponsor_rows=others, negative_face_ids=judged_negative_ids(raw),
        anchor_meta_by_id=metadata,
    )
    if nomination:
        # A burst with three files but only two captures cannot provide three supports.
        for reps in bank.values():
            for rep in reps:
                rep['anchor_count'] = rep['distinct_anchor_count']
    return bank


def representative_matches(anchors, reviews, photos, raw, context, stage1_dir, minimum,
                           faces, backend, thresholds, cache_dir, headshots):
    """Return verified photo matches and diagnostics for either fusion strategy."""
    start = time.monotonic()
    entries = load_headshot_entries(headshots, context=context, album_ids=photos) if headshots else []
    if not anchors and not entries:
        return {}, None
    allowed = allowed_sponsors(context)
    anchors = [r for r in anchors if canon_key(r['primary_sponsors'][0]) in allowed
               and not has_guard_flags(r)]
    counts = Counter(r['primary_sponsors'][0] for r in anchors)
    eligible = any(n >= minimum for n in counts.values())
    metadata = None
    if eligible and stage1_dir is not None:
        path = Path(stage1_dir) / 'rankings.json'
        rows = read_json(path)['images'] if path.is_file() else []
        metadata = capture_metadata(anchors, {x['id']: x['embedding_file'] for x in rows})

    # Precomputed vectors pin the backend for headshots too. Otherwise select once
    # for the entire batch, including any cache hits, before building centroids.
    if faces is None:
        embedder = FaceEmbedder(backend=backend or 'auto')
        items = [(row['file'], pid) for pid, row in photos.items()]
        faces = embedder.embed_photos_batch(items, cache_dir=cache_dir) if eligible or entries else {}
        backend = embedder.backend or embedder._resolve_backend()
    else:
        backend = backend if backend and backend != 'auto' else 'insightface_buffalo_l'
        embedder = None
    defs = thresholds or default_face_thresholds(backend)
    bank = build_scoped_bank(anchors, reviews, faces, defs, raw, metadata, minimum) if eligible else {}
    if entries:
        if embedder is None or embedder.backend is None:
            embedder = FaceEmbedder(backend=backend)
        bank, _ = _merge_entries(bank, entries, embedder, cache_dir)

    hits = {}
    if bank:
        flat = flatten_rep_bank(bank)
        for pid in photos:
            hit = score_face_against_rep_bank(faces.get(pid), *flat, defs['match_sim'], defs['margin_min'])
            if hit and hit[4]:
                hits[pid] = hit[0], hit[1], hit[3]
    return hits, {
        'status': 'complete' if bank else 'no_verified_reps',
        'backend': backend,
        'rep_sponsors': len(bank),
        'rep_centroids_by_sponsor': {sp: len(reps) for sp, reps in bank.items()},
        'face_hits_total': len(hits),
        'seconds': round(time.monotonic() - start, 2),
    }
