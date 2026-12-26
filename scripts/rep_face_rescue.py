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
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from image_decode import is_heif, open_rgb


def default_face_thresholds(backend):
    """Return canonical cosine thresholds for a face embedding backend."""
    if backend == 'insightface_buffalo_l':
        # ArcFace w600k_r50 L2-normalized cosine thresholds (tighter separation than VGGFace2)
        return {'rep_cluster_sim': 0.48, 'cross_sponsor_reject_sim': 0.40, 'match_sim': 0.45, 'margin_min': 0.08}
    return {'rep_cluster_sim': 0.72, 'cross_sponsor_reject_sim': 0.70, 'match_sim': 0.74, 'margin_min': 0.08}


def flatten_rep_bank(rep_bank):
    """Flatten {sponsor: [{'anchor_count', 'centroid'}, ...]} into parallel lists + matrix."""
    rep_sponsors, rep_counts, rep_vecs = [], [], []
    for sp, reps in rep_bank.items():
        for rep in reps:
            rep_sponsors.append(sp)
            rep_counts.append(rep['anchor_count'])
            rep_vecs.append(rep['centroid'])
    return rep_sponsors, rep_counts, np.stack(rep_vecs)


def score_face_against_rep_bank(vecs, rep_sponsors, rep_counts, rep_mat, match_sim, margin_min):
    """Return (top_sp, top_sim, second_sim, anchor_count, passed) or None if no faces."""
    if vecs is None or len(vecs) == 0:
        return None
    sims = vecs @ rep_mat.T
    sp_best, sp_cnt = {}, {}
    for j, sp in enumerate(rep_sponsors):
        val = float(sims[:, j].max())
        if val > sp_best.get(sp, -1.0):
            sp_best[sp] = val
            sp_cnt[sp] = rep_counts[j]
    ranked_sp = sorted(sp_best.items(), key=lambda x: -x[1])
    top_sp, top_sim = ranked_sp[0]
    second_sim = ranked_sp[1][1] if len(ranked_sp) > 1 else 0.0
    eff_match_sim = max(match_sim, 0.65) if sp_cnt[top_sp] < 3 else match_sim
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
                w, h = rgb.size
                m = max(w, h)
                if m > max_edge:
                    scale = max_edge / float(m)
                    return rgb.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
                return rgb.copy()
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
                if self.requested_backend == 'insightface':
                    raise
        import torch
        from facenet_pytorch import InceptionResnetV1, MTCNN
        self._device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        self._mtcnn = MTCNN(keep_all=True, min_face_size=36, device='cpu')
        self._resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self._device)
        self.backend = 'facenet_vggface2'

    @property
    def default_thresholds(self):
        return default_face_thresholds(self._resolve_backend())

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
        if self.backend != prev_backend and cache_dir is not None:
            still_uncached = []
            for photo_path, photo_id, _ in uncached:
                cfile = self._cache_file(cache_dir, photo_id)
                if cfile is not None and cfile.exists():
                    with np.load(cfile, allow_pickle=False) as z:
                        results[photo_id] = z['embeddings'].astype(np.float32)
                else:
                    still_uncached.append((photo_path, photo_id, cfile))
            uncached = still_uncached
            if not uncached:
                return results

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
    ids = list(anchor_ids)
    n = len(ids)
    if n <= 1:
        return n
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        mi = anchor_meta_by_id.get(ids[i])
        if mi is None:
            continue
        (ti, ci), vi = mi
        for j in range(i + 1, n):
            mj = anchor_meta_by_id.get(ids[j])
            if mj is None:
                continue
            (tj, cj), vj = mj
            sim = float(vi @ vj)
            same_burst = (
                bool(ci) and ci == cj and ci != '||'
                and ti is not None and tj is not None
                and abs(ti - tj) <= max_burst_seconds
                and sim >= burst_sim
            )
            near_dup = sim >= near_dup_sim
            if same_burst or near_dup:
                parent[find(i)] = find(j)
    return len({find(i) for i in range(n)})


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
            if not is_cross_sponsor and negative_face_ids:
                neg_hits = 0
                for neg_id in negative_face_ids:
                    nvecs = embs_by_id.get(neg_id)
                    if nvecs is not None and len(nvecs) and float((nvecs @ centroid).max()) >= cross_sponsor_reject_sim:
                        neg_hits += 1
                        if neg_hits >= max_negative_appearances:
                            is_cross_sponsor = True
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
    return rep_bank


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


def load_headshot_entries(rep_headshots_path):
    """Load validated headshot entries from a rep-headshots.json file."""
    import json
    p = Path(rep_headshots_path)
    if not p.is_file():
        return []
    data = json.loads(p.read_text())
    entries = data.get('headshots') if isinstance(data, dict) else []
    out = []
    for entry in (entries or []):
        name = str(entry.get('name') or '').strip()
        raw_file = str(entry.get('file') or '').strip()
        if not name or not raw_file:
            continue
        fp = Path(raw_file)
        if not fp.is_absolute():
            fp = (p.parent / fp).resolve()
        if not fp.is_file():
            continue
        sha = str(entry.get('sha256') or fp.stem)
        out.append({'name': name, 'file': str(fp), 'sha256': sha})
    return out


def merge_headshot_seeds(rep_bank, rep_headshots_path, embedder, cache_dir=None):
    """Embed optional user-supplied sponsor rep/speaker headshots into rep_bank.

    Takes the largest prominent face per headshot (skipping 0-face images cleanly)
    and adds it with source='user_headshot'. Downstream Stage 3 always routes
    face-only matches to needs_review (never auto_attributed).
    """
    entries = load_headshot_entries(rep_headshots_path)
    if not entries:
        return rep_bank, 0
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
            'anchor_count': 3,
            'anchor_ids': [f"headshot:{entry['sha256'][:12]}"],
            'source': 'user_headshot',
        })
        added += 1
    return rep_bank, added
