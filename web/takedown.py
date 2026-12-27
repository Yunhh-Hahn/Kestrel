"""Local face matching and file operations for photo release takedowns."""

from collections import Counter
from contextlib import contextmanager, suppress
import csv
import errno
import hashlib
import sys
from dataclasses import dataclass, field
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from urllib.parse import urlencode
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from fastapi import HTTPException
from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.rep_face_rescue import FaceEmbedder
from scripts.attribution_policy import safe_folder_name
from scripts.stage2_sponsor_attribution import _zero_copy_link, sha256_file
from web import run_manager as manager
from web.intake_translator import check_dimensions

MAX_EDGE = 1280
MIN_SIM = np.float32(0.22)
CONFIDENCE_COLORS = {"High": (239, 68, 68), "Medium": (245, 158, 11), "Low": (56, 189, 248)}
SESSION_ID = re.compile(r"[0-9a-f]{32}")
SESSION_FIELDS = ("session_id", "person_label", "source_kind", "album_dir", "run_id", "status",
                  "scanned", "total", "cached_hits", "error", "references", "matches")


def session_dir(runs, session_id):
    base = runs / ".takedown"
    if not SESSION_ID.fullmatch(session_id) or runs.is_symlink() or base.is_symlink():
        raise HTTPException(404, "Unknown takedown session")
    root = base / session_id
    if any(p.is_symlink() for p in (root, root / "session.json", root / "refs", root / "crops")):
        raise HTTPException(404, "Invalid takedown session")
    return root


def session_roots(runs):
    base = runs / ".takedown"
    if runs.is_symlink() or base.is_symlink() or (base.exists() and not base.is_dir()):
        raise OSError("Invalid session storage")
    if not base.exists():
        return
    for root in base.iterdir():
        if SESSION_ID.fullmatch(root.name):
            yield root


def read_session(runs, session_id):
    root = session_dir(runs, session_id)
    file = root / "session.json"
    session = manager._read_json(file) if file.is_file() else None
    if (not isinstance(session, dict) or session.get("session_id") != session_id
            or not all(k in session for k in SESSION_FIELDS)
            or not isinstance(session.get("_photos"), dict)
            or not isinstance(session["matches"], list) or not isinstance(session["references"], list)):
        raise HTTPException(404, "Unknown takedown session")
    return root, session


def new_session(runs, person_label):
    sid = uuid4().hex
    root = session_dir(runs, sid)
    root.mkdir(mode=0o700, parents=True)
    (root / "refs").mkdir()
    (root / "crops").mkdir()
    return root, dict(session_id=sid, person_label=person_label, source_kind="album", album_dir=None,
                      run_id=None, status="idle", scanned=0, total=0, cached_hits=0, error=None,
                      references=[], matches=[], _photos={})


def public_session(session):
    # Quarantine and undo affect every session that references the same original.
    # Refresh on read without rewriting all of their session files or reordering the queue.
    for match in session["matches"]:
        try:
            checked_photo(session["_photos"][match["photo_id"]])
            match["file_exists"] = True
        except HTTPException:
            match["file_exists"] = False
    counts = Counter(m["decision"] for m in session["matches"])
    result = {k: session[k] for k in SESSION_FIELDS}
    result["counts"] = dict(pending=counts["pending"], flagged=counts["flagged"],
                            dismissed=counts["dismissed"], total=len(session["matches"]))
    return result


def faces(session):
    return (face for ref in session["references"] for face in ref["faces"])


def _crop_url(root, key):
    return f"/api/takedown/sessions/{root.name}/face-crop/{key}.jpg"


def _crop(image, box, path, size):
    w, h = image.size
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) * w / 2, (y0 + y1) * h / 2
    radius = max(1, round(0.8 * max((x1 - x0) * w, (y1 - y0) * h)))
    # Keep the face centered. PIL pads the square when it crosses the image edge.
    with image.crop((round(cx) - radius, round(cy) - radius, round(cx) + radius, round(cy) + radius)) as cut:
        with manager.atomic_output(path) as out:
            cut.resize((size, size), Image.Resampling.LANCZOS).save(out, "JPEG", quality=90)


def oriented_image(source, *, reference=False):
    # web.server registers the HEIF opener once at startup.
    with Image.open(source) as raw:
        if reference:
            check_dimensions(raw)
        raw.draft("RGB", (MAX_EDGE, MAX_EDGE))
        image = ImageOps.exif_transpose(raw)
        image.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
        return image.convert("RGB")


def _detect(model, image, *, reference=False):
    model._ensure_loaded()
    w, h = image.size
    scores = None
    if model.backend == "insightface_buffalo_l":
        # FaceAnalysis otherwise discards detections below 0.5 before FaceEmbedder sees them.
        model._app.det_model.det_thresh = model.min_prob
    if reference and model.backend == "insightface_buffalo_l":
        # _embed_pil discards detection scores, which the reference picker needs.
        found = model._app.get(np.asarray(image)[:, :, ::-1].copy())
        keep = [f for f in found if f.det_score >= model.min_prob and
                (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) >= model.min_area_frac * w * h]
        vectors = [f.normed_embedding for f in keep]
        boxes = [f.bbox for f in keep]
        scores = [float(f.det_score) for f in keep]
    else:
        vectors, boxes = model._embed_pil(image)
    vectors = np.asarray(vectors, dtype=np.float32).reshape(-1, 512)
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    boxes = np.clip(boxes / np.array([w, h, w, h], np.float32), 0, 1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any() or not np.isfinite(boxes).all():
        raise ValueError("Invalid face embeddings or boxes.")
    return vectors / norms, boxes, scores


def add_references(root, session, files):
    model = FaceEmbedder(max_edge=MAX_EDGE, min_prob=0.35, min_area_frac=0.0004)
    added = []
    for upload in files:
        try:
            image = oriented_image(upload.file, reference=True)
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        with image:
            vectors, boxes, scores = _detect(model, image, reference=True)
            if not len(vectors):
                continue
            if session.get("_backend", model.backend) != model.backend:
                raise HTTPException(409, "Face model changed. Start a new session.")
            session["_backend"] = model.backend
            largest = int(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1).argmax())
            options = []
            for i, (vec, box) in enumerate(zip(vectors, boxes, strict=True)):
                fid = uuid4().hex
                with manager.atomic_output(root / "refs" / f"{fid}.npy") as out:
                    np.save(out, vec, allow_pickle=False)
                _crop(image, box, root / "refs" / f"{fid}.jpg", 160)
                options.append(dict(face_id=fid, bbox_norm=box.tolist(), selected=i == largest,
                                    det_score=scores[i] if scores is not None else 0.0,
                                    crop_url=_crop_url(root, fid)))
            added.append(dict(ref_id=uuid4().hex, filename=Path(upload.filename or "reference").name,
                              faces=options))
    if not added:
        raise HTTPException(400, "No faces detected in the uploaded images. Try a clearer photo.")
    session["references"].extend(added)


def reference_path(root, face, suffix):
    fid = face.get("face_id") if isinstance(face, dict) else None
    if not isinstance(fid, str) or not SESSION_ID.fullmatch(fid):
        raise HTTPException(409, "Invalid reference face ID.")
    directory = root / "refs"
    path = directory / (fid + suffix)
    if directory.is_symlink() or path.is_symlink() or path.resolve().parent != root.resolve() / "refs":
        raise HTTPException(409, "Invalid reference location.")
    return path


@contextmanager
def reference_files(root, ref):
    """Validate before committing deletion and pin the directory for each unlink."""
    names = [reference_path(root, face, suffix).name
             for face in ref["faces"] for suffix in (".jpg", ".npy")]
    directory = os.open(root / "refs", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        def remove_files():
            for name in names:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=directory)

        yield remove_files
    finally:
        os.close(directory)


def selected_vectors(root, session):
    vectors = []
    for face in faces(session):
        if face["selected"]:
            file = reference_path(root, face, ".npy")
            if file.is_symlink() or not file.is_file():
                raise HTTPException(400, "Missing reference. Upload the photo again.")
            try:
                vector = np.load(file, allow_pickle=False)
                if vector.shape != (512,) or not np.isfinite(vector).all():
                    raise ValueError("Invalid vector")
                vectors.append(vector)
            except (OSError, ValueError, EOFError, AttributeError) as exc:
                raise HTTPException(400, "Unreadable reference. Upload the photo again.") from exc
    if not vectors:
        raise HTTPException(400, "Select at least one reference face.")
    return np.stack(vectors)


@lru_cache(maxsize=32768)
def _digest(path, _identity):
    # The stat tuple invalidates this shortcut on replacement or an in-place edit.
    return sha256_file(path)


def photo_digest(path):
    if path.is_symlink() or not path.is_file() or path.resolve(strict=True) != path:
        raise FileNotFoundError(path)
    st = path.stat()
    return _digest(path, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))


def checked_photo(photo):
    path = Path(photo["file"])
    try:
        if photo_digest(path) == photo["sha256"]:
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    raise HTTPException(404, "Original photo unavailable or changed. Scan the album again.")


def _cached_faces(file, backend):
    if file.is_symlink() or not file.is_file():
        return None
    try:
        with np.load(file, allow_pickle=False) as cache:
            if cache["backend"].item() != backend:
                return None
            vectors, boxes = cache["embeddings"], cache["bboxes_norm"]
            if (vectors.shape == (len(boxes), 512) and boxes.shape == (len(boxes), 4)
                    and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
                    and ((boxes >= 0) & (boxes <= 1)).all()):
                return vectors, boxes
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError, OSError):
        pass
    return None


@contextmanager
def _indexed_photo(index, path, digest, model, backend):
    file = index / (digest + ".npz")
    cached = _cached_faces(file, backend)
    if cached is not None:
        yield *cached, None
        return
    with oriented_image(path) as image:
        vectors, boxes, _ = _detect(model, image)
        if model.backend != backend:
            raise ValueError("The album and reference face models differ. Start a new session.")
        if photo_digest(path) != digest:
            raise ValueError(f"{path.name} changed during the scan.")
        with manager.atomic_output(file) as out:
            np.savez(out, embeddings=vectors, bboxes_norm=boxes, backend=backend)
        # Reuse the decoded source for the preview on a cold scan.
        yield vectors, boxes, image


def _expanded_bank(session, paths, index, model, selected):
    anchors, rebuilt = [], set()
    for match in session["matches"]:
        pid = match["photo_id"]
        if match["decision"] != "flagged" or pid not in paths:
            continue
        photo = session["_photos"][pid]
        path = paths[pid]
        if str(path) != photo["file"] or photo_digest(path) != photo["sha256"]:
            continue
        with _indexed_photo(index, path, photo["sha256"], model, session["_backend"]) as (vectors, boxes, image):
            if image is not None:
                rebuilt.add(pid)
            if len(vectors):
                # Use the face the reviewer saw, even if the selected references have changed.
                best = np.linalg.norm(boxes - match["face_bbox"], axis=1).argmin()
                anchors.append(vectors[best])
    # Freeze the bank before scoring. New candidates cannot seed another hop.
    return np.vstack([selected, *anchors]), rebuilt


def _match(root, pid, path, vectors, boxes, image, bank, previous):
    decision = previous.get("decision", "pending")
    if not len(vectors):
        if decision != "pending":
            raise ValueError(f"Could not recover the reviewed face in {path.name}.")
        return None
    sims = (vectors @ bank.T).max(axis=1)
    best = sims.argmax()
    # Keep explicit decisions even if a different reference lowers the score.
    if sims[best] < MIN_SIM and decision == "pending":
        return None
    box = boxes[best].tolist()
    crop = root / "crops" / f"{pid}.jpg"
    if image is not None:
        _crop(image, box, crop, 128)
    elif previous.get("face_bbox") != box or crop.is_symlink() or not crop.is_file():
        with oriented_image(path) as original:
            _crop(original, box, crop, 128)
    query = urlencode(dict(session_id=root.name, photo_id=pid))
    return dict(photo_id=pid, filename=path.name, file=str(path), file_exists=True,
                similarity=round(float(np.clip(sims[best], -1, 1)), 7), face_bbox=box,
                face_count=len(vectors), decision=decision,
                thumb_url=f"/api/takedown/media/thumb?{query}&size=360",
                full_url=f"/api/takedown/media/full?{query}", face_crop_url=_crop_url(root, pid))


def scan(root, session, paths, selected, expand, progress):
    index = root.parent / "index"
    if index.is_symlink():
        raise ValueError("Invalid face index directory.")
    index.mkdir(mode=0o700, exist_ok=True)
    model = FaceEmbedder(max_edge=MAX_EDGE, min_prob=0.45, min_area_frac=0.0006)
    previous = {m["photo_id"]: m for m in session["matches"]}
    bank, rebuilt = _expanded_bank(session, paths, index, model, selected) if expand else (selected, set())
    photos, matches = {}, []
    last_update = time.monotonic()
    for pid, path in paths.items():
        digest = photo_digest(path)
        photos[pid] = dict(file=str(path), sha256=digest)
        prior = previous.get(pid, {}) if session["_photos"].get(pid) == photos[pid] else {}
        with _indexed_photo(index, path, digest, model, session["_backend"]) as (vectors, boxes, image):
            session["cached_hits"] += int(image is None and pid not in rebuilt)
            match = _match(root, pid, path, vectors, boxes, image, bank, prior)
            if match:
                matches.append(match)
        session["scanned"] += 1
        if time.monotonic() - last_update >= 0.5:
            progress()
            last_update = time.monotonic()
    matches.sort(key=lambda m: m["similarity"], reverse=True)
    session.update(matches=matches, _photos=photos, status="complete")


def set_decisions(session, photo_ids, decision):
    matches = {m["photo_id"]: m for m in session["matches"]}
    if not photo_ids or not all(pid in matches for pid in photo_ids):
        raise HTTPException(404, "Unknown match")
    for pid in photo_ids:
        matches[pid]["decision"] = decision


@dataclass
class FlaggedPhoto:
    path: Path
    people: dict[int, str] = field(default_factory=dict)
    match_labels: list[tuple[str, dict]] = field(default_factory=list)

    @property
    def matches(self):
        return (match for _, match in self.match_labels)

    @property
    def labels(self):
        return ", ".join(self.people.values())


def confidence_level(similarity):
    """Map cosine similarity to a human-readable confidence label."""
    if similarity >= 0.50:
        return "High"
    if similarity >= 0.35:
        return "Medium"
    return "Low"


def _annotated_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _render_annotated_preview(src_path, dest_path, annotations):
    """Render an annotated JPEG preview copy without modifying the original photo."""
    with oriented_image(src_path) as rgb:
        width, height = rgb.size
        draw = ImageDraw.Draw(rgb)
        stroke = max(3, round(min(width, height) * 0.004))
        font_size = max(14, round(min(width, height) * 0.022))
        font = _annotated_font(font_size)
        for bbox, person_label, sim in annotations:
            if not bbox or len(bbox) != 4:
                continue
            x0 = max(0, min(width - 1, round(bbox[0] * width)))
            y0 = max(0, min(height - 1, round(bbox[1] * height)))
            x1 = max(x0 + 1, min(width - 1, round(bbox[2] * width)))
            y1 = max(y0 + 1, min(height - 1, round(bbox[3] * height)))
            level = confidence_level(sim)
            color = CONFIDENCE_COLORS[level]
            draw.rectangle((x0 - 1, y0 - 1, x1 + 1, y1 + 1), outline=(0, 0, 0), width=stroke + 2)
            draw.rectangle((x0, y0, x1, y1), outline=color, width=stroke)
            score_text = f"{round(sim * 100)}% {level}"
            text = f"{person_label} · {score_text}" if person_label else score_text
            text_box = draw.textbbox((0, 0), text, font=font)
            tw, th = text_box[2] - text_box[0], text_box[3] - text_box[1]
            pad_x, pad_y = 6, 4
            pill_w, pill_h = tw + pad_x * 2, th + pad_y * 2
            px = max(0, min(width - pill_w, x0))
            py = y0 - pill_h - 2 if y0 >= pill_h + 4 else y0 + stroke + 2
            draw.rectangle((px, py, px + pill_w, py + pill_h), fill=(15, 23, 42))
            draw.rectangle((px, py, px + 4, py + pill_h), fill=color)
            draw.text((px + pad_x + 2, py + pad_y - text_box[1]), text, fill=(255, 255, 255), font=font)
        with manager.atomic_output(dest_path) as out:
            rgb.save(out, format="JPEG", quality=90, subsampling=0)


def flagged_photos(sessions):
    """Keep file identity separate from session-local photo IDs and person names."""
    flagged = {}
    for number, session in enumerate(sessions, 1):
        label = session["person_label"].strip() or f"Person-{number}"
        for match in session["matches"]:
            if match["decision"] != "flagged":
                continue
            photo = session["_photos"][match["photo_id"]]
            path = checked_photo(photo)
            key = (path, photo["sha256"])
            item = flagged.setdefault(key, FlaggedPhoto(path))
            item.match_labels.append((label, match))
            item.people[number] = label
    return flagged


def clean_photos(sessions, flagged):
    # Scans of the same source can be taken at different times.
    photos = {}
    for session in sessions:
        for photo in session["_photos"].values():
            key = (Path(photo["file"]), photo["sha256"])
            if key not in flagged and key not in photos:
                photos[key] = checked_photo(photo)
    return photos


def _unique_filename(path, used):
    """Flatten nested albums without overwriting duplicate names on macOS."""
    name = path.name
    i = 1
    while name.casefold() in used:
        i += 1
        name = f"{path.stem}__{i}{path.suffix}"
    used.add(name.casefold())
    return name


def output_names(photos):
    used = set()
    return {pid: _unique_filename(path, used) for pid, path in photos.items()}


def _person_folders(staged, flagged):
    people = {i: name for item in flagged.values() for i, name in item.people.items()}
    used = {"takedown-report.csv", "takedown-filenames.txt", "annotated"}
    folders = {}
    for number, label in sorted(people.items()):
        base = safe_folder_name(label)
        if base in {".", ".."}:
            base = f"Person-{number}"
        name = base
        suffix = 2
        while name.casefold() in used:
            name = f"{base}-{suffix}"
            suffix += 1
        (staged / name).mkdir()
        folders[number] = name
        used.add(name.casefold())
    return folders


def _report(directory, flagged, names, batch, folders=None):
    with (directory / "takedown-report.csv").open("x", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        header = ["photo_id", "filename", "similarity", "original_path", "exported_filename"]
        writer.writerow(header + (["person_label"] if batch else []))
        for key, item in flagged.items():
            match = max(item.matches, key=lambda m: m["similarity"])
            exported = names[key]
            if folders:
                exported = " | ".join(f"{folders[i]}/{names[key]}" for i in item.people)
            row = [match["photo_id"], item.path.name, match["similarity"], str(item.path), exported]
            writer.writerow(row + ([item.labels] if batch else []))


def export_photos(staged, photos, flagged, clean, link_mode, *, batch, annotate=False):
    names = output_names(photos)
    folders = _person_folders(staged, flagged) if batch and not clean else None
    annotated_dir = staged / "annotated" if annotate and not clean else None
    used_annotated = set()
    if annotated_dir is not None:
        annotated_dir.mkdir()
    for key, path in photos.items():
        if folders:
            for person in flagged[key].people:
                _zero_copy_link(path, staged / folders[person] / names[key], mode=link_mode)
        else:
            _zero_copy_link(path, staged / names[key], mode=link_mode)
        if annotated_dir is not None:
            out_name = _unique_filename(Path(names[key]).with_suffix(".jpg"), used_annotated)
            annotations = [
                (match.get("face_bbox"), label if batch else "", match["similarity"])
                for label, match in flagged[key].match_labels
            ]
            _render_annotated_preview(path, annotated_dir / out_name, annotations)
    listing = "takedown-removed.txt" if clean else "takedown-filenames.txt"
    with (staged / listing).open("x", encoding="utf-8") as out:
        for item in flagged.values():
            labels = f"\t{item.labels}" if batch and clean else ""
            out.write(f"{item.path.name}{labels}\n")
    if not clean:
        _report(staged, flagged, names, batch, folders)


@dataclass
class ActionPlan:
    run_id: str | None
    flagged: dict
    photos: dict
    revision: str


def action_plan(sessions, mode, *, batch):
    if not sessions or any(s["status"] != "complete" for s in sessions):
        raise HTTPException(400, "Complete every selected scan first.")
    active = [s for s in sessions if any(m["decision"] == "flagged" for m in s["matches"])]
    clean = mode == "export_clean_album"
    if not active:
        if batch or not clean:
            raise HTTPException(400, "Flag at least one photo.")
        active = sessions
    run_ids = {s["run_id"] for s in active}
    run_id = next(iter(run_ids)) if len(run_ids) == 1 else None
    if mode == "exclude_from_run" and not run_id:
        raise HTTPException(400, "All flagged sessions must use the same run.")
    if clean and not run_id:
        if run_ids != {None} or len({Path(s["album_dir"]).resolve() for s in active}) != 1:
            raise HTTPException(400, "All flagged sessions must use the same album or run.")
    flagged = flagged_photos(sessions)
    photos = clean_photos(active, flagged) if clean else {key: item.path for key, item in flagged.items()}
    identity = [(str(path), digest) for path, digest in sorted(photos)]
    flags = [(str(path), digest, [m["photo_id"] for m in item.matches])
             for (path, digest), item in sorted(flagged.items())]
    revision = hashlib.sha256(json.dumps([mode, run_id, identity, flags]).encode()).hexdigest()
    return ActionPlan(run_id, flagged, photos, revision)


def publish_exclusive(src, dest):
    """Publish a staged file or directory without replacing even an empty destination."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        result = libc.renamex_np(os.fsencode(src), os.fsencode(dest), 4)  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        result = libc.renameat2(-100, os.fsencode(src), -100, os.fsencode(dest), 1)  # RENAME_NOREPLACE
    else:
        raise OSError("Exclusive rename unavailable")
    if result:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), dest)


def _sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _copy_exclusive(src, dest, sha):
    # Cross-volume copies stay private and incomplete files never occupy a final path.
    tmp = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
    path = Path(tmp.name)
    try:
        with tmp, src.open("rb") as original:
            shutil.copyfileobj(original, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        if photo_digest(path) != sha:
            raise OSError("Copy verification failed.")
        shutil.copystat(src, path)
        publish_exclusive(path, dest)
    finally:
        path.unlink(missing_ok=True)


def _move_exclusive(src, dest, sha):
    if dest.parent.resolve(strict=True) != dest.parent or photo_digest(src) != sha:
        raise OSError("Photo changed during the move.")
    try:
        os.link(src, dest, follow_symlinks=False)
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.ENOTSUP, errno.EPERM):
            raise
        _copy_exclusive(src, dest, sha)
    _sync_directory(dest.parent)
    if photo_digest(dest) != sha or photo_digest(src) != sha:
        raise OSError("Photo changed during the move.")
    src.unlink()
    _sync_directory(src.parent)


def _move_files(moves):
    moved = []
    try:
        for src, dest, sha in moves:
            _move_exclusive(src, dest, sha)
            moved.append((src, dest, sha))
    except OSError:
        for src, dest, sha in reversed(moved):
            _move_exclusive(dest, src, sha)
        raise


def _journal_path(runs, target):
    base = runs / ".takedown"
    folder = base / "journals"
    if any(path.is_symlink() for path in (runs, base, folder)):
        raise ValueError("Invalid journal storage.")
    folder.mkdir(mode=0o700, exist_ok=True)
    return folder / (hashlib.sha256(os.fsencode(target)).hexdigest() + ".json")


def _write_journal(path, entries):
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            tmp.write(json.dumps(entries).encode())
            tmp.flush()
            os.fsync(tmp.fileno())
        publish_exclusive(tmp.name, path)
        _sync_directory(path.parent)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _public_map(entries):
    return [dict(original_path=e["original_path"], quarantined_path=e["quarantined_path"]) for e in entries]


def quarantine(runs, target, photos, *, report=None):
    names = output_names(photos)
    moves = [(src, target / names[key], key[1]) for key, src in photos.items()]
    entries = [dict(original_path=str(src), quarantined_path=str(dest), sha256=sha)
               for src, dest, sha in moves]
    journal = _journal_path(runs, target)
    target.mkdir(mode=0o700)
    restore = target / "restore-map.json"
    recorded = False
    try:
        _write_journal(journal, entries)
        recorded = True
        manager._write_json(restore, _public_map(entries))
        if report:
            _report(target, report, names, batch=True)
        _sync_directory(target)
        _move_files(moves)
    except OSError:
        if not any(os.path.lexists(dest) for _, dest, _ in moves):
            if recorded:
                (target / "takedown-report.csv").unlink(missing_ok=True)
                restore.unlink(missing_ok=True)
                journal.unlink()
            target.rmdir()
        raise


def _restore_plan(target, journal):
    if journal.is_symlink() or not journal.is_file():
        raise ValueError("This quarantine has no local journal.")
    entries = json.loads(journal.read_text())
    restore = target / "restore-map.json"
    if (not entries or restore.is_symlink() or not restore.is_file()
            or json.loads(restore.read_text()) != _public_map(entries)):
        raise ValueError("The restore map does not match the local journal.")
    moves, duplicates = [], []
    for entry in entries:
        src = Path(entry["quarantined_path"])
        dest = Path(entry["original_path"])
        sha = entry["sha256"]
        if (src.parent != target or dest.parent.resolve(strict=True) != dest.parent
                or not dest.parent.is_dir() or src.is_symlink() or dest.is_symlink()):
            raise ValueError("Invalid journal paths.")
        if src.exists() and photo_digest(src) != sha:
            raise ValueError("Quarantined photo changed.")
        if dest.exists():
            if not dest.is_file() or photo_digest(dest) != sha:
                raise HTTPException(409, f"Original file already exists: {dest.name}")
            # Interrupted before moving, after restoration, or between link and unlink.
            if src.exists():
                duplicates.append((src, dest, sha))
        elif src.is_file():
            moves.append((src, dest, sha))
        else:
            raise ValueError("Both copies of a journaled photo are missing.")
    return moves, duplicates


def restore_quarantine(runs, directory):
    if not directory.strip():
        raise ValueError("Choose a quarantine directory.")
    target = Path(directory).expanduser()
    if target.is_symlink() or not target.is_dir():
        raise ValueError("Invalid quarantine directory.")
    target = target.resolve(strict=True)
    journal = _journal_path(runs, target)
    moves, duplicates = _restore_plan(target, journal)
    _move_files(moves)
    for src, dest, sha in duplicates:
        if photo_digest(src) != sha or photo_digest(dest) != sha:
            raise OSError("Photo changed during recovery.")
        src.unlink()
    report = target / "takedown-report.csv"
    if report.is_file() and not report.is_symlink():
        report.unlink()
    (target / "restore-map.json").unlink()
    journal.unlink()
    if not any(target.iterdir()):
        target.rmdir()
    return target, len(moves)
