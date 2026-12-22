"""Local face matching and file operations for photo release takedowns."""

from collections import Counter
from contextlib import contextmanager
import csv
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
from PIL import Image, ImageOps

from scripts.rep_face_rescue import FaceEmbedder
from scripts.stage2_sponsor_attribution import _zero_copy_link, safe_folder_name, sha256_file

MAX_EDGE = 1280
MIN_SIM = np.float32(0.22)
SESSION_ID = re.compile(r"[0-9a-f]{32}")
SESSION_FIELDS = ("session_id", "person_label", "source_kind", "album_dir", "run_id", "status",
                  "scanned", "total", "cached_hits", "error", "references", "matches")


@contextmanager
def atomic_output(path):
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def session_dir(runs, session_id):
    base = runs / ".takedown"
    if not SESSION_ID.fullmatch(session_id) or runs.is_symlink() or base.is_symlink():
        raise HTTPException(404, "Unknown takedown session")
    root = base / session_id
    if any(p.is_symlink() for p in (root, root / "session.json", root / "refs", root / "crops")):
        raise HTTPException(404, "Invalid takedown session")
    return root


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
        with atomic_output(path) as out:
            cut.resize((size, size), Image.Resampling.LANCZOS).save(out, "JPEG", quality=90)


def oriented_image(source):
    # web.server registers the HEIF opener once at startup.
    with Image.open(source) as raw:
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
            image = oriented_image(upload.file)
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
                with atomic_output(root / "refs" / f"{fid}.npy") as out:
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


def selected_vectors(root, session):
    vectors = []
    for face in faces(session):
        if face["selected"]:
            file = root / "refs" / (face["face_id"] + ".npy")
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
def _digest(path, identity):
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
        with atomic_output(file) as out:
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
    matches: list[dict] = field(default_factory=list)
    people: dict[int, str] = field(default_factory=dict)

    @property
    def labels(self):
        return ", ".join(self.people.values())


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
            item.matches.append(match)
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


def output_names(photos):
    """Flatten nested albums without overwriting duplicate names on macOS."""
    names, used = {}, set()
    for pid, path in photos.items():
        name = path.name
        i = 1
        while name.casefold() in used:
            i += 1
            name = f"{path.stem}__{i}{path.suffix}"
        names[pid] = name
        used.add(name.casefold())
    return names


def _person_folders(staged, flagged):
    people = {i: name for item in flagged.values() for i, name in item.people.items()}
    used = {"takedown-report.csv", "takedown-filenames.txt"}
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


def export_photos(staged, photos, flagged, clean, link_mode, *, batch):
    names = output_names(photos)
    folders = _person_folders(staged, flagged) if batch and not clean else None
    for key, path in photos.items():
        if folders:
            for person in flagged[key].people:
                _zero_copy_link(path, staged / folders[person] / names[key], mode=link_mode)
        else:
            _zero_copy_link(path, staged / names[key], mode=link_mode)
    listing = "takedown-removed.txt" if clean else "takedown-filenames.txt"
    with (staged / listing).open("x", encoding="utf-8") as out:
        for item in flagged.values():
            labels = f"\t{item.labels}" if batch and clean else ""
            out.write(f"{item.path.name}{labels}\n")
    if not clean:
        _report(staged, flagged, names, batch, folders)


def _move_files(moves, *, cleanup=()):
    """Undo completed moves in reverse order if moving or finalizing fails."""
    moved = []
    try:
        for src, dest in moves:
            if (src.is_symlink() or not src.is_file() or src.resolve(strict=True) != src
                    or os.path.lexists(dest)):
                raise OSError(f"Unsafe move for {src.name}")
            shutil.move(src, dest)
            moved.append((src, dest))
        for path in cleanup:
            path.unlink()
    except OSError:
        for src, dest in reversed(moved):
            if os.path.lexists(src):
                raise OSError(f"Cannot roll back {dest}. An entry now exists at {src}.")
            shutil.move(dest, src)
        raise


def quarantine(target, photos, write_json, *, report=None):
    names = output_names(photos)
    moves = [(path, target / names[key]) for key, path in photos.items()]
    target.mkdir(mode=0o700)
    # Record the entire plan before touching any original, even if the process is interrupted.
    restore = target / "restore-map.json"
    try:
        write_json(restore, [dict(original_path=str(src), quarantined_path=str(dest)) for src, dest in moves])
        if report:
            _report(target, report, names, batch=True)
        _move_files(moves)
    except OSError:
        # Keep the recovery files if any photo is still in quarantine.
        if not any(os.path.lexists(dest) for _, dest in moves):
            (target / "takedown-report.csv").unlink(missing_ok=True)
            restore.unlink(missing_ok=True)
            target.rmdir()
        raise


def _restore_plan(target, restore):
    if restore.is_symlink() or not restore.is_file():
        raise ValueError("Missing or invalid restore-map.json.")
    entries = json.loads(restore.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a non-empty restore map.")
    moves, conflicts = [], []
    sources, destinations = set(), set()
    metadata = {restore, target / "takedown-report.csv"}
    for entry in entries:
        if not isinstance(entry, dict) or not all(isinstance(entry.get(key), str) and entry[key].strip()
                                                  and "\0" not in entry[key]
                                                  for key in ("quarantined_path", "original_path")):
            raise ValueError("Invalid restore-map entry.")
        src, dest = Path(entry["quarantined_path"]), Path(entry["original_path"])
        if not src.is_absolute() or src.is_symlink() or not src.is_file():
            raise ValueError(f"Invalid quarantined file {src.name}.")
        src = src.resolve(strict=True)
        if not src.is_relative_to(target) or src in metadata:
            raise ValueError(f"Invalid quarantined path for {src.name}.")
        if not dest.is_absolute() or not dest.name or not dest.parent.is_dir() or dest.parent.is_symlink():
            raise ValueError(f"Missing or invalid original folder for {dest.name}.")
        dest = dest.parent.resolve(strict=True) / dest.name
        if dest in metadata:
            raise ValueError("Cannot restore a photo over quarantine metadata.")
        if src in sources or dest in destinations:
            raise ValueError("Duplicate path in restore map.")
        sources.add(src)
        destinations.add(dest)
        if os.path.lexists(dest):
            conflicts.append(dest.name)
        moves.append((src, dest))
    if conflicts:
        raise HTTPException(409, "Original files already exist: " + ", ".join(conflicts))
    return moves


def restore_quarantine(directory):
    if not directory.strip():
        raise ValueError("Choose a quarantine directory.")
    target = Path(directory).expanduser()
    if target.is_symlink() or not target.is_dir():
        raise ValueError("Invalid quarantine directory.")
    target = target.resolve(strict=True)
    restore = target / "restore-map.json"
    report = target / "takedown-report.csv"
    moves = _restore_plan(target, restore)
    cleanup = [report, restore] if report.is_file() and not report.is_symlink() else [restore]
    _move_files(moves, cleanup=cleanup)
    if not any(target.iterdir()):
        target.rmdir()
    return target, len(moves)
