"""Local Kestrel studio. Run with .venv/bin/python -m web.server."""

from functools import lru_cache
import hashlib
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
from typing import Literal, get_args
from uuid import uuid4

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image, ImageOps
import pillow_heif
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware
from typing_extensions import TypedDict

REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

from scripts import presets
from web import export_service as exports, intake_translator as intake, run_manager as runs, takedown
from web.export_service import review_lock
from scripts.ocr_reference_candidates import run_ocr

logger = logging.getLogger(__name__)
JPEG_PREVIEW_SUFFIXES = {".heic", ".heif", ".tif", ".tiff"}

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
pillow_heif.register_heif_opener()

app.add_middleware(runs.UploadLimit)
app.post("/api/system/pick-folder")(runs.pick_folder)
app.get("/api/system/setup-models")(runs.get_model_setup_status)
app.post("/api/system/setup-models")(runs.start_model_setup)
app.get("/api/health")(runs.health)
app.post("/api/intake/extract-qwen")(runs.extract_qwen)
app.get("/api/runs/{run_id}/manifest")(exports.get_manifest)
app.get("/api/runs/{run_id}/export-readiness")(exports.export_readiness)
app.get("/api/runs/{run_id}/coverage.csv")(exports.coverage_csv)
app.post("/api/runs/{run_id}/export")(exports.export_run)


@app.get("/api/presets")
def list_presets():
    return presets.list_presets()


class TakedownScanRequest(BaseModel):
    source_kind: Literal["album", "run"]
    album_dir: str | None = None
    run_id: str | None = None
    person_label: str | None = None
    expand_confirmed: bool = False


class TakedownApplyRequest(BaseModel):
    revision: str | None = None
    mode: Literal["exclude_from_run", "export_flagged_list", "export_clean_album", "quarantine_move"]
    export_dir: str | None = None
    link_mode: Literal["clone", "symlink"] = "clone"
    annotate_flagged: bool = False


class TakedownBatchApplyRequest(TakedownApplyRequest):
    session_ids: list[str]


class TakedownRestoreQuarantineRequest(BaseModel):
    quarantine_dir: str


class TakedownRestoreQuarantineResponse(TypedDict):
    restored_count: int
    quarantine_dir: str
    message: str


TakedownDecision = Literal["pending", "flagged", "dismissed"]


@app.post("/api/intake/draft")
def create_draft():
    draft_id = uuid4().hex
    (runs.RUNS / ".drafts" / draft_id).mkdir(parents=True)
    return {"draft_id": draft_id}


@app.post("/api/intake/parse-text")
def parse_text(raw_text: str = Body(embed=True)):
    return intake.parse_sponsor_text(raw_text)


@app.post(runs.VENDOR_UPLOAD_PATH)
async def upload_logos(request: Request):
    async with request.form(max_files=runs.MAX_VENDOR_FILES) as form:
        draft_id, kind, files = form.get("draft_id"), form.get("kind"), form.getlist("files")
        if not isinstance(draft_id, str) or kind not in get_args(runs.Kind):
            raise HTTPException(422, "Select a draft and reference type.")
        if not files or any(isinstance(file, str) for file in files):
            raise HTTPException(422, "Choose at least one reference image.")
        read_text = kind == "logo" and form.get("read_logo_text") == "true"
        return await run_in_threadpool(_save_references, draft_id, kind, files, read_text)


def _save_references(draft_id, kind, files, read_text):
    directory = runs._draft_dir(draft_id)
    assets, errors = [], []
    for file in files:
        try:
            assets.append(intake.process_logo_upload(file.file, file.filename or "", directory, kind))
        except ValueError as exc:
            errors.append(f"{Path(file.filename or 'reference').name} — {exc}")
        except OSError:
            logger.exception("Reference upload failed")
            errors.append("Could not save a reference. Check available disk space.")
    if read_text and assets and runs._ocr_available():
        # Text is an optional hint for exact matches to the organizer's list.
        # A failed recognition must never discard an otherwise successful upload.
        try:
            _read_logo_text(assets)
        except Exception:
            logger.warning("Could not read local logo text. Leaving logos unassigned.", exc_info=True)
    return dict(draft_id=draft_id, assets=assets, errors=errors)


def _read_logo_text(assets):
    images = [dict(id=asset["sha256"], file=asset["file"]) for asset in assets]
    result = run_ocr({"images": images}, binary=runs.OCR, max_edge=1024, upright_first=True)
    for asset, image in zip(assets, result["images"], strict=True):
        lines = next(r["text"] for r in image["rotations"] if r["rotation_clockwise"] == 0)
        if (1 <= len(lines) <= 3
                and all(line.get("confidence", 0) >= 0.9 and line.get("text", "").strip() for line in lines)):
            asset["logo_text"] = " ".join(" ".join(line["text"].split()) for line in lines)


@app.get("/api/intake/logo/{draft_id}/{asset_name}")
def logo(draft_id: str, asset_name: str):
    return FileResponse(runs._asset(draft_id, asset_name), media_type="image/png")


@app.post("/api/intake/lint")
def lint(draft: runs.Draft = Body(), preset: runs.Preset = Body(presets.DEFAULT_PRESET_ID)):
    context, result = runs._preflight(draft, preset)
    try:
        runs._gallery(draft)
    except HTTPException as exc:
        result["ready"] = False
        result["issues"].append(dict(severity="error", code="invalid_reference", message=exc.detail))
    return dict(result, context_preview=context)


@app.put("/api/runs/{run_id}/overrides/{photo_id}")
def save_override(run_id: str, photo_id: str, edit: exports.Override):
    patch = exports.PhotoPatch(photo_id=photo_id, **edit.model_dump())
    return dict(photo_id=photo_id, override=exports.save_patches(runs._run(run_id), [patch])[photo_id])


@app.post("/api/runs/{run_id}/overrides/batch")
def save_batch(run_id: str, edit: exports.BatchOverride):
    values = edit.model_dump(exclude={"photo_ids"})
    patches = [exports.PhotoPatch(photo_id=pid, **values) for pid in dict.fromkeys(edit.photo_ids)]
    return {"updated": len(exports.save_patches(runs._run(run_id), patches))}


@app.post("/api/runs/{run_id}/overrides/transaction")
def save_transaction(run_id: str, transaction: exports.Transaction):
    return {"overrides": exports.save_patches(runs._run(run_id), transaction.patches)}


def _media_path(run_id, photo_id):
    if not runs.ID.fullmatch(photo_id):
        raise HTTPException(404, "Unknown photo")
    _, rows = exports._manifest(runs._run(run_id))
    row = rows.get(photo_id)
    path = runs._photo_path(row) if row else None
    if not path:
        raise HTTPException(404, "Unknown or unavailable photo")
    return path


def _write_media_jpeg(path, size, out):
    try:
        with Image.open(path) as image:
            if size:
                image.draft("RGB", (size, size))
            oriented = ImageOps.exif_transpose(image)
            if size:
                oriented.thumbnail((size, size), Image.Resampling.LANCZOS)
            oriented.convert("RGB").save(out, "JPEG", quality=85 if size else 94)
    except (OSError, ValueError) as exc:
        raise HTTPException(422, "Image could not be decoded.") from exc


def _jpeg(path, size=None):
    stat = path.stat()
    key = hashlib.sha256(f"{path}:{stat.st_mtime_ns}:{stat.st_size}:{size}".encode()).hexdigest()
    cached = runs.THUMB_CACHE / f"{key}.jpg"
    if not cached.is_file():
        runs.THUMB_CACHE.mkdir(parents=True, exist_ok=True)
        with runs.atomic_output(cached) as tmp:
            _write_media_jpeg(path, size, tmp)
    return FileResponse(cached, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/media/thumb")
def thumbnail(run_id: str, photo_id: str, size: int = Query(360, ge=1, le=2048)):
    return _jpeg(_media_path(run_id, photo_id), size)


@app.get("/api/media/full")
def full(run_id: str, photo_id: str):
    path = _media_path(run_id, photo_id)
    if path.suffix.lower() in JPEG_PREVIEW_SUFFIXES:
        return _jpeg(path)
    return FileResponse(path)


def _summary(run, meta):
    try:
        data, rows = exports._manifest(run)
        counts, _, unique = exports._counts(rows, exports._overrides(run))
        has_manifest = True
    except HTTPException:
        # A partial write can persist after cancellation. Still deliver the
        # terminal status and leave the direct manifest endpoint diagnostic.
        data, counts, unique, has_manifest = {}, {}, None, False
    event = data.get("event") or meta.get("event")
    event = event.strip() if isinstance(event, str) else ""
    name = re.sub(r"-[0-9a-f]{12}$", "", run.root.name.removeprefix("results_"), flags=re.I)
    display_label = f"{event} · {name}" if event and event.casefold() != "event" else name
    return dict(run_id=run.run_id, display_label=display_label, event=event or run.run_id,
                source=run.source, status=meta["status"],
                created_at=meta.get("created_at") or runs._timestamp(run.root.stat().st_mtime),
                manifest_path=str(run.manifest), has_manifest=has_manifest,
                album_size=data.get("album_size", meta.get("album_size", counts.get("total", 0))),
                auto_count=counts.get("auto_attributed", 0), review_count=counts.get("needs_review", 0),
                rejected_count=counts.get("rejected", 0), unique_stacks=unique)


def _detail(run):
    meta = runs._status(run)
    return dict(_summary(run, meta), **runs.diagnostics(run, meta))


@app.get("/api/runs")
def list_runs():
    summaries = [_summary(run, runs._status(run)) for run in runs._discover()]
    return sorted(summaries, key=lambda item: item["created_at"], reverse=True)


@app.post("/api/runs")
def create_run(request: runs.CreateRun):
    return _detail(runs.create_run(request))


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return _detail(runs._run(run_id))


@app.get("/api/runs/{run_id}/stream")
def stream_run(run_id: str):
    run = runs._run(run_id)

    def events():
        while True:
            detail = _detail(run)
            payload = {k: detail[k] for k in ("status", "stages", "log_tail", "has_manifest", "error")}
            yield "data: " + json.dumps(dict(payload, updated_at=runs._timestamp())) + "\n\n"
            if detail["status"] != "running":
                return
            time.sleep(1)

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(run_id: str):
    return _detail(runs.cancel_run(run_id))


def _save_session(root, session):
    runs._write_json(root / "session.json", session)
    return takedown.public_session(session)


def _session(session_id, *, edit=False):
    root, session = takedown.read_session(runs.RUNS, session_id)
    if edit and runs._scanning == session_id:
        raise HTTPException(409, "Wait for the scan to finish.")
    if session["status"] == "scanning" and runs._scanning != session_id:
        session.update(status="failed", error="Scan interrupted. Start another scan.")
        _save_session(root, session)
    return root, session


@app.post("/api/takedown/sessions")
def create_takedown_session(person_label: str = Body("", embed=True)):
    with review_lock:
        return _save_session(*takedown.new_session(runs.RUNS, person_label))


@app.get("/api/takedown/sessions")
def list_takedown_sessions():
    with review_lock:
        sessions = []
        for root in takedown.session_roots(runs.RUNS):
            try:
                mtime = root.stat().st_mtime_ns
                _, session = _session(root.name)
                sessions.append((mtime, takedown.public_session(session)))
            except (HTTPException, OSError, KeyError, TypeError, ValueError):
                # A broken or interrupted session must not hide the rest of the queue.
                continue
        return [s for _, s in sorted(sessions, key=lambda entry: (entry[0], entry[1]["session_id"]))]


@app.get("/api/takedown/sessions/{session_id}")
def get_takedown_session(session_id: str):
    with review_lock:
        _, session = _session(session_id)
        return takedown.public_session(session)


@app.delete("/api/takedown/sessions/{session_id}")
def delete_takedown_session(session_id: str):
    with review_lock:
        root, _ = _session(session_id, edit=True)
        shutil.rmtree(root)
        _takedown_allowlist.cache_clear()
        return {"deleted": True}


@app.post("/api/takedown/sessions/{session_id}/references")
def upload_takedown_references(session_id: str, files: list[UploadFile] = File()):
    with review_lock:
        root, session = _session(session_id, edit=True)
        try:
            runs.check_uploads(files)
            takedown.add_references(root, session, files)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(503, "Could not process reference faces.") from exc
        return _save_session(root, session)


@app.put("/api/takedown/sessions/{session_id}/references/{face_id}")
def toggle_takedown_face(session_id: str, face_id: str, selected: bool = Body(embed=True)):
    with review_lock:
        root, session = _session(session_id, edit=True)
        for face in takedown.faces(session):
            if face["face_id"] == face_id:
                face["selected"] = selected
                return _save_session(root, session)
        raise HTTPException(404, "Unknown face")


@app.delete("/api/takedown/sessions/{session_id}/references/{ref_id}")
def delete_takedown_reference(session_id: str, ref_id: str):
    with review_lock:
        root, session = _session(session_id, edit=True)
        ref = next((r for r in session["references"] if r["ref_id"] == ref_id), None)
        if ref is None:
            raise HTTPException(404, "Unknown reference")
        with takedown.reference_files(root, ref) as remove_files:
            session["references"].remove(ref)
            result = _save_session(root, session)
            remove_files()
            return result


def _takedown_run_photo(row):
    path = runs._photo_path(row)
    if path and runs.LEGACY_ROOT is not None and Path(row["file"]).is_relative_to(runs.LEGACY_ROOT):
        mapped = runs.REPO_ROOT / Path(row["file"]).relative_to(runs.LEGACY_ROOT)
        if mapped.is_symlink():
            return None
    return path.resolve(strict=True) if path else None


def _takedown_source(request):
    paths = {}
    album = run_id = None
    storage = (runs.RUNS / ".takedown").resolve()
    try:
        if request.source_kind == "run":
            run_id = request.run_id
            _, rows = exports._manifest(runs._run(run_id or ""))
            for pid, row in rows.items():
                path = _takedown_run_photo(row)
                if path and not path.is_relative_to(storage):
                    paths[pid] = path
        else:
            if not (request.album_dir or "").strip():
                raise ValueError("Missing album directory")
            album = Path(request.album_dir).expanduser().resolve(strict=True)
            if not album.is_dir() or album.is_relative_to(storage):
                raise ValueError("Invalid album directory")
            for path in sorted(album.rglob("*")):
                if (path.suffix.lower() in presets.SUPPORTED_PHOTO_SUFFIXES and not path.is_relative_to(storage)
                        and not path.is_symlink() and path.is_file()):
                    # Distinct paths can have identical bytes. Decisions belong to individual files.
                    paths[hashlib.sha256(os.fsencode(path)).hexdigest()] = path
    except (OSError, ValueError, RuntimeError, HTTPException) as exc:
        raise HTTPException(400, "Select a valid album or run with a readable manifest.") from exc
    if not paths:
        raise HTTPException(400, "No available photos in the selected source.")
    return paths, str(album) if album else None, run_id


def _scan_takedown(root, session, paths, vectors, expand):
    def progress():
        with review_lock:
            runs._write_json(root / "session.json", session)

    try:
        takedown.scan(root, session, paths, vectors, expand, progress)
    except Exception:
        logger.exception("Takedown scan failed")
        session.update(status="failed", error="Face model failed. Check local logs and retry.")
    finally:
        with review_lock, runs._job_lock:
            runs._scanning = None
            _save_session(root, session)


@app.post("/api/takedown/sessions/{session_id}/scan")
def start_takedown_scan(session_id: str, request: TakedownScanRequest):
    with review_lock, runs._job_lock:
        runs._check_job_slot()
        root, session = _session(session_id, edit=True)
        selected = takedown.selected_vectors(root, session)
        paths, album, run_id = _takedown_source(request)
        if (album, run_id) != (session["album_dir"], session["run_id"]):
            session.update(_photos={}, matches=[])
        if request.person_label is not None:
            session["person_label"] = request.person_label
        session.update(source_kind=request.source_kind, album_dir=album, run_id=run_id, status="scanning",
                       total=len(paths), scanned=0, cached_hits=0, error=None)
        initial = _save_session(root, session)
        runs._scanning = session_id
        try:
            threading.Thread(target=_scan_takedown, name="takedown-scan", daemon=True,
                             args=(root, session, paths, selected, request.expand_confirmed)).start()
        except RuntimeError:
            logger.exception("Could not start scan")
            runs._scanning = None
            session.update(status="failed", error="Could not start scan.")
            return _save_session(root, session)
        return initial


@app.put("/api/takedown/sessions/{session_id}/matches/{photo_id}")
def save_takedown_decision(session_id: str, photo_id: str, decision: TakedownDecision = Body(embed=True)):
    return save_takedown_batch(session_id, [photo_id], decision)


@app.post("/api/takedown/sessions/{session_id}/matches/batch")
def save_takedown_batch(session_id: str, photo_ids: list[str] = Body(), decision: TakedownDecision = Body()):
    with review_lock:
        root, session = _session(session_id, edit=True)
        takedown.set_decisions(session, photo_ids, decision)
        return _save_session(root, session)


def _exclusion_edits(run_id, flagged, batch):
    run = runs._run(run_id)
    _, rows = exports._manifest(run)
    edits = {}
    for item in flagged.values():
        note = exports.TAKEDOWN_NOTE
        if batch:
            note += f" ({item.labels})"
        for match in item.matches:
            pid = match["photo_id"]
            if pid not in rows or _takedown_run_photo(rows[pid]) != item.path:
                raise HTTPException(409, "Run photos changed. Scan the run again.")
            edits[pid] = exports.Override(decision="rejected", note=note)
    return run, edits


def _action_plan(request, sessions, *, batch):
    plan = takedown.action_plan(sessions, request.mode, batch=batch)
    if request.revision is not None and request.revision != plan.revision:
        raise HTTPException(409, "The selected photos changed. Reopen the action to verify them.")
    return plan


def _batch_sessions(request):
    return [_session(sid, edit=True)[1] for sid in dict.fromkeys(request.session_ids)]


@app.post("/api/takedown/batch/plan")
def plan_takedown(request: TakedownBatchApplyRequest):
    with review_lock:
        plan = _action_plan(request, _batch_sessions(request), batch=True)
        if request.mode == "exclude_from_run":
            _exclusion_edits(plan.run_id, plan.flagged, True)
        return dict(mode=request.mode, run_id=plan.run_id, affected_count=len(plan.photos),
                    flagged_count=len(plan.flagged), revision=plan.revision)


def _apply_takedown(request, sessions, *, batch):
    plan = _action_plan(request, sessions, batch=batch)
    run_id, photos, flagged = plan.run_id, plan.photos, plan.flagged
    clean = request.mode == "export_clean_album"
    if request.mode == "exclude_from_run":
        run, edits = _exclusion_edits(run_id, flagged, batch)
        exports._commit_overrides(run, edits, takedown_action=True)
        return dict(mode=request.mode, affected_count=len(flagged), output_path=None, run_id=run_id,
                    message=f"Excluded {len(flagged)} photos from the run.")
    if not (request.export_dir or "").strip():
        raise HTTPException(400, "Choose a new export directory.")
    try:
        target = exports.export_target(request.export_dir)
        if target.is_relative_to((runs.RUNS / ".takedown").resolve()):
            raise HTTPException(400, "Choose a directory outside takedown session storage.")
        moved = request.mode == "quarantine_move"
        if moved:
            with runs._job_lock:
                runs._check_job_slot()
                takedown.quarantine(runs.RUNS, target, photos, report=flagged if batch else None)
        else:
            with tempfile.TemporaryDirectory(dir=target.parent, prefix=".surge-takedown-") as staging:
                staged = Path(staging) / "photos"
                staged.mkdir()
                takedown.export_photos(
                    staged, photos, flagged, clean, request.link_mode,
                    batch=batch, annotate=request.annotate_flagged,
                )
                takedown.publish_exclusive(staged, target)
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(400, "Could not complete takedown action. Check the destination and originals.") from exc
    return dict(mode=request.mode, affected_count=len(photos), output_path=str(target), run_id=run_id,
                message=f"{'Quarantined' if moved else 'Exported'} {len(photos)} photos.")


@app.post("/api/takedown/sessions/{session_id}/actions/apply")
def apply_takedown_action(session_id: str, request: TakedownApplyRequest):
    with review_lock:
        _, session = _session(session_id, edit=True)
        return _apply_takedown(request, [session], batch=False)


@app.post("/api/takedown/batch/apply")
def apply_takedown_batch(request: TakedownBatchApplyRequest):
    with review_lock:
        return _apply_takedown(request, _batch_sessions(request), batch=True)


@app.post("/api/takedown/quarantine/restore")
def restore_takedown_quarantine(request: TakedownRestoreQuarantineRequest) -> TakedownRestoreQuarantineResponse:
    with review_lock, runs._job_lock:
        runs._check_job_slot()
        try:
            directory, count = takedown.restore_quarantine(runs.RUNS, request.quarantine_dir)
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(400, "Could not restore quarantine. Check the local journal, restore map and files.") from exc
        return dict(restored_count=count, quarantine_dir=str(directory), message=f"Restored {count} photos.")


@app.delete("/api/takedown/cache")
def clear_takedown_cache():
    with runs._job_lock:
        if runs._scanning:
            raise HTTPException(409, "Wait for the scan to finish.")
        base = runs.RUNS / ".takedown"
        index = base / "index"
        if runs.RUNS.is_symlink() or base.is_symlink() or index.is_symlink():
            raise HTTPException(404, "Invalid face index")
        cleared = 0
        for path in index.glob("*.npz"):
            if path.is_file() and not path.is_symlink():
                path.unlink()
                cleared += 1
        return {"cleared": cleared}


@lru_cache(maxsize=8)
def _takedown_allowlist(root, _inode, _mtime_ns):
    # Read the album-sized session once per revision, not once per grid thumbnail.
    _, session = takedown.read_session(runs.RUNS, root.name)
    photos = {m["photo_id"]: session["_photos"][m["photo_id"]] for m in session["matches"]}
    crops = {f"{pid}.jpg": root / "crops" / f"{pid}.jpg" for pid in photos if runs.ID.fullmatch(pid)}
    for face in takedown.faces(session):
        name = face["face_id"] + ".jpg"
        if runs.ID.fullmatch(face["face_id"]):
            crops[name] = root / "refs" / name
    return photos, crops


def _takedown_files(session_id):
    root = takedown.session_dir(runs.RUNS, session_id)
    try:
        stat = (root / "session.json").stat()
    except OSError as exc:
        raise HTTPException(404, "Unknown takedown session") from exc
    return _takedown_allowlist(root, stat.st_ino, stat.st_mtime_ns)


def _takedown_media(session_id, photo_id):
    photos, _ = _takedown_files(session_id)
    if not runs.ID.fullmatch(photo_id) or photo_id not in photos:
        raise HTTPException(404, "Unknown match")
    return takedown.checked_photo(photos[photo_id])


def _takedown_jpeg(path, size=None):
    out = BytesIO()
    _write_media_jpeg(path, size, out)
    return Response(out.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/takedown/media/thumb")
def takedown_thumbnail(session_id: str, photo_id: str, size: int = Query(360, ge=1, le=2048)):
    return _takedown_jpeg(_takedown_media(session_id, photo_id), size)


@app.get("/api/takedown/media/full")
def takedown_full(session_id: str, photo_id: str):
    path = _takedown_media(session_id, photo_id)
    if path.suffix.lower() in JPEG_PREVIEW_SUFFIXES:
        return _takedown_jpeg(path)
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@app.get("/api/takedown/sessions/{session_id}/face-crop/{crop_name}")
def takedown_crop(session_id: str, crop_name: str):
    _, crops = _takedown_files(session_id)
    path = crops.get(crop_name)
    if not path or path.is_symlink() or not path.is_file():
        raise HTTPException(404, "Unavailable face crop")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/{path:path}")
def spa(path: str):
    if path == "api" or path.startswith("api/") or not runs.DIST.is_dir():
        raise HTTPException(404)
    root = runs.DIST.resolve()
    asset = (root / path).resolve()
    if not asset.is_relative_to(root):
        raise HTTPException(404)
    if not asset.is_file():
        asset = root / "index.html"
    if not asset.is_file() or asset.is_symlink():
        raise HTTPException(404)
    return FileResponse(asset)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8765)
