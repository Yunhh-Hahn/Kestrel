"""Local Kestrel studio. Run with .venv/bin/python -m web.server."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache, partial
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Literal
from urllib.parse import urlencode
import urllib.request
from uuid import uuid4

from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image, ImageOps
import pillow_heif
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware
from typing_extensions import TypedDict

REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

from scripts import stage2_sponsor_attribution as stage2
from scripts import reference_retrieval
from web import intake_translator as intake
from web import takedown
from web.takedown import atomic_output as _atomic_output

WEB = REPO_ROOT / "web"
RUNS = WEB / "runs"
RESULTS = REPO_ROOT / "Results"
DIST = WEB / "app" / "dist"
THUMB_CACHE = WEB / ".thumb-cache"
LEGACY_ROOT = (Path(os.environ["KESTREL_LEGACY_ROOT"]).expanduser()
               if os.environ.get("KESTREL_LEGACY_ROOT") else None)
HUB = Path.home() / ".cache/huggingface/hub"
QWEN9B_ID = "mlx-community/Qwen3.5-9B-MLX-4bit"
SNAPSHOTS = HUB / ("models--" + stage2.DEFAULT_MODEL_ID.replace("/", "--")) / "snapshots"
QWEN9B_SNAPSHOTS = HUB / ("models--" + QWEN9B_ID.replace("/", "--")) / "snapshots"
SIGLIP_SNAPSHOTS = HUB / ("models--" + reference_retrieval.MODEL.replace("/", "--")) / "snapshots"
ADAPTER = RESULTS / "distill-astra-v1/lora-orpo-v2-r8-top8.safetensors"
ADAPTER_RELEASE_BASE = "https://github.com/Yunhh-Hahn/Kestrel/releases/download/v1.0"
OCR = REPO_ROOT / "scripts/ocr"
PROFILE = REPO_ROOT / "Sponsors/models/album-profile.json"
MANIFEST = "attribution-manifest.json"
OVERRIDES = "triage-overrides.json"
ID = re.compile(r"[A-Za-z0-9_-]+")
ASSET = re.compile(r"[a-z0-9-]+-([a-f0-9]{64})\.png")
MEDIA_SUFFIXES = intake.PHOTO_SUFFIXES | {".heif", ".tif", ".tiff", ".bmp"}
TIERS = ("auto_attributed", "needs_review", "rejected")
DECISIONS = {"approved": "auto_attributed", "needs_review": "needs_review", "rejected": "rejected"}
TAKEDOWN_NOTE = "Photo release takedown"

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
pillow_heif.register_heif_opener()

Kind = Literal["logo", "product", "booth", "headshot"]
Preset = Literal["balanced", "high_recall", "fast_named"]


class Reference(TypedDict):
    name: str
    kind: Kind
    file: str
    sha256: str
    original_filename: str
    preview_url: str


class Sponsor(TypedDict):
    name: str
    aliases: list[str]
    products: list[str]
    opt_out: bool


class Draft(TypedDict):
    draft_id: str
    event: str
    album_dir: str
    sponsors: list[Sponsor]
    host_names: list[str]
    event_facts: list[str]
    generic_ocr_stop: list[str]
    project_mappings: dict[str, str]
    partner_display_mappings: dict[str, str]
    event_stations: list[str]
    references: list[Reference]


class CreateRun(BaseModel):
    draft: Draft
    preset: Preset = "balanced"
    run_name: str | None = None
    enable_rep_face_rescue: bool = True
    named_only: bool = False


class Extract(BaseModel):
    raw_notes: str
    event_name: str | None = None


class ModelSetupStatus(TypedDict):
    status: Literal["idle", "running", "complete", "failed"]
    message: str
    current_step: str | None
    error: str | None


class Override(BaseModel):
    decision: Literal["approved", "rejected", "needs_review"]
    folder: str | None = None
    note: str | None = None


class BatchOverride(Override):
    photo_ids: list[str]


class Export(BaseModel):
    export_dir: str
    link_mode: Literal["clone", "symlink"]
    include_needs_review: bool
    hold_unresolved_takedowns: bool = False


class TakedownScanRequest(BaseModel):
    source_kind: Literal["album", "run"]
    album_dir: str | None = None
    run_id: str | None = None
    person_label: str | None = None
    expand_confirmed: bool = False


class TakedownApplyRequest(BaseModel):
    mode: Literal["exclude_from_run", "export_flagged_list", "export_clean_album", "quarantine_move"]
    export_dir: str | None = None
    link_mode: Literal["clone", "symlink"] = "clone"


class TakedownBatchApplyRequest(TakedownApplyRequest):
    session_ids: list[str]


class TakedownRestoreQuarantineRequest(BaseModel):
    quarantine_dir: str


class TakedownRestoreQuarantineResponse(TypedDict):
    restored_count: int
    quarantine_dir: str
    message: str


TakedownDecision = Literal["pending", "flagged", "dismissed"]


def _timestamp(seconds=None):
    dt = datetime.now(timezone.utc) if seconds is None else datetime.fromtimestamp(seconds, timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _write_json(path, data):
    with _atomic_output(path) as out:
        out.write((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def _read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except ValueError as exc:
        raise HTTPException(409, f"Cannot read {path.name}") from exc


def _model_snapshot(snapshots, preferred=None):
    """Check local metadata and weights without downloading or loading a model."""
    for path in sorted(snapshots.glob("*"), key=lambda p: (p.name != preferred, p.name)):
        if not (path / "config.json").is_file() or not (path / "tokenizer.json").is_file():
            continue
        if (path / "model.safetensors").is_file():
            return path
        # The 9B model is sharded. A partial download cannot run escalation.
        try:
            index = json.loads((path / "model.safetensors.index.json").read_text())
            shards = set(index["weight_map"].values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if shards and all(isinstance(s, str) and Path(s).name == s and s.endswith(".safetensors")
                          and (path / s).is_file() for s in shards):
            return path
    return None


def _snapshot():
    return _model_snapshot(SNAPSHOTS, stage2.DEFAULT_MODEL_REV)


def _siglip_snapshot(*, pinned=False):
    path = _model_snapshot(SIGLIP_SNAPSHOTS, reference_retrieval.REVISION)
    # Health reports any installed snapshot, but the offline CLI requires this revision.
    if pinned and path is not None and path.name != reference_retrieval.REVISION:
        return None
    return path


def _qwen9b_snapshot():
    return _model_snapshot(QWEN9B_SNAPSHOTS)


def _ocr_available():
    return OCR.is_file() and os.access(OCR, os.X_OK)


def _draft_dir(draft_id):
    folder = RUNS / ".drafts" / draft_id
    if not re.fullmatch(r"[a-f0-9]{32}", draft_id) or folder.is_symlink() or not folder.is_dir():
        raise HTTPException(404, "Unknown draft")
    return folder


def _asset(draft_id, name):
    folder = _draft_dir(draft_id) / "assets"
    path = folder / name
    if not ASSET.fullmatch(name) or folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise HTTPException(404, "Unknown reference")
    return path.resolve()


def _gallery(draft):
    references = []
    for ref in draft["references"]:
        path = _asset(draft["draft_id"], Path(ref["file"]).name)
        if (str(path) != ref["file"] or not ref["name"].strip()
                or stage2.sha256_file(path) != ref["sha256"]):
            raise HTTPException(400, "Reference name, draft path or SHA256 is invalid.")
        item = dict(name=ref["name"].strip(), kind=ref["kind"], file=str(path),
                    sha256=ref["sha256"], source_sha256=ASSET.fullmatch(path.name)[1])
        if ref["kind"] == "product":
            # User explicitly uploaded and confirmed this product reference in SetupWizard.
            item["visually_verified"] = True
        references.append(item)
    return {"references": references}


def _write_galleries(root, references):
    root = root.resolve()
    main, products, headshots = [], [], []
    for ref in references:
        if ref["kind"] == "product":
            # Only derive relative paths from the draft assets verified by _gallery.
            products.append(dict(ref, file=os.path.relpath(ref["file"], root)))
        elif ref["kind"] == "headshot":
            headshots.append({"name": ref["name"], "file": ref["file"],
                              "sha256": ref["sha256"], "source_sha256": ref["source_sha256"]})
        else:
            main.append(ref)
    _write_json(root / "gallery.json", {"references": main})
    if products:
        _write_json(root / "product-gallery.json", {"references": products})
    if headshots:
        _write_json(root / "rep-headshots.json", {"headshots": headshots})


@app.post("/api/system/pick-folder")
def pick_folder(prompt: str = Body("Select folder", embed=True)):
    if sys.platform != "darwin":
        raise HTTPException(501, "The native folder picker requires macOS.")
    prompt = re.sub(r"[\s\x00-\x1f\x7f-\x9f]+", " ", prompt).strip()[:120].rstrip() or "Select folder"
    script = "on run argv\nPOSIX path of (choose folder with prompt (item 1 of argv))\nend run"
    try:
        result = subprocess.run(["osascript", "-e", script, prompt], shell=False,
                                capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Folder selection timed out.") from exc
    except OSError as exc:
        raise HTTPException(503, "Could not open the macOS folder picker.") from exc
    if result.returncode and ("User canceled" in result.stderr or "-128" in result.stderr):
        return {"path": None, "cancelled": True}
    if result.returncode or not result.stdout.startswith("/"):
        raise HTTPException(502, "The macOS folder picker failed.")
    chosen = result.stdout.rstrip("\r\n").rstrip("/") or "/"
    return {"path": chosen, "cancelled": False}


@app.post("/api/intake/draft")
def create_draft():
    draft_id = uuid4().hex
    (RUNS / ".drafts" / draft_id).mkdir(parents=True)
    return {"draft_id": draft_id}


@app.post("/api/intake/parse-text")
def parse_text(raw_text: str = Body(embed=True)):
    return intake.parse_sponsor_text(raw_text)


@app.post("/api/intake/upload-logos")
def upload_logos(draft_id: str = Form(), kind: Kind = Form(), files: list[UploadFile] = File()):
    directory = _draft_dir(draft_id)
    assets, errors = [], []
    for file in files:
        try:
            assets.append(intake.process_logo_upload(file.file.read(), file.filename or "", directory, kind))
        except (OSError, ValueError) as exc:
            errors.append(f"{file.filename} — {exc}")
    return dict(draft_id=draft_id, assets=assets, errors=errors)


@app.get("/api/intake/logo/{draft_id}/{asset_name}")
def logo(draft_id: str, asset_name: str):
    return FileResponse(_asset(draft_id, asset_name), media_type="image/png")


def _preflight(draft, preset):
    context = intake.build_context_json(draft)
    # Check every editor row before normalization drops empty names and duplicates.
    check = intake.lint_intake(
        draft["album_dir"], dict(context, sponsors=draft["sponsors"]), draft["references"],
        preset=preset, qwen9b_available=_qwen9b_snapshot() is not None,
    )
    return context, check


@app.post("/api/intake/lint")
def lint(draft: Draft = Body(), preset: Preset = Body("balanced")):
    context, result = _preflight(draft, preset)
    try:
        _gallery(draft)
    except HTTPException as exc:
        result["ready"] = False
        result["issues"].append(dict(severity="error", code="invalid_reference",
                                     message=exc.detail, suggestion="Upload the reference again."))
    return dict(result, context_preview=context)


@dataclass(frozen=True)
class Run:
    run_id: str
    root: Path
    source: Literal["managed", "results"]

    @property
    def output(self):
        return self.root / "output" if (self.root / "output").is_dir() else self.root

    @property
    def manifest(self):
        if self.source == "results":
            return self.root / MANIFEST
        for file in (self.root / MANIFEST, self.root / "stage2-attribution" / MANIFEST):
            if file.is_file():
                return file
        return self.root / "output" / "stage2-attribution" / MANIFEST

    @property
    def metadata(self):
        return self.root / "run.json"


_catalog = {}
_catalog_lock = threading.Lock()
_override_lock = threading.Lock()


def _directory_id(source, relative):
    digest = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:12]
    return f"{source}_{intake.slug(relative.name)}-{digest}"


def _discover():
    # Scan Results on discovery only. Serving a grid must not walk the repo per image.
    with _catalog_lock:
        runs = {}
        for root in sorted(RUNS.glob("*")):
            if root.name.startswith(".") or root.is_symlink() or not root.is_dir():
                continue
            key = root.name
            if not ID.fullmatch(key) or key.startswith(("results_", "managed_")):
                key = _directory_id("managed", root.relative_to(RUNS))
            runs[key] = Run(key, root, "managed")
        for file in sorted(RESULTS.rglob(MANIFEST)):
            if file.is_symlink() or not file.is_file():
                continue
            root = file.parent
            # Include Results/ and every intermediate directory, independent of checkout location.
            key = _directory_id("results", root.relative_to(RESULTS.parent))
            runs[key] = Run(key, root, "results")
        _catalog.clear()
        _catalog.update(runs)
        return list(runs.values())


def _run(run_id):
    if not ID.fullmatch(run_id):
        raise HTTPException(404, "Unknown run")
    with _catalog_lock:
        run = _catalog.get(run_id)
    if run is None:
        run = next((r for r in _discover() if r.run_id == run_id), None)
    if not run or not run.root.is_dir() or run.root.is_symlink():
        raise HTTPException(404, "Unknown run")
    return run


def relocate_path(file: str | Path) -> Path:
    """Never remap a missing file or follow a legacy path outside the checkout."""
    path = Path(file)
    if LEGACY_ROOT is not None and path.is_relative_to(LEGACY_ROOT):
        try:
            root = REPO_ROOT.resolve()
            target = (root / path.relative_to(LEGACY_ROOT)).resolve(strict=True)
            if target != root and target.is_relative_to(root):
                return target
        except (OSError, ValueError, RuntimeError):
            pass
    return path


def _photo_path(row):
    path = relocate_path(row["file"])
    if (not path.is_absolute() or (LEGACY_ROOT is not None and path.is_relative_to(LEGACY_ROOT))
            or ".." in path.parts or path.suffix.lower() not in MEDIA_SUFFIXES
            or path.is_symlink() or not path.is_file()):
        return None
    return path


@lru_cache(maxsize=32)
def _index(path, mtime_ns, size):
    # Cached objects are read-only. Overrides and export always build fresh dictionaries.
    data = _read_json(path)
    if not isinstance(data, dict) or not any(tier in data for tier in TIERS):
        raise HTTPException(409, "Invalid attribution manifest")
    rows = {}
    for tier in (*TIERS, "invalid"):
        entries = data.get(tier, [])
        if not isinstance(entries, list):
            raise HTTPException(409, "Invalid manifest tier")
        for row in entries:
            if not isinstance(row, dict) or not isinstance(row.get("file"), str):
                raise HTTPException(409, "Invalid manifest photo")
            pid = row.get("id")
            if not isinstance(pid, str) or not ID.fullmatch(pid) or pid in rows:
                raise HTTPException(409, "Manifest contains invalid or duplicate photo IDs.")
            if not isinstance(row.get("review_stack_id"), (str, type(None))):
                raise HTTPException(409, "Invalid manifest stack ID")
            rows[pid] = dict(row, tier=row.get("tier", tier))
    return data, rows


def _manifest(run):
    try:
        path = run.manifest
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(run.root.resolve()):
            raise HTTPException(404, "No attribution manifest")
        stat = path.stat()
        return _index(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, RuntimeError) as exc:
        raise HTTPException(409, "Cannot read attribution manifest") from exc


def _overrides(run):
    path = run.manifest.with_name(OVERRIDES)
    if path.is_symlink():
        raise HTTPException(409, "Invalid overrides file")
    data = _read_json(path)
    if data is None:
        return {}
    if data.get("schema") != "surge-triage-overrides/v1" or not isinstance(data.get("overrides"), dict):
        raise HTTPException(409, "Unrecognized overrides format")
    return data["overrides"]


def _effective_tier(row, override):
    if override:
        return DECISIONS[override["decision"]]
    return row["tier"] if row["tier"] in TIERS else "rejected"


def _effective_labels(row, override):
    if override and override.get("folder"):
        folder = override["folder"]
        return folder, [] if folder == "Every sponsor" else [folder]
    return row.get("folder") or "Company unresolved", row.get("primary_sponsors") or []


def _sponsor_key(name):
    return stage2.canon_key(name) or name.strip().casefold()


def _sponsor_policy(run):
    """Keep opt-outs from both the captured pipeline configuration and the event context."""
    config = _read_json(run.manifest.with_name("config.json"), {})
    contexts = [config.get("compact_context") or {}]
    paths = {root / "context.json" for root in (run.root, run.output, run.manifest.parent)}
    if config.get("context_path"):
        source = relocate_path(config["context_path"])
        if source.is_absolute() and source.resolve().is_relative_to(REPO_ROOT.resolve()):
            paths.add(source)
    contexts.extend(_read_json(path, {}) for path in sorted(paths))
    entries = next((c["sponsors"] for c in contexts if c.get("sponsors")), [])
    names = [s["name"] if isinstance(s, dict) else s for s in entries]
    excluded = {_sponsor_key(s) for c in contexts for s in c.get("opt_out_sponsors", [])}
    for context in contexts:
        for alias, name in context.get("name_equivalents", {}).items():
            if _sponsor_key(name) in excluded:
                excluded.add(_sponsor_key(alias))
    return names, excluded


def _check_sponsors(excluded, folder, primary):
    if any(_sponsor_key(s) in excluded for s in [folder, *primary]):
        raise HTTPException(400, "Cannot assign or export photos to a sponsor that opted out.")


def _review_stack(row):
    # Every flagged package needs its own decision, even within a burst.
    return None if row.get("product_warning") else row.get("review_stack_id")


def _counts(rows, overrides):
    tiers, stacks = Counter(), Counter()
    for pid, row in rows.items():
        override = overrides.get(pid)
        tier = _effective_tier(row, override)
        tiers[tier] += 1
        if tier == "needs_review" and (stack := _review_stack(row)):
            stacks[stack] += 1
        if override and override["decision"] == "approved":
            tiers["approved"] += 1
    counts = {tier: tiers[tier] for tier in (*TIERS, "approved")}
    counts["total"] = len(rows)
    unique = tiers["needs_review"] - sum(stacks.values()) + len(stacks)
    return counts, dict(stacks), unique


def _photo_item(run_id, row, override):
    pid = row["id"]
    path = _photo_path(row)
    folder, sponsors = _effective_labels(row, override)
    query = urlencode(dict(run_id=run_id, photo_id=pid))
    optional = ("stage1_rank", "crop_source", "route", "folder", "evidence", "confidence",
                "meta_prob", "meta_source", "rep_face_sim", "vgr_candidate", "product_warning",
                "also_check", "review_reason")
    flags = ("corroborated", "exemplar_promoted", "override_used", "host_guard_triggered",
             "off_list_rejected", "vgr_used", "escalated")
    anchors = row.get("rep_face_anchors")
    scores = row.get("primary_scores") or {}
    check = row.get("review_evidence") or {}
    product_z = row.get("product_match_z")
    if product_z is None and check.get("reason") == "verified_product":
        product_z = check.get("z_score")
    return {
        **{k: row.get(k) for k in optional}, **{k: bool(row.get(k)) for k in flags},
        "id": pid, "file": str(path or row["file"]), "file_exists": path is not None,
        "filename": Path(row["file"]).name, "tier": row["tier"],
        "primary_sponsors": row.get("primary_sponsors") or [],
        "review_stack_id": _review_stack(row),
        "review_stack_representative": row.get("review_stack_representative") if _review_stack(row) else None,
        "primary_scores": {s: scores[s] for s in sponsors if s in scores},
        "product_match_z": product_z,
        "secondary_sponsors": row.get("secondary_sponsors") or [],
        # Older manifests contain only a count, not anchor identifiers.
        "rep_face_anchors": anchors if isinstance(anchors, list) else None,
        "effective_tier": _effective_tier(row, override), "effective_folder": folder,
        "effective_sponsors": sponsors, "override": override,
        "thumb_url": f"/api/media/thumb?{query}&size=360", "full_url": f"/api/media/full?{query}",
    }


@app.get("/api/runs/{run_id}/manifest")
def get_manifest(run_id: str):
    run = _run(run_id)
    data, rows = _manifest(run)
    overrides = _overrides(run)
    counts, stacks, unique = _counts(rows, overrides)
    items = [_photo_item(run_id, r, overrides.get(pid)) for pid, r in rows.items()]
    sponsors, excluded = _sponsor_policy(run)
    for item in items:
        sponsors.extend(item["effective_sponsors"])
    options = [s for s in dict.fromkeys(sponsors) if _sponsor_key(s) not in excluded]
    return dict(run_id=run_id, event=data.get("event") or run_id, schema=data.get("schema", ""),
                album_size=data.get("album_size", len(rows)), shortlist_count=data.get("shortlist_count", 0),
                fusion_mode=data.get("fusion_mode"), meta_model_name=data.get("meta_model_name"),
                meta_thresholds=data.get("meta_thresholds"), needs_review_unique_stacks=unique,
                sponsors=options, items=items, counts=counts, stack_sizes=stacks)


def _commit_overrides(run, edits):
    """Merge a set of validated, possibly distinct edits in a single atomic write."""
    with _override_lock:
        overrides = _overrides(run)
        now = _timestamp()
        updates = {pid: dict(decision=edit.decision, folder=edit.folder, note=edit.note, updated_at=now)
                   for pid, edit in edits.items()}
        overrides.update(updates)
        _write_json(run.manifest.with_name(OVERRIDES), {
            "schema": "surge-triage-overrides/v1", "updated_at": now, "overrides": overrides,
        })
    return updates


def _save_overrides(run, photo_ids, edit):
    _, rows = _manifest(run)
    if not photo_ids or not all(pid in rows for pid in photo_ids):
        raise HTTPException(404, "Unknown photo")
    folder = (edit.folder or "").strip() or None
    if folder in {".", ".."} or (folder and any(c in folder for c in "/\\\0")):
        raise HTTPException(400, "Invalid sponsor folder")
    _, excluded = _sponsor_policy(run)
    if folder:
        _check_sponsors(excluded, folder, [])
    elif edit.decision != "rejected":
        for pid in photo_ids:
            _check_sponsors(excluded, *_effective_labels(rows[pid], None))
    normalized = Override(decision=edit.decision, folder=folder, note=edit.note)
    updates = _commit_overrides(run, dict.fromkeys(photo_ids, normalized))
    return next(iter(updates.values()))


@app.put("/api/runs/{run_id}/overrides/{photo_id}")
def save_override(run_id: str, photo_id: str, edit: Override):
    return dict(photo_id=photo_id, override=_save_overrides(_run(run_id), [photo_id], edit))


@app.post("/api/runs/{run_id}/overrides/batch")
def save_batch(run_id: str, edit: BatchOverride):
    ids = set(edit.photo_ids)
    _save_overrides(_run(run_id), ids, edit)
    return {"updated": len(ids)}


def _sponsor_coverage(data, rows, overrides):
    counts = defaultdict(Counter)
    for sponsor in data.get("sponsors", []):
        name = sponsor["name"] if isinstance(sponsor, dict) else sponsor
        counts[name] = Counter()
    for pid, row in rows.items():
        override = overrides.get(pid)
        folder, primary = _effective_labels(row, override)
        for name in stage2.sponsor_folders(dict(row, folder=folder, primary_sponsors=primary)):
            counts[name][_effective_tier(row, override)] += 1

    coverage = []
    for sponsor, tiers in counts.items():
        approved = tiers["auto_attributed"]
        coverage.append(dict(sponsor=sponsor, approved=approved, pending=tiers["needs_review"],
                             rejected=tiers["rejected"], total=tiers.total(),
                             missing=sponsor != "Every sponsor" and approved == 0))
    return sorted(coverage, key=lambda item: (not item["missing"], item["sponsor"].casefold()))


def _export_readiness(run, data, rows, overrides):
    coverage = _sponsor_coverage(data, rows, overrides)
    missing_count = sum(item["missing"] for item in coverage)
    return coverage, missing_count, _takedown_privacy(run, rows, overrides)


@app.get("/api/runs/{run_id}/export-readiness")
def export_readiness(run_id: str):
    run = _run(run_id)
    data, rows = _manifest(run)
    coverage, missing_count, privacy = _export_readiness(run, data, rows, _overrides(run))
    return dict(run_id=run_id, coverage=coverage, missing_count=missing_count, privacy=privacy)


@app.get("/api/runs/{run_id}/coverage.csv")
def coverage_csv(run_id: str):
    run = _run(run_id)
    data, rows = _manifest(run)
    out = StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(["Sponsor", "Approved", "Pending", "Rejected", "Total", "Status"])
    for item in _sponsor_coverage(data, rows, _overrides(run)):
        sponsor = item["sponsor"]
        status = "shared" if sponsor == "Every sponsor" else "missing" if item["missing"] else "ok"
        writer.writerow([sponsor, item["approved"], item["pending"], item["rejected"], item["total"], status])
    return Response(out.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="kestrel-coverage-{run_id}.csv"'})


def _publish_export(staged, target):
    # macOS rename(2) may overwrite an empty directory created during export.
    if sys.platform == "darwin":
        import ctypes

        rename_excl = 0x00000004  # RENAME_EXCL in sys/stdio.h
        rename = ctypes.CDLL(None, use_errno=True).renamex_np
        rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
        if rename(os.fsencode(staged), os.fsencode(target), rename_excl):
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), target)
    else:
        if os.path.lexists(target):
            raise FileExistsError(target)
        staged.rename(target)


@app.post("/api/runs/{run_id}/export")
def export_run(run_id: str, request: Export):
    run = _run(run_id)
    data, rows = _manifest(run)
    overrides = _overrides(run)
    try:
        target = Path(request.export_dir).expanduser()
        if target.exists() or target.is_symlink():
            raise HTTPException(400, "Export directory already exists.")
        target = target.resolve()
    except (RuntimeError, ValueError, OSError) as exc:
        raise HTTPException(400, "Invalid export directory.") from exc
    _, excluded = _sponsor_policy(run)
    unresolved = set()
    held_unresolved = 0
    if request.hold_unresolved_takedowns:
        privacy = _takedown_privacy(run, rows, overrides)
        unresolved = set(privacy["unresolved_photo_ids"])
    merged = dict(data, auto_attributed=[], needs_review=[], rejected=[], invalid=[])
    for pid, row in rows.items():
        override = overrides.get(pid)
        tier = _effective_tier(row, override)
        if tier == "rejected" or (tier == "needs_review" and not request.include_needs_review):
            continue
        if pid in unresolved:
            held_unresolved += 1
            continue
        folder, primary = _effective_labels(row, override)
        _check_sponsors(excluded, folder, primary)
        path = _photo_path(row)
        if path is None:
            if Path(row["file"]).is_symlink():
                raise HTTPException(404, "Unknown or unavailable photo")
            raise HTTPException(400, f"Missing original for {pid}.")
        if any(stage2.safe_folder_name(f) in {".", ".."} for f in [folder, *primary]):
            raise HTTPException(400, "Invalid sponsor folder in manifest.")
        entry = dict(row, file=str(path.resolve()), tier=tier, folder=folder, primary_sponsors=primary)
        if override and override.get("folder"):
            entry["route"] = "every_sponsor" if folder == "Every sponsor" else "sponsor"
        merged[tier].append(entry)
    merged["folder_counts"] = {t: stage2.folder_counts(merged[t]) for t in TIERS[:2]}
    merged["needs_review_unique_stacks"] = len({r.get("review_stack_id") or r["id"]
                                                for r in merged["needs_review"]})
    mode = request.link_mode
    try:
        # The CLI creates its own output directory. Give it a fresh child of a
        # private sibling so cleanup can never remove the caller's destination.
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".surge-export-") as staging:
            staged = Path(staging) / "folders"
            links = stage2.export_symlink_folders(merged, staged, link_mode=mode)
            if mode == "clone" and any(p.is_symlink() for p in staged.rglob("*")):
                mode = "symlink"
            _publish_export(staged, target)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(400, f"Cannot export folders. {exc}") from exc
    return dict(export_dir=str(target), link_mode=mode, links_created=links, held_unresolved=held_unresolved,
                auto_count=len(merged["auto_attributed"]), review_count=len(merged["needs_review"]))


def _media_path(run_id, photo_id):
    if not ID.fullmatch(photo_id):
        raise HTTPException(404, "Unknown photo")
    _, rows = _manifest(_run(run_id))
    row = rows.get(photo_id)
    path = _photo_path(row) if row else None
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
    cached = THUMB_CACHE / f"{key}.jpg"
    if not cached.is_file():
        THUMB_CACHE.mkdir(parents=True, exist_ok=True)
        with _atomic_output(cached) as tmp:
            _write_media_jpeg(path, size, tmp)
    return FileResponse(cached, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/media/thumb")
def thumbnail(run_id: str, photo_id: str, size: int = Query(360, ge=1, le=2048)):
    return _jpeg(_media_path(run_id, photo_id), size)


@app.get("/api/media/full")
def full(run_id: str, photo_id: str):
    path = _media_path(run_id, photo_id)
    if path.suffix.lower() in {".heic", ".heif", ".tif", ".tiff"}:
        return _jpeg(path)
    return FileResponse(path)


# One local server owns the GPU. The lock protects the check-and-start transition
# in either direction, without blocking health/status requests during inference.
_job_lock = threading.RLock()
_jobs: dict[str, subprocess.Popen] = {}
_extracting = False
_scanning: str | None = None
_takedown_lock = threading.Lock()
_model_setup_state = ModelSetupStatus(status="idle", message="Model setup has not started.",
                                     current_step=None, error=None)


def _pipeline_processes() -> dict[int, str] | None:
    """Also detect terminal runs and surviving process groups after a server restart."""
    try:
        listing = subprocess.check_output(["ps", "-axo", "pid=,pgid=,command="], text=True, timeout=3)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    groups = {}
    for line in listing.splitlines():
        fields = line.split(None, 2)
        if len(fields) != 3:
            continue
        _, group, command = fields
        if re.search(r"(?:^|[/\s])(?:sponsor_album_pipeline|stage2_sponsor_attribution)\.py(?:\s|$)"
                     r"|\bscripts\.sponsor_album_pipeline\b", command):
            groups.setdefault(int(group), command)
    return groups


def _finish(run, metadata, status, error=None):
    _jobs.pop(run.run_id, None)
    metadata.update(status=status, error=error)
    _write_json(run.metadata, metadata)


def _status(run, *, for_cancel=False):
    if run.source == "results":
        return {"status": "complete"}
    with _job_lock:
        meta = _read_json(run.metadata, {})
        if meta.get("status") != "running":
            meta.setdefault("status", "complete" if run.manifest.is_file() else "idle")
            return meta
        process = _jobs.get(run.run_id)
        if process:
            code = process.poll()
            if code is None:
                return meta
        else:
            groups = _pipeline_processes()
            if groups is None:
                if for_cancel:
                    raise HTTPException(503, "Cannot verify the pipeline process before cancellation.")
                return meta
            if str(run.root) + "/" in groups.get(meta.get("pid"), ""):
                return meta
            code = 0 if (run.output / "completion.json").exists() else None
        if code == 0 and run.manifest.is_file():
            _finish(run, meta, "complete")
        else:
            error = _read_json(run.output / "failure.json", {}).get("error")
            _finish(run, meta, "failed", error or (f"Pipeline exited with code {code}." if code is not None
                                                  else "Pipeline interrupted."))
        return meta


def _active_run_id(*, require_inspection=False):
    with _job_lock:
        for run_id in list(_jobs):
            if _status(_run(run_id))["status"] == "running":
                return run_id
        groups = _pipeline_processes()
        if groups is None:
            if require_inspection:
                raise HTTPException(503, "Cannot verify whether another pipeline is running.")
            return None
        for group, cmd in groups.items():
            for root in RUNS.glob("*"):
                if not root.name.startswith(".") and str(root) + "/" in cmd:
                    return root.name
            return f"external-{group}"
    return None


def _check_job_slot(*, starting_setup=False):
    # Call under _job_lock so no other job can start between checking and claiming it.
    if _scanning:
        raise HTTPException(409, "A takedown scan is active.")
    if _extracting or _active_run_id(require_inspection=True):
        raise HTTPException(409, "A pipeline or extraction is active.")
    if not starting_setup and _model_setup_state["status"] == "running":
        raise HTTPException(409, "Local model setup is active.")


def _set_setup_status(status, message, current_step=None, error=None):
    with _job_lock:
        _model_setup_state.update(status=status, message=message, current_step=current_step, error=error)
        return _model_setup_state.copy()


def _download_model(repo_id, revision=None):
    import huggingface_hub

    huggingface_hub.snapshot_download(repo_id=repo_id, revision=revision, cache_dir=HUB,
                                      local_files_only=False)


def _compile_ocr():
    result = subprocess.run(["swiftc", "-O", str(OCR.with_suffix(".swift")), "-o", str(OCR)],
                            shell=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError((result.stderr or "").strip() or f"swiftc exited with code {result.returncode}.")


def _adapter_available():
    return ADAPTER.is_file() and ADAPTER.with_suffix(".json").is_file()


def _download_adapter():
    ADAPTER.parent.mkdir(parents=True, exist_ok=True)
    for target in (ADAPTER, ADAPTER.with_suffix(".json")):
        if target.is_file():
            continue
        url = f"{ADAPTER_RELEASE_BASE}/{target.name}"
        tmp = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out)
            os.replace(tmp, target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise


def _setup_steps(include_9b):
    if _siglip_snapshot(pinned=True) is None:
        yield "SigLIP2", partial(_download_model, reference_retrieval.MODEL, reference_retrieval.REVISION)
    if _snapshot() is None:
        yield "Qwen3.5-4B", partial(_download_model, stage2.DEFAULT_MODEL_ID)
    if not _adapter_available():
        yield "Fine-tune adapter", _download_adapter
    if include_9b and _qwen9b_snapshot() is None:
        yield "Qwen3.5-9B", partial(_download_model, QWEN9B_ID)
    if not _ocr_available():
        yield "Apple Vision OCR", _compile_ocr


def _run_model_setup(steps):
    for name, install in steps:
        _set_setup_status("running", f"Setting up {name}.", current_step=name)
        try:
            # Keep the server responsive while the hub or Swift compiler is busy.
            install()
        except Exception as exc:
            detail = str(exc).strip() or type(exc).__name__
            _set_setup_status("failed", f"Could not set up {name}.", error=detail)
            return
    _set_setup_status("complete", "Local models and OCR are ready.")


@app.get("/api/system/setup-models")
def get_model_setup_status() -> ModelSetupStatus:
    with _job_lock:
        return _model_setup_state.copy()


@app.post("/api/system/setup-models")
def start_model_setup(include_9b: bool = Body(False, embed=True)) -> ModelSetupStatus:
    with _job_lock:
        _check_job_slot(starting_setup=True)
        if _model_setup_state["status"] == "running":
            return _model_setup_state.copy()
        steps = list(_setup_steps(include_9b))
        if not steps:
            return _set_setup_status("complete", "Local models and OCR are ready.")
        initial = _set_setup_status("running", "Preparing local models and OCR.")
        try:
            threading.Thread(target=_run_model_setup, args=(steps,), name="model-setup", daemon=True).start()
        except RuntimeError as exc:
            return _set_setup_status("failed", "Could not start model setup.", error=str(exc))
        return initial


@app.get("/api/health")
def health():
    return dict(ok=True, repo_root=str(REPO_ROOT), python_version=platform.python_version(),
                active_run_id=_active_run_id(), qwen4b_available=_snapshot() is not None,
                siglip_available=_siglip_snapshot() is not None, qwen9b_available=_qwen9b_snapshot() is not None,
                orpo_v2_available=_adapter_available(),
                ocr_binary_available=_ocr_available(), low_power_mode=bool(stage2.detect_low_power_mode()))


@app.post("/api/intake/extract-qwen")
def extract_qwen(request: Extract):
    global _extracting
    with _job_lock:
        _check_job_slot()
        model = _snapshot()
        if model is None:
            raise HTTPException(503, "Local Qwen3.5-4B snapshot is missing.")
        _extracting = True
    try:
        result = subprocess.run(
            [sys.executable, "-m", "web.intake_translator", str(model)],
            input=request.model_dump_json(), text=True, capture_output=True, cwd=REPO_ROOT,
            shell=False, env=dict(os.environ, HF_HUB_OFFLINE="1"), timeout=240, check=True,
        )
        return intake.QwenExtraction.model_validate_json(result.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, IndexError, ValueError) as exc:
        raise HTTPException(502, "Local Qwen extraction failed to produce a valid draft.") from exc
    finally:
        with _job_lock:
            _extracting = False


def _pipeline_argv(run, album, model, preset, references, enable_rep_face_rescue: bool = True,
                   named_only: bool = False):
    cache = RUNS / ".cache"
    argv = [sys.executable, str(REPO_ROOT / "scripts/sponsor_album_pipeline.py"), str(album),
            "--gallery", str(run.root / "gallery.json"), "--context", str(run.root / "context.json"),
            "--profile", str(PROFILE), "--ocr-binary", str(OCR), "--output", str(run.root / "output"),
            "--attribution-model", str(model), "--fusion-mode", "meta", "--enum-escape",
            "--embedding-cache", str(cache / "embeddings"), "--ocr-cache", str(cache / "ocr"),
            "--attribution-cache", str(cache / "vlm")]
    if any(ref["kind"] == "product" for ref in references):
        argv += ["--product-gallery", str(run.root / "product-gallery.json")]
    if _adapter_available():
        argv += ["--lora-adapter", str(ADAPTER), "--lora-alpha", "0.5"]
    has_headshots = any(ref["kind"] == "headshot" for ref in references)
    match_reps = enable_rep_face_rescue or has_headshots
    if preset == "fast_named":
        argv += ["--prioritize-ready", "--ready-head-percent", "17", "--shortlist-fraction", "0.35",
                 "--sponsor-yield", "--auto-rescue-fraction", "0", "--max-unresolved-fraction", "0.03"]
    elif preset == "balanced":
        argv += ["--prioritize-ready", "--ready-head-percent", "25", "--shortlist-fraction", "0.52",
                 "--sponsor-yield", "--recheck-deferred", "--max-unresolved-fraction", "0"]
    elif preset == "high_recall":
        argv += ["--shortlist-fraction", "0.52", "--no-adaptive-stop", "--max-unresolved-fraction", "0"]
    if named_only:
        argv.append("--named-only")
    if has_headshots:
        argv += ["--rep-headshots", str(run.root / "rep-headshots.json")]
    if match_reps:
        argv.append("--enable-rep-face-rescue")
    return argv


def _summary(run, meta):
    try:
        data, rows = _manifest(run)
        counts, _, unique = _counts(rows, _overrides(run))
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
                created_at=meta.get("created_at") or _timestamp(run.root.stat().st_mtime),
                manifest_path=str(run.manifest), has_manifest=has_manifest,
                album_size=data.get("album_size", meta.get("album_size", counts.get("total", 0))),
                auto_count=counts.get("auto_attributed", 0), review_count=counts.get("needs_review", 0),
                rejected_count=counts.get("rejected", 0), unique_stacks=unique)


def _log_tail(path):
    if path.is_symlink() or not path.is_file():
        return ""
    with path.open("rb") as log:
        log.seek(max(0, path.stat().st_size - 8192))
        return log.read(8192).decode(errors="replace")


def _detail(run):
    meta = _status(run)
    try:
        stages = _read_json(run.output / "stages.json", [])
    except HTTPException:
        stages = []  # Direct write in progress.
    stage_log = ""
    if stages and ID.fullmatch(stages[-1]["stage"]):
        stage_log = _log_tail(run.output / (stages[-1]["stage"] + ".log"))
    log = stage_log + _log_tail(run.root / "pipeline.log")
    error = meta.get("error")
    # failure.json often only records the wrapper's CalledProcessError.
    if meta["status"] == "failed" and stage_log.strip() and (error or "").startswith("CalledProcessError"):
        error = stage_log.strip().splitlines()[-1]
    return dict(_summary(run, meta), stages=stages, log_tail=log[-8192:], error=error,
                preset=meta.get("preset"), album_dir=meta.get("album_dir"))


@app.get("/api/runs")
def list_runs():
    summaries = [_summary(run, _status(run)) for run in _discover()]
    return sorted(summaries, key=lambda item: item["created_at"], reverse=True)


@app.post("/api/runs")
def create_run(request: CreateRun):
    draft = request.draft
    context, check = _preflight(draft, request.preset)
    if not check["ready"]:
        raise HTTPException(400, " ".join(i["message"] for i in check["issues"] if i["severity"] == "error"))
    gallery = _gallery(draft)
    album = Path(draft["album_dir"]).expanduser().resolve()
    with _job_lock:
        _check_job_slot()
        model = _snapshot()
        if not model or not _ocr_available() or not PROFILE.is_file():
            raise HTTPException(503, "Local Qwen3.5-4B, OCR binary and album profile are required.")
        run_id = intake.slug(request.run_name or context["event"]) + "-" + uuid4().hex[:12]
        run = Run(run_id, RUNS / run_id, "managed")
        run.root.mkdir(parents=True)
        _write_json(run.root / "context.json", context)
        _write_galleries(run.root, gallery["references"])
        argv = _pipeline_argv(run, album, model, request.preset, gallery["references"],
                              enable_rep_face_rescue=request.enable_rep_face_rescue,
                              named_only=request.named_only)
        meta = dict(event=context["event"], created_at=_timestamp(), preset=request.preset,
                    album_dir=str(album), album_size=check["photo_count"], status="running", argv=argv)
        try:
            with (run.root / "pipeline.log").open("xb") as log:
                process = subprocess.Popen(argv, shell=False, cwd=REPO_ROOT, start_new_session=True,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1"))
        except OSError as exc:
            _finish(run, meta, "failed", str(exc))
            raise HTTPException(500, "Unable to start pipeline.") from exc
        _jobs[run_id] = process
        _write_json(run.metadata, dict(meta, pid=process.pid))
        with _catalog_lock:
            _catalog[run_id] = run
    return _detail(run)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return _detail(_run(run_id))


@app.get("/api/runs/{run_id}/stream")
def stream_run(run_id: str):
    run = _run(run_id)

    def events():
        while True:
            detail = _detail(run)
            payload = {k: detail[k] for k in ("status", "stages", "log_tail", "has_manifest", "error")}
            yield "data: " + json.dumps(dict(payload, updated_at=_timestamp())) + "\n\n"
            if detail["status"] != "running":
                return
            time.sleep(1)

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(run_id: str):
    run = _run(run_id)
    with _job_lock:
        meta = _status(run, for_cancel=True)
        if meta["status"] != "running":
            raise HTTPException(409, "This run is not active.")
        # The pipeline launches children for each compute stage. Stop the entire
        # session, including a child that outlives the top-level CLI.
        process = _jobs.get(run_id)
        group = process.pid if process else meta["pid"]
        try:
            os.killpg(group, signal.SIGTERM)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if process:
                    process.poll()
                os.killpg(group, 0)
                time.sleep(0.1)
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if process:
            process.wait(timeout=5)
        _finish(run, meta, "cancelled")
    return _detail(run)


def _save_session(root, session):
    _write_json(root / "session.json", session)
    return takedown.public_session(session)


def _session_roots():
    base = RUNS / ".takedown"
    if RUNS.is_symlink() or base.is_symlink() or not base.is_dir():
        return
    for root in base.iterdir():
        if takedown.SESSION_ID.fullmatch(root.name) and not root.is_symlink():
            yield root


def _read_session(session_id):
    root = takedown.session_dir(RUNS, session_id)
    file = root / "session.json"
    session = _read_json(file) if file.is_file() else None
    if (not isinstance(session, dict) or session.get("session_id") != session_id
            or not all(k in session for k in takedown.SESSION_FIELDS)
            or not isinstance(session.get("_photos"), dict)
            or not isinstance(session["matches"], list) or not isinstance(session["references"], list)):
        raise HTTPException(404, "Unknown takedown session")
    return root, session


def _session(session_id, *, edit=False):
    root, session = _read_session(session_id)
    if edit and _scanning == session_id:
        raise HTTPException(409, "Wait for the scan to finish.")
    if session["status"] == "scanning" and _scanning != session_id:
        session.update(status="failed", error="Scan interrupted. Start another scan.")
        _save_session(root, session)
    return root, session


def _takedown_privacy(run, rows, overrides):
    confirmed = set()
    for pid, override in overrides.items():
        if pid not in rows or override["decision"] != "rejected":
            continue
        note = override.get("note") or ""
        if note == TAKEDOWN_NOTE or (note.startswith(TAKEDOWN_NOTE + " (") and note.endswith(")")):
            confirmed.add(pid)

    unresolved = set()
    sessions = unprocessed = 0
    with _takedown_lock:
        for root in _session_roots():
            try:
                _, session = _read_session(root.name)
            except (HTTPException, OSError):
                continue
            if session["source_kind"] != "run" or session["run_id"] != run.run_id:
                continue
            sessions += 1
            # A session represents one person, even when it has multiple reference images.
            if session["status"] != "complete":
                unprocessed += 1
            for match in session["matches"]:
                if not isinstance(match, dict) or not isinstance(match.get("photo_id"), str):
                    continue
                if match.get("decision") == "flagged":
                    confirmed.add(match["photo_id"])
                elif match.get("decision") == "pending":
                    unresolved.add(match["photo_id"])
    return dict(sessions=sessions, confirmed_excluded=len(confirmed), unresolved_candidates=len(unresolved),
                unresolved_photo_ids=sorted(unresolved), unprocessed_people=unprocessed)


@app.post("/api/takedown/sessions")
def create_takedown_session(person_label: str = Body("", embed=True)):
    return _save_session(*takedown.new_session(RUNS, person_label))


@app.get("/api/takedown/sessions")
def list_takedown_sessions():
    with _takedown_lock:
        sessions = []
        for root in _session_roots():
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
    with _takedown_lock:
        _, session = _session(session_id)
        return takedown.public_session(session)


@app.delete("/api/takedown/sessions/{session_id}")
def delete_takedown_session(session_id: str):
    with _takedown_lock:
        root, _ = _session(session_id, edit=True)
        shutil.rmtree(root)
        _takedown_allowlist.cache_clear()
        return {"deleted": True}


@app.post("/api/takedown/sessions/{session_id}/references")
def upload_takedown_references(session_id: str, files: list[UploadFile] = File()):
    with _takedown_lock:
        root, session = _session(session_id, edit=True)
        try:
            takedown.add_references(root, session, files)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(503, f"Could not process reference faces. {exc}") from exc
        return _save_session(root, session)


@app.put("/api/takedown/sessions/{session_id}/references/{face_id}")
def toggle_takedown_face(session_id: str, face_id: str, selected: bool = Body(embed=True)):
    with _takedown_lock:
        root, session = _session(session_id, edit=True)
        for face in takedown.faces(session):
            if face["face_id"] == face_id:
                face["selected"] = selected
                return _save_session(root, session)
        raise HTTPException(404, "Unknown face")


@app.delete("/api/takedown/sessions/{session_id}/references/{ref_id}")
def delete_takedown_reference(session_id: str, ref_id: str):
    with _takedown_lock:
        root, session = _session(session_id, edit=True)
        ref = next((r for r in session["references"] if r["ref_id"] == ref_id), None)
        if ref is None:
            raise HTTPException(404, "Unknown reference")
        session["references"].remove(ref)
        result = _save_session(root, session)
        for face in ref["faces"]:
            for suffix in (".jpg", ".npy"):
                (root / "refs" / (face["face_id"] + suffix)).unlink(missing_ok=True)
        return result


def _takedown_run_photo(row):
    path = _photo_path(row)
    if path and LEGACY_ROOT is not None and Path(row["file"]).is_relative_to(LEGACY_ROOT):
        mapped = REPO_ROOT / Path(row["file"]).relative_to(LEGACY_ROOT)
        if mapped.is_symlink():
            return None
    return path.resolve(strict=True) if path else None


def _takedown_source(request):
    paths = {}
    album = run_id = None
    storage = (RUNS / ".takedown").resolve()
    try:
        if request.source_kind == "run":
            run_id = request.run_id
            _, rows = _manifest(_run(run_id or ""))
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
                if (path.suffix.lower() in MEDIA_SUFFIXES and not path.is_relative_to(storage)
                        and not path.is_symlink() and path.is_file()):
                    # Distinct paths can have identical bytes. Decisions belong to individual files.
                    paths[hashlib.sha256(os.fsencode(path)).hexdigest()] = path
    except (OSError, ValueError, RuntimeError, HTTPException) as exc:
        raise HTTPException(400, "Select a valid album or run with a readable manifest.") from exc
    if not paths:
        raise HTTPException(400, "No available photos in the selected source.")
    return paths, str(album) if album else None, run_id


def _scan_takedown(root, session, paths, vectors, expand):
    global _scanning
    try:
        takedown.scan(root, session, paths, vectors, expand,
                      lambda: _write_json(root / "session.json", session))
    except Exception as exc:
        session.update(status="failed", error=str(exc) or type(exc).__name__)
    finally:
        with _takedown_lock, _job_lock:
            _scanning = None
            _save_session(root, session)


@app.post("/api/takedown/sessions/{session_id}/scan")
def start_takedown_scan(session_id: str, request: TakedownScanRequest):
    global _scanning
    with _takedown_lock, _job_lock:
        _check_job_slot()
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
        _scanning = session_id
        try:
            threading.Thread(target=_scan_takedown, name="takedown-scan", daemon=True,
                             args=(root, session, paths, selected, request.expand_confirmed)).start()
        except RuntimeError as exc:
            _scanning = None
            session.update(status="failed", error=str(exc))
            return _save_session(root, session)
        return initial


@app.put("/api/takedown/sessions/{session_id}/matches/{photo_id}")
def save_takedown_decision(session_id: str, photo_id: str, decision: TakedownDecision = Body(embed=True)):
    return save_takedown_batch(session_id, [photo_id], decision)


@app.post("/api/takedown/sessions/{session_id}/matches/batch")
def save_takedown_batch(session_id: str, photo_ids: list[str] = Body(), decision: TakedownDecision = Body()):
    with _takedown_lock:
        root, session = _session(session_id, edit=True)
        takedown.set_decisions(session, photo_ids, decision)
        return _save_session(root, session)


def _takedown_target(directory):
    if not (directory or "").strip():
        raise HTTPException(400, "Choose a new export directory.")
    target = Path(directory).expanduser()
    if os.path.lexists(target):
        raise HTTPException(400, "Export directory already exists.")
    target = target.resolve()
    if target.is_relative_to((RUNS / ".takedown").resolve()):
        raise HTTPException(400, "Choose a directory outside takedown session storage.")
    return target


def _exclude_flagged(run_id, flagged, batch):
    run = _run(run_id)
    _, rows = _manifest(run)
    edits = {}
    for item in flagged.values():
        note = TAKEDOWN_NOTE
        if batch:
            note += f" ({item.labels})"
        for match in item.matches:
            pid = match["photo_id"]
            if pid not in rows or _takedown_run_photo(rows[pid]) != item.path:
                raise HTTPException(409, "Run photos changed. Scan the run again.")
            edits[pid] = Override(decision="rejected", note=note)
    _commit_overrides(run, edits)


def _apply_takedown(request, sessions, *, batch):
    active = [s for s in sessions if any(m["decision"] == "flagged" for m in s["matches"])]
    clean = request.mode == "export_clean_album"
    if not active:
        if batch or not clean:
            raise HTTPException(400, "Flag at least one photo.")
        active = sessions  # Single-session clean exports also support an unmodified album.

    run_ids = {s["run_id"] for s in active}
    run_id = next(iter(run_ids)) if len(run_ids) == 1 else None
    if request.mode == "exclude_from_run":
        if not run_id:
            raise HTTPException(400, "All flagged sessions must use the same run.")
        flagged = takedown.flagged_photos(sessions)
        _exclude_flagged(run_id, flagged, batch)
        return dict(mode=request.mode, affected_count=len(flagged), output_path=None, run_id=run_id,
                    message=f"Excluded {len(flagged)} photos from the run.")

    try:
        if clean and not run_id:
            if run_ids != {None} or len({Path(s["album_dir"]).resolve() for s in active}) != 1:
                raise HTTPException(400, "All flagged sessions must use the same album or run.")
        target = _takedown_target(request.export_dir)
        flagged = takedown.flagged_photos(sessions)
        if clean:
            photos = takedown.clean_photos(active, flagged)
        else:
            photos = {key: item.path for key, item in flagged.items()}
        moved = request.mode == "quarantine_move"
        if moved:
            with _job_lock:
                _check_job_slot()
                takedown.quarantine(target, photos, _write_json, report=flagged if batch else None)
        else:
            with tempfile.TemporaryDirectory(dir=target.parent, prefix=".surge-takedown-") as staging:
                staged = Path(staging) / "photos"
                staged.mkdir()
                takedown.export_photos(staged, photos, flagged, clean, request.link_mode, batch=batch)
                _publish_export(staged, target)
    except (ValueError, OSError, RuntimeError) as exc:
        raise HTTPException(400, f"Could not complete takedown action. {exc}") from exc
    return dict(mode=request.mode, affected_count=len(photos), output_path=str(target), run_id=run_id,
                message=f"{'Quarantined' if moved else 'Exported'} {len(photos)} photos.")


@app.post("/api/takedown/sessions/{session_id}/actions/apply")
def apply_takedown_action(session_id: str, request: TakedownApplyRequest):
    with _takedown_lock:
        _, session = _session(session_id, edit=True)
        if session["status"] != "complete":
            raise HTTPException(400, "Complete a scan first.")
        return _apply_takedown(request, [session], batch=False)


@app.post("/api/takedown/batch/apply")
def apply_takedown_batch(request: TakedownBatchApplyRequest):
    with _takedown_lock:
        sessions = [_session(sid, edit=True)[1] for sid in dict.fromkeys(request.session_ids)]
        return _apply_takedown(request, sessions, batch=True)


@app.post("/api/takedown/quarantine/restore")
def restore_takedown_quarantine(request: TakedownRestoreQuarantineRequest) -> TakedownRestoreQuarantineResponse:
    with _takedown_lock, _job_lock:
        _check_job_slot()
        try:
            directory, count = takedown.restore_quarantine(request.quarantine_dir)
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(400, f"Could not restore quarantine. {exc}") from exc
        return dict(restored_count=count, quarantine_dir=str(directory), message=f"Restored {count} photos.")


@app.delete("/api/takedown/cache")
def clear_takedown_cache():
    with _job_lock:
        if _scanning:
            raise HTTPException(409, "Wait for the scan to finish.")
        base = RUNS / ".takedown"
        index = base / "index"
        if RUNS.is_symlink() or base.is_symlink() or index.is_symlink():
            raise HTTPException(404, "Invalid face index")
        cleared = 0
        for path in index.glob("*.npz"):
            if path.is_file() and not path.is_symlink():
                path.unlink()
                cleared += 1
        return {"cleared": cleared}


@lru_cache(maxsize=8)
def _takedown_allowlist(root, inode, mtime_ns):
    # Read the album-sized session once per revision, not once per grid thumbnail.
    session = _read_json(root / "session.json")
    if not session or session["session_id"] != root.name:
        raise HTTPException(404, "Unknown takedown session")
    photos = {m["photo_id"]: session["_photos"][m["photo_id"]] for m in session["matches"]}
    crops = {f"{pid}.jpg": root / "crops" / f"{pid}.jpg" for pid in photos if ID.fullmatch(pid)}
    for face in takedown.faces(session):
        name = face["face_id"] + ".jpg"
        if ID.fullmatch(face["face_id"]):
            crops[name] = root / "refs" / name
    return photos, crops


def _takedown_files(session_id):
    root = takedown.session_dir(RUNS, session_id)
    try:
        stat = (root / "session.json").stat()
    except OSError as exc:
        raise HTTPException(404, "Unknown takedown session") from exc
    return _takedown_allowlist(root, stat.st_ino, stat.st_mtime_ns)


def _takedown_media(session_id, photo_id):
    photos, _ = _takedown_files(session_id)
    if not ID.fullmatch(photo_id) or photo_id not in photos:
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
    if path.suffix.lower() in {".heic", ".heif", ".tif", ".tiff"}:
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
    if path == "api" or path.startswith("api/") or not DIST.is_dir():
        raise HTTPException(404)
    root = DIST.resolve()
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
