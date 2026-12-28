"""Web run registry, input preparation, local setup and subprocess supervision."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import logging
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
import urllib.request
from uuid import uuid4

from fastapi import Body, HTTPException
from pydantic import BaseModel
from typing_extensions import TypedDict

from scripts import presets
from scripts import stage2_sponsor_attribution as stage2
from web import intake_translator as intake

REPO_ROOT = Path(__file__).resolve().parents[1]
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
SIGLIP_SNAPSHOTS = HUB / ("models--" + presets.SIGLIP_MODEL.replace("/", "--")) / "snapshots"
ADAPTER = RESULTS / "distill-astra-v1/lora-orpo-v2-r8-top8.safetensors"
ADAPTER_RELEASE_BASE = "https://github.com/Yunhh-Hahn/Kestrel/releases/download/v1.0"
OCR = REPO_ROOT / "scripts/ocr"
PROFILE = REPO_ROOT / "Sponsors/models/album-profile.json"
MANIFEST = "attribution-manifest.json"
OVERRIDES = "triage-overrides.json"
ID = re.compile(r"[A-Za-z0-9_-]+")
ASSET = re.compile(r"[a-z0-9-]+-([a-f0-9]{64})\.png")

logger = logging.getLogger(__name__)
VENDOR_UPLOAD_PATH = "/api/intake/upload-logos"
# Keep large single-request imports compatible while bounding multipart spooling.
# These limits apply per request, independently of takedown reference limits.
MAX_VENDOR_FILES = 2048
MAX_VENDOR_REQUEST_BYTES = 512 * 1024 * 1024
MAX_FILES = 64
MAX_UPLOAD_BYTES = 128 * 1024 * 1024
MAX_REQUEST_BYTES = 512 * 1024 * 1024


class UploadLimit:
    """Bound streamed bodies before FastAPI spools multipart files, even without Content-Length."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        limit = MAX_VENDOR_REQUEST_BYTES if scope["path"] == VENDOR_UPLOAD_PATH else MAX_REQUEST_BYTES
        remaining = limit

        async def limited_receive():
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                mb = limit // (1024 * 1024)
                raise HTTPException(413, f"Upload exceeds the {mb} MiB request limit.")
            return message

        await self.app(scope, limited_receive, send)


def check_uploads(files):
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"Upload at most {MAX_FILES} references at once.")
    mb = MAX_UPLOAD_BYTES // (1024 * 1024)
    if any(file.size is None or file.size > MAX_UPLOAD_BYTES for file in files):
        raise HTTPException(413, f"Each reference must be at most {mb} MiB.")


Kind = Literal["logo", "product", "booth", "headshot"]
Preset = Literal[tuple(p["id"] for p in presets.list_presets())]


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
    preset: Preset = presets.DEFAULT_PRESET_ID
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


def _timestamp(seconds=None):
    dt = datetime.now(timezone.utc) if seconds is None else datetime.fromtimestamp(seconds, timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


@contextmanager
def atomic_output(path):
    """Replace a studio file only after its temporary sibling closes successfully."""
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _write_json(path, data):
    with atomic_output(path) as out:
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


def _siglip_snapshot():
    return presets.pinned_siglip_snapshot(SIGLIP_SNAPSHOTS)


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
            item["visually_verified"] = True
        references.append(item)
    return {"references": references}


def _write_galleries(root, references):
    root = root.resolve()
    bindings = {}
    main, products, headshots = [], [], []
    for ref in references:
        if ref["kind"] == "product":
            # Only derive relative paths from the draft assets verified by _gallery.
            products.append(dict(ref, file=os.path.relpath(ref["file"], root)))
        elif ref["kind"] == "headshot":
            # Snapshot the verified bytes. A later draft edit must never change a running job.
            folder = root / "headshots"
            folder.mkdir(mode=0o700, exist_ok=True)
            asset = folder / (ref["sha256"] + ".png")
            if not asset.exists():
                with atomic_output(asset) as out, Path(ref["file"]).open("rb") as source:
                    shutil.copyfileobj(source, out)
            bindings[str(asset)] = ref["sha256"]
            headshots.append(dict(name=ref["name"], file=str(asset), sha256=ref["sha256"],
                                  source_sha256=ref["source_sha256"]))
        else:
            main.append(ref)
    _write_json(root / "gallery.json", {"references": main})
    if products:
        _write_json(root / "product-gallery.json", {"references": products})
    if headshots:
        _write_json(root / "rep-headshots.json", {"headshots": headshots})
        bindings[str(root / "rep-headshots.json")] = stage2.sha256_file(root / "rep-headshots.json")
    return bindings


def _verify_inputs(bindings):
    for filename, sha in bindings.items():
        path = Path(filename)
        if path.is_symlink() or not path.is_file() or stage2.sha256_file(path) != sha:
            raise ValueError("Headshot input changed.")


def pick_folder(prompt: str = Body("Select folder", embed=True)):
    if sys.platform != "darwin":
        raise HTTPException(501, "The native folder picker requires macOS.")
    prompt = re.sub(r"[\s\x00-\x1f\x7f-\x9f]+", " ", prompt).strip()[:120].rstrip() or "Select folder"
    script = "on run argv\nPOSIX path of (choose folder with prompt (item 1 of argv))\nend run"
    try:
        result = subprocess.run(["osascript", "-e", script, "--", prompt], shell=False,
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


def _preflight(draft, preset):
    context = intake.build_context_json(draft)
    # Check every editor row before normalization drops empty names and duplicates.
    check = intake.lint_intake(
        draft["album_dir"], dict(context, sponsors=draft["sponsors"]), draft["references"],
        preset=preset,
    )
    return context, check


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
            or ".." in path.parts or path.suffix.lower() not in presets.SUPPORTED_PHOTO_SUFFIXES
            or path.is_symlink() or not path.is_file()):
        return None
    return path


# One local server owns the GPU. The lock protects the check-and-start transition
# in either direction, without blocking health/status requests during inference.
_job_lock = threading.RLock()
_jobs: dict[str, subprocess.Popen] = {}
_extracting = False
_scanning: str | None = None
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
    metadata.update(status=status, error=error)
    try:
        _write_json(run.metadata, metadata)
    finally:
        _jobs.pop(run.run_id, None)


def _record_exit(run, meta, code):
    if code == 0 and run.manifest.is_file() and (run.output / "completion.json").is_file():
        try:
            _verify_inputs(meta.get("bindings", {}))
        except (OSError, ValueError):
            _finish(run, meta, "failed", "Headshot verification failed.")
        else:
            _finish(run, meta, "complete")
    else:
        _finish(run, meta, "failed", f"Pipeline exited with code {code}." if code is not None
                else "Pipeline interrupted.")


def _supervise(run, process, meta):
    code = process.wait()
    with _job_lock:
        # Cancellation already persisted a terminal decision.
        if _jobs.get(run.run_id) is process:
            _record_exit(run, meta, code)


def _status(run, *, for_cancel=False):
    if run.source == "results":
        return {"status": "complete"}
    with _job_lock:
        meta = _read_json(run.metadata, {})
        if meta.get("status") != "running":
            meta.setdefault("status", "idle")
            return meta
        if run.run_id in _jobs:
            return meta
        groups = _pipeline_processes()
        if groups is None:
            if for_cancel:
                raise HTTPException(503, "Cannot verify the pipeline process before cancellation.")
            return meta
        if str(run.root) + "/" in groups.get(meta.get("pid"), ""):
            return meta
        _record_exit(run, meta, 0 if (run.output / "completion.json").exists() else None)
        return meta


def _active_run_id(*, require_inspection=False):
    with _job_lock:
        if _jobs:
            return next(iter(_jobs))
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
                            shell=False, capture_output=True, text=True, timeout=180)
    if result.returncode:
        raise RuntimeError((result.stderr or "").strip() or f"swiftc exited with code {result.returncode}.")


def _adapter_meta_valid(path):
    try:
        meta = json.loads(path.read_text())
        return (int(meta["rank"]) > 0 and float(meta["alpha"]) > 0
                and int(meta["layer_start"]) >= 0 and str(meta["method"]).startswith("orpo_v2"))
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return False


def _adapter_weights_valid():
    return ADAPTER.is_file() and ADAPTER.stat().st_size > 0


def _adapter_available():
    return _adapter_weights_valid() and _adapter_meta_valid(ADAPTER.with_suffix(".json"))


def _download_adapter():
    ADAPTER.parent.mkdir(parents=True, exist_ok=True)
    meta_path = ADAPTER.with_suffix(".json")
    for target, valid in (
        (ADAPTER, _adapter_weights_valid()),
        (meta_path, _adapter_meta_valid(meta_path)),
    ):
        if valid:
            continue
        url = f"{ADAPTER_RELEASE_BASE}/{target.name}"
        with atomic_output(target) as out, urllib.request.urlopen(url, timeout=120) as resp:
            shutil.copyfileobj(resp, out)


def _setup_steps(include_9b):
    if _siglip_snapshot() is None:
        yield "SigLIP2", partial(_download_model, presets.SIGLIP_MODEL, presets.SIGLIP_REVISION)
    if _snapshot() is None:
        yield "Qwen3.5-4B", partial(_download_model, stage2.DEFAULT_MODEL_ID)
    if not _adapter_available():
        yield "ORPO v2 adapter", _download_adapter
    if include_9b and _qwen9b_snapshot() is None:
        yield "Qwen3.5-9B", partial(_download_model, QWEN9B_ID)
    if not _ocr_available():
        yield "Apple Vision OCR", _compile_ocr


def _run_model_setup(steps, include_9b):
    for name, install in steps:
        _set_setup_status("running", f"Setting up {name}.", current_step=name)
        try:
            # Keep the server responsive while the hub or Swift compiler is busy.
            install()
        except Exception:
            logger.exception("Setup failed for %s", name)
            detail = "Check disk space, network and developer tools, then retry."
            _set_setup_status("failed", f"Could not set up {name}.", error=detail)
            return
    missing = [name for name, _ in _setup_steps(include_9b)]
    if missing:
        _set_setup_status("failed", "Local setup is incomplete.",
                          error="Check the installed files for " + ", ".join(missing) + ".")
        return
    _set_setup_status("complete", "Local models and OCR are ready.")


def get_model_setup_status() -> ModelSetupStatus:
    with _job_lock:
        return _model_setup_state.copy()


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
            threading.Thread(target=_run_model_setup, args=(steps, include_9b), name="model-setup", daemon=True).start()
        except RuntimeError:
            logger.exception("Could not start setup")
            return _set_setup_status("failed", "Could not start model setup.", error="Check local resources and retry.")
        return initial


def health():
    return dict(ok=True, presets=presets.list_presets(), default_preset=presets.DEFAULT_PRESET_ID,
                repo_root=str(REPO_ROOT), python_version=platform.python_version(),
                active_run_id=_active_run_id(), qwen4b_available=_snapshot() is not None,
                siglip_available=_siglip_snapshot() is not None, qwen9b_available=_qwen9b_snapshot() is not None,
                orpo_v2_available=_adapter_available(),
                ocr_binary_available=_ocr_available(), low_power_mode=bool(stage2.detect_low_power_mode()))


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
    argv += ["--lora-adapter", str(ADAPTER), "--lora-alpha", "0.5"]
    headshots = run.root / "rep-headshots.json" if any(r["kind"] == "headshot" for r in references) else None
    return argv + presets.build_preset_argv(preset, named_only=named_only,
                                           enable_rep_face_rescue=enable_rep_face_rescue,
                                           rep_headshots=headshots)


def diagnostics(run, meta):
    # Validate structured stages separately from the local pipeline.log tail.
    try:
        records = _read_json(run.output / "stages.json", [])
    except (HTTPException, OSError):
        records = []
    stages = []
    for row in records if isinstance(records, list) else []:
        if not isinstance(row, dict) or row.get("stage") not in (
            "evidence", "ranking", "queue", "boundary", "stage2_attribution", "stage3_fusion", "export"
        ):
            continue
        status = row.get("status")
        if status not in ("pending", "running", "complete", "failed_or_interrupted", "failed"):
            status = "unknown"
        stage = dict(stage=row["stage"], status=status)
        for key in ("pid", "returncode", "seconds"):
            if type(row.get(key)) in (int, float) and abs(row[key]) < 1e12:
                stage[key] = row[key]
        stages.append(stage)
    log_path = run.root / "pipeline.log"
    tail = ""
    if log_path.is_file():
        try:
            with log_path.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                fh.seek(max(0, size - 8192))
                tail = fh.read().decode("utf-8", errors="replace")
        except OSError:
            tail = ""
    if not tail:
        tail = "\n".join(f"{s['stage']} · {s['status']}" for s in stages)
    error = None
    if meta["status"] == "failed":
        last_line = next((line.strip() for line in reversed(tail.splitlines()) if line.strip()), "")
        error = meta.get("error") or last_line or "Pipeline failed. See pipeline.log for details."
    return dict(stages=stages, log_tail=tail[-8192:], error=error,
                preset=meta.get("preset"), album_dir=meta.get("album_dir"))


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
        if not all((model, _ocr_available(), PROFILE.is_file(), _siglip_snapshot(), _adapter_available())):
            raise HTTPException(503, "Install pinned SigLIP2, Qwen3.5-4B, ORPO v2, OCR and the album profile first.")
        run_id = intake.slug(request.run_name or context["event"]) + "-" + uuid4().hex[:12]
        run = Run(run_id, RUNS / run_id, "managed")
        run.root.mkdir(parents=True)
        _write_json(run.root / "context.json", context)
        bindings = _write_galleries(run.root, gallery["references"])
        argv = _pipeline_argv(run, album, model, request.preset, gallery["references"],
                              enable_rep_face_rescue=request.enable_rep_face_rescue,
                              named_only=request.named_only)
        meta = dict(event=context["event"], created_at=_timestamp(), preset=request.preset,
                    album_dir=str(album), album_size=check["photo_count"], status="running", argv=argv)
        meta["bindings"] = bindings
        process = None
        try:
            _verify_inputs(bindings)
            _write_json(run.metadata, meta)
            with (run.root / "pipeline.log").open("xb") as log:
                process = subprocess.Popen(argv, shell=False, cwd=REPO_ROOT, start_new_session=True,
                                           stdout=log, stderr=subprocess.STDOUT,
                                           env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1"))
            meta["pid"] = process.pid
            _write_json(run.metadata, meta)
            _jobs[run_id] = process
            threading.Thread(target=_supervise, args=(run, process, meta),
                             name=f"pipeline-{run_id}", daemon=True).start()
        except Exception as exc:
            logger.exception("Could not launch pipeline")
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            try:
                _finish(run, meta, "failed", "Unable to start pipeline.")
            except OSError:
                logger.exception("Could not persist launch failure")
            raise HTTPException(500, "Unable to start pipeline.") from exc
        with _catalog_lock:
            _catalog[run_id] = run
    return run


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
        except PermissionError:
            # On macOS, killpg raises EPERM once only zombie processes remain in the group.
            if process:
                process.poll()
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                pass
            else:
                raise
        if process:
            process.wait(timeout=5)
        _finish(run, meta, "cancelled")
    return run
