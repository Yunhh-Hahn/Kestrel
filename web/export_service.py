"""Project persisted decisions for review, coverage and private, atomic exports."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import tempfile
import threading
from typing import Literal
import unicodedata
from urllib.parse import urlencode

from fastapi import HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, FiniteFloat, ValidationError

from scripts import attribution_policy as policy
from scripts import stage2_sponsor_attribution as stage2
from web import run_manager as runs, takedown

TIERS = ("auto_attributed", "needs_review", "rejected")
DECISIONS = {"approved": "auto_attributed", "needs_review": "needs_review", "rejected": "rejected"}
TAKEDOWN_NOTE = "Photo release takedown"

# Serialize takedown writes and override commits with the final publication check.
review_lock = threading.RLock()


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
    hold_unresolved_takedowns: bool = True
    ignore_unreadable_sessions: bool = False


class PhotoPatch(Override):
    photo_id: str


class Transaction(BaseModel):
    patches: list[PhotoPatch]


class Evidence(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


class Suggestion(Evidence):
    sponsor: str
    z: FiniteFloat
    cos: FiniteFloat | None = None
    crop: list[FiniteFloat] | None = None
    reason: str | None = None


class WarningEvidence(Evidence):
    reason: Literal["mark_and_code", "same_code_only"]
    disputed_owner: str
    possible_brand: str
    code: str


class ProductEvidence(Evidence):
    z_score: FiniteFloat
    matching_crops: int
    sponsor: str


class ReviewEvidence(Evidence):
    reason: str | None = None
    z_score: FiniteFloat | None = None
    product: ProductEvidence | None = None


class PhotoEvidence(Evidence):
    also_check: list[Suggestion] | None = None
    product_warning: WarningEvidence | None = None
    product_match_z: FiniteFloat | None = None
    primary_scores: dict[str, FiniteFloat] | None = None
    meta_prob: FiniteFloat | None = None
    rep_face_sim: FiniteFloat | None = None
    review_evidence: ReviewEvidence | None = None
    primary_sponsors: list[str] | None = None
    secondary_sponsors: list[str] | None = None
    folder: str | None = None
    route: str | None = None
    sha256: str | None = None
    evidence: str | None = None
    stage1_rank: FiniteFloat | None = None


ROUTES = {"sponsor", "every_sponsor", "none", "uncertain", "rep_face_match", "sponsor_incidental",
          "safety_floor_override", "invalid", "stage1_filtered", "stage2_skipped", "verified_none",
          "emeans_merch_rescue", "filtered", "burst_only", None}


@lru_cache(maxsize=32)
def _index(path, _mtime_ns, _size):
    # Cached objects are read-only. Overrides and export always build fresh dictionaries.
    data = runs._read_json(path)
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
            if not isinstance(pid, str) or not runs.ID.fullmatch(pid) or pid in rows:
                raise HTTPException(409, "Manifest contains invalid or duplicate photo IDs.")
            if not isinstance(row.get("review_stack_id"), (str, type(None))):
                raise HTTPException(409, "Invalid manifest stack ID")
            try:
                PhotoEvidence.model_validate(row)
            except ValidationError as exc:
                raise HTTPException(409, "Invalid attribution evidence.") from exc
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


def _override_record(run):
    path = run.manifest.with_name(runs.OVERRIDES)
    if path.is_symlink():
        raise HTTPException(409, "Invalid overrides file")
    if not path.exists():
        return {}
    data = runs._read_json(path)
    if (not isinstance(data, dict) or data.get("schema") != "surge-triage-overrides/v1"
            or not isinstance(data.get("overrides"), dict)):
        raise HTTPException(409, "Unrecognized overrides format")
    return data


def _overrides(run):
    return _override_record(run).get("overrides", {})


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
    return policy.canon_key(name) or name.strip().casefold()


def _sponsor_policy(run):
    """Keep opt-outs from both the captured pipeline configuration and the event context."""
    config = runs._read_json(run.manifest.with_name("config.json"), {})
    contexts = [config.get("compact_context") or {}]
    paths = {root / "context.json" for root in (run.root, run.output, run.manifest.parent)}
    if config.get("context_path"):
        source = runs.relocate_path(config["context_path"])
        if source.is_absolute() and source.resolve().is_relative_to(runs.REPO_ROOT.resolve()):
            paths.add(source)
    contexts.extend(runs._read_json(path, {}) for path in sorted(paths))
    entries = (s for context in contexts for s in context.get("sponsors", []))
    names = [s["name"] if isinstance(s, dict) else s for s in entries]
    excluded = set()
    for context in contexts:
        _, blocked = policy._sponsor_roster(context)
        excluded.update(blocked - {"", "everysponsor", "companyunresolved"})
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
    path = runs._photo_path(row)
    folder, sponsors = _effective_labels(row, override)
    stack = _review_stack(row)
    query = urlencode(dict(run_id=run_id, photo_id=pid))
    optional = ("stage1_rank", "crop_source", "folder", "evidence", "confidence",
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
    if product_z is None and row.get("meta_source") == "recheck_review":
        product_z = (check.get("product") or {}).get("z_score")
    return {
        **{k: row.get(k) for k in optional}, **{k: bool(row.get(k)) for k in flags},
        "route": row.get("route") if row.get("route") in ROUTES else "unknown",
        "id": pid, "file": str(path or row["file"]), "file_exists": path is not None,
        "filename": Path(row["file"]).name, "tier": row["tier"],
        "primary_sponsors": row.get("primary_sponsors") or [],
        "review_stack_id": stack,
        "review_stack_representative": row.get("review_stack_representative") if stack else None,
        "primary_scores": {s: scores[s] for s in sponsors if s in scores},
        "product_match_z": product_z,
        "secondary_sponsors": row.get("secondary_sponsors") or [],
        # Older manifests contain only a count, not anchor identifiers.
        "rep_face_anchors": anchors if isinstance(anchors, list) else None,
        "effective_tier": _effective_tier(row, override), "effective_folder": folder,
        "effective_sponsors": sponsors, "override": override,
        "thumb_url": f"/api/media/thumb?{query}&size=360", "full_url": f"/api/media/full?{query}",
    }


def get_manifest(run_id: str):
    run = runs._run(run_id)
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


def _applied(record):
    if "applied_excluded_photo_ids" in record:
        ids = record["applied_excluded_photo_ids"]
        if not isinstance(ids, list) or not all(isinstance(pid, str) for pid in ids):
            raise HTTPException(409, "Invalid exclusion record")
        return set(ids)
    # Migrate historical takedown markers on first write. New notes are never authority.
    return {pid for pid, edit in record.get("overrides", {}).items()
            if edit["decision"] == "rejected" and
            re.fullmatch(re.escape(TAKEDOWN_NOTE) + r"(?: \(.*\))?", edit.get("note") or "", re.S)}


def _commit_overrides(run, edits, *, takedown_action=False):
    with review_lock:
        record = _override_record(run)
        applied = _applied(record)
        if takedown_action:
            applied.update(edits)
        overrides = record.get("overrides", {})
        now = runs._timestamp()
        updates = {pid: dict(decision=edit.decision, folder=edit.folder, note=edit.note, updated_at=now)
                   for pid, edit in edits.items()}
        overrides.update(updates)
        runs._write_json(run.manifest.with_name(runs.OVERRIDES), {
            "applied_excluded_photo_ids": sorted(applied),
            "schema": "surge-triage-overrides/v1", "updated_at": now, "overrides": overrides,
        })
    return updates


def save_patches(run, patches):
    _, rows = _manifest(run)
    _, excluded = _sponsor_policy(run)
    edits = {}
    if not patches:
        raise HTTPException(400, "Provide at least one patch.")
    for edit in patches:
        pid = edit.photo_id
        if pid not in rows:
            raise HTTPException(404, "Unknown photo")
        if pid in edits:
            raise HTTPException(400, "Duplicate photo ID.")
        folder = (edit.folder or "").strip() or None
        if folder in {".", ".."} or (folder and any(c in folder for c in "/\\\0")):
            raise HTTPException(400, "Invalid sponsor folder")
        if folder:
            _check_sponsors(excluded, folder, [])
        elif edit.decision != "rejected":
            _check_sponsors(excluded, *_effective_labels(rows[pid], None))
        edits[pid] = Override(decision=edit.decision, folder=folder, note=edit.note)
    return _commit_overrides(run, edits)


def _project(row, override):
    folder, primary = _effective_labels(row, override)
    stack = _review_stack(row)
    item = dict(row, tier=_effective_tier(row, override), folder=folder, primary_sponsors=primary,
                review_stack_id=stack, review_stack_representative=row.get("review_stack_representative") if stack else None)
    if override and override.get("folder"):
        item["route"] = "every_sponsor" if folder == "Every sponsor" else "sponsor"
    return item


def _sponsor_coverage(roster, excluded, rows):
    counts = defaultdict(Counter)
    for name in roster:
        if _sponsor_key(name) not in excluded:
            counts[name] = Counter()
    for row in rows:
        for name in policy.sponsor_folders(row):
            if _sponsor_key(name) not in excluded:
                counts[name][row["tier"]] += 1

    coverage = []
    for sponsor, tiers in counts.items():
        approved = tiers["auto_attributed"]
        coverage.append(dict(sponsor=sponsor, approved=approved, pending=tiers["needs_review"],
                             rejected=tiers["rejected"], total=tiers.total(),
                             missing=sponsor not in {"Every sponsor", "Company unresolved", "Unresolved"} and approved == 0))
    return sorted(coverage, key=lambda item: (not item["missing"], item["sponsor"].casefold()))


def _takedown_privacy(run, record):
    applied = _applied(record)
    flagged, pending = set(), set()
    sessions = unprocessed = unreadable = 0
    revisions = []
    try:
        roots = sorted(takedown.session_roots(runs.RUNS))
    except OSError:
        roots = []
        unreadable = 1
    for root in roots:
        try:
            _, session = takedown.read_session(runs.RUNS, root.name)
            kind, rid = session["source_kind"], session["run_id"]
            if session["status"] not in ("idle", "scanning", "complete", "failed"):
                raise ValueError
            if kind == "album":
                continue
            if kind != "run" or not isinstance(rid, str) or not rid:
                raise ValueError
            if rid != run.run_id:
                continue
            sessions += 1
            if session["status"] != "complete":
                unprocessed += 1
            revisions.append((root.name, session["status"], session["matches"]))
            for match in session["matches"]:
                pid, decision = match["photo_id"], match["decision"]
                if not isinstance(pid, str) or not runs.ID.fullmatch(pid):
                    raise ValueError
                if decision == "flagged":
                    flagged.add(pid)
                elif decision == "pending":
                    pending.add(pid)
                elif decision != "dismissed":
                    raise ValueError
        except (HTTPException, OSError, ValueError, KeyError, TypeError):
            unreadable += 1
    flagged -= applied
    pending -= applied | flagged
    privacy = dict(sessions=sessions, unreadable_sessions=unreadable, unprocessed_people=unprocessed,
                   confirmed_excluded=len(applied), applied_excluded_photo_ids=sorted(applied),
                   flagged_unapplied_photo_ids=sorted(flagged), unresolved_photo_ids=sorted(pending),
                   unresolved_candidates=len(pending))
    token = hashlib.sha256(json.dumps([record, revisions, privacy], sort_keys=True).encode()).digest()
    return privacy, token


@dataclass
class ExportPlan:
    data: dict
    rows: list
    coverage: list
    privacy: dict
    revision: bytes
    excluded: set


def _require_complete(run):
    if run.source == "managed" and runs._status(run)["status"] != "complete":
        raise HTTPException(409, "Wait for the run to complete successfully before export.")


def _plan(run):
    _require_complete(run)
    data, rows = _manifest(run)
    with review_lock:
        record = _override_record(run)
        privacy, token = _takedown_privacy(run, record)
    overrides = record.get("overrides", {})
    blocked = set(privacy["applied_excluded_photo_ids"] + privacy["flagged_unapplied_photo_ids"])
    projected = [_project(row, overrides.get(pid)) for pid, row in rows.items() if pid not in blocked]
    roster, excluded = _sponsor_policy(run)
    return ExportPlan(data, projected, _sponsor_coverage(roster, excluded, projected), privacy, token, excluded)


def export_readiness(run_id: str):
    plan = _plan(runs._run(run_id))
    unresolved = set(plan.privacy["unresolved_photo_ids"])
    counts = Counter(row["tier"] for row in plan.rows)
    held = Counter(row["tier"] for row in plan.rows if row["id"] in unresolved)
    return dict(run_id=run_id, coverage=plan.coverage, missing_count=sum(c["missing"] for c in plan.coverage),
                privacy=plan.privacy, ready_count=counts["auto_attributed"], review_count=counts["needs_review"],
                held_ready=held["auto_attributed"], held_review=held["needs_review"])


def coverage_csv(run_id: str):
    run = runs._run(run_id)
    plan = _plan(run)
    out = StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(["Sponsor", "Approved", "Pending", "Rejected", "Total", "Status"])
    for item in plan.coverage:
        sponsor = item["sponsor"]
        status = "shared" if sponsor == "Every sponsor" else "missing" if item["missing"] else "ok"
        writer.writerow([sponsor, item["approved"], item["pending"], item["rejected"], item["total"], status])
    return Response(out.getvalue(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="kestrel-coverage-{run_id}.csv"'})


def _resolve_export_photo(row):
    path = runs._photo_path(row)
    pid = row["id"]
    if path is None:
        if Path(row["file"]).is_symlink():
            raise HTTPException(404, "Unknown or unavailable photo")
        raise HTTPException(400, f"Missing original for {pid}.")
    return str(path.resolve())


def _prepare_export(plan, request):
    if plan.privacy["unreadable_sessions"] and not request.ignore_unreadable_sessions:
        raise HTTPException(409, "Privacy coverage is incomplete. Resolve unreadable takedown sessions or enable override.")
    unresolved = set(plan.privacy["unresolved_photo_ids"]) if request.hold_unresolved_takedowns else set()
    held = 0
    destinations = {}
    merged = dict(plan.data, auto_attributed=[], needs_review=[], rejected=[], invalid=[])
    for row in plan.rows:
        tier = row["tier"]
        if tier == "rejected" or (tier == "needs_review" and not request.include_needs_review):
            continue
        if row["id"] in unresolved:
            held += 1
            continue
        _check_sponsors(plan.excluded, row["folder"], row["primary_sponsors"])
        for name in policy.sponsor_folders(row):
            safe = unicodedata.normalize("NFC", policy.safe_folder_name(name)).casefold()
            if safe in {".", ".."} or "\0" in safe:
                raise HTTPException(400, "Invalid sponsor folder in manifest.")
            if destinations.setdefault(safe, name) != name:
                raise HTTPException(409, "Two sponsor names would export to the same folder.")
        merged[tier].append(dict(row, file=_resolve_export_photo(row)))
    merged["folder_counts"] = {tier: policy.folder_counts(merged[tier]) for tier in TIERS[:2]}
    review = merged["needs_review"]
    merged["needs_review_unique_stacks"] = len({(bool(r["review_stack_id"]), r["review_stack_id"] or r["id"])
                                                for r in review})
    return merged, held


def export_target(directory):
    target = Path(directory).expanduser()
    if target.exists() or target.is_symlink():
        raise HTTPException(400, "Export directory already exists.")
    return target.resolve()


def export_run(run_id: str, request: Export):
    run = runs._run(run_id)
    plan = _plan(run)
    try:
        target = export_target(request.export_dir)
    except (RuntimeError, ValueError, OSError) as exc:
        raise HTTPException(400, "Invalid export directory.") from exc
    merged, held_unresolved = _prepare_export(plan, request)
    mode = request.link_mode
    try:
        # The CLI creates its own output directory. Give it a fresh child of a
        # private sibling so cleanup can never remove the caller's destination.
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".surge-export-") as staging:
            staged = Path(staging) / "folders"
            links = stage2.export_symlink_folders(merged, staged, link_mode=mode)
            if mode == "clone" and any(p.is_symlink() for p in staged.rglob("*")):
                mode = "symlink"
            with review_lock:
                _require_complete(run)
                _, token = _takedown_privacy(run, _override_record(run))
                if token != plan.revision or _sponsor_policy(run)[1] != plan.excluded:
                    raise HTTPException(409, "Exclusions or overrides changed during export. Review and retry.")
                takedown.publish_exclusive(staged, target)
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(400, "Cannot export folders. Check the destination and available space.") from exc
    return dict(export_dir=str(target), link_mode=mode, links_created=links, held_unresolved=held_unresolved,
                auto_count=len(merged["auto_attributed"]), review_count=len(merged["needs_review"]))
