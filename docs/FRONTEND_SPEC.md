# Kestrel: Frontend & Local API Specification

## 1. Product Goal

A local web studio for event organizers. It turns raw event inputs (sponsor lists, logo folders, pasted Slack or Notion notes, and a local photo album directory) into validated `context.json` and `gallery.json` files, runs the local multi-stage ML pipeline with live progress streaming, provides fast keyboard-driven triage over the `needs_review` queue, and exports zero-copy APFS clone sponsor folders.

All data stays local on the organizer's Mac. The server binds strictly to `127.0.0.1:8765`. Original album photos and saved `attribution-manifest.json` files are never modified.

---

## 2. Translation Layer Architecture

### Verdict

Use **deterministic Python (`web/intake_translator.py`) as the primary translation layer** (handles 80 to 90 percent of real organizer setups). Keep **Qwen3.5-4B strictly as an opt-in subprocess helper** (`POST /api/intake/extract-qwen`) for unstructured Slack dumps, Notion briefs, or sponsorship deck text.

### Why Qwen3.5-4B Is Not Mandatory

1. **RAM and latency cost:** Cold-loading `Qwen3.5-4B-MLX-4bit` uses about 4.2 GB unified RAM and adds 2 to 6 seconds per call. Running it while a pipeline job is active risks swap pressure or OOM on 16 GB Apple Silicon.
2. **Hallucination risk on clean input:** Sponsor lists and logo filenames are already structured. Routing them through an LLM can invent aliases or drop sponsors with no benefit.
3. **Speed and repeatability:** Deterministic parsing, filename cleanup, SVG rasterization (`cairosvg`), `sha256` hashing, and pre-flight linting run instantaneously with identical outputs every time.
4. **Opt-in assist for messy notes:** When an organizer pastes unstructured prose, clicking "Extract from messy notes with local Qwen3.5-4B" spawns a short-lived isolated subprocess with `llguidance` structured JSON output. GPU and unified RAM are freed on exit, and the extracted draft populates editable fields for human confirmation before launch.

---

## 3. Deterministic Intake Pipeline (`web/intake_translator.py`)

### 3.1 `parse_sponsor_text(raw_text: str)`

Accepts plain newline lists, CSV/TSV, Markdown bullet lists or tables, and Devpost copy-pastes:

- Strips tier headings and noise lines (`Platinum`, `Gold`, `Silver`, `Bronze`, `In-Kind`, `Community`, `Sponsors`, `Partners`, `Tier`).
- Extracts parenthetical aliases: `"Major League Hacking (MLH)"` produces sponsor `"Major League Hacking"` and `name_equivalents["MLH"] = "Major League Hacking"`.
- Strips leading bullet markers (`-`, `*`, `•`, numbered prefixes) and trailing tier annotations.
- Deduplicates case-insensitively while preserving the first seen casing.

### 3.2 `infer_sponsor_from_filename(filename: str)`

Cleans filenames for storage only. Uploaded assets have an empty `name`. The organizer assigns a vendor, or clear logo OCR matches a unique existing vendor name or alias.

- Removes extension and common boilerplate suffixes: `_logo`, `-logo`, `_blk`, `_black`, `_white`, `_wht`, `_clr`, `_color`, `_rgb`, `_cmyk`, `_horizontal`, `_stacked`, `_dark`, `_light`, `_highres`, `_version`, `_transparent`, `_icon`, `_mark`, `_full`.
- Normalizes `_`, `-`, and `.` separators to spaces.
- Preserves known and all-caps acronyms (`AMD`, `MLH`, `EA`, `SFU`, `SFSS`, `CDM`, `T1`, `AWS`, `IBM`, `RBC`, `TD`, `HUION`, `n8n`).

### 3.3 `process_logo_upload(file_bytes, filename, dest_dir, kind)`

Matches `scripts/prepare_reference_logos.py` (`gallery.json` schema: `{"references": [...]}`):

- Accepts `.png`, `.jpg`, `.jpeg`, `.webp`, `.svg`.
- Rasterizes `.svg` to PNG (max edge 1024px) via `cairosvg.svg2png`.
- Validates raster images via `PIL.Image`, saving a normalized asset file under the intake draft directory (`assets/<safe_slug>.png`).
- Computes `sha256` for the normalized PNG and `source_sha256` for the original file.
- Returns `ReferenceAsset` with `name` set to an empty string, `kind`, `file`, both hashes, `original_filename` and `preview_url`.

### 3.4 `build_context_json(draft: EventContextDraft)`

Emits clean JSON matching `scripts/stage2_sponsor_attribution.py:compact_context(ctx)`:

- `event`: string
- `sponsors`: `[{"name": "..."}]`
- `host_names`: string array
- `name_equivalents`: `Record<string, string>`
- `product_mappings`: `Record<string, string>`
- `project_mappings`: `Record<string, string>`
- `partner_display_mappings`: `Record<string, string>`
- `event_stations`: string array
- `event_facts`: string array
- `opt_out_sponsors`: string array (omitted when empty)
- `generic_ocr_stop`: lowercase string array (omitted when empty)

### 3.5 `lint_intake(album_dir, context, references)`

Runs deterministic pre-flight checks and returns `{ready, estimated_minutes, photo_count, low_power_mode, issues[]}`:

- **Album directory (`error`):** Directory must exist and contain at least 1 `.jpg`, `.jpeg`, `.png`, `.webp`, or `.heic` photo (recursive scan).
- **Sponsor list (`error`):** At least 1 sponsor name is required.
- **Reference logos (`error`):** `scripts/prepare_reference_logos.py` requires a non-empty `references` list (`ValueError: Gallery has no references`). At least 1 uploaded `logo` or `booth` reference is required before launch.
- **Host token collision (`warning`):** Flags if a token from `host_names` (length >= 3, e.g., `Event`) overlaps a sponsor name (e.g., `Event Partner`) so organizers can confirm host-guard behavior.
- **Merch/food/hardware heuristic (`warning`):** Flags sponsors matching keywords such as `pizza`, `noodle`, `bull`, `drink`, `gaming`, `steelseries`, `indomie`, `domino`, `t1`, `merch`, `cafe`, `ice cream` when no `product_mappings` entry references that sponsor.
- **Logo-less sponsors (`info`):** Non-blocking note listing sponsors without an uploaded reference asset ("Covered by OCR, VLM context, and e-means rescue only").
- **macOS Low Power Mode (`warning`):** Parses `pmset -g` for `lowpowermode 1` and warns that runtime will be slower.
- **Runtime estimate:** `estimated_minutes = round(photo_count * 2.2 / 1000 * 60)` cold estimate (notes that cached runs are much faster).

### 3.6 Optional Qwen3.5-4B Helper (`POST /api/intake/extract-qwen`)

- Runs in a **short-lived isolated subprocess** (`sys.executable`, `shell=False`) using the local cached `~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/*` model and `llguidance` structured JSON grammar.
- Returns **HTTP 409 Conflict** if any pipeline run is currently running (protects 16 GB RAM).
- Returns **HTTP 503 Service Unavailable** if the local model snapshot is missing.
- Returns editable draft fields (`sponsors`, `name_equivalents`, `product_mappings`, `event_facts`, `host_names`, `generic_ocr_stop`, `raw_warnings`). Never modifies `context.json` or starts a run automatically.

---

## 4. Local FastAPI Backend Contract (`web/server.py`)

### 4.1 Security & Data Integrity Invariants

1. **Loopback only:** Bind strictly to `127.0.0.1:8765`.
2. **Media allowlist:** `/api/media/thumb` and `/api/media/full` only accept `(run_id, photo_id)` and look up the file path from the loaded manifest map. Unknown IDs or path traversal attempts return `404`. Arbitrary filesystem paths are never accepted.
3. **Subprocess safety:** Spawn `scripts/sponsor_album_pipeline.py` with `subprocess.Popen(argv_list, shell=False, cwd=REPO_ROOT)`. No shell interpolation.
4. **Immutability:** Never modify original album photos or `attribution-manifest.json`. Human triage decisions persist atomically (write temp file + `os.replace`) to `triage-overrides.json` beside the manifest.
5. **Moved-repo safe path relocation:** Existing manifests can contain legacy absolute prefixes from an earlier checkout location. A safe relocator rewrites that prefix to `<REPO_ROOT>/` **only when** the relocated resolved path stays strictly inside `REPO_ROOT` and exists on disk.
6. **HEIC browser rendering:** Chromium does not decode raw `.HEIC`. Both `/api/media/thumb` and `/api/media/full` decode `.HEIC` with `pillow_heif` + `ImageOps.exif_transpose()` and serve JPEG/WebP (cached under `web/.thumb-cache/`).
7. **Zero-copy export:** `POST /api/runs/{run_id}/export` validates the target directory does not already exist (`exist_ok=False` -> HTTP 400 if it exists), applies `triage-overrides.json` onto an in-memory copy of the manifest with relocated real file paths, filters to `auto_attributed` (plus `needs_review` if requested), and delegates to `scripts.stage2_sponsor_attribution.export_symlink_folders(..., link_mode=...)`.

### 4.2 REST & SSE Endpoints

All JSON shapes are frozen in `web/app/src/types.ts`.

| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/health` | Returns repo root, Python version, active run status, local Qwen4B availability, Low Power Mode state. |
| `POST /api/intake/draft` | Creates or initializes a temporary intake draft directory (`draft_id`). |
| `POST /api/intake/parse-text` | Deterministic sponsor text parser -> sponsors, aliases, skipped lines. |
| `POST /api/intake/upload-logos` | Multipart references (`draft_id`, `kind`, `files[]`, optional `read_logo_text`) return unassigned PNG assets with both hashes. Each request supports up to 2,048 files and 512 MiB. The UI batches folders without a total file limit. |
| `GET /api/intake/logo/{draft_id}/{asset_name}` | Serves preview PNG for an uploaded logo within `draft_id` (filename sanitized, no traversal). |
| `POST /api/intake/lint` | Deterministic pre-flight check + `context.json` preview. |
| `POST /api/intake/extract-qwen` | Opt-in Qwen3.5-4B subprocess extraction from messy notes (`409` if run active, `503` if model missing). |
| `GET /api/runs` | Discovers both `web/runs/*` and existing `Results/**/attribution-manifest.json` runs (including 2024, 2025, 2026 ORPO v2 runs). |
| `POST /api/runs` | Materializes `context.json` + `gallery.json`, validates readiness, starts pipeline subprocess with preset (`balanced`, `high_recall`). |
| `GET /api/runs/{run_id}` | Returns run metadata, `stages.json` states, summary counts, and recent log tail. |
| `GET /api/runs/{run_id}/stream` | Server-Sent Events (`text/event-stream`) streaming status, `stages.json`, and log tail updates until completion. |
| `POST /api/runs/{run_id}/cancel` | Gracefully terminates active run subprocess (`SIGTERM`, then `SIGKILL` after timeout). |
| `GET /api/runs/{run_id}/manifest` | Returns manifest rows merged with `triage-overrides.json`, burst stack counts (`review_stack_id`), and `thumb_url`/`full_url`. |
| `PUT /api/runs/{run_id}/overrides/{photo_id}` | Persists single photo decision/folder override to `triage-overrides.json`. |
| `POST /api/runs/{run_id}/overrides/batch` | Persists batch override (e.g., approve/reject an entire burst stack). |
| `POST /api/runs/{run_id}/export` | Exports zero-copy APFS clone (`clone`) or `symlink` sponsor folders to a new directory. |
| `GET /api/media/thumb?run_id=...&photo_id=...&size=360` | Serves cached JPEG thumbnail with EXIF transpose and HEIC support. |
| `GET /api/media/full?run_id=...&photo_id=...` | Serves browser-safe full-resolution image (JPEG transcode for HEIC). |

### 4.3 Engine Presets (`POST /api/runs`)

- `balanced` (default): Protects the top 25%, judges strong evidence up to 52%, and uses sponsor yield, exemplar rescue, and deferred rechecks with the local ORPO v2 adapter.
- `high_recall`: Judges the full 52% shortlist without early stopping.

---

## 5. `triage-overrides.json` Schema

Stored adjacent to `attribution-manifest.json` (for `Results/...` runs, writable directly beside the manifest; for `web/runs/<id>/`, beside the run's manifest):

```json
{
  "schema": "surge-triage-overrides/v1",
  "updated_at": "2026-12-21T01:00:00Z",
  "overrides": {
    "<photo_id>": {
      "decision": "approved",
      "folder": "Defang",
      "note": "Sponsor booth banner visible",
      "updated_at": "2026-12-21T01:00:00Z"
    }
  }
}
```

When computing effective state:
- `decision === "approved"` -> `effective_tier = "auto_attributed"`
- `decision === "rejected"` -> `effective_tier = "rejected"`
- `decision === "needs_review"` -> `effective_tier = "needs_review"`
- No override -> inherits original `row.tier` and `row.folder`.
