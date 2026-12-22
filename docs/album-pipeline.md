# Local sponsor auto-attribution pipeline

The backend CLI connects **2 compute stages (`Retrieve -> Judge`)** followed by **1 single-pass Level-2 Late-Fusion decision layer** (`stage3_meta_fusion.py`), keeping full cold overnight runtime at **~3.3–3.65h per 1,000 photos** (~6.3h before Stage 1 FP16/single-decode + Stage 2 static system prefix-cache, dynamic `512px` cropped overview, and negative burst dedup optimizations; full fresh 361-photo 2024 validation measured 4B sustained mean `11.48s/photo = ~1.68h/1k` with `100.0%` `auto` precision, and 9B achieved `1.42–1.73x` prefix-cache speedup under its `3300s` budget cap; 2025/2026 scoreboard rows remain measured on `legacy_user`) on Apple Silicon (16 GB).

Full machine-readable metrics, LOYO/pooled weights, backtracking ladder, and disproved approaches are archived in [pipeline-report.json](pipeline-report.json).

## Architecture

1. **Stage 1 — Cheap multi-signal retrieval & evidence extraction (`stage1_signal_fusion.py`, ~1.73h/1k cold):**
   - SigLIP visual logo matching, Apple Vision OCR (`scripts/ocr`), optional `--product-gallery` & `--shared-gallery`, CombMNZ-weighted RRF (`k=8`) shortlist (`52%` default) with evidence-backed per-sponsor quotas, and same-camera EXIF burst linking (`Make|Model|Serial`, `dt <= 60s`, `scene_sim >= 0.75`).
2. **Stage 2 — Selective VLM judgment (`stage2_sponsor_attribution.py`, ~4.45h/1k cold):**
   - **Pass 2A (`Qwen3.5-4B-MLX-4bit`, ~4.15 GiB RAM):** 1-ahead PIL decode prefetch, smart detail-crop gating (`ocr > product > visual_z > rescue_crop > shared_merch`), deterministic `project_mappings`/`partner_display_mappings` resolution, host/shared-prefix guard, and optional `3%` Stage 2.5 in-album exemplar rescue (`--auto-rescue-fraction 0.03`).
   - **Pass 2C Separate-Phase 9B (`--escalation-model Qwen3.5-9B-MLX-4bit`, `--escalation-budget-seconds 3300`):** unloads `4B` before loading `9B` (~7.03 GiB RAM) to run a split-budget queue: `35%` recall escalation (`1024px` + crop on burst-linked / `F >= 2` Stage 2 drops) and `65%` independent verification (`768px` on truly uncorroborated `f==0` `needs_review` rows, skipping rows with existing OCR or `vis_z >= 1.5`).
   - Pass 2B Lineup VGR (`--enable-vgr`) remains opt-in (off by default).
3. **Stage 3 — Single unified late-fusion router (`stage3_unified_router.py` + `stage3_meta_fusion.py`, ~0.12h/1k cold):**
   - **Default (`--fusion-mode meta`):** Pure-NumPy L2-regularized Logistic Regression over **11 universal event-agnostic features** (`v4_score`, `v9_agree`, `v9_uncorrob_reject`, `ocr_hit_norm`, `vis_z_pos`, `vis_margin_pos`, `prod_sim_pos`, `ex_z_pos`, `ex_margin_pos`, `rep_face_pos`, `is_prod_uncorrob`) with Conformal Risk Control thresholds (`t_auto=0.7071`, `t_review=0.20` default or `0.25` low-clutter via `--review-threshold`).
   - **Scoped rep-face matching (`--enable-rep-face-rescue`, `rep_face_rescue.py`):** InsightFace `buffalo_l` (`min_anchor_appearances=3`, auto-excluding cross-sponsor organizers appearing in `>= 1` other `auto_attributed` or `>= 2` other `needs_review` photos).
   - **Hard policy invariants enforced strictly outside the classifier:** face-only / non-visible matches, incidental/background/laptop-sticker cues, multi-brand collisions, and burst-only rows are always capped at `needs_review` (never `auto_attributed`); opt-out sponsors are filtered pre-scoring.
   - **Review stack collapsing:** groups same-folder burst / near-duplicate photos in `needs_review` (`review_stack_id`) to cut human review clicks by ~24–49%.
   - **Symlink-only export (`--export-links`):** zero permanent photo copies.

## End-to-end command

Supply [local event files](macos-setup.md#supply-the-event-data) for the gallery and context arguments. Omit `--product-gallery` if you have no product references.

```sh
.venv/bin/python scripts/sponsor_album_pipeline.py ALBUM \
  --gallery gallery.json \
  --context context.json \
  --profile Sponsors/models/album-profile.json \
  --ocr-binary scripts/ocr \
  --product-gallery product-gallery.json \
  --attribution-model ~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3 \
  --escalation-model ~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-9B-MLX-4bit/snapshots/938d8919941c6e7efd3c7150eff7fe9d12afa631 \
  --escalation-budget-seconds 3300 \
  --enable-rep-face-rescue \
  --fusion-mode meta \
  --shortlist-fraction 0.52 \
  --auto-rescue-fraction 0.03 \
  --attribution-cache Results/system1/stage2-vlm-cache \
  --export-links NEW_SYMLINK_FOLDERS_DIR \
  --output NEW_RUN_DIRECTORY
```

### Optional MiniCPM review

Only `--boundary-model` requires a local `Sponsors/minicpm-boundary-contract.json`. On a fresh checkout with full Git history, restore the pinned contract once from the repository root.

```sh
if [ ! -e Sponsors/minicpm-boundary-contract.json ]; then
  git restore --source=47a8f34e3b169917ce64d3a25caeab51de8e8b27 --worktree -- Sponsors/minicpm-boundary-contract.json
fi
```

### Backtracking flags (to test generalization on fresh data)
- `--fusion-mode rules`: disables learned meta-classifier weights and uses deterministic consensus gating.
- Omit `--enable-rep-face-rescue`: disables face clustering/matching.
- Omit `--escalation-model`: disables the 9B verifier/escalation phase (~5.3h/1k cold).
- `--review-threshold 0.25` (or `--named-only`): cuts review workload/clutter without retraining.

## Verified Leave-One-Year-Out (LOYO) scoreboard

Each year was scored strictly Leave-One-Year-Out (trained only on the other two years; all 11 feature weights were 100% sign-consistent across every fold). Cold runtime: **~6.3h / 1,000 photos** (`1.73h` Stage 1 + `3.55h` 4B + `0.90h` 9B + `0.12h` InsightFace/Stage 3).

| Event | Album N | Raw Sol named recall / right folder | Organizer-curated deliverable recall | `auto_attributed` accuracy (Sol / visually audited) | `needs_review` (photos -> burst stacks) |
|---|---:|---|---|---|---|
| **StormHacks 2024** | 361 | `51/63` (**81.0%**) / `45/63` (**71.4%**) | **85.0%** (`51/60`, excl. MLH excess) · **96.2%** (`51/53`, booth/branded) | `90.0%` / **100.0%** (`30/30`) | `54` -> **39 stacks** |
| **StormHacks 2025** | 710 | `187/217` (**86.2%**) / `169/217` (**77.9%**) | `187/217` (**86.2%**, known `85.5%`) | `93.7%` / **~98.2%** (`109/111`) | `141` -> **128 stacks** (`102` at `0.25`) |
| **StormHacks 2026** | 1,297 | `162/208` (**77.9%**) / `154/208` (**74.0%**) | **90.5%** (`171/189` audited; **~94.3%** with 1 public Octocat plushie ref) | `88.9%` (`92.6%` broad) / **99.1%** (`107/108`) | `171` -> **117 stacks** (`76` at `0.25`) |

## Known limits & future improvements
- All 3 evaluated albums (2024, 2025, 2026) are historical development datasets; verify generalization on a truly unseen hackathon album using the backtracking flags above.
- **Next high-ROI improvements:** (1) LoRA fine-tuning `Qwen3.5-4B` for more consistent structured brand recognition, and (2) adding 1 quick reference photo per unbranded giveaway/mascot (e.g., official Octocat plushie gave `13/13 = 100%` precision across 1,297 photos) to `--product-gallery`.
- Requires Apple Silicon (MPS + MLX) and the compiled Swift Apple Vision OCR binary (`scripts/ocr`).
