# Local sponsor auto-attribution pipeline

For current web defaults, timings and results, see the [Standard preset specification](standard-web-preset.md). The historical CLI timings below cover different configurations.

The historical configuration below used the backend CLI to connect **2 compute stages (`Retrieve -> Judge`)** followed by **1 single-pass Level-2 Late-Fusion decision layer** (`stage3_meta_fusion.py`), keeping full cold overnight runtime at **~3.3–3.65h per 1,000 photos** (~6.3h before Stage 1 FP16/single-decode + Stage 2 static system prefix-cache, dynamic `512px` cropped overview, and negative burst dedup optimizations; full fresh 361-photo 2024 validation measured 4B sustained mean `11.48s/photo = ~1.68h/1k` with `100.0%` `auto` precision, and 9B achieved `1.42–1.73x` prefix-cache speedup under its `3300s` budget cap; 2025/2026 scoreboard rows remain measured on `legacy_user`) on Apple Silicon (16 GB).

Full machine-readable metrics, LOYO/pooled weights, backtracking ladder, and disproved approaches are archived in [pipeline-report.json](pipeline-report.json).

## Architecture

1. **Stage 1 — Cheap multi-signal retrieval & evidence extraction (`stage1_signal_fusion.py`, ~1.73h/1k cold):**
   - SigLIP2 visual logo matching (Core ML with MPS fallback), Apple Vision OCR (`scripts/ocr`), optional `--product-gallery` & `--shared-gallery`, CombMNZ-weighted RRF (`k=8`) shortlist (`52%` ceiling by default, with high-confidence yield stopping) with evidence-backed per-sponsor quotas, and same-camera EXIF burst linking (`Make|Model|Serial`, `dt <= 60s`, `scene_sim >= 0.75`).
2. **Stage 2 — Selective VLM judgment (`stage2_sponsor_attribution.py`, ~4.45h/1k cold):**
   - **Pass 2A (`Qwen3.5-4B-MLX-4bit`, ~4.15 GiB RAM):** 1-ahead PIL decode prefetch, smart detail-crop gating (`ocr > product > visual_z > rescue_crop > shared_merch`), deterministic `project_mappings`/`partner_display_mappings` resolution, host/shared-prefix guard, and optional `3%` Stage 2.5 in-album exemplar rescue (`--auto-rescue-fraction 0.03`).
   - **Pass 2C Separate-Phase 9B (`--escalation-model Qwen3.5-9B-MLX-4bit`, `--escalation-budget-seconds 3300`):** unloads `4B` before loading `9B` (~7.03 GiB RAM) to run a split-budget queue: `35%` recall escalation (`1024px` + crop on burst-linked / `F >= 2` Stage 2 drops) and `65%` independent verification (`768px` on truly uncorroborated `f==0` `needs_review` rows, skipping rows with existing OCR or `vis_z >= 1.5`).
   - Pass 2B Lineup VGR (`--enable-vgr`) remains opt-in (off by default).
3. **Stage 3 — Single unified late-fusion router (`stage3_unified_router.py` + `stage3_meta_fusion.py`, ~0.12h/1k cold):**
   - **Default (`--fusion-mode meta`):** Pure-NumPy L2-regularized Logistic Regression over **12 features in the pooled v7 model** (`v4_score`, `v9_agree`, `v9_uncorrob_reject`, `ocr_hit_norm`, `vis_z_pos`, `vis_margin_pos`, `prod_sim_pos`, `ex_z_pos`, `ex_margin_pos`, `rep_face_pos`, `is_prod_uncorrob`, `v4_conf_margin`). The default thresholds are `t_auto=0.73` and `t_review=0.22`. The CLI accepts `--review-threshold` overrides.
   - **Scoped rep-face matching (`--enable-rep-face-rescue`, `rep_face_rescue.py`):** InsightFace `buffalo_l` (`min_anchor_appearances=3`, auto-excluding cross-sponsor organizers appearing in `>= 1` other `auto_attributed` or `>= 2` other `needs_review` photos).
   - **Hard policy invariants enforced strictly outside the classifier:** face-only / non-visible matches, incidental/background/laptop-sticker cues, multi-brand collisions, and burst-only rows are always capped at `needs_review` (never `auto_attributed`); opt-out sponsors are filtered pre-scoring.
   - **Review stack collapsing:** groups same-folder burst / near-duplicate photos in `needs_review` (`review_stack_id`) to cut human review clicks by ~24–49%.
   - **Symlink-only export (`--export-links`):** zero permanent photo copies.

## Historical CLI example with optional 9B escalation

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

### Shortlist and image encoder options

In a normal 4B run, `--shortlist-fraction 0.52` sets the **ceiling** for the first pass. After 30% of the album, Kestrel checks blocks of 4% (at least 12 photos). It stops after two consecutive blocks with less than 20% yield. A hit requires high confidence and either Every sponsor or a primary sponsor in the event context. This filter applies only to the stopping decision. Lower-confidence judgments still reach the existing routing and review rules. The 3% exemplar rescue budget applies separately. Cache-only and limited tests skip adaptive stopping.

| Desired run | Album CLI options |
| --- | --- |
| High-confidence yield with 52% ceiling | Default |
| Favor named Ready assignments and reduce review | `--prioritize-ready` |
| Change the portion protected from evidence filtering | `--prioritize-ready --ready-head-percent 17` |
| Recheck strong product matches among skipped photos | `--prioritize-ready --recheck-deferred --product-gallery PATH` |
| Also recheck repeat appearances on signed-consent albums | Add `--enable-rep-face-rescue` to the preceding options |
| Count hits at any confidence | `--adaptive-stop-confidence any` |
| Full 52% for a control | `--shortlist-fraction 0.52 --no-adaptive-stop` |
| Fixed 36% for comparison | `--shortlist-fraction 0.36 --no-adaptive-stop` |

With `--prioritize-ready`, the first pass protects 25% of the album in shortlist order by default, up to the requested ceiling. Set `--ready-head-percent` to a whole percentage from 0 to 100 to change that portion. The count rounds down. Beyond that it keeps explicit rescues, safety-floor rows, matched sponsor OCR or products, a top visual z-score of at least 2.5, or a ranker hint crop with a top visual z-score of at least 1.5. Newly deferred rows follow the original background rows and remain eligible for the 3% exemplar rescue. With Ready prioritization the album-wide stop is suppressed. Sponsor yield can still defer weak visual leads. The option leaves the evidence prompt, Ready thresholds and review guardrails unchanged.

With deferred rechecks enabled, a sweep from 15% through 28% in one-point steps found that 17% kept the same number of correct named Ready matches as 25% on the three development albums (234/249). One AMD photo moved to Review and one Huawei photo moved to Ready. Correct first sponsors including Review fell from 373 to 368 out of 510. Estimated minutes per 1,000 for 2025–26 fell from 58.80 to 55.28. See `ready_head_sweep_2026_12_24` in the [pipeline report](pipeline-report.json) for album differences.

On the 2025–26 development albums this reduced 4B calls from 861 to 657. Estimated time fell from 70.4 to 57.5 minutes per 1,000 photos. The individual projections were 64.7 for 2025 and 53.6 for 2026. The same 200 correct named Ready assignments survived. Including review suggestions, correct first sponsors fell from 319 to 309, known photos retained from 357 to 338 and correct shared-only routes from 16 to 15. These replays used provisional labels, excluded face matching and 9B escalation, and reused matching judgments. Use the default when later-ranked matches or shared merchandise take priority.

`--recheck-deferred` spends up to another 1.5% of the album on original shortlist photos skipped by filtering or yield stopping. It runs after the exemplar rescue and skips limited tests. It checks verified product references against at least 50 remaining deferred photos. A reference needs cosine ≥0.50 and a score at least five standard deviations above its own deferred mean. A separate product brand must map to the owner in the event context. The signals select original packets for the 4B model. They stay separate from the prompts, the standard 0.70 product threshold and Ready decisions. The final Review step can use the sponsor that triggered the check.

Only enable representative matching on albums with signed consent. With explicit `--enable-rep-face-rescue`, rechecks may also use repeat appearances across two distinct high-confidence, single-sponsor model judgments, including Review photos. The regular Stage 3 representative pass retains its three-anchor requirement for automatic discovery. Face-only matches stay in Needs Review. When rechecking with face fusion, visual merchandise examples must clear the Ready threshold without the face contribution.

With both signals on 2025–26, 20 additional calls recovered nine of the 11 correct first sponsors lost by the faster pass. Totals were 326/447 correct first sponsors, 204/217 matching named Ready assignments, 353/451 known photos retained, 232 review photos and 15/54 shared-only matches. The projected average was 58.8 minutes per 1,000, including 66.6 in 2025 and 54.6 in 2026. See `deferred_recheck_2026_12_24` in the [pipeline report](pipeline-report.json) for the controls and limits.

#### Standard web preset and Review options

The studio reads mode settings and planning rates from `scripts/presets.py`. See the [Standard specification](standard-web-preset.md) for the full flags and four-album measurements. These estimates are for planning on the test Mac.

| Mode | First pass | Planning time per 1,000 photos |
| --- | --- | ---: |
| Fast (`fast_named`) | Protect 17%, then judge strong evidence up to 35%. Skip exemplar rescue and retain up to 30 skipped photos for review. | 42 min |
| Balanced (`balanced`, default) | Protect 25%, then judge strong evidence up to 52%. Use sponsor yield, 3% exemplar rescue and 1.5% deferred rechecks. | 54 min |
| High Recall (`high_recall`) | Judge the full 52% shortlist without early stopping. | 90 min |

Balanced passes `--prioritize-ready --ready-head-percent 25 --shortlist-fraction 0.52 --sponsor-yield --recheck-deferred --max-unresolved-fraction 0`. Only genuinely uncertain model decisions enter Company unresolved. All three web modes use the pinned SigLIP2 revision, Qwen3.5-4B with the ORPO v2 adapter at 0.5, `--enum-escape` and meta fusion. None starts 9B automatically. The independent `--named-only` option skips shared merchandise without reducing compute.

Use face matching only with signed consent. Uploading a headshot enables matching until you remove all headshots. Face-only matches stay in Review. The studio snapshots headshots for the run, and the CLI verifies their hashes. Confirm each product and sponsor pairing before launch.

Stage 3 includes burst recovery by default. Use `--no-review-bursts` to disable it. Assigning a vendor to a grouped burst affects every frame in that tier, including frames outside the vendor filter. Each frame keeps its note. Ungroup to edit one photo. A frame with a package warning always stands alone.

#### Product evidence and optional package warnings

Verified product matches can suggest a Review folder at z ≥ 3.0 and cosine ≥ 0.65, subject to per-reference limits and blocked rejections. **Also check** suggestions leave folders intact, including on Every sponsor photos. Use `--no-product-z-review` to disable this routing and its suggestions.

Package contradiction OCR is off by default. Pass `--product-check` to the CLI to request it. The check looks for conflicting brand and model-number evidence. Inspect `product_warning` on flagged rows and `product_check` in the Stage 2 summary. **Check brand** asks for a separate decision without changing the destinations. Keep retains all listed sponsors.

#### Studio export and takedowns

For a managed run, wait for successful completion. Check the coverage CSV for sponsors without Ready photos. The studio always withholds applied exclusions and flagged matches from sponsor exports. It also holds pending matches by default. Resolve unreadable sessions before exporting. If a takedown or review edit changes during staging, review the new state and retry.

Quarantine moves originals. Check the verified file count first. Keep the quarantine directory, its `restore-map.json` and the local journal under `web/runs/.takedown/journals/`. Restore from the same studio, including after an interrupted move. The public map alone cannot authorize a restore.

#### How multi-sponsor photos count

For a named sponsor route, each primary sponsor gets a folder entry. The app counts one photo per distinct vendor and one photo in the album. The sum of vendor counts can exceed the number of photos. Keep preserves the primary folders. Choosing a single vendor overrides them. Secondary mentions do not receive a folder. Shared event merchandise and full sponsor grids use the single `Every sponsor` folder.

New meta-fusion manifests store `primary_scores` by sponsor. Each routing score is independent. The top score in `meta_prob` can belong to a different sponsor than the first suggestion after product verification. A z-score measures how unusual the match is for that reference. It cannot establish that a second sponsor is absent.

For multi-sponsor evaluation, count a photo as Right folder when the expected folder appears anywhere in the export. Track extra incorrect destinations separately, including photos already in the right folder. Incomplete labels alone cannot prove an extra destination wrong.

#### Sponsor suggestions for deferred rechecks

Balanced uses deferred rechecks. A product or two supporting sponsor photos can still trigger a model call. After ordinary routing, a photo with a valid unnamed `none` can enter sponsor Review only if a single eligible signal has **at least three supporting matches**.

* A product match requires three local crops, each at cosine ≥0.50 to the exact verified reference that triggered the recheck. The whole image and crops matched to other references do not count.
* A repeat appearance requires three distinct photos in the corresponding sponsor face cluster. The album must have signed consent for face matching.

Evidence from separate signals cannot be pooled. If two sponsors independently qualify, both receive the photo with one Review decision. If neither qualifies, the model rejection stands. These low-confidence suggestions cannot produce Ready assignments. Hosts, organizers, opt-outs and `Every sponsor` are ineligible. The fallback skips invalid answers, guardrail rejections and decisions from later verifiers. Ordinary unjudged Review slots can still be unresolved.

Inspect `deferred_recheck.restored_to_review` and `deferred_recheck.fallback_seconds` in the Stage 2 summary. Restored rows keep the original `review_reason`. The `review_evidence` object contains `reason = recheck_fallback`, the previous model explanation and any qualifying `product.matching_crops` or `repeat.supporting_photos`.

The album CLI and the app use the batch-one Core ML SigLIP2 export by default. On macOS 15 or later, install the pinned requirements and make sure the pinned Hugging Face snapshot is available locally. Export once if the default package is absent.

```sh
.venv/bin/python scripts/siglip_coreml.py Results/models/siglip2-b1.mlpackage
```

Keep the adjacent `.mlpackage.json` manifest. Use `--siglip-coreml PATH` to select another export or `--siglip-mps` to force MPS. Kestrel verifies the export files, requests CPU and Neural Engine execution, and uses the same encoder for album, logo, product and shared-reference features. A missing default package falls back to MPS with a warning. Model load or prediction failures retry the entire image pass on MPS. Changed export files, missing manifests and invalid explicit paths fail the integrity checks. Separate cache keys keep backend features apart.

The 2025–26 development replays processed 52.0% and 37.9% of the albums before rescue. Projected processing time averaged 70.4 minutes per 1,000 photos, 13.8% below full 52% on Core ML. The first sponsor matched 319 of 447 labeled in-context photos (71.4%), including review suggestions. That preserved 319 of 322 matches from full 52% (99.1%). These estimates used cached judgments and excluded face matching and 9B escalation. See `coreml_high_yield_default_2026_12_24` in the [pipeline report](pipeline-report.json).

Small numerical changes can change crops, rankings, final assignments and the yield stopping point. Review the event comparison before switching an established workflow. The exporter uses a compatibility workaround scoped to conversion with Core ML Tools 9.0 and NumPy 2.4 or later. The tested Torch 2.14.1 version is newer than the converter's tested range.

Use `completion.json` for measured `minutes_per_1000` and `image_backend`. Check cache counts, the Stage 2 summary and `evidence-timing.json` before comparing runs. The older standalone Stage 2 estimate assumes a fixed Stage 1 cost.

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
- Omit `--escalation-model` to disable the optional 9B verifier in the historical command. All three studio modes already omit it.
- `--review-threshold 0.25` (or `--named-only`): cuts review workload/clutter without retraining.

## Historical Leave-One-Year-Out (LOYO) scoreboard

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
