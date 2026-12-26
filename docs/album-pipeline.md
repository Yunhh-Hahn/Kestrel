# Local sponsor auto-attribution pipeline

For current web defaults, timings and results, see the [Standard preset specification](standard-web-preset.md). The historical CLI timings below cover different configurations.

The backend CLI connects **2 compute stages (`Retrieve -> Judge`)** followed by **1 single-pass Level-2 Late-Fusion decision layer** (`stage3_meta_fusion.py`), keeping full cold overnight runtime at **~3.3–3.65h per 1,000 photos** (~6.3h before Stage 1 FP16/single-decode + Stage 2 static system prefix-cache, dynamic `512px` cropped overview, and negative burst dedup optimizations; full fresh 361-photo 2024 validation measured 4B sustained mean `11.48s/photo = ~1.68h/1k` with `100.0%` `auto` precision, and 9B achieved `1.42–1.73x` prefix-cache speedup under its `3300s` budget cap; 2025/2026 scoreboard rows remain measured on `legacy_user`) on Apple Silicon (16 GB).

Full machine-readable metrics, LOYO/pooled weights, backtracking ladder, and disproved approaches are archived in [pipeline-report.json](pipeline-report.json).

## Architecture

1. **Stage 1 — Cheap multi-signal retrieval & evidence extraction (`stage1_signal_fusion.py`, ~1.73h/1k cold):**
   - SigLIP2 visual logo matching (Core ML with MPS fallback), Apple Vision OCR (`scripts/ocr`), optional `--product-gallery` & `--shared-gallery`, CombMNZ-weighted RRF (`k=8`) shortlist (`52%` ceiling by default, with high-confidence yield stopping) with evidence-backed per-sponsor quotas, and same-camera EXIF burst linking (`Make|Model|Serial`, `dt <= 60s`, `scene_sim >= 0.75`).
2. **Stage 2 — Selective VLM judgment (`stage2_sponsor_attribution.py`, ~4.45h/1k cold):**
   - **Pass 2A (`Qwen3.5-4B-MLX-4bit`, ~4.15 GiB RAM):** 1-ahead PIL decode prefetch, smart detail-crop gating (`ocr > product > visual_z > rescue_crop > shared_merch`), deterministic `project_mappings`/`partner_display_mappings` resolution, host/shared-prefix guard, and optional `3%` Stage 2.5 in-album exemplar rescue (`--auto-rescue-fraction 0.03`).
   - **Pass 2C Separate-Phase 9B (`--escalation-model Qwen3.5-9B-MLX-4bit`, `--escalation-budget-seconds 3300`):** unloads `4B` before loading `9B` (~7.03 GiB RAM) to run a split-budget queue: `35%` recall escalation (`1024px` + crop on burst-linked / `F >= 2` Stage 2 drops) and `65%` independent verification (`768px` on truly uncorroborated `f==0` `needs_review` rows, skipping rows with existing OCR or `vis_z >= 1.5`).
   - Pass 2B Lineup VGR (`--enable-vgr`) remains opt-in (off by default).
3. **Stage 3 — Single unified late-fusion router (`stage3_unified_router.py` + `stage3_meta_fusion.py`, ~0.12h/1k cold):**
   - **Default (`--fusion-mode meta`):** Pure-NumPy L2-regularized Logistic Regression over **12 features in the pooled v7 model** (`v4_score`, `v9_agree`, `v9_uncorrob_reject`, `ocr_hit_norm`, `vis_z_pos`, `vis_margin_pos`, `prod_sim_pos`, `ex_z_pos`, `ex_margin_pos`, `rep_face_pos`, `is_prod_uncorrob`, `v4_conf_margin`). The default thresholds are `t_auto=0.6542` and `t_review=0.22`. The CLI accepts `--review-threshold` overrides.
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

With `--prioritize-ready`, the first pass protects 25% of the album in shortlist order by default, up to the requested ceiling. Set `--ready-head-percent` to a whole percentage from 0 to 100 to change that portion. The count rounds down. Beyond that it keeps explicit rescues, safety-floor rows, matched sponsor OCR or products, a top visual z-score of at least 2.5, or a ranker hint crop with a top visual z-score of at least 1.5. Newly deferred rows follow the original background rows and remain eligible for the 3% exemplar rescue. High-confidence stopping still applies to the retained sequence. The option leaves the evidence prompt, Ready thresholds and review guardrails unchanged.

With deferred rechecks enabled, a sweep from 15% through 28% in one-point steps found that 17% kept the same number of correct named Ready matches as 25% on the three development albums (234/249). One AMD photo moved to Review and one Huawei photo moved to Ready. Correct first sponsors including Review fell from 373 to 368 out of 510. Estimated minutes per 1,000 for 2025–26 fell from 58.80 to 55.28. See `ready_head_sweep_2026_12_24` in the [pipeline report](pipeline-report.json) for album differences.

On the 2025–26 development albums this reduced 4B calls from 861 to 657. Estimated time fell from 70.4 to 57.5 minutes per 1,000 photos. The individual projections were 64.7 for 2025 and 53.6 for 2026. The same 200 correct named Ready assignments survived. Including review suggestions, correct first sponsors fell from 319 to 309, known photos retained from 357 to 338 and correct shared-only routes from 16 to 15. These replays used provisional labels, excluded face matching and 9B escalation, and reused matching judgments. Use the default when later-ranked matches or shared merchandise take priority.

`--recheck-deferred` spends up to another 1.5% of the album on original shortlist photos skipped by filtering or yield stopping. It runs after the exemplar rescue and skips limited tests. It checks verified product references against at least 50 remaining deferred photos. A reference needs cosine ≥0.50 and a score at least five standard deviations above its own deferred mean. A separate product brand must map to the owner in the event context. The signals select original packets for the 4B model. They stay separate from the prompts, the standard 0.70 product threshold and Ready decisions. The final Review step can use the sponsor that triggered the check.

Only enable representative matching on albums with signed consent. With explicit `--enable-rep-face-rescue`, rechecks may also use repeat appearances across two distinct high-confidence, single-sponsor model judgments, including Review photos. The regular Stage 3 representative pass retains its three-anchor requirement for automatic discovery. Face-only matches stay in Needs Review. When rechecking with face fusion, visual merchandise examples must clear the Ready threshold without the face contribution.

With both signals on 2025–26, 20 additional calls recovered nine of the 11 correct first sponsors lost by the faster pass. Totals were 326/447 correct first sponsors, 204/217 matching named Ready assignments, 353/451 known photos retained, 232 review photos and 15/54 shared-only matches. The projected average was 58.8 minutes per 1,000, including 66.6 in 2025 and 54.6 in 2026. See `deferred_recheck_2026_12_24` in the [pipeline report](pipeline-report.json) for the controls and limits.

#### Standard web preset and Review options

See the [full Standard specification and four-album replay](standard-web-preset.md).

The default Standard web preset (`balanced`) adds `--prioritize-ready --ready-head-percent 17 --sponsor-yield --recheck-deferred --review-neighbors --review-bursts --review-unified` to the album CLI. The protected 17% sits inside the 52% first-pass ceiling. Global high-confidence yield and 3% exemplar rescue remain enabled. The face matching control still governs repeat appearance checks. The Standard estimate of one hour per 1,000 is a planning figure. The 17% cold controls took 56.2 and 46.2 minutes per 1,000 on StormHacks 2025 and 2026 and averaged 34.4 on Mountain Madness. The extra Review and package checks were timed separately on saved results.

The CLI still takes these switches individually. Thorough and Sponsors only retain their own shortlist and routing settings.

* `--prioritize-ready --sponsor-yield` tracks the latest six judgments for each leading visual sponsor with a z-score of at least 1.5. Fewer than two high-confidence hits for that sponsor defer further weak visual leads. The protected head, burst anchors, safety floor, OCR, products and shared evidence bypass that filter. The normal album-wide yield check still runs. Exemplar rechecks have a cap of eight per sponsor. Shared and excess exemplars can enter unresolved Review.
* `--extra-review-fraction 0.035` adds up to 3.5% of the album, rounded to the nearest whole photo, to unresolved Review in shortlist order. Only previously unjudged and still filtered photos qualify. This option alone makes no additional model calls.
* Add `--reference-recovery` to check verified products or agreement between the top visual sponsor and the nearest eligible Ready photo. The model sees the original packet. A single matching high-confidence sponsor that passes guardrails can receive a named Review slot. The check uses up to 1% of the album rounded up, capped at 15 calls and the requested slot count. Used alone it adds only confirmed names. Neither Review option changes Ready decisions.
* `--review-evidence` runs after normal routing on full albums. A verified product match can put the second of two model-named sponsors first in Needs Review. An unassigned Review photo can receive a low-confidence suggestion from three distinct Ready photos with the same sponsor, two direct OCR or product matches and a shared color inside the target photo. A single-name model decision within 0.05 of the Ready cutoff can move to Review when it lacks a crop, direct match, strong visual score or face support.
* `--review-neighbors` includes `--review-evidence`. It can also send filtered photos or model rejections to named Needs Review when the leading visual sponsor agrees with three distinct high-confidence model judgments. At least one must be Ready. The strongest matching sponsor must beat the closest alternative by 0.10. This adds at most 1% of the album rounded up, capped at 15 photos. The new suggestions cannot support further matches. Neither switch creates Ready assignments or calls the model. Inspect `review_evidence` on changed rows for the previous decision or supporting photos, and in the summary for counts and timing.
* `--review-bursts` runs on complete albums in Standard. It uses the existing whole-image embeddings and EXIF timestamps. The nearest eligible sponsor needs a 0.05 lead over other sponsors. The same sponsor must have a shot within 45 seconds on the same camera at cosine similarity ≥0.80. A model miss requires two supporting photos. Unjudged photos need one. Anchors must come from high-confidence single-sponsor model calls or direct fast-track evidence. Each anchor supports at most one suggestion. Only rejected and unresolved photos can move into named Review. The check skips guarded rows and the buffered deferred rechecks. It never changes Ready. See `summary.json` under `review_bursts` for elapsed seconds, added photos and named existing slots.
* `--review-unified` runs after burst recovery in Standard. It names unresolved Review photos first and uses remaining slots for previously filtered photos. Both must be unjudged. The cap is 1% of the album rounded down. The scorer ranks eligible sponsors using OCR, logos, text queries, verified products, related shots and matching capture times. It reuses existing InsightFace embeddings only when enabled and available for the whole album. A separate fit handles runs without those embeddings. The check requires at least two eligible sponsors, a nonnegative score and a lead of 0.5 over the runner-up. Scores are uncalibrated. Shared hits, conflicting direct evidence, prior assignments, guardrails, recheck exclusions and later verifier decisions take precedence. All suggestions stay in low-confidence Review. See `review_unified` in the summary for counts, variant and time. No model calls are added.
* Standard also passes `--review-unified-checks detail-context-guarded` by default with representative matching. It checks the capped winners after selection. A failed suggestion leaves its original row untouched and the slot stays empty. Sponsors with verified reference products need a direct cue from exact OCR, a leading logo (z ≥ 3) with a matching visual query (z ≥ 2), or a verified product. A reference qualifies at cosine ≥ 0.70, or ≥ 0.50 with z ≥ 5 and three matching local crops. All three conditions must come from the same reference. This check is separate from the earlier package conflict warnings.
* The detail and context check accepts an exact non-generic text hit of at least three characters, a qualifying product reference or a repeat representative. Otherwise the sponsor must lead the detail query at z ≥ 2, with support from the full frame at z ≥ 2 or a same-camera anchor within 45 seconds at cosine ≥ 0.80. Repeat faces use the existing InsightFace thresholds (0.45 match, 0.08 lead and at least two anchors). They require no extra scene match and cannot bypass the product check. Use face matching only for albums with signed consent.
* For Unified Review names that depend on a face, disregard that representative if at least five other distinct unjudged, unblocked, non-anchor Stage 1 filtered photos match at cosine ≥ 0.40 and all comparable same-camera sponsor anchor spans are under ten minutes. Require at least one comparable pair. Keep the name if another representative qualifies. This check runs after the cap and leaves Stage 3 unchanged.
* When representative matching is switched off and there are no headshot references, Standard passes `--review-unified-checks product` to keep only the product safeguard on the original no-face scorer. Headshots still opt into matching. The CLI retains its prior behavior if the checks option is omitted. The summary records the selected checks, the number of names withheld and the face variant actually used.

The weights in `scripts/review_model.json` are frozen L2 logistic fits over 26 signals with faces or 23 without. Training used four albums, equal weight per album and balanced class weights after downweighting unlabelled examples. Sponsor and event names are absent from the fitted features. Text vectors are indexed by the exact query text because the encoder sorts and deduplicates texts. The runtime needs only NumPy and the existing pipeline evidence. Keep held-out album results separate from a replay of the final fit on its training albums.

On Mountain Madness, 15 of 19 delivered photos reached the expected folder on the original 17% run. Fourteen listed that folder first. The follow-up replay reached 17, including one on privacy hold. Both runs put one photo in the expected folder and an incorrect extra folder. The new checks were developed after examining errors. Test on a new event before using these results to set defaults. The [pipeline report](pipeline-report.json) records the cold runs and separate replay.

#### Default product warnings

New full runs in each web preset and both CLIs check package claims after routing. The check rereads selected originals when a second sponsor lacks support or a package claim has a possible model number. It looks for an unfamiliar brand near a model number in overlapping OCR tiles. A matching number from another photo gives a weaker warning. Neither warning changes tiers, folder order or export destinations. Review shows each flagged frame separately with a **Check brand** badge. Open the photo or Info for the evidence. Keep retains every listed sponsor. Select a single vendor to narrow the assignment.

Inspect `product_warning` on flagged rows and `product_check` in the Stage 2 summary for timing, counts or OCR unavailability. Use `--no-product-check` to skip it. Cache-only and limited Stage 2 runs skip it automatically. For a read-only audit of an existing run, use `python scripts/product_contradictions.py --manifest PATH/attribution-manifest.json --config PATH/config.json --output NEW_DIRECTORY` with the matching Stage 2 files and compiled Apple Vision OCR helper. The diagnostic writes `audit.json` and, when selected photos exist, local OCR readings. It leaves the source manifest unchanged.

#### How multi-sponsor photos count

For a named sponsor route, each primary sponsor gets a folder entry. The app counts one photo per distinct vendor and one photo in the album. The sum of vendor counts can exceed the number of photos. Keep preserves the primary folders. Choosing a single vendor overrides them. Secondary mentions do not receive a folder. Shared event merchandise and full sponsor grids use the single `Every sponsor` folder.

New meta-fusion manifests store `primary_scores` by sponsor. Each routing score is independent. The top score in `meta_prob` can belong to a different sponsor than the first suggestion after product verification. The `--review-evidence` step uses a minimum cosine of 0.50 and a z-score of at least 5.0 relative to the album for that reference. It can reorder two existing primary names. Both remain in Review. A z-score measures how unusual the match is for that reference. It cannot establish that a second sponsor is absent.

For multi-sponsor evaluation, count a photo as Right folder when the expected folder appears anywhere in the export. Track extra incorrect destinations separately, including photos already in the right folder. Incomplete labels alone cannot prove an extra destination wrong.

#### Sponsor suggestions for deferred rechecks

Standard keeps the original recheck selection and budget. A product or two supporting sponsor photos can still trigger a model call. After ordinary routing and neighbor recovery, a buffered photo with a valid unnamed `none` can enter sponsor Review only if a single eligible signal has **at least three supporting matches**.

* A product match requires three local crops, each at cosine ≥0.50 to the exact verified reference that triggered the recheck. The whole image and crops matched to other references do not count.
* A repeat appearance requires three distinct photos in the corresponding sponsor face cluster. The album must have signed consent for face matching.

Evidence from separate signals cannot be pooled. If two sponsors independently qualify, both receive the photo with one Review decision. If neither qualifies, the model rejection stands. These low-confidence suggestions cannot produce Ready assignments. Hosts, organizers, opt-outs and `Every sponsor` are ineligible. The fallback skips unbuffered photos, invalid answers, guardrail rejections and decisions from later verifiers. Ordinary unjudged Review slots can still be unresolved.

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
