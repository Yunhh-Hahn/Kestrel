# Kestrel — Clean Standard Preset Specification

This document describes the cleaned default Standard (`balanced`) preset as of December 26, 2026. Overfit post-Stage-3 patches (`review_unified.py`, `review_model.json`, `review_evidence.py`, `review_neighbors`, executive heuristic) were removed. Same-camera burst recovery (`recover_bursts`) is built directly into Stage 3.

## 1. Pipeline configuration

| Component | Standard default |
|---|---|
| Visual encoder | SigLIP2 Base/16, FP16 Core ML with MPS fallback |
| OCR | Apple Vision, 2,400 px, upright-first with rotation fallback |
| Ranking | CombMNZ-weighted reciprocal rank fusion |
| Shortlist ceiling | 52% |
| Protected portion | 17% of album (`--prioritize-ready --ready-head-percent 17`) |
| Yield stopping | Per-sponsor tail deferral (`--sponsor-yield`); global `adaptive_stop` disabled when `prioritize_ready` is active |
| VLM | Qwen3.5-4B MLX 4-bit |
| LoRA | ORPO v2, strength 0.5 |
| Output | 192 tokens, evidence retained, `--enum-escape` |
| 9B escalation | Disabled |
| Exemplar rescue | 3%, maximum 8 per sponsor; bank built from anchor `evidence_crop` tiles only (legacy callers unchanged) |
| Protected head ordering | Direct-evidence photos (`OCR`, `product`, `shared`, or `visual_z >= 2.0`) run first inside protected head; tail order untouched |
| Stage 1 OCR GPU prewarm | Enabled when Core ML + attribution model/cache + RAM >= 12 GB (opt-out via `--no-ocr-prewarm`); `prewarmed: True` entries never override fast-track |
| Product-Z Review routing | Enabled in Stage 3 (`z >= 3.0`, `cos >= 0.65`, per-ref cap; opt-out via `--no-product-z-review`). Never mutates Ready or named Review |
| Multi-sponsor `also_check` | Non-destructive UI suggestion chips on named Ready/Review photos (`z >= 3.0` or VLM-secondary `z >= 2.5`, `cos >= 0.65`) |
| Speculative early `none` exit | Opt-in only via `--early-none-margin` (default off; empirical probe showed overlapping margins `pos >= +0.250` vs `neg [-3.125, +0.250]`) |
| Deferred rechecks | 1.5% (`--recheck-deferred`), 3-match fallback; web product uploads now emit `visually_verified: true` |
| InsightFace | Enabled (`--enable-rep-face-rescue`) |
| Stage 3 fusion | 12-feature pooled logistic regression (`t_auto = 0.73`, `t_review = 0.22`) |
| `Every sponsor` Ready guard | Requires Stage 1 `shared_hits` to enter Ready |
| Face anchor diversity | `min_anchor_appearances = 3`, `min_distinct_anchors = 2` (collapses `<=15 s` bursts with cosine `>=0.70` and near-duplicates `>=0.90`) |
| Burst recovery | Built into Stage 3 (`recover_bursts`), opt-out via `--no-review-bursts` |
| `Company unresolved` cap | `--max-unresolved-fraction 0.05` (minimum 15, ranked by `stage1_rank`) |
| Product contradiction OCR | Off by default, opt-in via `--product-check` |

## 2. Measured performance (4 albums, 3,267 photos)

| Album | Photos | VLM calls | Ready (prec) | Review (unres / stacks) | Right folder | Known recall | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| StormHacks 2024 (`off`) | 361 | 73 | 25 | 63 (19 / 50) | replay | replay | cached |
| StormHacks 2025 (`on`) | 710 | 243 | 95 (`94/95` = **98.95%**) | 159 (33 / 124) | `172/221` (**77.83%**) | `186/221` (**84.16%**) | cached |
| StormHacks 2026 (`on`) | 1,320 | 270 | 101 (`91/91` = **100.00%**) | 207 (65 / 141) | `161/230` (**70.00%**) | `191/230` (**83.04%**) | cached |
| Mountain Madness (`on`, audited) | 876 | 135 | 37 (`33/37` = **89.2%**) | 109 (43 / 56) | `13/19` delivered | `14/19` delivered | **28.75 min cold (`32.82 min/1,000`)** |
| **Total** | **3,267** | **721** | **258 (7.90%)** | **538 (160 / 371)** | — | — | — |

- Mountain Madness audited `rep_face_match` (RBC): **`11/12` (`91.7%`)** correct (includes walking-around RBC reps and organizer-confirmed Spendy challenge winners; 1 incidental background).
- Mountain Madness `Company unresolved`: **`43`** photos (down from `85`), preserving **`4/4`** missed positives.
- Cold benchmark (`Results/clean-preset-20261226/cold-mm/output/completion.json`, run just prior to `t_auto 0.755 -> 0.73` and `min_distinct 3 -> 2` with identical 135 VLM calls): Stage 1 Core ML + overlapped OCR `5.92 min`, Stage 2 + Stage 3 `22.59 min`, total **`28.75 min` (`32.82 min/1,000`)**.

## 3. Validation

- `scripts` tests: `334/334` passed.
- `web` tests: `65/65` passed.
- Frontend production build: passed (`npm run build`).
- Cross-event `product_z_review` (`z >= 3.0`, `cos >= 0.65`) & `also_check`: `0` false positives added on StormHacks 2025 (`0` added, `1` `also_check`), StormHacks 2026 (`0` added, `0` `also_check`), and Mountain Madness Indomie (`0` added). Held-out Steve's Poké Bar (`n = 873`): `19/71` -> `23/71` in folder (`+4` Review, `0` new FP) + `4` `also_check` suggestions (`27/71` total surfaced).
- All 4 album replays (`Results/clean-preset-20261226/replays-v2/`) completed with `0` fresh calls and `0` invalid rows.
- Mountain Madness full active-set visual audit: `Results/mountain-madness-20261226/label-audit-20261226/mm-audited-labels.json` (`209` photos: 45 Ready, 79 named Review, 85 unresolved).
