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

## 2. Measured true-cold performance (4 albums, 3,267 photos)

Measured sequentially on December 26–27, 2026 (`Results/cold-final-20261226/`, commit `38e1237`) with fresh empty embedding, OCR, and VLM caches (`0` cache hits, `0` invalid rows, every album under 1 hour). Run occurred before fixing the `infer_model_revision` `NameError` in `prewarm_ocr_vlm_cache`, so Stage 1 OCR GPU prewarm logged `prewarmed: 0`.

| Album | Photos | VLM calls | Stage 1 | Stage 2 + 3 | Cold wall (`min/1,000`) | Ready (prec) | Review (unres / stacks) | Right folder | Known recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| StormHacks 2024 (4-sponsor subset) | 361 | 62 | 2.26 min | 8.56 min | **10.97 min** (`30.38`) | 21 (`19/21` = **90.5%**) | 50 (`18` / `36`) | `24/38` in-ctx (**63.2%**) | `44/68` (**64.7%**) |
| StormHacks 2025 | 710 | 236 | 4.97 min | 38.29 min | **43.57 min** (`61.36`) | 95 (`94/95` = **98.9%**) | 156 (`32` / `126`) | `168/217` (**77.4%**) | `185/221` (**83.7%**) |
| StormHacks 2026 | 1,320 | 283 | 11.56 min | 44.59 min | **56.65 min** (`42.92`) | 96 (`89/89` = **100.0%** broad; `7` uninspected) | 203 (`66` / `144`) | `159/230` (**69.1%**) | `186/230` (**80.9%**) |
| Mountain Madness (audited) | 876 | 142 | 6.72 min | 22.58 min | **29.57 min** (`33.75`) | 37 (`33/37` = **89.2%**) | 113 (`44` / `58`) | `11/12` RBC face (**91.7%**) | audited active set |
| **Total** | **3,267** | **723** | **25.51 min** | **114.02 min** | **140.75 min** (`43.08`) | **249 (7.62%)** | **522 (`160` / `364`)** | — | — |

- StormHacks 2026 primary-only Ready precision: `86/89` (**96.6%**; `89/89` = **100.0%** including Sol secondary/broad, `7` uninspected). Huawei folder precision improved from `32/48` (`66.7%`) to `30/35` (`85.7%`).
- `product_z_review` (`z >= 3.0`, `cos >= 0.65`) added `0` false positives across all 4 albums (`2025`: `0` added, `1` `also_check`; `2026`: `0` added, `0` `also_check`; `MM`: `0` added, `0` `also_check`).
- `rep_face_rescue` rescued counts: `2024`: `20`, `2025`: `9`, `2026`: `10`, `MM`: `12` (`11/12` = **91.7%** audited).

## 3. Validation

- `scripts` tests: `334/334` passed.
- `web` tests: `65/65` passed.
- Frontend production build: passed (`npm run build`).
- Cross-event `product_z_review` (`z >= 3.0`, `cos >= 0.65`) & `also_check`: `0` false positives added on StormHacks 2025 (`0` added, `1` `also_check`), StormHacks 2026 (`0` added, `0` `also_check`), and Mountain Madness Indomie (`0` added). Held-out Steve's Poké Bar (`n = 873`): `19/71` -> `23/71` in folder (`+4` Review, `0` new FP) + `4` `also_check` suggestions (`27/71` total surfaced).
- All 4 album replays (`Results/clean-preset-20261226/replays-v2/`) completed with `0` fresh calls and `0` invalid rows.
- Mountain Madness full active-set visual audit: `Results/mountain-madness-20261226/label-audit-20261226/mm-audited-labels.json` (`209` photos: 45 Ready, 79 named Review, 85 unresolved).
