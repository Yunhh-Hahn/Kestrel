# Kestrel — Clean Standard Preset Specification

This document describes the cleaned 3-mode preset contract (**Fast**, **Balanced**, **High Recall**) as of December 27, 2026. Overfit post-Stage-3 patches, broken `prewarm_ocr_vlm_cache`, dead `_order_protected_head_evidence_first`, and speculative `--early-none-margin` were removed.

## 1. Three-mode preset contract

Shared by all 3 modes: Qwen3.5-4B MLX 4-bit, ORPO v2 LoRA (`0.5`), `--enum-escape`, `--fusion-mode meta` (`t_auto = 0.73`, `t_review = 0.22`), `product_z_review` (`z >= 3.0`, `cos >= 0.65`, honoring `blocked` rejections), non-destructive `also_check` chips (including on `Every sponsor` rows), burst recovery (`recover_bursts`), and the face-matching toggle. **"Skip shared event merch (`--named-only`)"** is an independent checkbox because it saves zero compute.

| Mode | CLI ID | Exact mode flags | Planning rate (`h/1k`) | Behavior |
|---|---|---|---:|---|
| **Fast** | `fast_named` | `--prioritize-ready --ready-head-percent 17 --shortlist-fraction 0.35 --sponsor-yield --auto-rescue-fraction 0 --max-unresolved-fraction 0.03` | **0.7** (~42 min/1k) | Judges top 17%, then strong evidence to 35%; keeps up to `min(30, max(15, 3%))` skipped photos for skimming. |
| **Balanced (default)** | `balanced` | `--prioritize-ready --ready-head-percent 25 --shortlist-fraction 0.52 --sponsor-yield --recheck-deferred --max-unresolved-fraction 0` | **0.9** (~54 min/1k) | Judges top 25%, then strong evidence to 52%; `Company unresolved` holds only genuine `vlm_uncertain` photos (`0–3`/album). |
| **High Recall (overnight)** | `high_recall` | `--shortlist-fraction 0.52 --no-adaptive-stop --max-unresolved-fraction 0` | **1.5** (~90 min/1k) | Judges the full 52% shortlist with no early stopping and no automatic 9B escalation. |

## 2. Core pipeline configuration

| Component | Default |
|---|---|
| Visual encoder | SigLIP2 Base/16, FP16 Core ML with MPS fallback |
| OCR | Apple Vision, 2,400 px, upright-first with rotation fallback |
| Ranking | CombMNZ-weighted reciprocal rank fusion; queue expands if protected photos exceed requested fraction |
| VLM | Qwen3.5-4B MLX 4-bit, ORPO v2 (`0.5`), 192 tokens, `--enum-escape` |
| Exemplar rescue | 3%, max 8 per sponsor; bank built from anchor `evidence_crop` tiles; `shared_reserve_fraction = 0` when `sponsor_yield` is active |
| Deferred rechecks | 1.5% (`--recheck-deferred`), 3-match fallback (decoupled from `review_buffer`) |
| InsightFace | Enabled (`--enable-rep-face-rescue`); cannot override a confirmed `Every sponsor` grid |
| Stage 3 fusion | 12-feature pooled logistic regression (`t_auto = 0.73`, `t_review = 0.22`); secondary-only marks excluded from primary folder (except `route == 'uncertain'`); 3+ equal primaries preserved |
| `Every sponsor` Ready guard | Requires Stage 1 `shared_hits` to enter Ready |
| Face anchor diversity | `min_anchor_appearances = 3`, `min_distinct_anchors = 2` (collapses `<=15 s` bursts with cosine `>=0.70` and near-duplicates `>=0.90`) |
| Product-Z Review routing | Enabled (`z >= 3.0`, `cos >= 0.65`, per-ref cap, honors `blocked` rejections) |
| Multi-sponsor `also_check` | Non-destructive UI chips on named and `Every sponsor` rows |
| Burst recovery | Built into Stage 3 (`recover_bursts`), opt-out via `--no-review-bursts` |
| Burst folder assignment | UI assigns a chosen folder across the entire grouped burst |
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
