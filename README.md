# Kestrel

Turn thousands of event photos into sponsor-ready folders. Review uncertain matches and handle attendee opt-outs, entirely on your Mac.

![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-48484A?style=flat-square)
![100% Local](https://img.shields.io/badge/100%25%20Local-396859?style=flat-square)

![Kestrel Setup with album selection, sponsor references, and local models](docs/assets/kestrel-setup.png)
![Kestrel Takedown with a multi-person queue and face matches](docs/assets/kestrel-takedown.png)

## Workflow

Import -> Match sponsors -> Review -> Apply opt-outs -> Export

Sample output

```text
sorted/
├── Acme/
│   └── IMG_1042.jpg
├── Northstar/
│   └── IMG_2180.jpg
├── Every sponsor/
│   └── IMG_3124.jpg
└── coverage.csv
```

## What it does

- Sorts albums into sponsor and vendor folders. Choose **Symlink** to keep originals untouched without duplicating photos.
- Uses Qwen3.5-4B, SigLIP2, and Apple Vision OCR to spot logos, branded food and merch, stage shots, and workshop photos.
- Groups bursts in the review studio. Zoom and pan in the lightbox, then press `K` to keep, `R` to reject, or `Esc` to go back.
- With optional CLI package OCR (`--product-check`), shows **Check brand** when a package may belong to another brand. Open the photo for the evidence. The warning leaves sponsor folders intact.
- **Takedown** uses face matching to find photos of attendees who opted out. Queue multiple people and quarantine confirmed matches with the option to undo.
- Check sponsor coverage in `coverage.csv`. Sponsor exports always exclude flagged photos and applied takedowns. Pending opt-out matches are held by default.
- Runs 100% locally on `127.0.0.1`. Nothing leaves your Mac.

## Performance

Two web presets share Qwen3.5-4B (MLX 4-bit) with the ORPO v2 adapter (`0.5`), SigLIP2 Base/16 (FP16 Core ML on Apple Neural Engine with MPS fallback), Apple Vision OCR (`2,400 px`), 12-feature meta-fusion (`t_auto = 0.73`, `t_review = 0.22`), product-Z review routing (`z >= 3.0`, `cos >= 0.65`), burst grouping, and optional InsightFace (`buffalo_l`) representative matching with consent.

- **Balanced (default, CLI: `balanced`):** Protects the top 25% of the ranked album, then judges strong sponsor evidence up to 52%, with sponsor yield, 3% exemplar rescue, and 1.5% deferred rechecks. Planning rate: **54 min / 1,000 photos**.
- **Thorough (CLI: `high_recall`):** Judges the full 52% shortlist without early stopping. Planning rate: **90 min / 1,000 photos**.

See the [preset specification and measurements](docs/standard-web-preset.md) and [review and export notes](docs/album-pipeline.md#standard-web-preset-and-review-options).

True-cold benchmark across four event albums (`3,267` photos total) on an Apple M2 Mac (16 GB RAM, empty caches, `0` cache hits, `0` invalid rows, every album under 1 hour):

| Album | Photos | Cold runtime (min/1k) | Auto-sorted precision | Review stacks | Right folder / Known recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Event A (4-sponsor subset) | 361 | 11.0 min (30.4) | 90.5% (19/21) | 36 | 63.2% / 64.7% |
| Event B | 710 | 43.6 min (61.4) | 98.9% (94/95) | 126 | 77.4% / 83.7% |
| Event C | 1,320 | 56.7 min (42.9) | 96.6% primary (86/89)* | 144 | 69.1% / 80.9% |
| Event D (audited active set) | 876 | 29.6 min (33.8) | 89.2% (33/37) | 58 | audited active set |
| **Total** | **3,267** | **140.8 min (43.1)** | **249 Ready (7.6%)** | **364 stacks** | — |

\*Event C reached 100.0% (89/89) including secondary marks; 7 Ready photos were uninspected.

## Requirements

- macOS on Apple Silicon (M1 or newer)
- **8 GB RAM minimum** (16 GB recommended for large albums)
- ~5 GB of disk space for local models, downloaded once from the **Setup** tab
- Python 3.12 and Xcode Command Line Tools (`xcode-select --install`), plus Node.js 20+ for the Web UI

## Quickstart

Run once from the project root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r <(grep -v '^facenet-pytorch' requirements.txt)
```

### Web UI

```sh
brew install cairo
python -m pip install cairosvg
(cd web/app && npm ci && npm run build)
python -m web.server
```

Open [Kestrel](http://127.0.0.1:8765), download the models in **Setup**, then choose your album and add sponsor logos.

#### Vendor images

In **Vendors → Upload logos**, choose or drop files or folders. Kestrel reads images in all subfolders and ignores file and folder names when assigning vendors. Local OCR joins one to three clear lines with spaces. Kestrel assigns the logo only when the combined text exactly matches a single vendor’s name or short name. This also works if you paste the list or import notes after the logos. Each unmatched logo gets its own editable row. Enter a vendor name and press Tab to name the next row, or use the dropdown to assign an existing vendor.

Use multiple logo variants for each vendor when available. Select files with **+**, use the folder button, or drop a folder directly on the vendor’s row to add all its logos together. Click any thumbnail to zoom, change its type or move it to another vendor. You can also drag a thumbnail to another vendor or drop it in a different reference section to change its type.

Expand **References** on a row to add **Products & prizes**, **Booths** or **Headshots**. Each section accepts files and folders. Enter specific item names, such as “cup noodles”, under **Products & prizes**. Face-only matches stay in *To review*.

Matching vendor names share a single entry for the run, ignoring capitalization and surrounding spaces. **Merge rows** combines manual duplicates in Setup. Kestrel keeps their aliases, products and distinct images. If any matching row has **Folder** unchecked, that vendor gets no export folder.

### CLI

Use your album path, logo gallery, and event context. Pick new folders for the export and run data.

```sh
swiftc -O scripts/ocr.swift -o scripts/ocr
hf download google/siglip2-base-patch16-224 --revision 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2
hf download mlx-community/Qwen3.5-4B-MLX-4bit --local-dir ~/Models/Qwen3.5-4B
# Recommended on macOS 15+ (~1.8x faster Stage 1, falls back to MPS if skipped):
python scripts/siglip_coreml.py Results/models/siglip2-b1.mlpackage

python scripts/sponsor_album_pipeline.py ~/Pictures/Event \
  --gallery gallery.json \
  --context context.json \
  --profile Sponsors/models/album-profile.json \
  --ocr-binary scripts/ocr \
  --attribution-model ~/Models/Qwen3.5-4B \
  --export-links ./sorted \
  --output ./run
```

## Models & licenses

Kestrel itself is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).

- **Qwen3.5-4B** (`mlx-community/Qwen3.5-4B-MLX-4bit`, Apache-2.0) + Kestrel fine-tune adapter (auto-downloaded from Release `v1.0` in **Setup**)
- **SigLIP2** (`google/siglip2-base-patch16-224`, Apache-2.0)
- **InsightFace** (`buffalo_l` — code is MIT; pretrained model weights are for non-commercial / research use only)
- **Apple Vision** (built-in macOS OCR)
