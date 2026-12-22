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
- **Takedown** uses face matching to find photos of attendees who opted out. Queue multiple people and quarantine confirmed matches with the option to undo.
- Before export, check sponsor coverage in `coverage.csv` and hold back photos with unresolved opt-out matches for privacy.
- Runs 100% locally on `127.0.0.1`. Nothing leaves your Mac.

## Performance

Across three event albums (361 to 1,297 photos), visual audits found **98–100% accuracy** in auto-sorted folders.
Kestrel achieved **85–90% recall** on deliverable sponsor shots, and grouping bursts reduced manual review.
Estimated runtime on an M2 Mac is **~2.2 h per 1,000 photos**.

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

### CLI

Use your album path, logo gallery, and event context. Pick new folders for the export and run data.

```sh
swiftc -O scripts/ocr.swift -o scripts/ocr
hf download google/siglip2-base-patch16-224 --revision 75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2
hf download mlx-community/Qwen3.5-4B-MLX-4bit --local-dir ~/Models/Qwen3.5-4B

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
