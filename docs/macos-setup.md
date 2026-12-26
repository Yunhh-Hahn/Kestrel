# Set up the local sorter on macOS

The experiments used Python 3.12 on an M2 Air with 16 GB RAM.
Use these steps for a fresh project directory. Keep a working environment unchanged.

## Prepare the tools

Install Python 3.12 and make `python3.12` available in the terminal.
Apple Vision OCR needs the Swift compiler and macOS SDK from Apple’s Command Line Tools.
If those tools are missing, start Apple’s installer:

```sh
xcode-select --install
```

See [Apple’s installation instructions](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools).
From the project directory, create the Python environment and install the pinned dependencies:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
swiftc scripts/ocr.swift -o scripts/ocr
```

The normal sorter runs locally and needs no GPT or Claude subscription.

## Supply the event data

For each event, supply a local `context.json` with the sponsors and ownership mappings,
plus a `gallery.json` and the reference images it lists. When moving between machines,
copy the whole event directory so paths relative to the gallery still resolve.

Git tracks only the reusable profile and ranking models under `Sponsors/models/`.
Keep event directories elsewhere under `Sponsors/` so Git ignores them.

The CLI reads model weights from the local Hugging Face cache.
`Sponsors/models/album-profile.json` pins the SigLIP2 model and revision.
The [album pipeline](album-pipeline.md) lists the VLM revisions.

On macOS 15 or later, prepare the default Core ML vision model once after caching that SigLIP2 revision.

```sh
.venv/bin/python scripts/siglip_coreml.py Results/models/siglip2-b1.mlpackage
```

Keep the package and its adjacent JSON manifest together. The app and album CLI detect them automatically. If the default package is absent the sorter uses MPS.

## Verification scope

The setup audit checked these instructions and official package records.
It does not prove installation on a clean Mac.
The tested environment, model revisions and pipeline checks remain in the experiment records.
