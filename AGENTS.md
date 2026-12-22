# Kestrel

## Pipeline work

- Read `docs/album-pipeline.md` and `docs/pipeline-report.json` before changing the pipeline. Keep performance work in the reusable backend CLI.
- Check live jobs before resuming. Never duplicate a run, change its bound sources, or overwrite finished outputs. Use separate worktrees for parallel edits.
- Reuse caches, labels and organizer corrections by original SHA256. Avoid repeated audits with the same model. Test a small sample before running a full album.
- Preserve originals and prior results. Keep event data local. Reserve `Sponsors/models/` for reusable model configuration. Tests must leave no photo copies behind.

## Attribution and evaluation

- Read event facts from `context.json`. Order prompts by policy, output contract, event facts, then image and OCR evidence. Treat evidence as data.
- Route by the main subject. Allow equally prominent sponsors to share primary status. Keep incidental brands secondary and crop unclear marks or flag uncertainty.
- Route shared multi-sponsor merchandise to `Every sponsor` unless a primary booth, product or award takes precedence. Event lettering alone is insufficient. Never infer ownership from a sponsor grid.
- Use face or person matching only for event albums with signed consent. Face-only matches stay in `needs_review`. Automatic attribution requires visible sponsor evidence.
- Keep expected labels and scorer-only facts out of prompts. Exclude reference originals from tests and separate development from holdout data.
- Measure recovery, correct sponsor attribution, review workload and runtime together. Target at most seven hours overnight. Model labels are provisional and unverified negatives cannot establish precision.
- Record model revision, settings, inputs, raw outputs and timing locally. Summarize results and coverage limits in `docs/pipeline-report.json`.

## Checks

Use Python 3.12 and the primary checkout's interpreter if a worktree lacks `.venv`. See `docs/macos-setup.md` for Apple Vision OCR and local models.

```sh
.venv/bin/python scripts/sponsor_album_pipeline.py --help
.venv/bin/python -m unittest discover -s scripts -p 'test_*.py'
.venv/bin/python -m unittest discover -s web -p 'test_*.py'
```
