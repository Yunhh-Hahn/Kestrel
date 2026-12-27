"""CLI preset descriptors, supported inputs and offline SigLIP2 readiness."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

SUPPORTED_PHOTO_SUFFIXES = frozenset({
    '.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff', '.heic', '.heif', '.bmp',
})
DEFAULT_PRESET_ID = 'balanced'
DEFAULT_AUTO_RESCUE = 0.03
DEFAULT_SHORTLIST_FRACTION = 0.52

# Match reference_retrieval without loading the image decoder or model libraries.
SIGLIP_MODEL = 'google/siglip2-base-patch16-224'
SIGLIP_REVISION = '75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'


def pinned_siglip_snapshot(snapshots_dir: Path | str) -> Path | None:
    """Return the complete pinned revision under a local HF snapshots directory."""
    path = Path(snapshots_dir) / SIGLIP_REVISION
    if not all((path / name).is_file() for name in ('config.json', 'tokenizer.json')):
        return None
    if (path / 'model.safetensors').is_file():
        return path
    try:
        index = json.loads((path / 'model.safetensors.index.json').read_text())
        shards = set(index['weight_map'].values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if shards and all(isinstance(s, str) and Path(s).name == s and s.endswith('.safetensors')
                      and (path / s).is_file() for s in shards):
        return path
    return None


@dataclass(frozen=True, slots=True)
class _Preset:
    id: str
    label: str
    description: str
    hours_per_1k: float
    shortlist_fraction: float
    ready_head_fraction: float
    sponsor_yield: bool
    # CLI request. Stage 2 suppresses album-wide stopping under --prioritize-ready.
    adaptive_stop: bool
    recheck_deferred: bool = False
    auto_rescue_fraction: float = DEFAULT_AUTO_RESCUE
    max_unresolved_fraction: float = 0.0
    requires_orpo_adapter: bool = True


_PRESETS = {p.id: p for p in (
    _Preset(
        'fast_named', 'Fast',
        'Checks the top 17%, then strong sponsor signals up to 35%. '
        'Keeps up to 30 top skipped photos for quick skimming.',
        hours_per_1k=0.7, shortlist_fraction=0.35, ready_head_fraction=0.17,
        sponsor_yield=True, adaptive_stop=True, auto_rescue_fraction=0.0, max_unresolved_fraction=0.03,
    ),
    _Preset(
        DEFAULT_PRESET_ID, 'Balanced (Recommended)',
        'Checks the top 25%, then strong sponsor signals up to 52%. '
        'Company unresolved holds only genuine uncertain photos.',
        hours_per_1k=0.9, shortlist_fraction=DEFAULT_SHORTLIST_FRACTION, ready_head_fraction=0.25,
        sponsor_yield=True, adaptive_stop=True, recheck_deferred=True,
    ),
    _Preset(
        'high_recall', 'High Recall (Overnight)',
        'Checks the full 52% shortlist with no early stopping for maximum sponsor recovery.',
        hours_per_1k=1.5, shortlist_fraction=DEFAULT_SHORTLIST_FRACTION, ready_head_fraction=0.0,
        sponsor_yield=False, adaptive_stop=False,
    ),
)}
PRESET_RATES_HOURS_PER_1K = {key: p.hours_per_1k for key, p in _PRESETS.items()}


def _preset(preset_id: str) -> _Preset:
    try:
        return _PRESETS[preset_id]
    except KeyError:
        raise ValueError(f'Unknown preset: {preset_id!r}') from None


def get_preset(preset_id: str) -> dict:
    """Return an independent JSON-compatible descriptor."""
    return asdict(_preset(preset_id))


def list_presets() -> list[dict]:
    return [get_preset(key) for key in _PRESETS]


def build_preset_argv(preset_id: str, *, named_only: bool = False,
                      enable_rep_face_rescue: bool = False, rep_headshots: Path | str | None = None) -> list[str]:
    """Build the mode and optional routing flags after common model, gallery and cache arguments."""
    p = _preset(preset_id)
    argv = []
    if p.ready_head_fraction:
        argv += ['--prioritize-ready', '--ready-head-percent', str(round(p.ready_head_fraction * 100))]
    argv += ['--shortlist-fraction', f'{p.shortlist_fraction:g}']
    if p.sponsor_yield:
        argv.append('--sponsor-yield')
    if not p.adaptive_stop:
        argv.append('--no-adaptive-stop')
    if p.recheck_deferred:
        argv.append('--recheck-deferred')
    if p.auto_rescue_fraction != DEFAULT_AUTO_RESCUE:
        argv += ['--auto-rescue-fraction', f'{p.auto_rescue_fraction:g}']
    argv += ['--max-unresolved-fraction', f'{p.max_unresolved_fraction:g}']
    if named_only:
        argv.append('--named-only')
    if rep_headshots:
        argv += ['--rep-headshots', str(rep_headshots)]
    if enable_rep_face_rescue or rep_headshots:
        argv.append('--enable-rep-face-rescue')
    return argv
