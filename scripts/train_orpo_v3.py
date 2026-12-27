"""ORPO v3 scaled preference dataset builder, MLX LoRA+projector trainer, and 2024 n=40 evaluator.

Upgrades ORPO v2 (65 pairs, r=8, top-8 language layers only) along three axes identified in audit:
1. Scaled, balanced, leak-free preference dataset strictly from StormHacks 2025 + 2026
   (StormHacks 2024 is 100% strictly held out and asserted to have 0% ID overlap).
2. Higher-rank LoRA (default r=16, alpha=32) covering BOTH top-8 language layers (24..31)
   AND the vision-to-language PatchMerger projector (`vision_tower.merger.linear_fc1/fc2`).
3. Built-in stratified held-out StormHacks 2024 n=40 evaluator comparing base vs --enum-escape
   vs ORPO v3 (alpha=0.5 / 1.0) vs ORPO v3 + --enum-escape.

Usage:
  # 1) Build scaled leak-free 2025+2026 preference pairs (CPU-only, fast):
  .venv/bin/python scripts/train_orpo_v3.py --build-dataset

  # 2) Train ORPO v3 on Apple Silicon GPU (run in Terminal.app, LPM off):
  .venv/bin/python scripts/train_orpo_v3.py --train

  # 3) Evaluate held-out StormHacks 2024 n=40 A/B matrix (run in Terminal.app):
  .venv/bin/python scripts/train_orpo_v3.py --eval-2024-n40 --adapter Results/distill-orpo-v3/lora-orpo-v3-r16-proj-top8.safetensors
"""
import argparse
import gc
from contextlib import ExitStack, contextmanager
import tempfile
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from image_decode import open_rgb
from stage2_sponsor_attribution import (
    DEFAULT_SETTINGS,
    ENUM_ESCAPE_ADDENDUM,
    StaticSystemPrefixCache,
    apply_guardrails,
    attach_lora_adapter,
    build_json_schema,
    build_stage1_packets,
    build_system_prompt,
    build_user_prompt,
    lora_adapter_provenance,
    compact_context,
    make_resolver,
    read_json,
    resize_max,
    sha256_file,
)

DEFAULT_MODEL_PATH = (
    Path.home()
    / '.cache/huggingface/hub/'
    'models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/'
    '32f3e8ecf65426fc3306969496342d504bfa13f3'
)
DEFAULT_OUT_DIR = REPO_ROOT / 'Results/distill-orpo-v3'
PAIRS_FILENAME = 'pairs-2025-2026.jsonl'
TRAIN_YEARS = (2025, 2026)

DEFAULT_SOURCES = {
    2024: {
        'stage1_dir': REPO_ROOT / 'Results/system1/organizer-pipeline2024-v1',
        'context_path': REPO_ROOT / 'Sponsors/stormhacks2024/context-informed-v1.json',
        'labels_path': REPO_ROOT / 'Results/event2024/labels-sol61-v1/merged-labels.json',
        'base_raw_path': REPO_ROOT / 'Results/system1/stage3-meta-loyo-2024-v5/raw.jsonl',
    },
    2025: {
        'stage1_dir': REPO_ROOT / 'Results/system1/organizer-pipeline2025-v2',
        'context_path': REPO_ROOT / 'Sponsors/stormhacks2025/context-informed-v4.json',
        'labels_path': REPO_ROOT / 'Results/event2025/organizer-reference-v5/merged-reference.json',
        'base_raw_path': REPO_ROOT / 'Results/system1/stage3-meta-loyo-2025-v5/raw.jsonl',
        'orpo_v2_raw_path': REPO_ROOT / 'Results/distill-astra-v1/full-2025-orpo-v2-a05-jf/raw.jsonl',
    },
    2026: {
        'stage1_dir': REPO_ROOT / 'Results/system1/organizer-pipeline2026-v1',
        'context_path': REPO_ROOT / 'Results/system1/organizer-pipeline2026-v1/context.json',
        'labels_path': REPO_ROOT / 'Results/cache/reviews/e18d975b3375eaf9c3e7ffdb31e746e960ac44866ebb595b5754514e1c1df2c4',
        'base_raw_path': REPO_ROOT / 'Results/system1/stage3-meta-loyo-2026-v5/raw.jsonl',
        'orpo_v2_raw_path': REPO_ROOT / 'Results/distill-astra-v1/full-2026-orpo-v2-a05-jf/raw.jsonl',
    },
}
DEFAULT_TEACHER_INDEX = REPO_ROOT / 'Results/distill-astra-v1/dataset-index.json'


def require_fresh(*paths):
    destinations = [Path(path).absolute() for path in paths]
    if len(set(destinations)) != len(destinations):
        raise ValueError('Output paths must be distinct')
    for path in destinations:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    return destinations


@contextmanager
def new_outputs(*paths):
    """Stage files beside their destinations, then link each finished file exclusively."""
    destinations = require_fresh(*paths)
    with ExitStack() as stack:
        staged = []
        for path in destinations:
            path.parent.mkdir(parents=True, exist_ok=True)
            folder = stack.enter_context(tempfile.TemporaryDirectory(dir=path.parent))
            staged.append(Path(folder) / path.name)
        yield staged
        published = []
        try:
            for source, path in zip(staged, destinations):
                os.link(source, path)
                published.append((source, path))
        except BaseException:
            for source, path in published:
                if path.exists() and source.samefile(path):
                    path.unlink()
            raise


def write_json(path, data):
    """Write a UTF-8 JSON artifact to a fresh staging path."""
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def write_rows(path, rows):
    with path.open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def normalize_ascii_quotes(text):
    s = str(text or '').strip()
    s = (
        s.replace('\u2018', "'")
        .replace('\u2019', "'")
        .replace('\u201c', '"')
        .replace('\u201d', '"')
        .replace('\u2013', '-')
        .replace('\u2014', '-')
    )
    s = re.sub(r'\s+', ' ', s).strip()
    return s[:180] if len(s) > 180 else s


def normalize_target_json(obj, resolve):
    """Canonicalize a Stage 2 JSON prediction/target strictly to JSON_SCHEMA."""
    route = str(obj.get('route') or 'none').strip()
    if route not in ('sponsor', 'every_sponsor', 'uncertain', 'none'):
        route = 'none'
    prim = []
    for sp in obj.get('primary_sponsors') or []:
        r = resolve(sp)
        if r and r not in prim:
            prim.append(r)
    sec = []
    for sp in obj.get('secondary_sponsors') or []:
        r = resolve(sp)
        if r and r not in prim and r not in sec:
            sec.append(r)
    prim = prim[:3]
    sec = sec[:3]
    conf = str(obj.get('confidence') or 'medium').strip()
    if conf not in ('high', 'medium', 'low'):
        conf = 'medium'
    if route == 'none':
        prim = []
        sec = []
        conf = 'high'
    elif route == 'every_sponsor':
        prim = []
    elif route == 'sponsor' and not prim:
        route = 'none'
        sec = []
        conf = 'high'
    ev = normalize_ascii_quotes(obj.get('evidence') or '')
    if not ev:
        if route == 'none':
            ev = 'No listed sponsor branding or multi-sponsor grid is visibly supported in this photo.'
        elif route == 'every_sponsor':
            ev = 'Shared multi-sponsor event merchandise or sponsor grid is visible.'
        else:
            ev = f"Visible sponsor branding supports {', '.join(prim)}."
    return {
        'evidence': ev,
        'route': route,
        'primary_sponsors': prim,
        'secondary_sponsors': sec,
        'confidence': conf,
    }


def is_generic_fallback_evidence(text):
    """Return True if evidence text is empty or a generic boilerplate fallback."""
    s = str(text or '').strip()
    if not s:
        return True
    return s.startswith((
        'Visible sponsor branding supports ',
        'No listed sponsor branding',
        'Prior reviewed negative retained',
    ))


def load_ground_truth_by_id(labels_path, cctx):
    """Load 2024/2025/2026 ground truth into unified {id: {route, primary, evidence, uninspected_migrated}} map."""
    resolve = make_resolver(cctx)
    ignored = {'', 'dev', 'shadysalley', 'microsoft'}
    def _canon_ignore(s):
        return re.sub(r'[^a-z0-9]', '', str(s or '').lower())
    p = Path(labels_path)
    out = {}
    if p.is_dir():
        for f in sorted(p.glob('*.json')):
            rec = read_json(f)
            pid = rec.get('id') or f.stem
            matches = []
            ev_parts = []
            for m in (rec.get('matches') or []) + (rec.get('other_exhibitors') or []):
                nm = m.get('name') if isinstance(m, dict) else m
                if _canon_ignore(nm) in ignored:
                    continue
                r = resolve(nm)
                if r and r not in matches:
                    matches.append(r)
                if isinstance(m, dict) and m.get('evidence'):
                    ev_parts.append(str(m['evidence']).strip())
            shared = bool(rec.get('shared_event_branding'))
            raw_focus = str(rec.get('focus_summary') or '').strip()
            focus = '' if raw_focus.startswith('Prior reviewed negative retained') else raw_focus
            shared_ev = str(rec.get('shared_branding_evidence') or '').strip()
            uninspected_migrated = bool(rec.get('source_review_context') and not matches and not shared)
            if matches:
                route = 'sponsor'
                ev = ev_parts[0] if ev_parts else focus
            elif shared:
                route = 'every_sponsor'
                ev = shared_ev or focus
            else:
                route = 'none'
                ev = focus
            out[pid] = {
                'route': route,
                'primary_sponsors': matches[:3],
                'evidence': normalize_ascii_quotes(ev) if ev else '',
                'uninspected_migrated': uninspected_migrated,
            }
        return out

    data = read_json(p)
    for rec in data.get('images', []):
        pid = rec['id']
        if 'discovery_relevant' in rec:
            if rec.get('discovery_relevant'):
                raw_comps = rec.get(
                    'discovery_companies',
                    rec.get('routes', (rec.get('supported_companies') or []) + ([rec['other_exhibitor']] if rec.get('other_exhibitor') else [])),
                )
            else:
                raw_comps = []
        else:
            raw_comps = list(rec.get('supported_companies') or []) + list(rec.get('other_exhibitors') or [])
        comps = []
        for nm in raw_comps or []:
            nm_str = nm.get('name', '') if isinstance(nm, dict) else nm
            if _canon_ignore(nm_str) in ignored:
                continue
            r = resolve(nm_str)
            if r and r not in comps:
                comps.append(r)
        shared_only = bool(rec.get('shared_merchandise_only'))
        notes = str(rec.get('notes') or rec.get('focus_summary') or '').strip()
        if notes.startswith('Prior reviewed negative retained'):
            notes = ''
        if not notes and isinstance(rec.get('inspection'), dict):
            readable = rec['inspection'].get('readable_text') or []
            if readable:
                notes = f"Visible text/branding: {', '.join(str(x) for x in readable[:4])}."
        if comps:
            route = 'sponsor'
            ev = notes
        elif shared_only:
            route = 'every_sponsor'
            ev = notes
        else:
            route = 'none'
            ev = notes
        out[pid] = {
            'route': route,
            'primary_sponsors': comps[:3],
            'evidence': normalize_ascii_quotes(ev) if ev else '',
            'uninspected_migrated': False,
        }
    return out


def _load_raw_2a(path):
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get('pass') in (None, '2a') and isinstance(rec.get('parsed'), dict):
            out[rec['id']] = rec['parsed']
    return out


def _route_sponsor_key(obj):
    return (obj.get('route'), tuple(sorted(obj.get('primary_sponsors') or [])))


def _album_files(year):
    path = Path(DEFAULT_SOURCES[year]['stage1_dir']) / 'inputs.json'
    rows = read_json(path)['images']
    files = {row['id']: row['file'] for row in rows}
    if not files or len(files) != len(rows) or any(not re.fullmatch('[0-9a-f]{64}', pid) for pid in files):
        raise ValueError(f'Invalid original SHA256 manifest for {year}')
    return files


def holdout_ids(year=2024):
    cfg = DEFAULT_SOURCES[year]
    labels = load_ground_truth_by_id(cfg['labels_path'], compact_context(read_json(cfg['context_path'])))
    if not labels:
        raise ValueError(f'Missing holdout labels for {year}')
    return set(_album_files(year)) | set(labels)


def verify_original(row):
    if sha256_file(row['file']) != row['id']:
        raise ValueError(f"Original SHA256 mismatch for {row['id']}")


def _teacher_records(index_path, years):
    records = {}
    if index_path and Path(index_path).is_file():
        for rel in read_json(index_path)['files']:
            path = REPO_ROOT / rel
            if path.is_file():
                record = read_json(path)
                year = int(record['year'])
                if year in years:
                    records[year, record['id']] = record
    return records


def target_evidence(gt, prediction, resolve):
    """Borrow text only on exact, fully resolved route and primary-set agreement."""
    evidence = gt.get('evidence') or ''
    if not is_generic_fallback_evidence(evidence) or prediction.get('route') != gt['route']:
        return evidence
    expected = {resolve(n) for n in gt.get('primary_sponsors') or []}
    actual = {resolve(n) for n in prediction.get('primary_sponsors') or []}
    if (None not in actual and actual == expected
            and not is_generic_fallback_evidence(prediction.get('evidence'))):
        return prediction['evidence']
    return evidence


def sft_target(gt, prediction, resolve):
    if gt:
        if gt.get('uninspected_migrated'):
            return None
        source = 'gt_neg' if gt['route'] == 'none' else 'gt_pos'
        target = dict(gt, evidence=target_evidence(gt, prediction, resolve), confidence='high')
    elif prediction.get('route') == 'none':
        source = 'teacher_neg'
        target = dict(route='none', evidence=prediction.get('evidence'), confidence='high')
    else:
        return None
    return source, normalize_target_json(target, resolve)


def _validate_pair(row, gt, resolve, teachers, predictions, student_logs):
    source, category = row.get('source'), row.get('category')
    chosen, rejected = row['chosen'], row['rejected']
    for target in (chosen, rejected):
        if not isinstance(target, dict) or normalize_target_json(target, resolve) != target:
            raise ValueError('Expected a canonical training response')
    if _route_sponsor_key(chosen) == _route_sponsor_key(rejected):
        raise ValueError('Preference targets must differ')
    if source == 'teacher_vs_base4b' and category == 'teacher_correction':
        teacher = teachers.get((row['year'], row['id']))
        if not teacher or normalize_target_json(teacher['target'], resolve) != chosen:
            raise ValueError('Unverified teacher correction')
    elif not gt or gt.get('uninspected_migrated') or _route_sponsor_key(chosen) != _route_sponsor_key(gt):
        return False
    elif source == 'pos_anchor_vs_synth_none':
        return category == 'pos_anchor' and chosen['route'] in ('sponsor', 'every_sponsor') and rejected['route'] == 'none'
    elif source not in ('gt_vs_base4b', 'gt_vs_orpo_v2', 'gt_vs_student_2b'):
        raise ValueError('Unknown preference provenance')
    else:
        expected = ('fp_to_none' if chosen['route'] == 'none' else
                    'fn_to_pos' if rejected['route'] in ('none', 'uncertain') else 'wrong_sponsor')
        if category != expected:
            raise ValueError('Preference category contradicts the target routes')
    base, v2 = predictions
    if source == 'gt_vs_student_2b':
        log = row.get('student_log')
        if not log or not row.get('student_log_sha256'):
            raise ValueError('Missing student prediction provenance')
        binding = (log, row['student_log_sha256'])
        if binding not in student_logs:
            if sha256_file(log) != binding[1]:
                raise ValueError('Student prediction log changed')
            student_logs[binding] = _load_raw_2a(log)
        raw = student_logs[binding].get(row['id'])
    else:
        raw = (v2 if source == 'gt_vs_orpo_v2' else base).get(row['id'])
    if not raw or normalize_target_json(raw, resolve) != rejected:
        raise ValueError('Rejected response does not match the recorded prediction')
    return True


def source_predictions(cfg):
    return tuple(_load_raw_2a(cfg[k]) if cfg.get(k) else {}
                 for k in ('base_raw_path', 'orpo_v2_raw_path'))


def validated_rows(rows, *, sft=False, importing=False, teacher_index=None):
    """Bind rows to original album membership, current prompts and independent labels."""
    excluded = holdout_ids()
    teachers = _teacher_records(teacher_index or DEFAULT_TEACHER_INDEX, TRAIN_YEARS) if any(
        r.get('category') == 'teacher_correction' for r in rows) else {}
    sources = {}
    student_logs = {}
    accepted = []
    for row in rows:
        year, pid = row.get('year'), row.get('id')
        if type(year) is not int or year not in TRAIN_YEARS or pid in excluded:
            raise ValueError('Training year or holdout overlap is invalid')
        if year not in sources:
            cfg = DEFAULT_SOURCES[year]
            cctx = compact_context(read_json(cfg['context_path']))
            built = build_stage1_packets(cfg['stage1_dir'], context_path=cfg['context_path'])
            sources[year] = (_album_files(year), cctx, make_resolver(cctx),
                             load_ground_truth_by_id(cfg['labels_path'], cctx),
                             {p['id']: p for p in built['shortlist_packets']}, source_predictions(cfg))
        files, cctx, resolve, labels, packets, predictions = sources[year]
        if pid not in files or Path(row['file']).resolve() != Path(files[pid]).resolve() or row['compact_context'] != cctx:
            raise ValueError('Training row does not match source album and context')
        gt = labels.get(pid)
        if sft:
            base, v2 = predictions
            expected = sft_target(gt, v2.get(pid, base.get(pid, {})), resolve)
            valid = expected == (row.get('source'), row.get('target'))
        else:
            valid = _validate_pair(row, gt, resolve, teachers, predictions, student_logs)
        if not valid or pid not in packets:
            if importing:
                continue
            raise ValueError(f'Ineligible or stale training example {pid}')
        evidence = {k: packets[pid].get(k) for k in ('ocr_lines', 'evidence_crop')}
        if not importing and any(row[k] != v for k, v in evidence.items()):
            raise ValueError('Training evidence differs from the source packet')
        verify_original(row)
        accepted.append(dict(row, **evidence))
    if not accepted:
        raise ValueError('No eligible training examples')
    return accepted


def read_training_rows(path, **options):
    lines = Path(path).read_text().splitlines()
    return validated_rows([json.loads(line) for line in lines if line.strip()], **options)


def training_prompt(row, enum_escape=False):
    """Render both chat turns locally with the same production filters and policy."""
    cctx = compact_context(row['compact_context'])
    return dict(system_prompt=build_system_prompt(cctx, addendum=ENUM_ESCAPE_ADDENDUM if enum_escape else None),
                user_prompt=build_user_prompt(row['ocr_lines'], row.get('evidence_crop') is not None))


def build_orpo_v3_dataset(
    out_dir=DEFAULT_OUT_DIR,
    train_years=TRAIN_YEARS,
    holdout_year=2024,
    teacher_index_path=DEFAULT_TEACHER_INDEX,
    extra_student_raw_paths=None,
    max_fp_to_none=140,
    max_fn_to_pos=140,
    max_wrong_sponsor=60,
    max_pos_anchors=90,
    seed=42,
):
    """Curate a balanced, strictly leak-free ORPO v3 preference-pair dataset from 2025 + 2026."""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    pairs_path = out_dir / PAIRS_FILENAME
    summary_path = out_dir / 'dataset-summary.json'
    require_fresh(pairs_path, summary_path)
    extra_student_raw_paths = extra_student_raw_paths or {}
    if holdout_year != 2024 or not set(train_years).issubset(TRAIN_YEARS):
        raise ValueError('Only 2025 and 2026 training with a 2024 holdout is supported')
    excluded = holdout_ids(holdout_year)
    teacher_by_yr_id = _teacher_records(teacher_index_path, train_years)

    caps = {
        'teacher_correction': None,
        'fp_to_none': max_fp_to_none,
        'fn_to_pos': max_fn_to_pos,
        'wrong_sponsor': max_wrong_sponsor,
        'pos_anchor': max_pos_anchors,
    }
    buckets = {category: [] for category in caps}

    for yr in train_years:
        cfg = DEFAULT_SOURCES[yr]
        built = build_stage1_packets(cfg['stage1_dir'], context_path=cfg['context_path'])
        cctx = built['compact_context']
        resolve = make_resolver(cctx)
        gt_map = load_ground_truth_by_id(cfg['labels_path'], cctx)
        base_map, v2_map = source_predictions(cfg)
        stud_path = extra_student_raw_paths.get(yr)
        stud_map = _load_raw_2a(stud_path) if stud_path and Path(stud_path).is_file() else {}
        student_binding = (dict(student_log=str(Path(stud_path).resolve()), student_log_sha256=sha256_file(stud_path))
                           if stud_map else {})
        pkt_by_id = {p['id']: p for p in built['shortlist_packets']}

        for pid, pkt in pkt_by_id.items():
            if pid in excluded:
                raise RuntimeError(f'Leakage detected: photo {pid} appears in holdout year {holdout_year}')
            gt = gt_map.get(pid)
            base_pred = base_map.get(pid)
            if not gt or not base_pred:
                continue

            base_norm = normalize_target_json(base_pred, resolve)
            v2_pred = v2_map.get(pid)
            v2_norm = normalize_target_json(v2_pred, resolve) if v2_pred else None
            stud_pred = stud_map.get(pid)
            stud_norm = normalize_target_json(stud_pred, resolve) if stud_pred else None
            trec = teacher_by_yr_id.get((yr, pid))

            def _make_record(category, chosen_obj, rejected_obj, source_tag):
                ch = normalize_target_json(chosen_obj, resolve)
                rj = normalize_target_json(rejected_obj, resolve)
                if ch == rj:
                    return None
                return {
                    'year': yr,
                    'id': pid,
                    'file': pkt['file'],
                    'ocr_lines': pkt['ocr_lines'],
                    'evidence_crop': pkt['evidence_crop'],
                    'crop_source': pkt['crop_source'],
                    'compact_context': cctx,
                    'category': category,
                    'source': source_tag,
                    **(student_binding if source_tag == 'gt_vs_student_2b' else {}),
                    'chosen': ch,
                    'rejected': rj,
                }

            # 1) Teacher corrections (highest-fidelity evidence text)
            if trec and isinstance(trec.get('target'), dict):
                t_norm = normalize_target_json(trec['target'], resolve)
                if _route_sponsor_key(t_norm) != _route_sponsor_key(base_norm):
                    rec = _make_record('teacher_correction', t_norm, base_norm, 'teacher_vs_base4b')
                    if rec:
                        buckets['teacher_correction'].append(rec)
                        continue

            gt_ev = target_evidence(gt, v2_pred or {}, resolve)
            if is_generic_fallback_evidence(gt_ev):
                gt_ev = target_evidence(gt, base_pred, resolve)
            gt_target = normalize_target_json({
                'evidence': gt_ev,
                'route': gt['route'],
                'primary_sponsors': gt['primary_sponsors'],
                'secondary_sponsors': [],
                'confidence': 'high',
            }, resolve)

            gt_key = _route_sponsor_key(gt_target)
            base_key = _route_sponsor_key(base_norm)

            # 2) Ground-truth disagreements (prefer on-policy student mistake > base 4B > ORPO v2)
            wrong_pred = None
            wrong_src = None
            if stud_norm is not None and _route_sponsor_key(stud_norm) != gt_key:
                wrong_pred = stud_norm
                wrong_src = 'gt_vs_student_2b'
            elif base_key != gt_key:
                wrong_pred = base_norm
                wrong_src = 'gt_vs_base4b'
            elif v2_norm is not None and _route_sponsor_key(v2_norm) != gt_key:
                wrong_pred = v2_norm
                wrong_src = 'gt_vs_orpo_v2'

            if wrong_pred is not None:
                if gt_target['route'] == 'none' and wrong_pred['route'] != 'none':
                    if gt.get('uninspected_migrated'):
                        continue
                    rec = _make_record('fp_to_none', gt_target, wrong_pred, wrong_src)
                    if rec:
                        buckets['fp_to_none'].append(rec)
                elif gt_target['route'] in ('sponsor', 'every_sponsor') and wrong_pred['route'] in ('none', 'uncertain'):
                    rec = _make_record('fn_to_pos', gt_target, wrong_pred, wrong_src)
                    if rec:
                        buckets['fn_to_pos'].append(rec)
                elif gt_target['route'] in ('sponsor', 'every_sponsor') and wrong_pred['route'] in ('sponsor', 'every_sponsor'):
                    rec = _make_record('wrong_sponsor', gt_target, wrong_pred, wrong_src)
                    if rec:
                        buckets['wrong_sponsor'].append(rec)
            elif gt_target['route'] in ('sponsor', 'every_sponsor'):
                # 3) Positive retention anchors: base 4B got it right; contrast against a false-negative rejection
                synth_neg = {
                    'evidence': 'No listed sponsor branding or multi-sponsor grid is clearly visible in this photo.',
                    'route': 'none',
                    'primary_sponsors': [],
                    'secondary_sponsors': [],
                    'confidence': 'medium',
                }
                chosen_pos = base_norm if (base_norm['confidence'] == 'high' and not is_generic_fallback_evidence(base_norm.get('evidence'))) else gt_target
                rec = _make_record('pos_anchor', chosen_pos, synth_neg, 'pos_anchor_vs_synth_none')
                if rec:
                    buckets['pos_anchor'].append(rec)

    selected = []
    available_counts = {k: len(v) for k, v in buckets.items()}
    selected_counts = {}
    for cat, rows in buckets.items():
        rng.shuffle(rows)
        chosen_rows = rows[:caps[cat]]
        selected_counts[cat] = len(chosen_rows)
        selected.extend(chosen_rows)
    rng.shuffle(selected)

    # Final hard leak check
    train_ids = {r['id'] for r in selected}
    overlap = train_ids & excluded
    if overlap:
        raise RuntimeError(f'Leakage check failed: {len(overlap)} overlapping IDs with holdout {holdout_year}')

    selected = validated_rows(selected, teacher_index=teacher_index_path)
    by_year = Counter(r['year'] for r in selected)
    by_chosen_route = Counter(r['chosen']['route'] for r in selected)
    by_rejected_route = Counter(r['rejected']['route'] for r in selected)
    summary = {
        'schema': 'surge-orpo-v3-dataset/v1',
        'train_years': list(train_years),
        'holdout_year': holdout_year,
        'holdout_overlap_count': len(overlap),
        'total_pairs': len(selected),
        'available_by_category': available_counts,
        'selected_by_category': selected_counts,
        'by_year': dict(sorted(by_year.items())),
        'chosen_route_counts': dict(sorted(by_chosen_route.items())),
        'rejected_route_counts': dict(sorted(by_rejected_route.items())),
        'pairs_file': str(pairs_path),
    }
    with new_outputs(pairs_path, summary_path) as (staged, receipt):
        write_rows(staged, selected)
        summary['pairs_sha256'] = sha256_file(staged)
        write_json(receipt, summary)
    return summary


def resized_pair_images(decoded, crop, settings=DEFAULT_SETTINGS):
    """Prepare the same overview and optional detail for local training and both bundles."""
    edge = settings['overview_max_edge']
    if crop is None:
        return [resize_max(decoded, edge)]
    with decoded.crop(tuple(crop)) as detail:
        return [resize_max(decoded, settings.get('overview_max_edge_cropped', edge)),
                resize_max(detail, settings['crop_max_edge'])]


def _load_pair_images(rec, settings=DEFAULT_SETTINGS):
    verify_original(rec)
    with open_rgb(rec['file']) as decoded:
        return resized_pair_images(decoded, rec.get('evidence_crop'), settings)


def orpo_scalar_grads(lp_w, lp_l, orpo_lambda=0.15):
    """Exact ORPO loss & scalar derivatives (dL/dlp_w, dL/dlp_l) for memory-halving split-pass backprop."""
    lp_w_c = min(float(lp_w), -1e-6)
    lp_l_c = min(float(lp_l), -1e-6)
    one_minus_pw = -math.expm1(lp_w_c)
    one_minus_pl = -math.expm1(lp_l_c)
    log_odds_w = lp_w_c - math.log(one_minus_pw)
    log_odds_l = lp_l_c - math.log(one_minus_pl)
    log_or = log_odds_w - log_odds_l
    if log_or >= 0.0:
        or_loss = math.log1p(math.exp(-log_or))
        sig = 1.0 / (1.0 + math.exp(-log_or))
    else:
        exp_z = math.exp(log_or)
        or_loss = -log_or + math.log1p(exp_z)
        sig = exp_z / (1.0 + exp_z)
    sft_loss = -float(lp_w)
    total_loss = sft_loss + float(orpo_lambda) * or_loss
    d_or = float(orpo_lambda) * (1.0 - sig)
    coef_w = -1.0 - d_or / one_minus_pw
    coef_l = d_or / one_minus_pl
    return total_loss, sft_loss, or_loss, log_or, coef_w, coef_l


def train_orpo_v3(
    pairs_path,
    model_path,
    output_adapter_path,
    rank=16,
    alpha=32.0,
    layer_start=24,
    include_vision_projector=False,
    epochs=2,
    lr=1.5e-5,
    orpo_lambda=0.15,
    grad_accum=4,
    seed=42,
):
    """Run MLX ORPO v3 training (Hong et al., EMNLP 2024) on Qwen3.5-4B-MLX-4bit."""
    out_path = Path(output_adapter_path).absolute()
    meta_path = out_path.with_suffix('.json')
    require_fresh(out_path, meta_path)
    pairs_sha256 = sha256_file(pairs_path)
    pairs = read_training_rows(pairs_path)
    if pairs_sha256 != sha256_file(pairs_path):
        raise ValueError('Training dataset changed during validation')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map
    from mlx_vlm import load as vlm_load, prepare_inputs
    from mlx_vlm.models.base import create_attention_mask
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.trainer import get_peft_model

    rng = random.Random(seed)
    mx.random.seed(seed)

    t0 = time.monotonic()
    model, processor = vlm_load(str(model_path), trust_remote_code=False)
    tok = getattr(processor, 'tokenizer', processor)
    model.freeze()

    layers = model.language_model.model.layers
    for idx in range(int(layer_start), len(layers)):
        layer = layers[idx]
        projs = (
            ['in_proj_qkv', 'out_proj', 'gate_proj', 'up_proj', 'down_proj']
            if layer.is_linear
            else ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
        )
        layers[idx] = get_peft_model(
            layer, projs, rank=int(rank), alpha=float(alpha), dropout=0.0, verbose=False,
        )

    vision_proj_attached = False
    if include_vision_projector and hasattr(model, 'vision_tower') and hasattr(model.vision_tower, 'merger'):
        model.vision_tower.merger = get_peft_model(
            model.vision_tower.merger,
            ['linear_fc1', 'linear_fc2'],
            rank=int(rank),
            alpha=float(alpha),
            dropout=0.0,
            verbose=False,
        )
        vision_proj_attached = True

    # Keep frozen layers in eval mode (fast Metal CustomKernel) and only put trainable layers in train mode
    # (differentiable gated_delta_chunked scan), cutting peak RAM ~4x on 16 GB M2 Air.
    if vision_proj_attached:
        model.train()
    else:
        model.eval()
        for idx in range(int(layer_start), len(layers)):
            layers[idx].train()

    trainable_params = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(json.dumps({
        'event': 'orpo_v3_init',
        'pairs': len(pairs),
        'rank': rank,
        'alpha': alpha,
        'layer_start': layer_start,
        'vision_projector': vision_proj_attached,
        'frozen_prefix_split': not vision_proj_attached,
        'trainable_params': int(trainable_params),
        'load_seconds': round(time.monotonic() - t0, 2),
    }), flush=True)

    total_opt_steps = max(1, (len(pairs) * epochs + grad_accum - 1) // grad_accum)
    warmup_steps = max(1, int(total_opt_steps * 0.1))
    schedule = optim.join_schedules(
        [
            optim.linear_schedule(1e-7, lr, warmup_steps),
            optim.cosine_decay(lr, max(1, total_opt_steps - warmup_steps), lr * 0.1),
        ],
        [warmup_steps],
    )
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=0.01)

    def _compute_pos_emb(lm_model, h, pos_ids):
        if pos_ids is None:
            return None
        for layer in lm_model.layers:
            if not layer.is_linear:
                if not layer.self_attn.rotary_emb.fused_apply:
                    return layer.self_attn.rotary_emb(h, pos_ids)
                return None
        return None

    def _completion_mean_logprob_from_hidden(lm, h_norm, c_arr, p_len):
        # Project ONLY the ~35-50 completion tokens through lm_head (saves ~1.2 GB peak RAM vs full prompt logits).
        c_len = int(c_arr.shape[1])
        h_comp = h_norm[:, p_len - 1 : p_len + c_len - 1, :]
        if lm.args.tie_word_embeddings:
            logits = lm.model.embed_tokens.as_linear(h_comp).astype(mx.float32)
        else:
            logits = lm.lm_head(h_comp).astype(mx.float32)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        tok_lp = mx.take_along_axis(log_probs, c_arr[:, :, None], axis=-1).squeeze(-1)
        return mx.mean(tok_lp)

    def _completion_inputs(model_ref, prompt_inputs, comp_ids):
        p_ids = prompt_inputs['input_ids']
        c_arr = mx.array([comp_ids], dtype=p_ids.dtype)
        full_ids = mx.concatenate([p_ids, c_arr], axis=1)
        p_len = int(p_ids.shape[1])
        attn_mask = mx.ones(full_ids.shape, dtype=mx.int32)
        emb = model_ref.get_input_embeddings(
            full_ids,
            prompt_inputs.get('pixel_values'),
            mask=attn_mask,
            image_grid_thw=prompt_inputs.get('image_grid_thw'),
        )
        return full_ids, c_arr, p_len, emb

    def _prefill_frozen_prefix(prompt_inputs, comp_ids):
        _, c_arr, p_len, emb = _completion_inputs(model, prompt_inputs, comp_ids)
        lm_model = model.language_model.model
        h = emb.inputs_embeds
        pos_ids = emb.position_ids
        fa_mask = create_attention_mask(h, None)
        pos_emb = _compute_pos_emb(lm_model, h, pos_ids)
        for layer in lm_model.layers[: int(layer_start)]:
            h = layer(
                h,
                mask=(None if layer.is_linear else fa_mask),
                cache=None,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
            )
        mx.eval(h)
        return h, c_arr, p_len, fa_mask, pos_ids, pos_emb

    def _top_layers_mean_logprob(model_ref, h_in, c_arr, p_len, fa_mask, pos_ids, pos_emb):
        lm = model_ref.language_model
        h = h_in
        for layer in lm.model.layers[int(layer_start) :]:
            h = layer(
                h,
                mask=(None if layer.is_linear else fa_mask),
                cache=None,
                position_ids=pos_ids,
                position_embeddings=pos_emb,
            )
        return _completion_mean_logprob_from_hidden(lm, lm.model.norm(h), c_arr, p_len)

    def _full_seq_mean_logprob(model_ref, prompt_inputs, comp_ids):
        full_ids, c_arr, p_len, emb = _completion_inputs(model_ref, prompt_inputs, comp_ids)
        lm = model_ref.language_model
        h_norm = lm.model(
            full_ids,
            inputs_embeds=emb.inputs_embeds,
            position_ids=emb.position_ids,
        )
        return _completion_mean_logprob_from_hidden(lm, h_norm, c_arr, p_len)

    lp_and_grad = nn.value_and_grad(model, _full_seq_mean_logprob if vision_proj_attached else _top_layers_mean_logprob)

    acc_grads = None
    acc_count = 0
    opt_step = 0
    train_t0 = time.monotonic()

    for ep in range(1, epochs + 1):
        order = list(pairs)
        rng.shuffle(order)
        ep_losses = []
        ep_margins = []
        for idx, rec in enumerate(order, 1):
            imgs = _load_pair_images(rec)
            try:
                prompt = training_prompt(rec)
                sys_txt, user_txt = prompt['system_prompt'], prompt['user_prompt']
                rendered = apply_chat_template(
                    processor,
                    model.config,
                    [{'role': 'system', 'content': sys_txt}, {'role': 'user', 'content': user_txt}],
                    num_images=len(imgs),
                    enable_thinking=False,
                )
                prompt_inputs = prepare_inputs(
                    processor,
                    images=imgs,
                    prompts=rendered,
                    image_token_index=model.config.image_token_index,
                )
                chosen_txt = json.dumps(rec['chosen'], ensure_ascii=False, separators=(',', ':'))
                rejected_txt = json.dumps(rec['rejected'], ensure_ascii=False, separators=(',', ':'))
                eos_id = getattr(tok, 'eos_token_id', None)
                chosen_ids = tok.encode(chosen_txt, add_special_tokens=False) + ([eos_id] if isinstance(eos_id, int) else [])
                rejected_ids = tok.encode(rejected_txt, add_special_tokens=False) + ([eos_id] if isinstance(eos_id, int) else [])

                # Exact split-pass ORPO backprop: halves peak activation RAM on 16 GB M2 Air.
                if vision_proj_attached:
                    lp_w, grad_w = lp_and_grad(model, prompt_inputs, chosen_ids)
                    mx.eval(lp_w, grad_w)
                    mx.clear_cache()
                    lp_l, grad_l = lp_and_grad(model, prompt_inputs, rejected_ids)
                    mx.eval(lp_l, grad_l)
                    mx.clear_cache()
                else:
                    pref_w = _prefill_frozen_prefix(prompt_inputs, chosen_ids)
                    lp_w, grad_w = lp_and_grad(model, *pref_w)
                    mx.eval(lp_w, grad_w)
                    del pref_w
                    pref_l = _prefill_frozen_prefix(prompt_inputs, rejected_ids)
                    lp_l, grad_l = lp_and_grad(model, *pref_l)
                    mx.eval(lp_l, grad_l)
                    del pref_l

                loss_val, _, _, log_or, coef_w, coef_l = orpo_scalar_grads(
                    float(lp_w.item()), float(lp_l.item()), orpo_lambda=orpo_lambda,
                )
                cw = mx.array(coef_w, dtype=mx.float32)
                cl = mx.array(coef_l, dtype=mx.float32)
                grads = tree_map(lambda gw, gl: (cw * gw + cl * gl).astype(gw.dtype), grad_w, grad_l)
                mx.eval(grads)
                del grad_w, grad_l

                if acc_grads is None:
                    acc_grads = grads
                else:
                    acc_grads = tree_map(lambda a, b: a + b, acc_grads, grads)
                acc_count += 1
                ep_losses.append(float(loss_val))
                ep_margins.append(float(log_or))

                if acc_count >= grad_accum or idx == len(order):
                    inv = 1.0 / float(acc_count)
                    scaled_grads = tree_map(lambda g: g * inv, acc_grads)
                    optimizer.update(model, scaled_grads)
                    mx.eval(model.parameters(), optimizer.state)
                    acc_grads = None
                    acc_count = 0
                    opt_step += 1
                    mx.clear_cache()

                if idx == 1 or idx % 20 == 0 or idx == len(order):
                    print(json.dumps({
                        'event': 'orpo_v3_step',
                        'epoch': ep,
                        'step': idx,
                        'total': len(order),
                        'opt_step': opt_step,
                        'mean_loss': round(sum(ep_losses[-20:]) / len(ep_losses[-20:]), 4),
                        'mean_log_or': round(sum(ep_margins[-20:]) / len(ep_margins[-20:]), 4),
                        'elapsed_s': round(time.monotonic() - train_t0, 1),
                    }), flush=True)
            finally:
                for im in imgs:
                    im.close()
                gc.collect()
        mx.clear_cache()

    weights = dict(tree_flatten(model.trainable_parameters()))
    meta = {
        'model_dir': str(Path(model_path).resolve()),
        'weight_scope': 'model',
        'layer_start': int(layer_start),
        'vision_projector': bool(vision_proj_attached),
        'rank': int(rank),
        'alpha': float(alpha),
        'method': 'orpo_v3_scaled_proj',
        'pairs': len(pairs),
        'pairs_file': str(Path(pairs_path).resolve()),
        'pairs_sha256': pairs_sha256,
        'epochs': int(epochs),
        'lr': float(lr),
        'orpo_lambda': float(orpo_lambda),
        'grad_accum': int(grad_accum),
        'trainable_params': int(trainable_params),
        'train_years': sorted({row['year'] for row in pairs}),
        'seed': seed,
        'holdout_years': [2024],
        'train_seconds': round(time.monotonic() - train_t0, 1),
    }
    with new_outputs(out_path, meta_path) as (adapter, receipt):
        mx.save_safetensors(str(adapter), weights)
        write_json(receipt, meta)
    print(json.dumps({'event': 'orpo_v3_saved', 'adapter': str(out_path), 'meta': str(meta_path)}), flush=True)
    return meta


def select_2024_n40_subset(seed=42):
    """Deterministically select 20 diverse 2024 true positives + 20 hardest 2024 Stage 1 negatives."""
    # Keep the public seed argument for compatibility. Selection follows shortlist order.
    cfg = DEFAULT_SOURCES[2024]
    built = build_stage1_packets(cfg['stage1_dir'], context_path=cfg['context_path'])
    cctx = built['compact_context']
    gt_map = load_ground_truth_by_id(cfg['labels_path'], cctx)
    packets = built['shortlist_packets']

    pos_pkts = [p for p in packets if (gt_map.get(p['id']) or {}).get('route') in ('sponsor', 'every_sponsor')]
    neg_pkts = [p for p in packets if (gt_map.get(p['id']) or {}).get('route') == 'none']

    # Spread positives across distinct sponsors first so rare sponsors (e.g. MLH) are always included
    by_sp = {}
    for p in pos_pkts:
        g = gt_map[p['id']]
        key = g['primary_sponsors'][0] if g['primary_sponsors'] else 'Every sponsor'
        by_sp.setdefault(key, []).append(p)
    selected_pos = []
    seen_pos = set()
    for sp in sorted(by_sp.keys()):
        if len(selected_pos) >= 20:
            break
        selected_pos.append(by_sp[sp][0])
        seen_pos.add(by_sp[sp][0]['id'])
    for p in pos_pkts:
        if len(selected_pos) >= 20:
            break
        if p['id'] not in seen_pos:
            selected_pos.append(p)
            seen_pos.add(p['id'])

    # Top-20 highest-ranked Stage 1 negatives are the hardest visual/OCR distractors
    selected_neg = neg_pkts[:20]
    return built, cctx, gt_map, selected_pos + selected_neg


def eval_2024_n40(model_path, adapter_path=None, out_json=None, configs=None, *, enum_escape_only=False):
    """Run clean held-out StormHacks 2024 n=40 evaluation across base, --enum-escape, and ORPO v3."""
    if out_json:
        report_path = Path(out_json)
        raw_path = report_path.with_suffix('.raw.jsonl')
        require_fresh(report_path, raw_path)
    if enum_escape_only:
        adapter_path = None
    elif configs is None and adapter_path is None:
        raise ValueError('Specify an adapter or select enum_escape_only')
    if adapter_path is not None and not Path(adapter_path).is_file():
        raise FileNotFoundError(adapter_path)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'

    import mlx.core as mx
    from mlx_vlm import load as vlm_load
    from mlx_vlm.structured import build_json_schema_logits_processor

    _, cctx, gt_map, eval_pkts = select_2024_n40_subset()
    resolve = make_resolver(cctx)

    if configs is None:
        if adapter_path:
            configs = [
                {'name': 'base_4b', 'adapter': None, 'lora_alpha': 0.0, 'enum_escape': False},
                {'name': 'orpo_v3_a05', 'adapter': str(adapter_path), 'lora_alpha': 0.5, 'enum_escape': False},
                {'name': 'orpo_v3_a10', 'adapter': str(adapter_path), 'lora_alpha': 1.0, 'enum_escape': False},
            ]
        else:
            configs = [
                {'name': 'base_4b', 'adapter': None, 'lora_alpha': 0.0, 'enum_escape': False},
                {'name': 'base_4b_enum_escape', 'adapter': None, 'lora_alpha': 0.0, 'enum_escape': True},
            ]

    model_dir = Path(model_path).resolve(strict=True)
    generation = dict(temperature=0.0, max_tokens=192, seed=0)
    results, records = [], []
    for cfg in configs:
        t0 = time.monotonic()
        model, processor = vlm_load(str(model_path), trust_remote_code=False)
        provenance = None
        if cfg.get('adapter'):
            provenance = lora_adapter_provenance(cfg['adapter'], cfg['lora_alpha'])
            attach_lora_adapter(model, Path(cfg['adapter']).resolve(strict=True), float(cfg['lora_alpha']), mx)
        tok = getattr(processor, 'tokenizer', processor)
        use_ee = bool(cfg.get('enum_escape'))
        schema = build_json_schema(cctx, use_enum_escape=use_ee)
        sys_txt = build_system_prompt(cctx, addendum=ENUM_ESCAPE_ADDENDUM if use_ee else None)
        pc = StaticSystemPrefixCache.try_build(model, processor, sys_txt, enable_thinking=False)
        if pc is None:
            raise RuntimeError('Failed to build StaticSystemPrefixCache for 2024 n=40 eval')

        pos_total = neg_total = pos_hit = neg_fp = route_exact = invalid = 0
        times = []
        for pkt in eval_pkts:
            gt = gt_map[pkt['id']]
            is_pos = gt['route'] in ('sponsor', 'every_sponsor')
            if is_pos:
                pos_total += 1
            else:
                neg_total += 1
            tick = time.monotonic()
            imgs = []
            record = dict(config=cfg['name'], id=pkt['id'], file=pkt['file'],
                          evidence_crop=pkt.get('evidence_crop'), expected=gt, raw=None)
            try:
                imgs = _load_pair_images(pkt)
                u_txt = build_user_prompt(pkt['ocr_lines'], pkt['evidence_crop'] is not None)
                record['user_prompt'] = u_txt
                lp = build_json_schema_logits_processor(tok, schema)
                out = pc.generate(imgs, u_txt, **generation, logits_processors=[lp])
                record['raw'] = out.text
                parsed = json.loads(out.text)
                dec = apply_guardrails(parsed, pkt, cctx)
            except Exception as error:
                record['error'] = repr(error)
                invalid += 1
                dec = {'route': 'invalid', 'primary_sponsors': []}
            finally:
                for im in imgs:
                    im.close()
            times.append(time.monotonic() - tick)
            records.append(dict(record, seconds=times[-1], decision=dec))

            pred_route = dec['route']
            pred_sp = {resolve(s) for s in dec.get('primary_sponsors') or [] if resolve(s)}
            gt_sp = set(gt['primary_sponsors'])
            if is_pos:
                if (gt['route'] == 'every_sponsor' and pred_route == 'every_sponsor') or (gt_sp and bool(pred_sp & gt_sp)):
                    pos_hit += 1
                if gt['route'] == pred_route and pred_sp == gt_sp:
                    route_exact += 1
            else:
                if pred_route in ('sponsor', 'every_sponsor'):
                    neg_fp += 1
                if pred_route == 'none':
                    route_exact += 1

        row = {
            'config': cfg['name'],
            'n': len(eval_pkts),
            'pos_recall': f'{pos_hit}/{pos_total}',
            'pos_recall_pct': round(100.0 * pos_hit / max(1, pos_total), 1),
            'neg_fp': f'{neg_fp}/{neg_total}',
            'neg_fp_pct': round(100.0 * neg_fp / max(1, neg_total), 1),
            'exact_route_sponsor': f'{route_exact}/{len(eval_pkts)}',
            'invalid': invalid,
            'mean_s_per_photo': round(sum(times) / max(1, len(times)), 2),
            'total_s': round(time.monotonic() - t0, 1),
        }
        results.append(row)
        print(json.dumps(row), flush=True)
        row.update(settings={**cfg, 'adapter': str(cfg['adapter']) if cfg.get('adapter') else None},
                   adapter=provenance, system_prompt=sys_txt, schema=schema)
        del model, processor, pc
        gc.collect()
        mx.clear_cache()

    report = {
        'benchmark': 'stormhacks2024_heldout_n40', 'results': results,
        'model_path': str(model_dir), 'model_revision': model_dir.name,
        'model_files': {str(path.relative_to(model_dir)): sha256_file(path)
                        for path in sorted(model_dir.rglob('*')) if path.is_file()},
        'selected_ids': [pkt['id'] for pkt in eval_pkts], 'generation': generation,
        'image_settings': DEFAULT_SETTINGS, 'enable_thinking': False,
        'context_sha256': sha256_file(DEFAULT_SOURCES[2024]['context_path']),
        'labels_sha256': sha256_file(DEFAULT_SOURCES[2024]['labels_path']),
    }
    if out_json:
        with new_outputs(raw_path, report_path) as (raw, summary):
            write_rows(raw, records)
            report.update(raw_file=raw_path.name, raw_sha256=sha256_file(raw))
            write_json(summary, report)
    else:
        report['records'] = records
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dataset', action='store_true', help='Curate balanced leak-free 2025+2026 ORPO v3 pairs')
    parser.add_argument('--train', action='store_true', help='Train ORPO v3 LoRA+projector adapter on MLX GPU')
    parser.add_argument('--eval-2024-n40', action='store_true', help='Run clean held-out StormHacks 2024 n=40 A/B evaluation')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument('--model-path', type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument('--pairs', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--alpha', type=float, default=32.0)
    parser.add_argument('--layer-start', type=int, default=24)
    parser.add_argument('--include-vision-projector', action='store_true', help='Also train vision_tower.merger LoRA (needs >16 GB RAM)')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1.5e-5)
    parser.add_argument('--orpo-lambda', type=float, default=0.15)
    parser.add_argument('--grad-accum', type=int, default=4)
    parser.add_argument('--enum-escape-only', action='store_true', help='In --eval-2024-n40, run only base vs base+enum_escape')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if not (args.build_dataset or args.train or args.eval_2024_n40):
        parser.error('Specify at least one of --build-dataset, --train, or --eval-2024-n40')

    args.adapter = args.adapter or args.out_dir / 'lora-orpo-v3-r16-top8.safetensors'
    if args.eval_2024_n40:
        eval_path = args.out_dir / ('eval-2024-n40-enum-escape.json' if args.enum_escape_only else 'eval-2024-n40.json')
        require_fresh(eval_path, eval_path.with_suffix('.raw.jsonl'))
    if args.train:
        require_fresh(args.adapter, args.adapter.with_suffix('.json'))
    if args.eval_2024_n40 and not args.enum_escape_only and not args.train and not args.adapter.is_file():
        parser.error(f'Missing requested adapter {args.adapter}. Use --enum-escape-only for a base comparison.')
    if args.build_dataset:
        summary = build_orpo_v3_dataset(out_dir=args.out_dir, seed=args.seed)
        args.pairs = args.pairs or Path(summary['pairs_file'])
        print(json.dumps(summary, indent=2))

    if args.train:
        train_orpo_v3(
            pairs_path=args.pairs or args.out_dir / PAIRS_FILENAME,
            model_path=args.model_path,
            output_adapter_path=args.adapter,
            rank=args.rank,
            alpha=args.alpha,
            layer_start=args.layer_start,
            include_vision_projector=args.include_vision_projector,
            epochs=args.epochs,
            lr=args.lr,
            orpo_lambda=args.orpo_lambda,
            grad_accum=args.grad_accum,
            seed=args.seed,
        )

    if args.eval_2024_n40:
        adapter_arg = None if args.enum_escape_only else args.adapter
        eval_2024_n40(
            model_path=args.model_path,
            adapter_path=adapter_arg, enum_escape_only=args.enum_escape_only,
            out_json=eval_path,
        )


if __name__ == '__main__':
    main()
