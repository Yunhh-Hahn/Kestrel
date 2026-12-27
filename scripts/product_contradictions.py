"""Check package claims against tiled OCR. Only annotate, never change assignments."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import time

from attribution_policy import _evidence_text, build_lexicon, canon_key, direct_owners, has_guard_flags
from stage2_inference import read_json, sha256_file
from stage2_sponsor_attribution import DEFAULT_SHORTLIST_FRACTION, build_stage1_packets


_PACKAGE = re.compile(r'\b(?:box(?:es)?|packaging|packages?|headsets?|headphones?|earbuds?|tablets?|keyboards?|mouse)\b', re.I)
_CODE = re.compile(r'\b[A-Z]{2,}[- ]?[0-9]{2,}[A-Z]*\b')
_MARK = re.compile(r'[A-Z]{3,12}')
_PRINTED = re.compile(
    r'\b([A-Z]{3,12})\s+(?:[A-Z]{2,}[- ]?\d{2,}[A-Z]*|headphones?|headsets?|earbuds?|tablets?|keyboards?|mouse)\b')


def _protected_terms(context):
    # Include components of names, e.g. an acronym on a registered partner's packaging.
    terms = [e['term'] for e in build_lexicon(context)]
    for key in ('organizer_names', 'opt_out_sponsors', 'host_names'):
        terms.extend(context.get(key, []))
    return {canon_key(part) for term in terms for part in [term, *term.split()]}


def _checkable(row):
    return (row.get('route') == 'sponsor' and row.get('meta_source') == 'vlm_4b'
            and 1 <= len(row['primary_sponsors']) <= 2
            and not has_guard_flags(row, 'burst_only', 'collision', 'rep_face_sim'))


def _targets(row, packet):
    supported = direct_owners(packet)
    if (row.get('review_evidence') or {}).get('reason') == 'verified_product':
        supported.add(row['folder'])
    return set(row['primary_sponsors']) - supported


def should_read(row, packet):
    """Check ambiguous primaries even if initial OCR missed every letter of the brand."""
    if not _checkable(row) or not _targets(row, packet):
        return False
    return len(row['primary_sponsors']) == 2 or (
        bool(_PACKAGE.search(row.get('evidence') or ''))
        and any(_CODE.search(line.upper()) for line in packet['ocr_lines'])
    )


def text_conflicts(row, protected):
    """Conservative baseline. Require an explicit brand next to a model or product type."""
    if not _checkable(row):
        return []
    return [mark for mark in _PRINTED.findall(row.get('evidence') or '') if canon_key(mark) not in protected]


def _locations(ocr):
    # Invert Vision's lower-left coordinates and the four overlapping tiles in ocr.swift.
    for rotation in ocr['rotations']:
        if rotation['rotation_clockwise'] != 0:
            continue
        for hit in rotation['text']:
            if hit['confidence'] < .8:
                continue
            region = hit['region_index']
            x, bottom, w, h = hit['box_in_region']
            scale = .6 if region else 1.
            cx = (x + w / 2) * scale + (.4 if region in (2, 4) else 0.)
            cy = (1 - bottom - h / 2) * scale + (.4 if region in (3, 4) else 0.)
            yield hit['text'].strip(), region, (cx, cy, w * scale, h * scale)


def _repeated(groups):
    for word, spots in groups.items():
        for region, box in spots:
            if any(region != other and abs(box[0]-b[0]) < .02 and abs(box[1]-b[1]) < .02
                   for other, b in spots):
                yield word, box
                break


def packages(ocr, protected):
    """Find stable model codes, plus any repeated unlisted mark in the same crop."""
    codes, marks = defaultdict(list), defaultdict(list)
    width, height = ocr['original_exif_oriented_size']
    for text, region, box in _locations(ocr):
        match = _CODE.search(text)
        if match:
            codes[re.sub('[^A-Z0-9]', '', match[0])].append((region, box))
        if _MARK.fullmatch(text) and canon_key(text) not in protected:
            marks[text].append((region, box))
    results = []
    for code, (x, y, w, h) in _repeated(codes):
        if canon_key(code) in protected:
            continue
        edge = max(.23 * width, min(.42 * width, 7 * max(w * width, h * height)))
        left = max(0, round(x * width - edge / 2))
        top = max(0, round(y * height - edge / 2))
        right = min(width, round(x * width + edge / 2))
        bottom = min(height, round(y * height + edge / 2))
        nearby = [word for word, (a, b, _, _) in _repeated(marks)
                  if left <= a*width <= right and top <= b*height <= bottom]
        results.append(dict(code=code, crop=[left, top, right, bottom], marks=nearby))
    return results


def disputed_owner(row, packet, verified_product=None):
    """Only isolate a claim that ties one unsupported primary to this package."""
    if not _checkable(row):
        return None
    targets = _targets(row, packet)
    targets.discard(verified_product)
    if len(targets) != 1 or packet['shared_hits']:
        return None
    owner = next(iter(targets))
    if any(v['owner'] == owner and v['z_score'] >= 2 for v in packet['visual_top5']):
        return None
    names = {name: _evidence_text(name) for name in row['primary_sponsors']}
    alternatives = '|'.join(re.escape(n) for n in sorted(names.values(), key=len, reverse=True) if n)
    for clause in re.split(r'[.!?;\n]', row.get('evidence') or ''):
        if _PACKAGE.search(clause):
            spans = re.findall(r'(?<!\w)(?:' + alternatives + r')(?!\w)', _evidence_text(clause))
            if names[owner] and set(spans) == {names[owner]}:
                return owner
    return None


class OCRUnavailable(RuntimeError):
    pass


def _read_ocr(binary, rows, output):
    if not rows:
        return {}
    command = [str(binary), '--daemon', '--tiles', '--upright-first', '--max-edge', '4608']
    paths = []
    for row in rows:
        path = Path(row['file']).resolve(strict=True)
        if sha256_file(path) != row['id']:
            raise ValueError('Photo changed since the album run')
        paths.append(str(path))
    requests = ''.join(json.dumps(dict(file=p, max_edge=4608)) + '\n' for p in paths)
    try:
        proc = subprocess.run(command, input=requests, stdout=subprocess.PIPE, text=True,
                              check=True, timeout=30 + 15 * len(rows))
        lines = proc.stdout.splitlines()
        if len(lines) != len(rows) + 1 or not json.loads(lines[0]).get('daemon_ready'):
            raise OCRUnavailable('OCR unavailable')
        readings = {}
        for row, path, line in zip(rows, paths, lines[1:]):
            result = json.loads(line)
            if result.get('error') or result.get('file') != path or not result.get('rotations'):
                raise OCRUnavailable('Invalid OCR response')
            readings[row['id']] = result
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, UnicodeError, AttributeError) as exc:
        raise OCRUnavailable('OCR failed') from exc
    # Only the standalone diagnostic persists the full text of the selected originals.
    if output is not None:
        with (output / 'ocr.jsonl').open('x') as log:
            for i, result in readings.items():
                print(json.dumps(dict(id=i, ocr=result, seconds=result.get('seconds'))), file=log)
    return readings


def review_proposals(checks, rows):
    """Keep weak same-code links separate. Never let a linked photo support another one."""
    sources = defaultdict(lambda: defaultdict(list))
    for check in checks:
        for item in check['packages']:
            for mark in item['marks']:
                sources[item['code']][mark].append(check['id'])

    proposals = []
    for check in checks:
        owner = check['claimed_owner']
        if not owner or len(check['packages']) != 1:
            continue
        item = check['packages'][0]
        by_mark = sources[item['code']]
        if len(by_mark) != 1:
            continue
        mark, source_ids = next(iter(by_mark.items()))
        row = rows[check['id']]
        proposal = dict(id=check['id'], disputed_owner=owner, code=item['code'],
                        possible_brand=mark, source_ids=source_ids, requires_review=True)
        if check['flag']:
            proposal['reason'] = 'mark_and_code'
            proposal['suggested_primaries'] = [s for s in row['primary_sponsors'] if s != owner]
        else:
            # The same model number can occur on unrelated products. No removal on this basis.
            proposal['reason'] = 'same_code_only'
        proposals.append(proposal)
    return proposals


def audit(manifest, built, binary, output=None, *, stage1_dir=None):
    start = time.monotonic()
    protected = _protected_terms(built['compact_context'])
    active = manifest['auto_attributed'] + manifest['needs_review']
    text = {r['id']: matches for r in active if (matches := text_conflicts(r, protected))}
    text_end = time.monotonic()
    chosen = [(r, built['make_packet'](r['id'])) for r in active if _checkable(r)]
    selected = [(r, p) for r, p in chosen if should_read(r, p)]
    selection_end = time.monotonic()
    readings = _read_ocr(binary, [r for r, _ in selected], output)
    checks = []
    products = None
    for row, packet in selected:
        try:
            items = packages(readings[row['id']], protected)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            raise OCRUnavailable('Invalid OCR readings') from exc
        # The default app doesn't run the experimental product reordering step.
        # Verify a competing product only when a repeated code needs disambiguation.
        verified = None
        if stage1_dir is not None and len(items) == 1 and len(_targets(row, packet)) == 2:
            if products is None:
                from deferred_recheck import product_matches
                embeddings = built['embedding_by_id']
                products = product_matches(stage1_dir, embeddings, list(embeddings), built['compact_context'])
            verified = products.get(row['id'], (None, None))[0]
        owner = disputed_owner(row, packet, verified)
        conflict = bool(owner and len(items) == 1 and len(items[0]['marks']) == 1)
        checks.append(dict(id=row['id'], packages=items, claimed_owner=owner, flag=conflict))
    proposals = review_proposals(checks, {r['id']: r for r, _ in selected})
    return dict(album_size=built['album_size'], active=len(active), text_flags=text, checks=checks,
                review_proposals=proposals,
                text_seconds=text_end-start, selection_seconds=selection_end-text_end,
                ocr_and_analysis_seconds=time.monotonic()-selection_end)


def annotate_product_warnings(stage1_dir, built, manifest, binary):
    """Keep tiers and all export destinations intact, including genuine ties."""
    start = time.monotonic()
    try:
        result = audit(manifest, built, binary, stage1_dir=stage1_dir)
    except OCRUnavailable as exc:
        # A failed optional OCR pass must not discard a completed attribution run.
        # Source and reference integrity failures (ValueError) still stop the run.
        return dict(status='unavailable', error=type(exc).__name__, seconds=time.monotonic()-start)
    proposals = {p['id']: p for p in result['review_proposals']}
    for row in manifest['auto_attributed'] + manifest['needs_review']:
        if row['id'] in proposals:
            row['product_warning'] = {k: proposals[row['id']][k] for k in
                                      ('reason', 'disputed_owner', 'possible_brand', 'code')}
    direct = sum(p['reason'] == 'mark_and_code' for p in proposals.values())
    return dict(status='complete', checked=len(result['checks']), direct=direct,
                same_code_only=len(proposals)-direct, seconds=time.monotonic()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True, help='Stage 2 config for this manifest')
    parser.add_argument('--ocr-binary', type=Path, default=Path(__file__).with_name('ocr'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    cfg = read_json(args.config)
    manifest = read_json(args.manifest)
    built = build_stage1_packets(
        cfg['stage1_dir'], context_path=cfg.get('context_path'),
        shortlist_fraction=cfg.get('shortlist_fraction', DEFAULT_SHORTLIST_FRACTION),
        settings=cfg.get('settings'), shared_candidates_path=cfg.get('shared_candidates_path'),
        extra_ids=cfg.get('rescued_ids'), rescue_crops=cfg.get('rescue_crops'),
    )
    ids = [r['id'] for k in ('auto_attributed', 'needs_review', 'rejected', 'invalid') for r in manifest[k]]
    if len(ids) != len(set(ids)) or set(ids) != set(built['embedding_by_id']):
        raise ValueError('Mismatched source album')
    args.output.mkdir(parents=True, exist_ok=False)
    result = audit(manifest, built, args.ocr_binary, args.output, stage1_dir=cfg['stage1_dir'])
    result.update(manifest_sha256=sha256_file(args.manifest), config_sha256=sha256_file(args.config),
                  binary_sha256=sha256_file(args.ocr_binary), total_seconds=time.monotonic()-start)
    with (args.output / 'audit.json').open('x') as out:
        json.dump(result, out, indent=2)
    print(json.dumps(dict(checked=len(result['checks']), flags=sum(c['flag'] for c in result['checks']),
                          text_flags=len(result['text_flags']), seconds=result['total_seconds'])))


if __name__ == '__main__':
    main()
