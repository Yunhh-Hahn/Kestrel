"""Plan adaptive candidate review; create image files only with an explicit mode."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

# Only the event-agnostic shared-merchandise folder name is built in; sponsor names come from event context.
DISPLAY = {
    'everysponsor': 'Every sponsor',
}
LOCAL_REVIEW_FORMAT = 'surge-local-photo-review-v1'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def safe_name(name, display_map=None):
    if not isinstance(name, str) or not name.strip() or len(name) > 160:
        raise ValueError('Candidate needs a short nonempty name')
    name = name.strip()
    if any(c in name for c in '/\\:') or name in {'.', '..'} or any(ord(c) < 32 for c in name):
        raise ValueError('Unsafe candidate name: ' + repr(name))
    normalized = re.sub(r'[^a-z0-9]', '', name.casefold())
    if not normalized:
        raise ValueError('Candidate name needs letters or numbers')
    display = (display_map or DISPLAY).get(normalized, DISPLAY.get(normalized, name))
    if display.rstrip(' .') != display or normalized in {'con', 'prn', 'aux', 'nul'} or re.fullmatch(r'(com|lpt)[1-9]', normalized):
        raise ValueError('Unsafe candidate name: ' + repr(name))
    return display


def destinations(parsed):
    if parsed is None:
        return []
    if not isinstance(parsed, dict):
        raise ValueError('Parsed decisions must be an object or null')
    matches = [r for r in [*parsed.get('candidates', []), *parsed.get('discoveries', [])]
               if r.get('match') in {'YES', 'UNCERTAIN'} and r.get('name')]
    names = {safe_name(r['name']) for r in matches}
    shared = parsed.get('shared_event_branding')
    def advisory(folders):
        if parsed.get('possible_shared_event_branding')is True and 'Every sponsor'not in folders:
            folders.append('Review possible Every sponsor')
        return folders
    if shared is True:
        folders = ['Every sponsor']
        if names - {'Every sponsor'} or parsed.get('unresolved_claims'):
            folders.append('Review shared conflicts')
        return advisory(folders)
    if shared is not False and shared is not None:
        # Invalid flags cannot authorize a sponsor-specific destination.
        return advisory(['Review shared conflicts'] if names or parsed.get('unresolved_claims') else [])
    folders = [str(Path('Candidates') / name) for name in sorted(names)]
    if shared is None and (names or parsed.get('unresolved_claims')):
        # Unknown shared status needs review, but is not evidence of a shared grid.
        folders.append('Review shared conflicts')
    if shared is False and parsed.get('unresolved_claims'):
        folders.append('Review unresolved claims')
    return advisory(folders)


def human_reviewed(row, predictions):
    """Recognize a saved local human decision, not a legacy model review flag."""
    local = predictions.get('local_review')
    return (isinstance(local, dict) and local.get('format') == LOCAL_REVIEW_FORMAT
            and isinstance(local.get('binding'), dict)
            and local['binding'].get('format') == LOCAL_REVIEW_FORMAT
            and row.get('reviewed') is True and row.get('status') == 'manual_review_saved'
            and isinstance(row.get('review'), dict))


def accepted_destinations(row, reviewed):
    """Route saved YES decisions only. Fail before output on unresolved shared state."""
    if not reviewed:
        return [], 'no_explicit_human_review'
    parsed = row.get('final')
    if not isinstance(parsed, dict):
        raise ValueError('Accepted-only export needs a final human decision: ' + row['id'])
    shared = parsed.get('shared_event_branding')
    if type(shared) is not bool:
        raise ValueError('Accepted-only export needs an explicit shared decision: ' + row['id'])
    names = set()
    for candidate in [*parsed.get('candidates', []), *parsed.get('discoveries', [])]:
        match = candidate.get('match')
        if match not in {'YES', 'NO', 'UNCERTAIN', 'POSSIBLE_NO'}:
            raise ValueError('Accepted-only export has an invalid company decision: ' + row['id'])
        if match == 'YES':
            names.add(safe_name(candidate.get('name')))
    if shared:
        if names - {'Every sponsor'}:
            raise ValueError('Accepted-only export has conflicting shared and company decisions: ' + row['id'])
        return ['Every sponsor'], 'accepted_shared'
    if 'Every sponsor' in names:
        raise ValueError('Accepted-only export needs shared branding true for Every sponsor: ' + row['id'])
    return [str(Path('Candidates') / name) for name in sorted(names)], 'accepted_company' if names else 'no_accepted_company'


def export(predictions_path, output, mode='manifest', accepted_only=False, include_possible_no=False):
    if mode not in {'manifest', 'symlink', 'copy'}:
        raise ValueError('Mode must be manifest, symlink, or copy')
    if type(accepted_only) is not bool:
        raise ValueError('accepted_only must be a boolean')
    if type(include_possible_no) is not bool:
        raise ValueError('include_possible_no must be a boolean')
    if accepted_only and include_possible_no:
        raise ValueError('Accepted-only export cannot include possible-no review evidence')
    predictions_path, output = Path(predictions_path).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError('Output must be a new directory; existing directories are never changed')
    source_bytes = predictions_path.read_bytes()
    predictions = json.loads(source_bytes)
    photos, copies, seen = [], [], set()
    for row in predictions['images']:
        identity = row['id']
        if not isinstance(identity, str) or not re.fullmatch(r'[a-f0-9]{64}', identity):
            raise ValueError('Photo ID must be a lowercase SHA256 hash')
        if identity in seen:
            raise ValueError('Duplicate photo ID: ' + identity)
        seen.add(identity)
        source = Path(row['file']).expanduser()
        if not source.is_absolute():
            source = predictions_path.parent / source
        source = source.resolve(strict=True)
        if not source.is_file() or digest(source) != identity:
            raise ValueError('Source bytes differ from photo ID: ' + identity)
        parsed = row.get('final')
        reviewed = human_reviewed(row, predictions)
        if accepted_only:
            folders, reason = accepted_destinations(row, reviewed)
        else:
            folders = destinations(parsed)
            if include_possible_no and not reviewed and not folders and isinstance(parsed, dict):
                weak = parsed.get('possible_no_candidates', [])
                if not isinstance(weak, list) or any(
                        not isinstance(candidate, dict) or candidate.get('match') != 'POSSIBLE_NO'
                        for candidate in weak):
                    raise ValueError('Possible-no review needs a list of POSSIBLE_NO decisions')
                if weak:
                    folders = ['Review possible no']
        suffix = source.suffix.lower()
        if not re.fullmatch(r'\.[a-z0-9]{1,10}', suffix):
            suffix = '.photo'
        paths = [str(Path(folder) / (identity + suffix)) for folder in folders]
        photos.append(dict(id=identity, source_file=str(source), source_sha256=identity,
                           status=row.get('status'), reviewed=reviewed,
                           raw_decisions=parsed, destinations=paths, materialized=False,
                           evidence={k: v for k, v in row.items() if k not in {'first_pass', 'final'}},
                           first_pass=row.get('first_pass')))
        if accepted_only:
            photos[-1]['acceptance'] = dict(included=bool(folders), reason=reason)
        copies.extend(dict(id=identity, source_file=str(source), destination=p,
                           mode=mode, materialized=False) for p in paths)
    manifest = dict(format='surge-reference-candidates-v1', mode=mode, predictions_file=str(predictions_path),
                    predictions_sha256=hashlib.sha256(source_bytes).hexdigest(),
                    config=predictions.get('config'), summary=predictions.get('summary'),
                    discoveries=predictions.get('discoveries'), photos=photos, copies=copies,
                    policy='YES and UNCERTAIN candidates require manual review. Confirmed shared branding stays outside brand folders. Unknown shared status retains candidates plus conflict review.')
    if accepted_only:
        manifest.update(accepted_only=True, local_review=predictions.get('local_review'),
                        policy='Only explicit local human review decisions with YES company labels or resolved shared-only routing authorize images. All source decisions remain metadata. Human review is not independent truth.')
    if include_possible_no:
        manifest.update(include_possible_no=True,
                        possible_no_review_photos=sum(
                            any(Path(path).parts[0] == 'Review possible no' for path in photo['destinations'])
                            for photo in photos))
        manifest['policy'] += ' Optional possible-no evidence sends otherwise unqueued photos to one neutral review lane. Weak company names do not authorize sponsor folders.'
    output.mkdir(parents=True, exist_ok=False)
    (output / '.reference-candidates-export.json').write_text(json.dumps({'format': manifest['format']}) + '\n')
    for entry in copies:
        if mode == 'manifest':
            continue
        target = output / entry['destination']
        if not target.resolve().is_relative_to(output.resolve()):
            raise ValueError('Copy destination escapes output')
        target.parent.mkdir(parents=True, exist_ok=True)
        if mode == 'copy':
            shutil.copyfile(entry['source_file'], target)
        else:
            target.symlink_to(entry['source_file'])
        if digest(target) != entry['id']:
            raise ValueError('Copied bytes differ from photo ID: ' + entry['id'])
        entry['sha256'] = entry['id']
        entry['materialized'] = True
    for photo in photos:
        photo['materialized'] = mode != 'manifest' and bool(photo['destinations'])
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mode', choices=['manifest', 'symlink', 'copy'], default='manifest',
                        help='Default: manifest only; image creation requires an explicit mode')
    parser.add_argument('--accepted-only', action='store_true',
                        help='Export saved local human YES labels or shared-only decisions. Unknown or conflicting accepted shared decisions fail before output.')
    parser.add_argument('--include-possible-no', action='store_true',
                        help='Send otherwise unqueued weak-evidence photos to one neutral review lane. Does not accept company labels; incompatible with --accepted-only.')
    args = parser.parse_args()
    result = export(args.predictions, args.output, mode=args.mode, accepted_only=args.accepted_only,
                    include_possible_no=args.include_possible_no)
    print(json.dumps({'photos': len(result['photos']), 'planned_destinations': len(result['copies']),
                      'materialized_images': sum(r['materialized'] for r in result['copies']),
                      'manifest': str(args.output.absolute() / 'manifest.json')}))


if __name__ == '__main__':
    main()
