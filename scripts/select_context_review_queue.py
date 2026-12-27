"""Select candidate reviews from a saved graph ranking, event context and cached OCR.

No labels or image inference are used. Deferred photos are not confirmed negatives.
Context names are review hints, never confirmed company assignments.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
import unicodedata
from pathlib import Path

DEFAULT_REVIEW_FRACTION = 0.35

# Preserve the frozen context-name-promotion-v1 matching semantics.
def tokens(s,fold=False):
 s=unicodedata.normalize('NFKC',s)
 return re.findall(r'\w+',s.casefold() if fold else s)
def extract(c):
 rows={}
 def add(name,source):
  if isinstance(name,str) and tokens(name):rows.setdefault(name,[]).append(source)
 for field in ['sponsors','partners']:
  for r in c.get(field,[]):add(r.get('name') if isinstance(r,dict) else r,field)
 for field in ['aliases','name_equivalents']:
  for a,b in c.get(field,{}).items():add(a,field);add(b,field)
 for r in c.get('event_facts',[]):
  if isinstance(r,dict):add(r.get('organization'),'event_facts.organization')
 for field in ['known_event_facts','event_facts']:
  for fact in c.get(field,[]):
   if isinstance(fact,str):
    for word in re.findall(r'\b[A-Z][A-Z0-9]{2,}\b',fact):add(word,field+'.acronym')
 excluded={tuple(tokens(x,True)) for f in ['host_names','event_stations'] for x in c.get(f,[])}
 return [{'name':n,'sources':s,'case_sensitive':n.isupper(),'role':'candidate_only'} for n,s in sorted(rows.items()) if tuple(tokens(n,True)) not in excluded]
def matches(text,entry):
 fold=not entry['case_sensitive'];a=tokens(text,fold);b=tokens(entry['name'],fold)
 return any(a[k:k+len(b)]==b for k in range(len(a)-len(b)+1))

def validate_context(context):
    for field in ['sponsors', 'partners']:
        values = context.get(field, [])
        if not isinstance(values, list) or any(
            not isinstance(v if isinstance(v, str) else v.get('name') if isinstance(v, dict) else None, str)
            for v in values
        ):
            raise ValueError(f'{field} must be a list of names or named objects')
    for field in ['aliases', 'name_equivalents']:
        values = context.get(field, {})
        if not isinstance(values, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in values.items()):
            raise ValueError(f'{field} must map names to names')
    for field in ['host_names', 'event_stations', 'known_event_facts']:
        values = context.get(field, [])
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
            raise ValueError(f'{field} must be a list of strings')
    facts = context.get('event_facts', [])
    if not isinstance(facts, list) or any(not isinstance(v, (str, dict)) for v in facts):
        raise ValueError('event_facts must be a list of strings or objects')
    for fact in facts:
        if isinstance(fact, dict) and 'organization' in fact and not isinstance(fact['organization'], str):
            raise ValueError('event_facts.organization must be a name')


def select(ranking, context, ocr, fraction):
    if not 0 < fraction <= 1:
        raise ValueError('Review fraction must be in (0, 1]')
    ids = ranking['ids']
    core = ranking['protected']
    tail = ranking['graph_order']
    for name, values in [('ids', ids), ('protected', core), ('graph_order', tail)]:
        if not all(isinstance(x, str) for x in values) or len(set(values)) != len(values):
            raise ValueError(f'{name} must contain unique string IDs')
    if set(core) & set(tail) or set(core) | set(tail) != set(ids):
        raise ValueError('Protected IDs and graph order must partition the album')
    rows = ocr['images']
    ocr_ids = [r['id'] for r in rows]
    if len(ocr_ids) != len(set(ocr_ids)) or set(ocr_ids) != set(ids):
        raise ValueError('OCR IDs must match the album exactly')
    # Never fail logo-dense albums (>35% protected); expand the queue to keep all protected photos.
    tail_budget = max(0, math.floor(fraction * len(ids)) - len(core))
    validate_context(context)
    entries = extract(context)
    if not entries:
        raise ValueError('Context produced no candidate names')
    matched = {}
    for row in rows:
        if row.get('source_sha256') != row['id']:
            raise ValueError('OCR source SHA256 must match its photo ID')
        if row.get('error') or row.get('status') in ['failed', 'error'] or not row.get('rotations'):
            raise ValueError(f"Failed or incomplete OCR for {row['id']}")
        for rotation in row['rotations']:
            if rotation.get('error') or rotation.get('status') in ['failed', 'error']:
                raise ValueError(f"Failed OCR rotation for {row['id']}")
        lines = [t['text'] for rotation in row['rotations'] for t in rotation['text']]
        names = [e['name'] for e in entries if any(matches(t, e) for t in lines)]
        if names:
            matched[row['id']] = names
    order = [i for i in tail if i in matched] + [i for i in tail if i not in matched]
    review = core + order[:tail_budget]
    deferred = order[tail_budget:]
    return {
        'schema': 'surge-context-review-queue-v1',
        'policy': 'protected_core_graph_order_exact_context_promotion',
        'status': 'human_review_required',
        'review_fraction_requested': fraction,
        'input_count': len(ids), 'review_count': len(review),
        'protected_count': len(core),
        'review_order': review, 'deferred_order': deferred,
        'review_ids': sorted(review), 'deferred_ids': sorted(deferred),
        'candidate_name_hints': matched,
        'context_entries': entries,
        'limits': ['Deferred is not definitive no', 'Name hints are not company assignments',
                   'No calibrated confidence or independent validation is claimed',
                   'Policy evaluated only on exposed development events'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['ranking', 'context', 'ocr', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--context-sha256', required=True, help='Expected context digest from the upstream run configuration')
    parser.add_argument('--event-key', help='Select an event from a multi-event ranking file')
    parser.add_argument('--review-fraction', type=float, default=DEFAULT_REVIEW_FRACTION)
    args = parser.parse_args()
    started = time.perf_counter()
    payloads = {name: getattr(args, name).read_bytes() for name in ['ranking', 'context', 'ocr']}
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in payloads.items()}
    if hashes['context'] != args.context_sha256:
        raise ValueError('Context differs from the expected upstream configuration')
    data = {name: json.loads(raw) for name, raw in payloads.items()}
    ranking = data['ranking'][args.event_key] if args.event_key else data['ranking']
    for name in ('context', 'ocr'):
        key = f'{name}_sha256'
        if key in ranking and ranking[key] != hashes[name]:
            raise ValueError(f'{name} differs from the ranking input')
    result = select(ranking, data['context'], data['ocr'], args.review_fraction)
    result['inputs'] = {name: {'path': str(getattr(args, name).resolve()), 'sha256': sha}
                        for name, sha in hashes.items()}
    result['ocr_settings'] = data['ocr'].get('settings')
    result['ocr_executable_sha256'] = data['ocr'].get('executable_sha256')
    result['python_version'] = sys.version
    result['unicode_version'] = unicodedata.unidata_version
    result['event_key'] = args.event_key
    result['code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['seconds'] = time.perf_counter() - started
    # Exclusive creation preserves previous results and rejects accidental reruns.
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: result[k] for k in ['input_count', 'review_count', 'seconds']}))


if __name__ == '__main__':
    main()
