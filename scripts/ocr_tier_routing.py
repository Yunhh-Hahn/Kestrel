"""Keep weak OCR evidence outside the primary review routes."""
import copy


def split(proposals):
    """Validate tiers and partition proposals; missing tiers retain legacy routing."""
    positive, weak = [], []
    for proposal in proposals:
        if not isinstance(proposal, dict):
            raise ValueError('OCR candidate must be an object.')
        tier = proposal.get('tier')
        if tier is None or tier == 'possible_yes':
            positive.append(proposal)
        elif tier == 'possible_no':
            weak.append(proposal)
        else:
            raise ValueError('Unknown OCR candidate tier.')
    return positive, weak


def add_backup(parsed, name, evidence):
    """Retain one optional entry per owner without authorizing a destination."""
    backups = parsed.setdefault('possible_no_candidates', [])
    saved = next((c for c in backups if c['name'] == name), None)
    if saved is None:
        saved = dict(name=name, match='POSSIBLE_NO', sources=[])
        backups.append(saved)
        backups.sort(key=lambda c: c['name'])
    if evidence not in saved['sources']:
        saved['sources'].append(copy.deepcopy(evidence))


def attach_backups(parsed, primary, name):
    """Carry optional evidence when independent support establishes a primary entry."""
    backups = parsed.get('possible_no_candidates', [])
    for backup in backups:
        if backup['name'] == name:
            primary.setdefault('sources', []).extend(copy.deepcopy(backup['sources']))
    if backups:
        parsed['possible_no_candidates'] = [c for c in backups if c['name'] != name]


def weak_only(decision, max_depth=8, max_nodes=1000):
    """Recognize old UNCERTAIN entries supported only by explicit weak OCR leaves."""
    remaining = max_nodes

    def consume():
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise ValueError('Preserved OCR provenance exceeds the supported bounds.')

    def visit(node, depth):
        consume()
        if depth > max_depth:
            raise ValueError('Preserved OCR provenance exceeds the supported bounds.')
        if (not isinstance(node, dict) or not isinstance(node.get('sources', []), list)
                or not isinstance(node.get('match'), (str, type(None)))):
            raise ValueError('Preserved OCR provenance is malformed.')
        sources = node.get('sources', [])
        weak = node.get('match') in {'UNCERTAIN', 'POSSIBLE_NO'} and bool(sources)
        for source in sources:
            consume()
            if not isinstance(source, dict):
                raise ValueError('Preserved OCR provenance is malformed.')
            if source.get('kind') == 'ocr_proposal':
                if not isinstance(source.get('proposal'), dict):
                    raise ValueError('Preserved OCR provenance is malformed.')
                positive, _ = split([source['proposal']])
                weak = weak and not positive
            elif source.get('kind') == 'preserved_candidate':
                child_weak = visit(source.get('prior_decision'), depth + 1)
                weak = weak and child_weak
            else:
                weak = False
        return weak

    return visit(decision, 0)


def backup_summary(images):
    """Count standalone optional entries separately from primary review workload."""
    counts = [len((r.get('final') or {}).get('possible_no_candidates', [])) for r in images]
    return dict(possible_no_photos=sum(n > 0 for n in counts), possible_no_assignments=sum(counts))
