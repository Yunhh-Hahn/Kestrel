"""Runtime evidence adapter for an arbitrary supplied event; no reference labels."""
import numpy as np
from fast_reference_sort import assemble, canonicalizer
from ocr_reference_candidates import proposals
from logo_score_ranker import pool_logo_scores


def _features(row):
    with np.load(row['embedding_file'], allow_pickle=False) as archive:
        return archive['features']


def build(rankings,readings,context,queries,texts,text_vectors):
    can = canonicalizer(context)
    rows = rankings['images']
    ids = [r['id'] for r in rows]
    refs = rankings['references']
    groups = {}
    for index, ref in enumerate(refs):
        owner = can(ref['name'])
        if owner is None:
            raise ValueError('Unknown reference owner')
        groups.setdefault(owner, []).append(index)
    owners = list(groups)
    assert len(set(ids)) == len(ids)
    assert all(r['id']==r['sha256'] for r in rows)
    assert {r['id'] for r in readings['images']}==set(ids)
    assert len(set(texts))==len(texts) and text_vectors.shape==(len(texts),768)
    query_rows = [dict(q, owner=can(q['owner'])) for q in queries]
    if any(q['owner'] is None for q in query_rows):
        raise ValueError('Unknown text query owner')
    axis = {text: j for j, text in enumerate(texts)}
    qv = text_vectors[[axis[q['text']] for q in query_rows]]
    rv = np.stack([_features(r)[0] for r in refs])
    raw, margin, cosine, pooled = [], [], [], []
    for row in rows:
        a = _features(row)
        assert a.dtype == np.float32 and a.shape == (len(row['boxes']), 768) and np.isfinite(a).all()
        # Compete against other owners on each tile, never another variant of the same logo.
        tiles = a @ rv.T
        if len(groups) != len(refs):
            tiles = np.column_stack([tiles[:, indices].max(1) for indices in groups.values()])
        if len(owners) == 1:
            r, m = tiles.max(0), np.zeros(1)
        else:
            r, m = pool_logo_scores(tiles)
        raw.append(r)
        margin.append(m)
        cosine.append((a @ qv.T).max(0))
        full = [0, 0, row['width'], row['height']]
        assert row['boxes'].count(full) == 1
        index = row['boxes'].index(full)
        local = a.astype(np.float64)
        if len(a) > 1:
            local = np.delete(local, index, axis=0)
        mean, maximum = local.mean(0), local.max(0)
        v = np.concatenate([mean/max(np.linalg.norm(mean),1e-12), maximum/max(np.linalg.norm(maximum),1e-12)])
        pooled.append(v/np.linalg.norm(v))
    ocr = {'images': [proposals(r, context) for r in readings['images']]}
    report = assemble([{'id': r['id'], 'file': r['file']} for r in rows], rankings, ocr, context, 5, .70)
    core, guard = {}, set()
    for row in report['images']:
        names = {owner for field in ('candidates', 'discoveries') for v in row['final'].get(field, [])
                 if v.get('match') in {'YES', 'UNCERTAIN'} and (owner := can(v['name']))}
        core[row['id']]={'names':sorted(names),'queued':bool(row['review_destinations'])}
        for candidate in row['first_pass']['candidates']:
            for source in candidate.get('sources',[]):
                proposal=source.get('proposal',{})
                if source.get('kind')=='ocr_proposal' and proposal.get('tier')=='possible_yes' and proposal.get('sources'):guard.add(row['id'])
    assert guard<={i for i,v in core.items() if v['queued']}
    return {'ids':ids,'owners':owners,'raw':np.asarray(raw,dtype=np.float64),'margin':np.asarray(margin,dtype=np.float64),'text_cosines':np.stack(cosine),'queries':query_rows,'core':core,'ocr_ids':guard},np.stack(pooled),report
