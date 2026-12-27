"""Event-independent frozen ranking math. No filesystem, labels, or model calls."""
import math
import numpy as np
from logo_score_ranker import (ENCODER, MIN_BANK_STD, additional_candidates,
                               inference_crop_settings, make_features, score)
from text_owner_candidates import owner_scores


def percentile(a):
    a = np.asarray(a, dtype=float)
    out = np.zeros(len(a))
    finite = np.isfinite(a)
    _, inverse, counts = np.unique(a[finite], return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - counts + (counts - 1) / 2) / max(1, len(a) - 1)
    out[finite] = ranks[inverse]
    return out


def _fuse_orders(baseline, hints):
    """Combine reciprocal ranks. Photos without a hint keep their baseline score."""
    scores = {i: 1 / (60 + rank) for rank, i in enumerate(baseline, 1)}
    for rank, i in enumerate(hints, 1):
        scores[i] += 1 / (60 + rank)
    return sorted(baseline, key=lambda i: (-scores[i], i))


def evidence_features(ids,raw,margin,text_cosines,queries,ocr_ids):
    raw=np.asarray(raw,dtype=np.float64);margin=np.asarray(margin,dtype=np.float64);z=np.asarray(text_cosines,dtype=np.float32)
    assert raw.shape==margin.shape and len(raw)==len(ids) and z.shape==(len(ids),len(queries))
    assert np.isfinite(raw).all() and np.isfinite(margin).all() and np.isfinite(z).all()
    owners = sorted({q['owner'] for q in queries})
    v = np.column_stack([z[:, [j for j,q in enumerate(queries) if q['owner']==owner]].max(1)
                         for owner in owners])
    std = v.std(0)
    # Float32 accumulation alone can give constant columns a non-zero std.
    active = (std > 1e-8) & (v.std(0, dtype=np.float64) > 1e-8)
    text = ((v[:,active]-v[:,active].mean(0))/std[active]).max(1) if active.any() else np.zeros(len(ids))
    x=np.column_stack([percentile(raw.max(1)),percentile(margin.max(1)),percentile(text),[int(i in ocr_ids) for i in ids]])/2/np.sqrt(2)
    return x,text


def initial_order(ids,owners,raw,margin,text_cosines,queries,core,ocr_ids,logo_model,ridge):
    assert len(set(ids))==len(ids) and set(core)==set(ids) and set(ocr_ids)<=set(ids)
    raw=np.asarray(raw,dtype=np.float64);margin=np.asarray(margin,dtype=np.float64)
    n = len(ids)
    if raw.shape != (n, len(owners)) or np.abs(raw).max() > 1.00001 or np.abs(margin).max() > 2.00002:
        raise ValueError('Invalid logo evidence')
    x, text = evidence_features(ids, raw, margin, text_cosines, queries, ocr_ids)
    # A z-score needs a nonconstant bank and margins need a competing owner.
    # Keep direct evidence and the ridge ordering when calibration is undefined.
    if n < 2 or len(owners) < 2 or (raw.std(0) <= MIN_BANK_STD).any():
        learned = None
        add = core
    else:
        crop_settings = inference_crop_settings(logo_model)
        learned = score(make_features(raw, margin, raw), logo_model, encoder=ENCODER, crop_settings=crop_settings)
        add = additional_candidates(ids, owners, learned, core, set(), assignment_budget=int(.3*n+.5),
                                    new_photo_budget=int(87*n/349+.5))['observations']
    axis = {i:j for j,i in enumerate(ids)}
    protected = {i for i in ids if core[i]['queued']}
    base = {i: {'names': list(add[i]['names']), 'queued': bool(add[i]['queued'])} for i in ids}
    text_selected = []
    if np.any(text):
        text_hints, _ = owner_scores(text_cosines, queries)
        text_selected = sorted((i for i in ids if not add[i]['queued']),
                               key=lambda i: (-text_hints[axis[i]]['score'], i))[:math.floor(n * .172)]
        for i in text_selected:
            base[i] = {'names': [text_hints[axis[i]]['owner']], 'queued': True}

    # Text hints only fill unqueued photos, so these two pools are disjoint.
    pools = [(text_selected, text)]
    if learned is not None:
        learned_pool = [i for i in ids if add[i]['queued'] and i not in protected]
        pools.append((learned_pool, learned.max(1)))
    priority = {}
    for pool, values in pools:
        ordered = sorted(pool, key=lambda i: (-float(values[axis[i]]), i))
        for rank, i in enumerate(ordered):
            priority[i] = 1 - rank / len(ordered)
    source = sorted(priority, key=lambda i: (-priority[i], i))
    ridge_values = np.column_stack([x, np.ones(n)]) @ ridge
    rr = sorted(set(ids) - protected, key=lambda i: (-float(ridge_values[axis[i]]), i))
    combined = _fuse_orders(rr, source)
    return {'ids':list(ids),'protected':sorted(protected),'order':combined,'candidates':base,'source_order':source,'ridge_order':rr,'evidence':x,'text_scores':text,'learned_scores':learned}


def graph_order(ids,protected,order,pooled,ocr_ids):
    assert set(ocr_ids)<=set(protected) and set(ids)==set(protected)|set(order) and not set(protected)&set(order)
    if not ocr_ids:return None,{'status':'unavailable_no_OCR_anchors'}
    x=np.asarray(pooled,dtype=np.float64);assert x.shape==(len(ids),1536) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4)
    dist=np.maximum(0,2-2*x@x.T);np.fill_diagonal(dist,np.inf);edges=[(i,j) for i in range(len(ids)) for j in sorted(range(len(ids)),key=lambda j:(dist[i,j],ids[j]))[:min(10,len(ids)-1)]]
    if not edges:return list(order),{'status':'baseline_no_neighbors'}
    rr,cc=np.array(edges).T;ds=dist[rr,cc];positive=ds[ds>1e-12]
    if not len(positive):return list(order),{'status':'baseline_zero_distance_bandwidth'}
    bw=float(np.median(positive));w=np.zeros((len(ids),len(ids)));w[rr,cc]=np.exp(-ds/bw);w=np.maximum(w,w.T);degree=w.sum(1)
    if not (degree>0).all():return None,{'status':'unavailable_zero_degree'}
    normalized = w / np.sqrt(degree[:, None] * degree[None, :])
    seed = np.array([1 / len(ocr_ids) if i in ocr_ids else 0 for i in ids])
    f = np.linalg.solve(np.eye(len(ids)) - .8 * normalized, .2 * seed) / np.sqrt(degree)
    assert np.isfinite(f).all()
    value = dict(zip(ids, map(float, f)))
    ranked = sorted(order, key=lambda i: (-value[i], i))
    return _fuse_orders(order, ranked), {'status': 'available', 'scores': value, 'bandwidth': bw, 'anchors': len(ocr_ids)}
