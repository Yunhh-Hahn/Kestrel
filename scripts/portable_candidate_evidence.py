"""Runtime evidence adapter for an arbitrary supplied event; no reference labels."""
import numpy as np
from fast_reference_sort import assemble,canonicalizer
from ocr_reference_candidates import proposals
from logo_score_ranker import pool_logo_scores


def build(rankings,readings,context,queries,texts,text_vectors):
    can=canonicalizer(context);rows=rankings['images'];ids=[r['id'] for r in rows];refs=rankings['references'];owners=[can(r['name']) for r in refs]
    assert len(set(ids))==len(ids) and len(set(owners))==len(owners) and None not in owners
    assert all(r['id']==r['sha256'] for r in rows)
    assert {r['id'] for r in readings['images']}==set(ids)
    assert len(set(texts))==len(texts) and text_vectors.shape==(len(texts),768)
    query_rows=[dict(q,owner=can(q['owner'])) for q in queries];assert all(q['owner'] in owners for q in query_rows)
    axis={text:j for j,text in enumerate(texts)};qv=text_vectors[[axis[q['text']] for q in query_rows]];rv=np.stack([np.load(r['embedding_file'])['features'][0] for r in refs]);raw=[];margin=[];cosine=[];pooled=[]
    for row in rows:
        a=np.load(row['embedding_file'])['features'];assert a.dtype==np.float32 and a.shape==(len(row['boxes']),768) and np.isfinite(a).all();r,m=pool_logo_scores(a@rv.T);raw.append(r);margin.append(m);cosine.append((a@qv.T).max(0));full=[0,0,row['width'],row['height']];assert row['boxes'].count(full)==1;index=row['boxes'].index(full);local=np.delete(a.astype(np.float64),index,axis=0) if len(a)>1 else a.astype(np.float64);mean=local.mean(0);maximum=local.max(0);v=np.concatenate([mean/max(np.linalg.norm(mean),1e-12),maximum/max(np.linalg.norm(maximum),1e-12)]);pooled.append(v/np.linalg.norm(v))
    ocr={'images':[proposals(r,context) for r in readings['images']]};report=assemble([{'id':r['id'],'file':r['file']} for r in rows],rankings,ocr,context,5,.70);core={};guard=set()
    for row in report['images']:
        names={can(v['name']) for field in ['candidates','discoveries'] for v in row['final'].get(field,[]) if v.get('match') in {'YES','UNCERTAIN'} and can(v['name'])}
        core[row['id']]={'names':sorted(names),'queued':bool(row['review_destinations'])}
        for candidate in row['first_pass']['candidates']:
            for source in candidate.get('sources',[]):
                proposal=source.get('proposal',{})
                if source.get('kind')=='ocr_proposal' and proposal.get('tier')=='possible_yes' and proposal.get('sources'):guard.add(row['id'])
    assert guard<={i for i,v in core.items() if v['queued']}
    return {'ids':ids,'owners':owners,'raw':np.asarray(raw,dtype=np.float64),'margin':np.asarray(margin,dtype=np.float64),'text_cosines':np.stack(cosine),'queries':query_rows,'core':core,'ocr_ids':guard},np.stack(pooled),report
