"""Strict cached-feature contracts and frozen text-backup ranking math."""
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from export_reference_candidates import destinations
from reference_retrieval import MODEL,REVISION,PREPROCESS,crop_boxes

CLAIM='unassigned photo ranked by sponsor-name similarity; no company proposed'


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):value.update(chunk)
    return value.hexdigest()


def read(path):return json.loads(Path(path).read_text())
def path(value,base):return str((base/Path(value)).resolve())


def queries(context):
    names=[r['name']for r in context['sponsors']]
    if not names or any(not isinstance(n,str)or not n.strip()for n in names)or len(set(names))!=len(names):raise ValueError('Canonical sponsors must be nonempty and distinct.')
    rows=[dict(owner=n,group='names',text=f'this is a photo of the {n} logo.'.lower())for n in names]
    for product,owner in context.get('product_mappings',{}).items():
        if not isinstance(product,str)or not product.strip()or owner not in names:raise ValueError('Invalid supplied product or owner.')
        rows.append(dict(owner=owner,group='products',text=f'this is a photo of {product}.'.lower()))
    return sorted({(r['owner'],r['text']):r for r in rows}.values(),key=lambda r:(r['group'],r['owner'],r['text']))


def source_rows(review,source,review_path,source_path,context_path):
    if 'local_review'in review:raise ValueError('Local/manual review sources are unsupported.')
    rows=review['images'];by_id={r['id']:r for r in source['images']}
    if not rows or len({r['id']for r in rows})!=len(rows)or len(by_id)!=len(source['images'])or set(by_id)!={r['id']for r in rows}:raise ValueError('Cohort IDs differ or repeat.')
    for row in rows:
        if row.get('reviewed')is not False or any(k in row for k in ('local_review','manual_review','manually_reviewed','human_review')):raise ValueError('Only automatic unreviewed manifests are supported.')
        if not isinstance(row.get('final'),dict):raise ValueError('An automatic fast-review final decision is required.')
        if not re.fullmatch('[0-9a-f]{64}',row['id']):raise ValueError('Original IDs must be SHA256 values.')
        if path(row['file'],review_path.parent)!=path(by_id[row['id']]['file'],source_path.parent):raise ValueError('Original paths differ.')
        if row['review_destinations']!=destinations(row['final']):raise ValueError('Source destinations differ from canonical routing.')
        if not row['review_destinations']and row['final'].get('shared_event_branding')is not None and row['final'].get('shared_event_branding')is not False:raise ValueError('Unassigned shared status is unsupported.')
    bound=review_path.with_name('binding.json');provenance=review.get('provenance',{})
    if source.get('review_manifest_sha256',sha(review_path))!=sha(review_path)or source.get('context_sha256',sha(context_path))!=sha(context_path):raise ValueError('Feature source review/context binding differs.')
    if provenance.get('binding_sha256'):
        if sha(bound)!=provenance['binding_sha256']or read(bound)['context_sha256']!=sha(context_path):raise ValueError('Review context binding differs.')
        context_binding={str(bound):sha(bound)}
    elif source.get('review_manifest_sha256')==sha(review_path)and source.get('context_sha256')==sha(context_path):context_binding={}
    else:raise ValueError('Supply the bound review binding or an explicit feature manifest binding review/context hashes.')
    return [dict(r,file=path(r['file'],review_path.parent))for r in rows],by_id,context_binding


def load_cache(row,source,base):
    key=row['id'];feature=row.get('embedding_file',row.get('feature_file',row.get('npz')))
    if not isinstance(feature,str)or not feature:raise ValueError('Missing cached feature path. Image encoding is unavailable.')
    npz=path(feature,base)
    side=path(row.get('sidecar',str(Path(npz).with_suffix('.json'))),base);metadata=read(side)
    if Path(npz).with_suffix('.json')!=Path(side):raise ValueError('Feature must use its own adjacent sidecar.')
    expected={'model':MODEL,'revision':REVISION,'preprocess':PREPROCESS}
    if metadata.get('sha256')!=key or any(metadata.get(k)!=v for k,v in expected.items()):raise ValueError('Cache source/model revision differs.')
    if any(source.get(k,source.get('model_revision')if k=='revision'else None)not in(None,v)for k,v in expected.items()):raise ValueError('Feature source signature differs.')
    if source.get('model_revision',REVISION)!=REVISION:raise ValueError('Feature source model revision differs.')
    boxes=metadata['boxes'];width=row.get('width',boxes[0][2]);height=row.get('height',boxes[0][3])
    policies=[dict(scales=scales,overlap=.25)for scales in ([.5,.25],[.5])if boxes==[list(b)for b in crop_boxes(width,height,scales,.25)]]
    declared=source.get('crop_settings')
    if (declared is not None and declared not in policies)or (declared is None and len(policies)!=1):raise ValueError('Unsupported or ambiguous crop policy.')
    policy=declared or policies[0]
    if row.get('boxes',boxes)!=boxes or row.get('sha256',key)!=key:raise ValueError('Feature row identity/crops differ.')
    if 'decoder'in row and row['decoder']!=metadata.get('decoder'):raise ValueError('Decoder binding differs.')
    if source.get('runtime',metadata['runtime'])!=metadata['runtime']or not {'transformers','torch','Pillow','torchvision'}<=metadata['runtime'].keys():raise ValueError('Cache runtime differs or is incomplete.')
    if Path(side).stem!=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest():raise ValueError('Sidecar settings key differs.')
    hashes={npz:sha(npz),side:sha(side)}
    if row.get('npz_sha256',hashes[npz])!=hashes[npz]or row.get('sidecar_sha256',hashes[side])!=hashes[side]:raise ValueError('Selected cache hash differs.')
    with np.load(npz,allow_pickle=False)as archive:array=archive['features']
    if array.shape!=(len(boxes),768)or array.dtype!=np.float32 or not np.isfinite(array).all()or not np.allclose(np.linalg.norm(array,axis=1),1,atol=1e-4,rtol=0):raise ValueError('Invalid normalized float32 crop vectors.')
    return array,dict(id=key,file=path(row['file'],base),crop_settings=policy,runtime=metadata['runtime'],decoder=metadata.get('decoder'),hashes=hashes)


def rank(cosine):
    values=np.asarray(cosine,np.float64);mean=values.mean(0);std=values.std(0,ddof=0);active=std>1e-8
    if not active.any():raise ValueError('All text queries are inactive. No similarity-ranked backup can be produced.')
    z=np.full_like(values,-np.inf);z[:,active]=(values[:,active]-mean[active])/std[active]
    return [dict(score=float(z[i,j])if active.any()else None,raw_cos=float(values[i,j])if active.any()else None,best_query=int(j)if active.any()else None)
        for i,j in enumerate(np.argmax(z,axis=1))],dict(mean=mean.tolist(),std=std.tolist(),inactive_queries=np.flatnonzero(~active).tolist())


def backup(rows,scores,budget):
    if isinstance(budget,bool)or not math.isfinite(budget)or not 0<budget<=100:raise ValueError('Budget percent must be finite and greater than zero through 100.')
    ranked=sorted([(row,score)for row,score in zip(rows,scores)if not row['review_destinations']],key=lambda pair:(pair[1]['score']is None,-pair[1]['score']if pair[1]['score']is not None else 0,pair[0]['id']))
    selected=[]
    for row,score in ranked[:math.ceil(len(ranked)*budget/100)]:
        parsed=dict(candidates=[],discoveries=[],shared_event_branding=row['final'].get('shared_event_branding'),unresolved_claims=[CLAIM])
        routes=destinations(parsed)
        if len(routes)!=1 or any(r.startswith('Candidates/')for r in routes):raise ValueError('Backup needs one neutral canonical destination.')
        selected.append(dict(id=row['id'],file=row['file'],status='candidate_review',reviewed=False,first_pass=parsed,final=dict(parsed),review_destinations=routes,text_backup=score))
    return selected,len(ranked)
