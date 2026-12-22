"""Possible shared-item review from supplied crop references and cached target features."""
import json
from pathlib import Path
import re

import numpy as np

from image_decode import decoder_identity, open_rgb
from reference_retrieval import MODEL,REVISION,PREPROCESS,digest


def gallery(path):
    path=Path(path).resolve();data=json.loads(path.read_text())
    if set(data)!={'references'}or not isinstance(data['references'],list)or not data['references']:
        raise ValueError('Shared gallery requires a nonempty references list.')
    references=[]
    for supplied in data['references']:
        ref=dict(supplied)
        ref['file']=str((path.parent/ref['file']).resolve(strict=True))
        actual=digest(ref['file'])
        if ref.get('sha256',actual)!=actual:raise ValueError('Shared crop bytes differ from declared hash.')
        ref['sha256']=actual
        if not isinstance(ref.get('source_id'),str)or not re.fullmatch('[0-9a-f]{64}',ref['source_id']):
            raise ValueError('Shared references require the original source SHA256 ID.')
        if ref.get('embedding_file'):
            ref['embedding_file']=str((path.parent/ref['embedding_file']).resolve(strict=True))
            if not ref.get('embedding_sha256')or digest(ref['embedding_file'])!=ref['embedding_sha256']:
                raise ValueError('Shared reference vector hash differs.')
            sidecar=Path(ref['embedding_file']).with_suffix('.json')
            if not ref.get('embedding_metadata_sha256')or digest(sidecar)!=ref['embedding_metadata_sha256']:
                raise ValueError('Shared reference metadata hash differs.')
        references.append(ref)
    if len({r['sha256']for r in references})!=len(references):raise ValueError('Duplicate shared crop.')
    return references


def assets(references):
    result={}
    for row in references:
        result[row['file']]=digest(row['file'])
        if row.get('embedding_file'):
            path=Path(row['embedding_file']);result[str(path)]=digest(path);result[str(path.with_suffix('.json'))]=digest(path.with_suffix('.json'))
    return result


def feature_assets(rankings):
    result={}
    for row in rankings['images']:
        path=Path(row.get('embedding_file',row.get('feature_file',''))).resolve(strict=True)
        result[str(path)]=digest(path);result[str(path.with_suffix('.json'))]=digest(path.with_suffix('.json'))
    return result


def features(row,runtime=None,reference=False):
    path=Path(row.get('embedding_file',row.get('feature_file','')))
    meta=json.loads(path.with_suffix('.json').read_text())
    if (meta.get('model'),meta.get('revision'),meta.get('preprocess'))!=(MODEL,REVISION,PREPROCESS):
        raise ValueError('Shared advisory feature model or preprocessing differs.')
    if meta.get('sha256')!=row.get('sha256',row.get('id'))or meta.get('boxes')!=row.get('boxes'):
        raise ValueError('Shared advisory source or crop boxes differ.')
    if not isinstance(meta.get('runtime'),dict)or not meta['runtime']or(runtime is not None and meta['runtime']!=runtime):
        raise ValueError('Shared advisory feature runtime differs or is missing.')
    if row.get('file') and Path(row['file']).is_file():
        if meta.get('decoder') != decoder_identity(row['file']):
            raise ValueError('Shared advisory image decoder differs.')
    boxes=meta['boxes'];width=row.get('width');height=row.get('height')
    if (not isinstance(boxes,list)or not boxes or type(width)is not int or type(height)is not int
            or any(not isinstance(b,list)or len(b)!=4 or any(type(v)is not int for v in b)
                   or not(0<=b[0]<b[2]<=width and 0<=b[1]<b[3]<=height)for b in boxes)):
        raise ValueError('Invalid shared advisory crop coordinates.')
    if reference and boxes!=[[0,0,width,height]]:raise ValueError('Encode shared cropped items as one full crop.')
    with np.load(path,allow_pickle=False)as archive:values=archive['features']
    if (values.ndim!=2 or values.shape[0]!=len(boxes)or values.shape[1]!=768
            or not np.issubdtype(values.dtype,np.floating)or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values,axis=1),1,rtol=0,atol=.002)):
        raise ValueError('Invalid normalized shared advisory feature array.')
    return values,meta['runtime']


def prepare(references,cache,model_path=None,device='auto'):
    """Reuse explicit vectors, or encode only missing shared reference crops."""
    prepared=[];encoder=None;encoded=0;cache_hits=0
    for source in references:
        row=dict(source)
        with open_rgb(row['file'])as image:width,height=image.size
        row.update(width=width,height=height,boxes=[[0,0,width,height]])
        decoder=decoder_identity(row['file'])
        if decoder is not None:row['decoder']=decoder
        if not row.get('embedding_file'):
            from reference_retrieval import Encoder,embeddings,embedding_cache_path
            if encoder is None:encoder=Encoder(model_path,device=device)
            _,hit=embeddings(row,row['boxes'],encoder,cache)
            row['embedding_file']=str(embedding_cache_path(row,row['boxes'],encoder,cache)[0])
            row['embedding_sha256']=digest(row['embedding_file'])
            row['embedding_metadata_sha256']=digest(Path(row['embedding_file']).with_suffix('.json'))
            cache_hits+=int(hit);encoded+=int(not hit)
        else:cache_hits+=1
        features(row,reference=True);prepared.append(row)
    return prepared,{'encoded_shared_reference_images':encoded,'reference_cache_hits':cache_hits,'encoded_target_images':0}


def match(rankings,references,threshold=.70):
    if (rankings.get('model'),rankings.get('model_revision'),rankings.get('preprocess'))!=(MODEL,REVISION,PREPROCESS):
        raise ValueError('Shared advisory target model or preprocessing differs.')
    vectors=[];runtime=None
    for ref in references:
        values,current=features(ref,runtime,reference=True)
        runtime=current;vectors.append(values[0])
    results={}
    for target in rankings['images']:
        values,_=features(target,runtime)
        matches=[]
        for ref,vector in zip(references,vectors):
            if target['id']in {ref['source_id'],ref['sha256']}:continue
            if values.shape[1]!=vector.shape[0]:raise ValueError('Shared advisory feature dimensions differ.')
            scores=values@vector;best=int(np.argmax(scores));score=float(scores[best])
            matches.append({'similarity':score,'target_crop':target['boxes'][best],'target_crop_index':best,
                'reference_file':ref['file'],'reference_sha256':ref['sha256'],'reference_source_id':ref['source_id'],
                'score_semantics':'Raw max-crop cosine; not a probability or a verified shared classification.',
                'background_correction_applied':False})
        matches.sort(key=lambda m:(-m['similarity'],m['reference_sha256']))
        results[target['id']]={'possible':bool(matches and matches[0]['similarity']>=threshold),
                              'matches':matches,'self_excluded_references':len(references)-len(matches)}
    return results
