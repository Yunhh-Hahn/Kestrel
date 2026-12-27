"""Optional logo-score ranking. Scores are review evidence, not probabilities.

The caller supplies public-logo cosine columns, canonical owner names and an
explicit Every-sponsor skip set. This module does not encode images or export
photos. It keeps all baseline candidates and adds at most three names per photo.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

FEATURE_ORDER=('raw','median','zscore','margin')
MIN_BANK_STD = 1e-8
ENCODER={'model':'google/siglip2-base-patch16-224',
         'model_revision':'75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2',
         'preprocess':'exif-rgb-siglip2-224-v1'}
CROP_SETTINGS={'scales':[.5,.25],'overlap':.25}
# The frozen two-scale coefficients also support pooling the fine tiles alone.
# Both policies retain the full image and the same overlap.
SUPPORTED_CROP_SETTINGS=(CROP_SETTINGS, {'scales':[.25],'overlap':.25})
SCHEMA='sponsor-logo-score-v1'


def validate_model(model):
    if not isinstance(model,dict)or model.get('schema')!=SCHEMA:
        raise ValueError('Unsupported logo-score model schema.')
    if model.get('feature_order')!=list(FEATURE_ORDER):
        raise ValueError('Logo-score feature order differs.')
    if (model.get('encoder')!=ENCODER or model.get('crop_settings') not in SUPPORTED_CROP_SETTINGS
            or ('inference_crop_settings' in model and model['inference_crop_settings'] not in SUPPORTED_CROP_SETTINGS)):
        raise ValueError('Logo-score encoder or crop policy differs.')
    coefficients=model.get('coefficients')
    if (not isinstance(coefficients,list)or len(coefficients)!=len(FEATURE_ORDER)
            or any(type(v)not in(int,float)for v in coefficients)
            or not np.isfinite(coefficients).all()):
        raise ValueError('Logo-score coefficients must contain four finite numbers.')
    if model.get('pool_dtype')!='float32'or model.get('bank_statistics_dtype')!='float64':
        raise ValueError('Logo-score pooling or bank dtype differs.')
    if model.get('reference_domain')!='one_public_logo_per_owner' or model.get('probabilities')is not False:
        raise ValueError('Use the public-logo review model, not probability labels.')
    return model


def read_json(path):
    return json.loads(Path(path).read_text())


def load_model(path):
    return validate_model(read_json(path))


def inference_crop_settings(model):
    return model.get('inference_crop_settings', model['crop_settings'])


def _matrix(value, name):
    array=np.asarray(value,dtype=np.float64)
    if array.ndim!=2 or array.shape[1]<2 or not np.isfinite(array).all():
        raise ValueError(name+' must be a finite matrix with at least two owners.')
    return array


def pool_logo_scores(tile_cosines):
    """Pool float32 per-tile/per-owner public-logo cosines into raw and margin.

    Margin subtracts each tile's best *other* owner before the tile maximum.
    Subtracting pooled owner maxima is a different, unsupported computation.
    """
    array=np.asarray(tile_cosines)
    if (array.dtype!=np.float32 or array.ndim!=2 or not array.shape[0]
            or array.shape[1]<2 or not np.isfinite(array).all()
            or np.abs(array).max()>1.00001):
        raise ValueError('Use nonempty float32 per-tile logo cosine scores.')
    winners=np.argmax(array,axis=1)
    top2=np.partition(array,-2,axis=1)[:,-2:]
    competitors=np.repeat(top2.max(axis=1)[:,None],array.shape[1],axis=1)
    competitors[np.arange(len(array)),winners]=top2.min(axis=1)
    return array.max(axis=0), (array-competitors).max(axis=0)


def make_features(raw, margin, bank_raw):
    """Use float64 bank statistics, matching the frozen score experiment."""
    raw=_matrix(raw,'Raw scores');margin=_matrix(margin,'Local margins');bank=_matrix(bank_raw,'Bank scores')
    if raw.shape!=margin.shape or bank.shape[1]!=raw.shape[1]or len(bank)<2:
        raise ValueError('Logo-score query, margin and bank axes differ.')
    if np.abs(raw).max(initial=0)>1.00001 or np.abs(bank).max(initial=0)>1.00001 or np.abs(margin).max(initial=0)>2.00002:
        raise ValueError('Logo-score inputs are outside cosine or margin bounds.')
    scale=bank.std(axis=0,ddof=0)
    if (scale <= MIN_BANK_STD).any():
        raise ValueError('Logo-score bank has a constant or near-constant owner column.')
    return np.stack([raw,raw-np.median(bank,axis=0),(raw-bank.mean(axis=0))/scale,margin],axis=-1)


def score(features, model, *, encoder, crop_settings):
    validate_model(model)
    if (encoder!=model['encoder'] or crop_settings not in SUPPORTED_CROP_SETTINGS
            or model.get('inference_crop_settings',crop_settings)!=crop_settings):
        raise ValueError('Feature source differs from the logo-score model.')
    array=np.asarray(features,dtype=np.float64)
    if array.ndim!=3 or array.shape[2]!=len(FEATURE_ORDER) or not np.isfinite(array).all():
        raise ValueError('Expected finite query-by-owner-by-four features.')
    result=array@np.asarray(model['coefficients'],dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError('Logo-score output is not finite.')
    return result


def additional_candidates(ids, owners, scores, baseline, skip_ids, *, assignment_budget, new_photo_budget):
    """Apply the tested global pair budget, preserving all baseline evidence."""
    if any(type(v)is not int or v<0 for v in [assignment_budget,new_photo_budget]):
        raise ValueError('Logo-score budgets must be nonnegative integers.')
    if (len(set(ids))!=len(ids)or len(set(owners))!=len(owners)
            or any(not isinstance(v,str)or not v for v in [*ids,*owners])):
        raise ValueError('Distinct nonempty photo IDs and owner names are required.')
    matrix=np.asarray(scores,dtype=np.float64)
    if matrix.shape!=(len(ids),len(owners))or not np.isfinite(matrix).all():
        raise ValueError('Logo-score matrix axes differ from photo IDs or owners.')
    if set(baseline)!=set(ids)or not set(skip_ids)<=set(ids):
        raise ValueError('Baseline and skip IDs must belong to the query cohort.')
    for row in baseline.values():
        names=row.get('names')
        if (type(row.get('queued'))is not bool or not isinstance(names,(list,tuple,set))
                or any(not isinstance(n,str)or not n for n in names)):
            raise ValueError('Baseline rows need names and a boolean queued field.')
    added={i:set()for i in ids};new=set();pairs=[]
    candidates=sorted((-float(s),i,owner)for i,row in zip(ids,matrix)if i not in skip_ids
                      for owner,s in zip(owners,row)if owner not in baseline[i]['names'])
    for negative,i,owner in candidates:
        if len(pairs)>=assignment_budget:break
        if len(added[i])>=3:continue
        if not baseline[i]['queued']and i not in new:
            if len(new)>=new_photo_budget:continue
            new.add(i)
        added[i].add(owner);pairs.append(dict(id=i,owner=owner,score=-negative))
    observations={i:dict(names=sorted(set(baseline[i]['names'])|added[i]),queued=baseline[i]['queued']or bool(added[i]))for i in ids}
    return dict(observations=observations,added_pairs=pairs,new_photo_ids=sorted(new))


def content_sha256(value):
    """Bind model, source, owner order, bank, baseline and policy in callers."""
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
