"""Optional possible-only logo ranking stage over existing feature caches."""
from pathlib import Path
import time
import numpy as np
from logo_score_ranker import (ENCODER, FEATURE_ORDER, MIN_BANK_STD, SUPPORTED_CROP_SETTINGS,
                               additional_candidates, content_sha256, load_model, make_features,
                               pool_logo_scores, read_json, score)
from reference_retrieval import digest,save_json,crop_boxes
from ocr_reference_candidates import normalized

POLICY='public-logo-four-score-v1/max3-new/preserve-decisions/Every-route-skip'
ARTIFACTS=('binding.json','selected-hints.json','timing.json','features.npz')


def configuration(model_path,assignments,new_photos,bank_path=None):
    if model_path is None:
        if assignments or new_photos or bank_path:raise ValueError('Logo-score options require a model file.')
        return None
    if any(type(v)is not int or v<0 for v in [assignments,new_photos])or assignments==0:
        raise ValueError('Logo-score budgets require positive assignments and nonnegative new photos.')
    load_model(model_path)
    bank=None
    if bank_path is not None:
        data = read_json(bank_path)
        if set(data)!={'ids'}or not isinstance(data['ids'],list)or len(set(data['ids']))!=len(data['ids'])or any(not isinstance(i,str)or not i for i in data['ids']):
            raise ValueError('Logo-score bank must contain distinct photo IDs.')
        bank=data['ids']
    return dict(model_path=str(Path(model_path).resolve()),model_sha256=digest(model_path),assignment_budget=assignments,
        new_photo_budget=new_photos,bank_ids=bank,bank_source_sha256=digest(bank_path)if bank_path else None,
        bank_policy='explicit-order'if bank is not None else'sha256-logo-score-bank-v1/min96/all-photos-retained',
        policy=POLICY,numerical_runtime={'numpy':np.__version__},helpers={name:digest(Path(__file__).with_name(name))for name in ['logo_rank_stage.py','logo_score_ranker.py','shared_reference_advisory.py','ocr_reference_candidates.py','fast_reference_sort.py','export_reference_candidates.py','ocr_tier_routing.py','reference_retrieval.py','image_decode.py']})


def feature_assets(rankings):
    from shared_reference_advisory import feature_assets as target_assets
    assets=target_assets(rankings)
    for ref in rankings['references']:
        if ref['kind']!='logo':continue
        if not ref.get('embedding_file'):raise ValueError('Logo-score reference needs an embedding file.')
        path=Path(ref['embedding_file']).resolve(strict=True)
        assets[str(path)]=digest(path);assets[str(path.with_suffix('.json'))]=digest(path.with_suffix('.json'))
    return assets


def validate_saved(folder):
    folder = Path(folder)
    seal = read_json(folder / 'seal.json')
    if set(seal['artifacts'])!=set(ARTIFACTS)or any(digest(folder/name)!=sha for name,sha in seal['artifacts'].items()):
        raise ValueError('Logo-score artifacts changed. Use a new output.')
    binding = read_json(folder / 'binding.json')
    if binding['configuration']['numerical_runtime']!={'numpy':np.__version__}:
        raise ValueError('Logo-score numerical runtime changed. Use a new output.')
    if any(digest(path)!=sha for path,sha in binding['source_hashes'].items()):
        raise ValueError('Logo-score source assets changed. Use a new output.')
    return read_json(folder / 'selected-hints.json')


def apply_hints(report,selected,displays,provenance):
    from export_reference_candidates import destinations
    from ocr_tier_routing import backup_summary,attach_backups
    if not selected:
        report['summary'].update(logo_score_added_assignments=0,logo_score_added_photos=0)
        return
    by_id={r['id']:r for r in report['images']};new_photos=set()
    for hint in selected:
        row=by_id[hint['id']]
        if row.get('reviewed')is not False:raise ValueError('Logo-score hint targets a reviewed photo.')
        name=displays[hint['owner']]
        if not row['review_destinations']:new_photos.add(row['id'])
        evidence=dict(kind='logo_score_rank_hint',rank_only=True,probability=False,binding_sha256=provenance,**hint)
        candidate=dict(name=name,match='UNCERTAIN',sources=[evidence])
        attach_backups(row['final'],candidate,name)
        row['final'].setdefault('candidates',[]).append(candidate)
        row['review_destinations']=list(dict.fromkeys(row['review_destinations']+destinations(row['final'])))
        if row['id']in new_photos:row.update(status='candidate_review',requires_manual_shared_check=True)
    rows=report['images'];queued=sum(bool(r['review_destinations'])for r in rows)
    report['summary'].update(candidate_review_photos=queued,unassigned_photos=len(rows)-queued,
        possible_named_assignments=report['summary']['possible_named_assignments']+len(selected),
        logo_score_added_assignments=len(selected),logo_score_added_photos=len(new_photos))
    if 'company_plus_shared_assignments'in report['summary']:report['summary']['company_plus_shared_assignments']+=len(selected)
    report['backup_summary']=backup_summary(rows)


def run_stage(report,rankings,context,folder,config):
    from fast_reference_sort import canonicalizer
    from shared_reference_advisory import features as load_features
    started=time.perf_counter();folder=Path(folder);canonical=canonicalizer(context)
    signature={k:rankings.get(k)for k in ENCODER}
    crop_settings=rankings.get('crop_settings')
    if signature!=ENCODER or crop_settings not in SUPPORTED_CROP_SETTINGS:
        raise ValueError('Logo-score stage needs the pinned encoder and supported crop settings.')
    if context.get('disabled_reference_sha256'):
        raise ValueError('Logo scoring does not support a masked reference gallery. Use a new unmasked gallery.')
    refs = [r for r in rankings['references'] if r['kind'] == 'logo']
    displays = {}
    for r in refs:
        name=canonical(r['name'])
        if name is None:raise ValueError('Logo owner is outside the supplied context.')
        owner=normalized(name)
        if owner in displays:raise ValueError('Logo-score model supports one public logo per canonical owner.')
        displays[owner] = name
    owners=sorted(displays);rows=rankings['images'];ids=[r['id']for r in rows]
    if ids!=[r['id']for r in report['images']]:raise ValueError('Logo-score report and features cover different photos.')
    bank=config['bank_ids']
    if bank is None:bank=sorted(ids,key=lambda i:content_sha256(['logo-score-bank-v1',i]))[:96]
    if not set(bank)<=set(ids):raise ValueError('Logo-score bank includes a photo outside the input cohort.')
    assets=feature_assets(rankings);assets[config['model_path']]=config['model_sha256']
    for name,sha in config['helpers'].items():assets[str(Path(__file__).with_name(name))]=sha
    binding=dict(configuration=config,context_sha256=content_sha256(context),source_hashes=assets,
        reference_identities=[{k:r.get(k)for k in ['name','kind','sha256','source_id','embedding_file']}for r in refs],
        owners=owners,bank_ids=bank,baseline_sha256=content_sha256(report['images']),encoder=signature,crop_settings=crop_settings)
    if any(digest(path)!=sha for path,sha in assets.items()):raise ValueError('Logo-score source changed during setup.')
    folder.mkdir(parents=True,exist_ok=True);bound=folder/'binding.json'
    if bound.exists() and read_json(bound) != binding:
        raise ValueError('Logo-score binding changed. Use a new output.')
    reused=(folder/'seal.json').exists()
    if reused:result=validate_saved(folder)
    else:
        save_json(bound,binding);skip=set();baseline={}
        for row in report['images']:
            # All saved decisions reserve their owner, including explicit NO.
            names={normalized(canonical(c['name'])or c['name'])for collection in ['candidates','discoveries']for c in row['final'].get(collection,[])if c.get('name')}
            baseline[row['id']]=dict(names=sorted(names),queued=bool(row['review_destinations']))
            if row.get('reviewed')is not False or any('everysponsor'in normalized(route)for route in row['review_destinations']):skip.add(row['id'])
        status, reason, selected = 'complete', None, []
        feature_array = np.empty((0, len(owners), len(FEATURE_ORDER)))
        if len(bank)<2 or len(owners)<2:
            status='skipped';reason='At least two photos and two logo owners are required.'
        else:
            vectors=[];runtime=None
            for r in refs:
                values,runtime=load_features(r,runtime,reference=True)
                if values.dtype!=np.float32:raise ValueError('Logo-score cache must contain float32 features.')
                vectors.append(values[0])
            vectors = np.stack(vectors)
            # Displays retain the reference order. The score columns use sorted owners.
            ref_index = {owner: j for j, owner in enumerate(displays)}
            order = [ref_index[owner] for owner in owners]
            raw, margin = [], []
            for row in rows:
                values,_=load_features(row,runtime)
                if values.dtype!=np.float32 or row['boxes']!=[list(b)for b in crop_boxes(row['width'],row['height'],**crop_settings)]:
                    raise ValueError('Logo-score target feature dtype or crop boxes differ.')
                a,b=pool_logo_scores((values@vectors.T)[:,order]);raw.append(a);margin.append(b)
            raw=np.asarray(raw,dtype=np.float64);margin=np.asarray(margin,dtype=np.float64);index={i:j for j,i in enumerate(ids)};bank_raw=raw[[index[i]for i in bank]]
            if (bank_raw.std(axis=0, ddof=0) <= MIN_BANK_STD).any():
                status='skipped';reason='Logo-score bank contains a constant or near-constant owner column.'
            else:
                feature_array=make_features(raw,margin,bank_raw);scores=score(feature_array,load_model(config['model_path']),encoder=signature,crop_settings=crop_settings)
                selected=additional_candidates(ids,owners,scores,baseline,skip,assignment_budget=config['assignment_budget'],new_photo_budget=config['new_photo_budget'])['added_pairs']
        result=dict(status=status,reason=reason,selected=selected,displays=displays,bank_ids=bank,owners=owners,skipped_photo_ids=sorted(skip))
        with (folder / 'features.npz').open('wb') as f:
            np.savez(f, features=feature_array)
        save_json(folder/'selected-hints.json',result);save_json(folder/'timing.json',dict(wall_seconds=time.perf_counter()-started,new_visual_or_OCR_or_generative_calls=0))
        if any(digest(path)!=sha for path,sha in assets.items()):raise ValueError('Logo-score source changed during scoring.')
        save_json(folder/'seal.json',dict(artifacts={name:digest(folder/name)for name in ARTIFACTS}))
    binding_sha256 = digest(bound)
    apply_hints(report, result['selected'], result['displays'], binding_sha256)
    report['summary']['logo_score_status']=result['status']
    return dict(status=result['status'],reason=result['reason'],selected=len(result['selected']),bank_photos=len(result['bank_ids']),
        binding_sha256=binding_sha256,artifact_reused=reused,policy=POLICY)
