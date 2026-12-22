"""Propose possible sponsor candidates from retrieval and OCR. No language model or photo export."""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
import time

from export_reference_candidates import destinations
from image_decode import decoder_identity
from ocr_tier_routing import split, add_backup, attach_backups, weak_only, backup_summary
from ocr_reference_candidates import (alias_map, normalized, proposals, max_edge_argument,
    validate_ocr_settings, ocr_settings, validate_candidate_count, candidate_count_argument)
from reference_retrieval import digest, save_json, shortlist, MODEL, REVISION, PREPROCESS

ROOT=Path(__file__).resolve().parents[1]
PHOTOS={'.jpg','.jpeg','.png','.webp','.tif','.tiff','.heic','.heif','.bmp'}


def text_owner_budget_argument(value):
    from text_owner_candidates import budget_percent
    return budget_percent(value)


def canonicalizer(context):
    aliases=alias_map(context)
    names={row['name']for row in context['sponsors']}
    if not names or len({normalized(name)for name in names})!=len(names):
        raise ValueError('Context sponsor names must be nonempty and unambiguous.')
    return lambda name: aliases.get(normalized(name)) if aliases.get(normalized(name)) in names else None


def assemble(rows,rankings,ocr,context,top_k=3,threshold=.70):
    """Keep all selected brands possible; shared merchandise remains unknown."""
    if type(top_k)is not int or top_k<1 or type(threshold)not in(int,float)or not math.isfinite(threshold):
        raise ValueError('Use positive top_k and a finite similarity threshold.')
    disabled=context.get('disabled_reference_sha256',[])
    if not isinstance(disabled,list)or any(not isinstance(v,str)or not re.fullmatch(r'[0-9a-f]{64}',v)for v in disabled)or len(set(disabled))!=len(disabled):
        raise ValueError('disabled_reference_sha256 must be a list of distinct lowercase SHA256 values.')
    if disabled:
        identities={}
        for ref in rankings.get('references',[]):
            file=ref.get('file');sha=ref.get('sha256')
            if not isinstance(file,str)or not file or not isinstance(sha,str)or not re.fullmatch(r'[0-9a-f]{64}',sha):
                raise ValueError('Reference masking requires complete reference path/hash identities.')
            if file in identities:raise ValueError('Reference masking has ambiguous reference paths.')
            identities[file]=sha
        if not set(disabled)<=set(identities.values()):raise ValueError('Disabled reference hash is unknown.')
        if set(disabled)==set(identities.values()):raise ValueError('Cannot disable all reference identities.')
        rankings=copy.deepcopy(rankings)
        for row in rankings['images']:
            remaining=[]
            for brand in row['ranking']:
                matches=[]
                for match in brand['matches']:
                    if match.get('reference_file')not in identities:raise ValueError('Retrieval match lacks a reference hash identity.')
                    if identities[match['reference_file']]not in disabled:matches.append(match)
                if not matches:continue
                for match in matches:
                    raw=match.get('score');adjusted=match.get('adjusted_score',raw)
                    if type(raw)not in(int,float)or not math.isfinite(raw)or not -1<=raw<=1 or type(adjusted)not in(int,float)or not math.isfinite(adjusted):
                        raise ValueError('Invalid masked reference similarity.')
                matches.sort(key=lambda m:(-m.get('adjusted_score',m['score']),m['reference_file']))
                brand.update(matches=matches,score=max(m['score']for m in matches))
                if 'adjusted_score'in brand:brand['adjusted_score']=max(m.get('adjusted_score',m['score'])for m in matches)
                remaining.append(brand)
            row['ranking']=remaining
    canonical=canonicalizer(context);ranked=[]
    for row in rankings['images']:
        merged={}
        for brand in row['ranking']:
            name=canonical(brand['name'])
            if name is None:continue
            raw_score=brand['score']
            score=brand.get('adjusted_score',raw_score)
            if type(raw_score)not in(int,float)or not math.isfinite(raw_score)or not -1<=raw_score<=1:
                raise ValueError('Invalid raw retrieval similarity.')
            if type(score)not in(int,float)or not math.isfinite(score):raise ValueError('Invalid adjusted retrieval score.')
            matches=brand['matches']
            if not matches:raise ValueError('Retrieval candidate lacks reference evidence.')
            if name not in merged or score>merged[name].get('adjusted_score',merged[name]['score']):
                merged[name]=dict(brand,name=name)
        ranked.append(dict(row,ranking=sorted(merged.values(),key=lambda x:(-x.get('adjusted_score',x['score']),x['name']))))
    selection_rows=[dict(row,ranking=[dict(brand,score=brand.get('adjusted_score',brand['score']))for brand in row['ranking']])for row in ranked]
    selected=shortlist(dict(rankings,images=selection_rows),top_k=top_k,threshold=threshold)
    jobs={row['id']:row for row in selected['jobs']};ocr_by_id={row['id']:row for row in ocr['images']}
    ranked_by_id={row['id']:row for row in ranked};images=[]
    for source in rows:
        candidates={}
        for candidate in jobs.get(source['id'],{}).get('candidates',[]):
            name=candidate['name'];brand=next(b for b in ranked_by_id[source['id']]['ranking']if b['name']==name)
            candidates[name]={'name':name,'match':'UNCERTAIN','sources':[{'kind':'reference_retrieval',
                'similarity':brand['score'],
                **({'adjusted_similarity':brand['adjusted_score'],'selected_reference_raw_similarity':brand['matches'][0]['score']}if 'adjusted_score'in brand else{}),
                'target_crop':candidate['target_crop'],
                'reference_images':candidate['reference_images'],'reference_source_ids':candidate['reference_source_ids']}]}
        positive,weak=split(ocr_by_id.get(source['id'],{}).get('candidates',[]))
        parsed={'possible_no_candidates':[]}
        for candidate in positive+weak:
            name=canonical(candidate['name'])
            if name is None:continue
            evidence={'kind':'ocr_proposal','proposal':copy.deepcopy(candidate)}
            if candidate.get('tier')=='possible_no'and name not in candidates:
                add_backup(parsed,name,evidence)
                continue
            saved=candidates.setdefault(name,{'name':name,'match':'UNCERTAIN','sources':[]})
            saved['sources'].append(evidence)
        parsed={'candidates':sorted(candidates.values(),key=lambda c:c['name']),'discoveries':[],
                'shared_event_branding':None,'unresolved_claims':[],**parsed}
        images.append(dict(source,status='candidate_review'if candidates else'unassigned',
            reviewed=False,shared_status='unknown',requires_manual_shared_check=bool(candidates),
            first_pass=parsed,final=copy.deepcopy(parsed),review_destinations=destinations(parsed)))
    return {'format':'surge-fast-reference-review-v1','images':images,'backup_summary':backup_summary(images),
        'summary':{'total_photos':len(images),'candidate_review_photos':sum(bool(row['final']['candidates'])for row in images),
                   'unassigned_photos':sum(not row['final']['candidates']for row in images),
                   'possible_named_assignments':sum(len(row['final']['candidates'])for row in images),'language_model_calls':0},
        'policy':'Primary brand proposals are UNCERTAIN and require manual shared-merchandise checks. Shared status is unknown. Unassigned means no primary proposal, not a negative classification. possible_no_candidates retain optional evidence without review routing. Retrieval scores are similarities, not probabilities. No memory promotion or image materialization.'}


def inputs_from(path,output):
    path=Path(path).resolve();output=Path(output).resolve()
    if path.is_dir():
        declared=[{'file':str(p.resolve())}for p in sorted(path.rglob('*'))
                  if p.is_file()and p.suffix.lower()in PHOTOS and not p.resolve().is_relative_to(output)]
    else:
        manifest=json.loads(path.read_text())
        if set(manifest)!={'images'}or any(set(row)!={'id','file'}for row in manifest['images']):
            raise ValueError('Use a neutral manifest with only images containing id/file.')
        declared=manifest['images']
    resolved = []
    for row in declared:
        file=Path(row['file']).expanduser()
        file=file if file.is_absolute()else path.parent/file
        resolved.append((row, file.resolve(strict=True)))
    if len(resolved) > 8:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as pool:
            shas = list(pool.map(lambda item: digest(item[1]), resolved))
    else:
        shas = [digest(file) for _, file in resolved]
    rows=[]
    for (row, file), sha in zip(resolved, shas):
        if row.get('id',sha)!=sha:raise ValueError('Input ID differs from original image bytes.')
        rows.append({'id':sha,'file':str(file)})
    if not rows or len({row['id']for row in rows})!=len(rows):raise ValueError('Inputs must be nonempty and unique.')
    return rows,digest(path)if path.is_file()else None


def check_evidence_rows(evidence,rows,sha_field):
    if [r['id']for r in evidence['images']]!=[r['id']for r in rows]:
        raise ValueError('Cached evidence image order or coverage differs from inputs.')
    for cached,source in zip(evidence['images'],rows):
        if cached.get(sha_field)!=source['id']or Path(cached['file']).resolve()!=Path(source['file']):
            raise ValueError('Cached evidence differs from the original source identity.')
        if cached.get('decoder')!=decoder_identity(source['file']):
            raise ValueError('Cached evidence image decoder differs from the original source policy.')


def load_preserved_candidates(path,rows):
    """Read decisions from the exact original cohort, independent of its order."""
    path=Path(path).resolve();raw=path.read_bytes();prior=json.loads(raw)
    images=prior.get('images')if isinstance(prior,dict)else None
    if not isinstance(images,list):raise ValueError('Preserved candidate manifest needs images.')
    by_id={}
    for row in images:
        if not isinstance(row,dict):raise ValueError('Preserved candidate image rows must be objects.')
        identity=row.get('id')
        if not isinstance(identity,str)or identity in by_id:
            raise ValueError('Preserved candidate manifest has invalid or duplicate IDs.')
        by_id[identity]=row
    if set(by_id)!={row['id']for row in rows}:
        raise ValueError('Preserved candidate cohort coverage differs from inputs.')
    for source in rows:
        row=by_id[source['id']];file=row.get('file')
        if not isinstance(file,str)or not file:
            raise ValueError('Preserved candidate original file identity is missing.')
        original=Path(file).expanduser()
        if not original.is_absolute():original=path.parent/original
        if original.resolve()!=Path(source['file']).resolve():
            raise ValueError('Preserved candidate original file identity differs from inputs.')
        if not isinstance(row.get('final'),dict):
            raise ValueError('Preserved candidate manifest needs final decisions for each image.')
        parsed=row['final']
        for collection in ('candidates','discoveries','unresolved_claims','possible_no_candidates'):
            if not isinstance(parsed.get(collection,[]),list):
                raise ValueError('Preserved decision collections must be lists.')
        for candidate in [*parsed.get('candidates',[]),*parsed.get('discoveries',[])]:
            if not isinstance(candidate,dict):raise ValueError('Preserved candidates must be objects.')
            if candidate.get('match')in ('YES','UNCERTAIN'):
                if not isinstance(candidate.get('name'),str)or not candidate['name'].strip():
                    raise ValueError('Preserved positive candidates need names.')
                destinations({'candidates':[candidate]})
                weak_only(candidate)
        for candidate in parsed.get('possible_no_candidates',[]):
            if (not isinstance(candidate,dict)or candidate.get('match')!='POSSIBLE_NO'
                    or not isinstance(candidate.get('name'),str)or not candidate['name'].strip()
                    or not isinstance(candidate.get('sources'),list)):
                raise ValueError('Preserved backups need names, POSSIBLE_NO and source lists.')
            weak_only(candidate)
    return by_id,{'file':str(path),'sha256':hashlib.sha256(raw).hexdigest()}


def preserve_candidate_report(report,prior,source,context):
    """Union prior positive proposals without promoting them to verified labels."""
    canonical=canonicalizer(context)
    for row in report['images']:
        saved=prior[row['id']];parsed=saved['final']
        for stage in ('first_pass','final'):
            current=row[stage];by_name={c['name']:c for c in current['candidates']}
            for collection in ('candidates','discoveries','possible_no_candidates'):
                for candidate in parsed.get(collection,[]):
                    is_backup=collection=='possible_no_candidates'
                    if candidate.get('match')not in (('POSSIBLE_NO',)if is_backup else('YES','UNCERTAIN'))or not candidate.get('name'):continue
                    name=canonical(candidate['name'])or candidate['name']
                    evidence={'kind':'preserved_candidate','manifest_sha256':source['sha256'],
                        'collection':collection,'prior_decision':copy.deepcopy(candidate)}
                    if (is_backup or weak_only(candidate))and name not in by_name:
                        add_backup(current,name,evidence)
                        continue
                    merged=by_name.setdefault(name,{'name':name,'match':'UNCERTAIN','sources':[]})
                    merged['match']='UNCERTAIN'
                    if evidence not in merged['sources']:merged['sources'].append(evidence)
                    attach_backups(current,merged,name)
            current['candidates']=sorted(by_name.values(),key=lambda c:c['name'])
            for claim in parsed.get('unresolved_claims',[]):
                if claim not in current['unresolved_claims']:current['unresolved_claims'].append(copy.deepcopy(claim))
            if parsed.get('shared_event_branding')is True:current['shared_event_branding']=True
            if parsed.get('possible_shared_event_branding')is True or saved.get('possible_shared_event_branding')is True:
                current['possible_shared_event_branding']=True
        row['preserved_candidate_evidence']={'manifest_sha256':source['sha256'],
            'shared_event_branding':parsed.get('shared_event_branding'),
            'possible_shared_event_branding':parsed.get('possible_shared_event_branding'),
            'row_possible_shared_event_branding':saved.get('possible_shared_event_branding'),
            'unresolved_claims':copy.deepcopy(parsed.get('unresolved_claims',[]))}
        if row['final'].get('possible_shared_event_branding')is True:row['possible_shared_event_branding']=True
        row['review_destinations']=destinations(row['final'])
        queued=bool(row['review_destinations'])
        row.update(status='candidate_review'if queued else'unassigned',requires_manual_shared_check=queued)
        if row['final'].get('shared_event_branding')is True:row['shared_status']='shared'
    images=report['images'];queued=sum(bool(row['review_destinations'])for row in images)
    named=sum(len(row['final']['candidates'])for row in images)
    shared=sum(row['final'].get('shared_event_branding')is True or row['final'].get('possible_shared_event_branding')is True for row in images)
    report['summary'].update(candidate_review_photos=queued,unassigned_photos=len(images)-queued,
        possible_named_assignments=named,possible_shared_assignments=shared,company_plus_shared_assignments=named+shared)
    report['backup_summary']=backup_summary(images)
    report['policy']=report['policy'].replace('Shared status is unknown.',
        'Shared status is unknown unless a prior positive shared route is retained.')
    report['policy']+=' Prior YES/UNCERTAIN named proposals remain UNCERTAIN; their source decisions are provenance, not verified truth.'


def run(inputs,gallery,context,output,rankings=None,ocr_candidates=None,ocr_readings=None,
        skip_ocr=False,top_k=3,threshold=.70,cache=None,device='auto',model_path=None,background_calibration=None,shared_gallery=None,crop_policy='full',ocr_max_edge=2400,preserve_candidates=None,
        ocr_candidate_count=1,ocr_language_correction=False,text_owner_budget_percent=0,native_ocr=False,native_ocr_import=None,logo_score_model=None,logo_score_assignments=0,logo_score_new_photos=0,logo_score_bank=None):
    text_owner_budget_percent=text_owner_budget_argument(text_owner_budget_percent)
    logo_config=None
    if logo_score_model is not None or logo_score_assignments or logo_score_new_photos or logo_score_bank is not None:
        from logo_rank_stage import configuration as logo_configuration
        logo_config=logo_configuration(logo_score_model,logo_score_assignments,logo_score_new_photos,logo_score_bank)
    if logo_config and crop_policy!='full':raise ValueError('Logo-score stage requires full crops.')
    if native_ocr_import and not native_ocr:raise ValueError('Native OCR imports require --native-ocr.')
    if native_ocr and (skip_ocr or ocr_max_edge!=2400 or ocr_candidate_count!=1 or ocr_language_correction):
        raise ValueError('Native OCR requires full2400 OCR, top1, correction disabled.')
    validate_candidate_count(ocr_candidate_count)
    selected_ocr_settings=ocr_settings(ocr_max_edge,ocr_language_correction)
    if ocr_candidate_count>1:selected_ocr_settings['candidate_count']=ocr_candidate_count
    ocr_options=dict(candidate_count=ocr_candidate_count,language_correction=ocr_language_correction)
    if crop_policy not in ('full','coarse'):raise ValueError('crop_policy must be full or coarse.')
    crop_settings={'scales':[.5,.25]if crop_policy=='full'else[.5],'overlap':.25}
    if background_calibration:
        from reference_background_calibration import validate_calibration
        calibration=json.loads(Path(background_calibration).read_text());validate_calibration(calibration)
        if calibration['signature']!={'model':MODEL,'model_revision':REVISION,'preprocess':PREPROCESS,'crop_settings':crop_settings}:
            raise ValueError('Calibration model, preprocessing or crop settings differ.')
    if rankings:
        declared=json.loads(Path(rankings).read_text()).get('crop_settings')
        # Historical full rankings may omit settings; coarse requires explicit evidence.
        if declared!=crop_settings and not(declared is None and crop_policy=='full'):
            raise ValueError('Cached rankings crop settings differ from selected crop policy.')
    started=time.perf_counter();output=Path(output).resolve()
    rows,input_hash=inputs_from(inputs,output)
    gallery,context=Path(gallery).resolve(),Path(context).resolve()
    supplied=json.loads(context.read_text());canonical=canonicalizer(supplied)
    text_owner_config=None
    if text_owner_budget_percent:
        from text_owner_candidates import configuration
        if model_path is None or not Path(model_path).is_dir():
            raise ValueError('Text owner hints require an existing local --model-path.')
        text_owner_config=configuration(supplied,text_owner_budget_percent)
    refs=json.loads(gallery.read_text())
    if not refs.get('references'):raise ValueError('Reference gallery is empty.')
    for ref in refs['references']:
        if canonical(ref['name'])is None or ref.get('kind')not in {'logo','booth'}:
            raise ValueError('Use named logo/booth references from the supplied context.')
        ref['file']=str((gallery.parent/ref['file']).resolve(strict=True))
    assets=[{'file':ref['file'],'sha256':digest(ref['file'])}for ref in refs['references']]
    excluded=[r for r in rows if r['id']in {a['sha256']for a in assets}|{str(ref.get('source_id'))for ref in refs['references']}]
    included=[r for r in rows if r not in excluded]
    if not included:raise ValueError('No targets remain after reference-source exclusion.')
    preserved,preservation=load_preserved_candidates(preserve_candidates,included)if preserve_candidates else(None,None)
    shared_refs=[];shared_assets={};shared_target_assets={}
    if shared_gallery:
        from shared_reference_advisory import gallery as read_shared_gallery,assets as shared_assets_for_refs,feature_assets
        shared_refs=read_shared_gallery(shared_gallery);shared_assets=shared_assets_for_refs(shared_refs)
        if rankings:shared_target_assets=feature_assets(json.loads(Path(rankings).read_text()))
    evidence_paths={'rankings':rankings,'ocr_candidates':ocr_candidates,'ocr_readings':ocr_readings}
    image_decoders={}
    for asset in included+assets+shared_refs:
        identity=decoder_identity(asset['file'])
        if identity is not None:
            source_sha=asset.get('sha256')or digest(asset['file'])
            image_decoders[source_sha]=identity
    binding={'schema':1,'inputs':rows,'gallery_sha256':digest(gallery),'context_sha256':digest(context),
        'image_decoders':image_decoders,'ocr_max_edge':ocr_max_edge,'ocr_settings':selected_ocr_settings,
        'assets':assets,'crop_policy':crop_policy,'crop_settings':crop_settings,'top_k':top_k,'threshold':threshold,'skip_ocr':skip_ocr,
        'evidence':{key:digest(value)if value else None for key,value in evidence_paths.items()},
        'retrieval_model':MODEL,'retrieval_revision':REVISION,'preprocess':PREPROCESS,
        'script_sha256':digest(__file__),'helpers':{name:digest(Path(__file__).with_name(name))for name in
            ('reference_retrieval.py','ocr_reference_candidates.py','ocr_url_evidence.py','ocr_tier_routing.py','export_reference_candidates.py','image_decode.py','local_inference_processes.py')},
        'background_calibration_sha256':digest(background_calibration)if background_calibration else None,
        'background_helper_sha256':digest(Path(__file__).with_name('reference_background_calibration.py'))if background_calibration else None,
        'shared_gallery_sha256':digest(shared_gallery)if shared_gallery else None,
        'shared_reference_assets':shared_assets,'shared_target_feature_assets':shared_target_assets,
        'shared_helper_sha256':digest(Path(__file__).with_name('shared_reference_advisory.py'))if shared_gallery else None,
        'device':device,'model_path':str(Path(model_path).resolve())if model_path else None}
    native_config=None
    if native_ocr:
        from native_ocr_candidates import configuration
        native_config=configuration()
        binding['native_ocr']=dict(configuration=native_config,imports={str(Path(p).resolve()):digest(p) for p in (native_ocr_import or [])})
    if preservation:binding['preserve_candidates']=preservation
    if text_owner_config:
        binding['text_owner']=dict(text_owner_config,helpers={name:digest(Path(__file__).with_name(name))for name in
            ('text_owner_candidates.py','text_backup.py','text_backup_features.py')})
    if logo_config:
        binding['logo_score']=logo_config
        if rankings:
            from logo_rank_stage import feature_assets as logo_feature_assets
            binding['logo_score_feature_assets']=logo_feature_assets(json.loads(Path(rankings).read_text()))
    if type(top_k)is not int or top_k<1 or type(threshold)not in(int,float)or not math.isfinite(threshold):
        raise ValueError('Invalid shortlist parameters.')
    if output.exists()and not(output/'binding.json').exists():raise ValueError('Use a new or owned output folder.')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        bound=output/'binding.json'
        if bound.exists()and json.loads(bound.read_text())!=binding:raise ValueError('Output binding changed; use a new output folder.')
        save_json(bound,binding)
        marker=output/'output-sha256.json';report_path=output/'review-manifest.json'
        if marker.exists():
            if logo_config:
                from logo_rank_stage import validate_saved as validate_logo_saved
                validate_logo_saved(output/'logo-score')
            if native_config is not None:
                from native_ocr_candidates import verify_saved,load_bound_import
                verify_saved(output/'native-ocr')
                for receipt in native_ocr_import or []:load_bound_import(receipt,native_config)
            if text_owner_config:
                from text_owner_candidates import validate_saved
                validate_saved(output/'text-owner')
            if shared_gallery:
                stored=json.loads((output/'shared-reference-binding.json').read_text())
                if any(digest(path)!=sha for path,sha in stored.items()):raise ValueError('Shared advisory cache assets changed.')
            if digest(report_path)!=json.loads(marker.read_text())['sha256']:raise ValueError('Saved review manifest changed.')
            return dict(json.loads(report_path.read_text())['summary'],artifact_reused=True,wall_seconds=time.perf_counter()-started)
        save_json(output/'inputs.json',{'images':included});save_json(output/'gallery.json',refs)
        stages={};fresh=(native_config is not None or text_owner_config is not None or rankings is None or not(skip_ocr or ocr_candidates or ocr_readings)
                        or any(not ref.get('embedding_file')for ref in shared_refs))
        shared=None;process_check=None
        try:
            if fresh:
                shared_path=ROOT/'Results/reference-matching/.reference-benchmark.lock'
                shared_path.parent.mkdir(parents=True,exist_ok=True)
                shared=shared_path.open('a')
                fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
                from local_inference_processes import snapshot
                receipt=snapshot(owned_roots=[os.getpid()])
                receipt['caller_policy']='Reject incomplete snapshots and known foreign stages. Unknown processes do not certify an idle machine.'
                receipt_path=output/'process-checks'/f'{time.time_ns()}.json'
                save_json(receipt_path,receipt)
                process_check={'file':str(receipt_path),'sha256':digest(receipt_path)}
                if receipt['snapshot_complete']is not True:raise RuntimeError('Process snapshot is incomplete. See the saved process receipt.')
                if receipt['known_blockers']:raise RuntimeError('A known foreign model or OCR stage is active. See the saved process receipt.')
            tick=time.perf_counter()
            retrieval_runtime=None
            if rankings:
                ranked=json.loads(Path(rankings).read_text())
                if ranked.get('gallery_sha256')!=digest(gallery)or ranked.get('target_manifest_sha256')!=input_hash:
                    raise ValueError('Cached rankings gallery/input binding differs.')
            else:
                from reference_retrieval import Encoder,retrieve
                encoder=Encoder(model_path,device=device)
                ranked=retrieve(output/'gallery.json',output/'inputs.json',output/'rankings.json',
                                cache or output/'embedding-cache',encoder,scales=tuple(crop_settings['scales']),overlap=crop_settings['overlap'])
                retrieval_runtime={'libraries':getattr(encoder,'cache_signature',{}),'device':encoder.device}
                ranked['runtime']=copy.deepcopy(getattr(encoder,'cache_signature',{}))
                save_json(output/'rankings.json',ranked)
                del encoder
            if ranked.get('model')!=MODEL or ranked.get('model_revision')!=REVISION or ranked.get('preprocess')!=PREPROCESS:
                raise ValueError('Cached retrieval model or preprocessing differs.')
            cached_assets={str(Path(ref['file']).resolve()):ref.get('sha256')for ref in ranked.get('references',[])}
            if cached_assets!={row['file']:row['sha256']for row in assets}:
                raise ValueError('Cached reference assets differ from the supplied gallery.')
            for ref in ranked['references']:
                if ref.get('decoder')!=decoder_identity(ref['file']):
                    raise ValueError('Cached reference image decoder differs from the source policy.')
            for image in ranked['images']:
                for brand in image['ranking']:
                    for match in brand['matches']:
                        if str(Path(match['reference_file']).resolve())not in cached_assets:
                            raise ValueError('Ranking uses a reference outside the supplied gallery.')
            check_evidence_rows(ranked,included,'sha256')
            if background_calibration:
                from reference_background_calibration import apply
                ranked=apply(ranked,json.loads(Path(background_calibration).read_text()))
                save_json(output/'adjusted-rankings.json',ranked)
            stages['retrieval_seconds']=time.perf_counter()-tick
            tick=time.perf_counter()
            if skip_ocr:
                ocr={'images':[]}
            elif ocr_candidates:
                ocr=json.loads(Path(ocr_candidates).read_text())
                validate_ocr_settings(ocr,ocr_max_edge,candidates=True,**ocr_options)
                if ocr.get('context_sha256')!=digest(context):raise ValueError('Cached OCR context binding differs.')
                if ocr.get('source_kind')=='inputs'and ocr.get('source_sha256')!=input_hash:
                    raise ValueError('Cached OCR input binding differs.')
                check_evidence_rows(ocr,included,'source_sha256')
            else:
                from ocr_reference_candidates import run_ocr,validate_readings
                readings=json.loads(Path(ocr_readings).read_text())if ocr_readings else run_ocr({'images':included},output/'ocr-cache',max_edge=ocr_max_edge,**ocr_options)
                validate_ocr_settings(readings,ocr_max_edge,**ocr_options)
                check_evidence_rows(readings,included,'source_sha256')
                for image in readings['images']:validate_readings(image['rotations'],ocr_candidate_count)
                ocr={'images':[proposals(image,supplied)for image in readings['images']]}
                if not ocr_readings:save_json(output/'ocr-readings.json',readings)
            stages['ocr_seconds']=time.perf_counter()-tick
            report=assemble(included,ranked,ocr,supplied,top_k,threshold)
            shared_provenance=None
            if shared_gallery:
                from shared_reference_advisory import prepare,match,assets as shared_assets_for_refs,feature_assets
                tick=time.perf_counter()
                prepared,counts=prepare(shared_refs,output/'shared-reference-cache',model_path,device)
                decisions=match(ranked,prepared)
                save_json(output/'prepared-shared-gallery.json',{'references':prepared})
                save_json(output/'shared-reference-binding.json',dict(shared_assets_for_refs(prepared),**feature_assets(ranked)))
                for row in report['images']:
                    decision=decisions[row['id']];possible=decision['possible']
                    row['possible_shared_event_branding']=possible
                    row['shared_reference_evidence']=decision
                    row['first_pass']['possible_shared_event_branding']=possible
                    row['final']['possible_shared_event_branding']=possible
                    if possible:
                        row['status']='candidate_review';row['requires_manual_shared_check']=True
                    row['review_destinations']=destinations(row['final'])
                shared_count=sum(row['possible_shared_event_branding']for row in report['images'])
                queued=sum(bool(row['review_destinations'])for row in report['images'])
                report['summary'].update(possible_shared_assignments=shared_count,
                    company_plus_shared_assignments=report['summary']['possible_named_assignments']+shared_count,
                    candidate_review_photos=queued,unassigned_photos=len(report['images'])-queued)
                stages['shared_advisory_seconds']=time.perf_counter()-tick
                shared_provenance=dict(counts,threshold=.70,advisory_only=True,
                    binding_sha256=digest(output/'shared-reference-binding.json'))
            if preservation:preserve_candidate_report(report,preserved,preservation,supplied)
            text_owner_provenance=None
            if text_owner_config:
                from text_owner_candidates import run as add_text_owner_hints
                tick=time.perf_counter()
                text_owner_provenance=add_text_owner_hints(report,ranked,supplied,rankings or output/'rankings.json',
                    output/'text-owner',model_path,text_owner_budget_percent)
                stages['text_owner_seconds']=time.perf_counter()-tick
            native_provenance=None
            if native_config is not None:
                from native_ocr_candidates import run_stage
                tick=time.perf_counter()
                native_provenance=run_stage(report,supplied,output/'native-ocr',native_config,import_receipts=native_ocr_import or [])
                stages['native_ocr_seconds']=time.perf_counter()-tick
            logo_provenance=None
            if logo_config:
                from logo_rank_stage import run_stage as run_logo_stage
                tick=time.perf_counter()
                logo_provenance=run_logo_stage(report,ranked,supplied,output/'logo-score',logo_config)
                stages['logo_score_seconds']=time.perf_counter()-tick
            report.update(provenance={'binding_sha256':digest(bound),'cache_sources':evidence_paths,'ocr_max_edge':ocr_max_edge,'ocr_settings':selected_ocr_settings,
                'retrieval_configuration':{key:ranked.get(key)for key in ('model','model_revision','preprocess','crop_settings')},
                'retrieval_runtime':retrieval_runtime or ranked.get('runtime'),
                'process_check':process_check,
                'rankings_sha256':digest(rankings or output/'rankings.json'),
                'background_calibration_sha256':digest(background_calibration)if background_calibration else None,
                'shared_advisory':shared_provenance,
                'adjusted_rankings_sha256':digest(output/'adjusted-rankings.json')if background_calibration else None,
                'retrieval_mode':'cached'if rankings else'fresh','ocr_mode':'disabled'if skip_ocr else'cached'if ocr_candidates or ocr_readings else'fresh'},
                excluded_reference_sources=excluded,timing=dict(stages,wall_seconds=time.perf_counter()-started))
            # Paths in provenance are metadata only; no image materialization occurs.
            report['provenance']['cache_sources']={key:str(value)if value else None for key,value in evidence_paths.items()}
            if preservation:report['provenance']['preserve_candidates']=preservation
            if text_owner_provenance:report['provenance']['text_owner']=text_owner_provenance
            if native_provenance is not None:report['provenance']['native_ocr']=native_provenance
            if logo_provenance is not None:report['provenance']['logo_score']=logo_provenance
            save_json(report_path,report);save_json(marker,{'sha256':digest(report_path)})
            return dict(report['summary'],artifact_reused=False,wall_seconds=time.perf_counter()-started)
        finally:
            if shared is not None:shared.close()


def parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path,help='Photo folder or neutral id/file manifest.')
    for name in ('gallery','context','output'):parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--rankings',type=Path,help='Reuse existing bound retrieval output without loading an encoder.')
    parser.add_argument('--preserve-candidates',type=Path,help='Retain prior YES/UNCERTAIN proposals from the exact same original cohort for manual review.')
    parser.add_argument('--text-owner-budget-percent',type=text_owner_budget_argument,default=0,
        help='Optional rank-only UNCERTAIN owner hints. Floor percent of the full cohort, capped at unassigned photos (0..100, default off).')
    parser.add_argument('--logo-score-model',type=Path,help='Optional frozen logo-score model; adds uncertain review candidates only.')
    parser.add_argument('--logo-score-assignments',type=int,default=0,help='Maximum additional named suggestions; default off.')
    parser.add_argument('--logo-score-new-photos',type=int,default=0,help='Maximum newly queued photos from logo scoring.')
    parser.add_argument('--logo-score-bank',type=Path,help='Optional explicit unlabeled bank manifest with an ids list.')
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--ocr-candidates',type=Path)
    source.add_argument('--ocr-readings',type=Path)
    source.add_argument('--skip-ocr',action='store_true')
    parser.add_argument('--native-ocr',action='store_true',help='Optional native scene tiles for photos unqueued after cheap stages. Off by default.')
    parser.add_argument('--native-ocr-import',action='append',type=Path,help='Explicit approved SHA-bound raw native import receipt; requires --native-ocr.')
    parser.add_argument('--ocr-max-edge',type=max_edge_argument,default=2400,help='OCR maximum edge in pixels (256..8192). Images are never enlarged.')
    parser.add_argument('--ocr-candidate-count',type=candidate_count_argument,default=1,help='OCR text candidates per observation (1..10). Saved OCR must match this count.')
    parser.add_argument('--ocr-language-correction',action='store_true',help='Enable Vision language correction without custom words. Saved OCR must match this policy.')
    parser.add_argument('--crop-policy',choices=('full','coarse'),default='full',help='Fixed full+.5+.25 or full+.5 crop policy.')
    parser.add_argument('--top-k',type=int,default=3)
    parser.add_argument('--threshold',type=float,default=.70,help='Minimum retrieval similarity; not a probability.')
    parser.add_argument('--shared-gallery',type=Path,help='Optional shared-item crop gallery; advisory possible Every sponsor only.')
    parser.add_argument('--background-calibration',type=Path,help='Optional fixed unlabeled booth-background calibration; raw scores stay intact.')
    parser.add_argument('--cache',type=Path,help='Fresh-run embedding cache directory.')
    parser.add_argument('--device',choices=('auto','cpu','mps'),default='auto')
    parser.add_argument('--model-path',type=Path)
    return parser


def main():
    print(json.dumps(run(**vars(parser().parse_args()))))


if __name__=='__main__':main()
