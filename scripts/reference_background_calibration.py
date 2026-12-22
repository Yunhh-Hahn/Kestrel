"""Fit/apply fixed reference-background centering from unlabeled retrieval metadata."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from reference_retrieval import digest,save_json

SCHEMA='reference-background-centering-v1'
EXTENSION_SCHEMA='reference-background-centering-extension-v1'
SIGNATURE=('model','model_revision','preprocess','crop_settings')
ROOT_FIELDS=set(SIGNATURE)|{'runtime','references','images','gallery_sha256','target_manifest_sha256','excluded_targets','seconds'}
IMAGE_FIELDS={'id','file','sha256','seconds','embedding_cache_hit','crop_count','embedding_file','feature_file','boxes','width','height','ranking'}


def number(value,raw=False):
    if type(value)not in(int,float)or not math.isfinite(value)or(raw and not -1<=value<=1):
        raise ValueError('Expected a finite raw cosine in [-1,1] or a finite adjusted score.')
    return value


def identity(ref):
    if not isinstance(ref,dict):raise ValueError('Reference identity must be an object.')
    if not isinstance(ref.get('name'),str)or not ref['name']or ref.get('kind')not in {'logo','booth'}:
        raise ValueError('References require a name and logo/booth kind.')
    sha=ref.get('sha256')
    if not isinstance(sha,str)or not re.fullmatch('[0-9a-f]{64}',sha):raise ValueError('Reference SHA256 is required.')
    return (sha,ref['name'],ref['kind'])


def validate(rankings):
    if not isinstance(rankings,dict)or set(rankings)-ROOT_FIELDS or not all(key in rankings for key in SIGNATURE):
        raise ValueError('Supply unlabeled retrieval rankings, not scorer or candidate labels.')
    if any(not isinstance(rankings[key],str)or not rankings[key]for key in ('model','model_revision','preprocess')):
        raise ValueError('Model, revision and preprocessing must be nonempty strings.')
    crops=rankings['crop_settings']
    if not isinstance(crops,dict)or not isinstance(crops.get('scales'),list)or not crops['scales']:
        raise ValueError('Crop settings must include scales and overlap.')
    if any(type(v)not in(int,float)or not math.isfinite(v)or not 0<v<=1 for v in crops['scales']):
        raise ValueError('Invalid crop scales.')
    overlap=crops.get('overlap')
    if type(overlap)not in(int,float)or not math.isfinite(overlap)or not 0<=overlap<1:
        raise ValueError('Invalid crop overlap.')
    if not isinstance(rankings.get('references'),list):raise ValueError('References must be a list.')
    if rankings.get('runtime')is not None and not isinstance(rankings['runtime'],dict):raise ValueError('Invalid feature runtime.')
    refs={}
    seen=set()
    for ref in rankings.get('references',[]):
        ident=identity(ref);path=str(Path(ref['file']).resolve())
        if ident in seen or path in refs:raise ValueError('Duplicate reference identity.')
        if digest(path)!=ident[0]:raise ValueError('Reference file bytes differ from declared hash.')
        refs[path]=ident;seen.add(ident)
    if not refs:raise ValueError('References are required.')
    rows=rankings.get('images')
    if (not isinstance(rows,list)or not rows or any(not isinstance(r,dict)or not isinstance(r.get('id'),str)or not r['id']for r in rows)
            or len({r['id']for r in rows})!=len(rows)):raise ValueError('Distinct unlabeled image rows are required.')
    for row in rows:
        if set(row)-IMAGE_FIELDS:raise ValueError('Image rows must contain retrieval metadata only.')
        if not isinstance(row.get('ranking'),list):raise ValueError('Image ranking must be a list.')
        found=set()
        for brand in row['ranking']:
            if not isinstance(brand,dict)or set(brand)!={'name','score','matches'}:raise ValueError('Use raw unlabeled brand rankings only.')
            number(brand['score'],True)
            if not isinstance(brand['matches'],list)or not brand['matches']:raise ValueError('Reference matches are required.')
            for match in brand['matches']:
                if not isinstance(match,dict)or not isinstance(match.get('reference_file'),str):raise ValueError('Invalid reference match object.')
                if set(match)-{'score','target_crop','reference_file','reference_source_id','kind'}:
                    raise ValueError('Use raw reference matches, not adjusted or labeled inputs.')
                path=str(Path(match['reference_file']).resolve());ident=refs.get(path)
                if ident is None or ident[1]!=brand['name']or ident[2]!=match['kind']or path in found:
                    raise ValueError('Reference match identity or coverage differs.')
                number(match.get('score'),True);found.add(path)
        # The centering bank must cover every supplied reference for every image.
        if found!=set(refs):raise ValueError('Every calibration/apply row must cover every reference.')
    return refs


def fit(rankings,source_sha256=None,legacy=None,legacy_sha256=None):
    refs=validate(rankings);values={path:[]for path,ident in refs.items()if ident[2]=='booth'}
    if not values:raise ValueError('At least one booth reference is required for centering.')
    for image in rankings['images']:
        matches={str(Path(m['reference_file']).resolve()):m for b in image['ranking']for m in b['matches']}
        for path in values:values[path].append(matches[path]['score'])
    medians={path:statistics.median(scores)for path,scores in values.items()};anchor=statistics.median(medians.values())
    if legacy is not None:
        old={str(Path(row['file']).resolve()):row['median']for row in legacy['reference_medians']}
        if legacy.get('labels_used')is not False or old!=medians or legacy['anchor']!=anchor:
            raise ValueError('Legacy parameters differ from this fixed unlabeled fit.')
    return {'schema':SCHEMA,'rule':'booth raw - per-reference median + median of booth medians; logos unchanged',
        'signature':copy.deepcopy({key:rankings[key]for key in SIGNATURE}),'runtime':copy.deepcopy(rankings.get('runtime')),
        'reference_identities':[{'sha256':sha,'name':name,'kind':kind}for sha,name,kind in sorted(refs.values())],
        'booth_medians':[{'sha256':refs[path][0],'name':refs[path][1],'kind':'booth','median':median,
                          'observations':len(values[path])}for path,median in sorted(medians.items(),key=lambda pair:refs[pair[0]])],
        'anchor':anchor,'cohort_images':len(rankings['images']),
        'background_cohort_ids':sorted(row['id']for row in rankings['images']),'labels_used':False,'clamping':False,'probabilities':False,
        'source_rankings_sha256':source_sha256,'legacy_calibration_sha256':legacy_sha256}


def content_sha256(value):
    """Bind embedded JSON content independently of a source file's whitespace."""
    try:raw=json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    except (TypeError,ValueError)as exc:raise ValueError('Calibration metadata must be finite JSON.')from exc
    return hashlib.sha256(raw).hexdigest()


def validate_calibration(calibration):
    """Pure validation for v1 calibrations and recursively bound fixed-anchor growth."""
    content_sha256(calibration)
    if (not isinstance(calibration,dict)or calibration.get('schema')not in {SCHEMA,EXTENSION_SCHEMA}
            or calibration.get('labels_used')is not False or calibration.get('clamping')is not False
            or calibration.get('probabilities')is not False):raise ValueError('Unsupported or label-derived calibration.')
    signature=calibration.get('signature')
    if not isinstance(signature,dict)or set(signature)!=set(SIGNATURE):raise ValueError('Malformed calibration signature.')
    if any(not isinstance(signature[key],str)or not signature[key]for key in ('model','model_revision','preprocess')):
        raise ValueError('Malformed calibration model signature.')
    crops=signature['crop_settings']
    if (not isinstance(crops,dict)or not isinstance(crops.get('scales'),list)or not crops['scales']
            or any(type(v)not in(int,float)or not math.isfinite(v)or not 0<v<=1 for v in crops['scales'])
            or type(crops.get('overlap'))not in(int,float)or not 0<=crops['overlap']<1):
        raise ValueError('Malformed calibration crop signature.')
    if calibration.get('runtime')is not None and not isinstance(calibration['runtime'],dict):raise ValueError('Malformed calibration runtime.')
    for field in ('source_rankings_sha256','legacy_calibration_sha256'):
        value=calibration.get(field)
        if value is not None and(not isinstance(value,str)or not re.fullmatch('[0-9a-f]{64}',value)):
            raise ValueError('Malformed calibration source hash.')
    count=calibration.get('cohort_images')
    if type(count)is not int or count<1:raise ValueError('Calibration cohort count must be positive.')
    def indexed(field):
        rows=calibration.get(field)
        if not isinstance(rows,list)or not rows:raise ValueError('Calibration '+field+' must be nonempty.')
        result={}
        for row in rows:
            ident=identity(row)
            if ident in result:raise ValueError('Duplicate calibration '+field+'.')
            result[ident]=row
        return result
    references=indexed('reference_identities');entries=indexed('booth_medians')
    if set(entries)!={ident for ident in references if ident[2]=='booth'}:
        raise ValueError('Calibration booth median identities are missing or unexpected.')
    medians={ident:number(row.get('median'),True)for ident,row in entries.items()}
    if any(type(row.get('observations'))is not int or row['observations']!=count for row in entries.values()):
        raise ValueError('Calibration median observation counts differ from cohort.')
    anchor=number(calibration.get('anchor'),True)
    cohort=calibration.get('background_cohort_ids')
    if cohort is not None and (not isinstance(cohort,list)or any(not isinstance(i,str)or not i for i in cohort)
                              or len(cohort)!=count or len(set(cohort))!=count):raise ValueError('Malformed or duplicate background cohort IDs.')
    if calibration['schema']==SCHEMA:
        if anchor!=statistics.median(medians.values()):raise ValueError('Calibration anchor differs from booth median anchor.')
    else:
        parent=calibration.get('parent_calibration')
        if calibration.get('parent_content_sha256')!=content_sha256(parent):raise ValueError('Embedded parent calibration hash differs.')
        previous=validate_calibration(parent)
        if signature!=parent['signature']or calibration.get('runtime')!=parent.get('runtime'):
            raise ValueError('Extension signature or runtime differs from parent.')
        if anchor!=previous['anchor']:raise ValueError('Extension anchor differs from parent anchor.')
        if not set(previous['references'])<set(references):raise ValueError('Extension must preserve and genuinely grow parent identities.')
        for ident,row in previous['references'].items():
            if references[ident]!=row:raise ValueError('Extension mutated a parent reference identity.')
        for ident,row in previous['entries'].items():
            if entries.get(ident)!=row:raise ValueError('Extension mutated a parent median or metadata.')
        if count!=parent['cohort_images']or cohort is None:raise ValueError('Extension background cohort differs from parent.')
        verification=calibration.get('parent_cohort_verification')
        if not isinstance(verification,dict)or verification.get('parent_calibration_validated')is not True:
            raise ValueError('Extension lacks parent cohort verification.')
        recorded_ids=verification.get('parent_cohort_ids')
        if (not isinstance(recorded_ids,list)or any(not isinstance(i,str)or not i for i in recorded_ids)
                or len(recorded_ids)!=count or len(set(recorded_ids))!=count):raise ValueError('Malformed parent cohort verification IDs.')
        parent_ids=previous['cohort_ids']or recorded_ids
        if set(recorded_ids)!=set(parent_ids):raise ValueError('Parent cohort verification IDs differ.')
        if (not isinstance(parent_ids,list)or len(parent_ids)!=count or len(set(parent_ids))!=count
                or set(cohort)!=set(parent_ids)):raise ValueError('Extension background cohort IDs differ from parent.')
        observed=verification.get('parent_rankings_sha256');expected=parent.get('source_rankings_sha256')
        if observed is not None and(not isinstance(observed,str)or not re.fullmatch('[0-9a-f]{64}',observed)):
            raise ValueError('Malformed parent rankings hash.')
        if observed is not None and expected is not None and observed!=expected:
            raise ValueError('Extension parent rankings source hash differs.')
        method=verification.get('method')
        if method not in {'legacy_parent_rankings_fit_and_ids','recorded_parent_cohort_ids'}:
            raise ValueError('Malformed parent cohort verification method.')
        if previous['cohort_ids']is None and(method!='legacy_parent_rankings_fit_and_ids'
                or verification.get('parent_rankings_fit_validated')is not True):
            raise ValueError('Legacy extension requires validated parent rankings provenance.')
        if type(verification.get('parent_rankings_fit_validated'))is not bool:
            raise ValueError('Malformed parent fit verification flag.')
        if any(ident[0]in {i[0]for i in previous['references']}for ident in set(references)-set(previous['references'])):
            raise ValueError('Added identities must use genuinely new reference bytes.')
    return {'references':references,'entries':entries,'medians':medians,'anchor':anchor,'cohort_ids':cohort}


def extend(rankings,calibration,source_sha256=None,parent_rankings=None,parent_rankings_sha256=None):
    """Fit only new references on the same unlabeled cohort; keep all old offsets."""
    previous=validate_calibration(calibration);refs=validate(rankings)
    if {key:rankings[key]for key in SIGNATURE}!=calibration['signature']or rankings.get('runtime')!=calibration.get('runtime'):
        raise ValueError('Extension rankings signature or runtime differs from parent.')
    old=set(previous['references']);current=set(refs.values())
    if not old<current:raise ValueError('Extension must preserve and genuinely grow parent identities.')
    if any(i[0]in {p[0]for p in old}for i in current-old):raise ValueError('Added identities must use genuinely new reference bytes.')
    cohort=sorted(row['id']for row in rankings['images']);parent_ids=previous['cohort_ids']
    method='recorded_parent_cohort_ids'
    if parent_rankings is not None:
        parent_refs=validate(parent_rankings)
        if ({key:parent_rankings[key]for key in SIGNATURE}!=calibration['signature']
                or parent_rankings.get('runtime')!=calibration.get('runtime')
                or set(parent_refs.values())!=old):raise ValueError('Parent rankings metadata differs from parent calibration.')
        supplied_ids=sorted(row['id']for row in parent_rankings['images'])
        if parent_ids is None:
            parent_fit=fit(parent_rankings)
            for field in ('signature','runtime','anchor','cohort_images'):
                if parent_fit.get(field)!=calibration.get(field):raise ValueError('Parent rankings do not reproduce the parent fit.')
            fitted=validate_calibration(parent_fit)
            if fitted['references']!=previous['references']or fitted['medians']!=previous['medians']:
                raise ValueError('Parent rankings do not reproduce parent identities and medians.')
            parent_ids=supplied_ids;method='legacy_parent_rankings_fit_and_ids'
        elif set(parent_ids)!=set(supplied_ids):raise ValueError('Provided parent rankings cohort IDs differ.')
        expected=calibration.get('source_rankings_sha256')
        if expected is not None and parent_rankings_sha256 is not None and expected!=parent_rankings_sha256:
            raise ValueError('Parent rankings source hash differs from calibration.')
    if parent_ids is None:raise ValueError('Legacy v1 parent lacks cohort IDs; supply parent_rankings (--parent-rankings).')
    if set(cohort)!=set(parent_ids):raise ValueError('Expanded background cohort IDs differ from parent.')
    result=copy.deepcopy(calibration)
    result.update(schema=EXTENSION_SCHEMA,rule='booth raw - per-reference median + inherited parent anchor; logos unchanged',
        parent_calibration=copy.deepcopy(calibration),
        parent_content_sha256=content_sha256(calibration),background_cohort_ids=cohort,
        source_rankings_sha256=source_sha256,
        parent_cohort_verification={'method':method,'parent_calibration_validated':True,
            'parent_rankings_fit_validated':method=='legacy_parent_rankings_fit_and_ids','parent_cohort_ids':sorted(parent_ids),
            'parent_rankings_sha256':parent_rankings_sha256,
            'byte_binding':'provided_file_digest'if parent_rankings_sha256 else'not_supplied_in_memory; cohort/fit validation only'})
    result['reference_identities']=copy.deepcopy(calibration['reference_identities'])
    result['booth_medians']=copy.deepcopy(calibration['booth_medians'])
    for ident in sorted(current-old):
        sha,name,kind=ident;result['reference_identities'].append({'sha256':sha,'name':name,'kind':kind})
        if kind=='booth':
            values=[m['score']for image in rankings['images']for brand in image['ranking']for m in brand['matches']
                    if refs[str(Path(m['reference_file']).resolve())]==ident]
            result['booth_medians'].append({'sha256':sha,'name':name,'kind':kind,'median':statistics.median(values),'observations':len(values)})
    validate_calibration(result)
    return result


def apply(rankings,calibration):
    refs=validate(rankings)
    checked=validate_calibration(calibration)
    if calibration['signature']!={key:rankings[key]for key in SIGNATURE}:
        raise ValueError('Calibration model, preprocessing or crop settings differ.')
    if calibration.get('runtime')is not None and calibration['runtime']!=rankings.get('runtime'):
        raise ValueError('Calibration feature runtime differs.')
    if set(refs.values())!=set(checked['references']):raise ValueError('Calibration reference identities differ from gallery.')
    medians=checked['medians'];anchor=checked['anchor']
    output=copy.deepcopy(rankings)
    for image in output['images']:
        for brand in image['ranking']:
            for match in brand['matches']:
                ident=refs[str(Path(match['reference_file']).resolve())]
                offset=anchor-medians[ident]if ident[2]=='booth'else 0.
                match.update(adjusted_score=number(match['score']+offset),background_offset=offset)
            brand['matches'].sort(key=lambda m:(-m['adjusted_score'],m['reference_file']))
            brand['adjusted_score']=max(m['adjusted_score']for m in brand['matches'])
        image['ranking'].sort(key=lambda b:(-b['adjusted_score'],b['name']))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest='command',required=True)
    for command in ('fit','apply','extend'):
        sub=commands.add_parser(command);sub.add_argument('--rankings',required=True,type=Path);sub.add_argument('--output',required=True,type=Path)
        if command=='fit':sub.add_argument('--legacy-calibration',type=Path)
        else:sub.add_argument('--calibration',required=True,type=Path)
        if command=='extend':sub.add_argument('--parent-rankings',type=Path)
    args=parser.parse_args();rankings=json.loads(args.rankings.read_text())
    if args.output.exists():raise ValueError('Output exists. Preserve it and choose a new path.')
    if args.command=='fit':
        legacy=json.loads(args.legacy_calibration.read_text())if args.legacy_calibration else None
        result=fit(rankings,digest(args.rankings),legacy,digest(args.legacy_calibration)if args.legacy_calibration else None)
    elif args.command=='extend':
        parent=json.loads(args.parent_rankings.read_text())if args.parent_rankings else None
        result=extend(rankings,json.loads(args.calibration.read_text()),digest(args.rankings),parent,
                      digest(args.parent_rankings)if args.parent_rankings else None)
    else:
        result=apply(rankings,json.loads(args.calibration.read_text()))
        result['background_calibration']={'calibration_sha256':digest(args.calibration),
                                          'source_rankings_sha256':digest(args.rankings),'helper_sha256':digest(__file__)}
    save_json(args.output,result)
    print(json.dumps({'output':str(args.output),'images':len(rankings['images'])}))


if __name__=='__main__':main()
