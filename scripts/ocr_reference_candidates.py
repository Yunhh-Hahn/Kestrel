"""Propose UNCERTAIN names from raw OCR; never promote memory or use score labels."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import queue
import re
import subprocess
import tempfile
import time
import unicodedata

from PIL import Image
from image_decode import decoder_identity, open_rgb
from ocr_url_evidence import non_url_segments, url_evidence

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = dict(rotations_clockwise=[0,90,180,270],exif_transpose=True,max_edge=2400,
                jpeg_quality=95,subsampling=0,tiles=False,recognition='accurate',
                language_correction=False,language='en-US',confidence_filter=None)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_readings(readings, candidate_count=1, upright_first=False):
    candidate_count=validate_candidate_count(candidate_count)
    if not isinstance(readings,list) or any(
            not isinstance(r,dict) or type(r.get('rotation_clockwise')) is not int
            or not isinstance(r.get('text'),list) for r in readings):
        raise ValueError('OCR rotations need integer angles and text lists')
    angles=sorted(r['rotation_clockwise'] for r in readings)
    if angles!=[0,90,180,270] and not (upright_first and angles==[0]):
        raise ValueError('OCR must return all four rotations or just 0° in upright-first mode')
    for rotation in readings:
        for row in rotation['text']:
            if not isinstance(row,dict):
                raise ValueError('OCR text observations must be objects')
            alternatives=row.get('candidates')
            if alternatives is None:
                continue
            if not isinstance(alternatives,list) or not alternatives:
                raise ValueError('OCR candidates must be a non-empty list when present')
            if len(alternatives)>candidate_count:
                raise ValueError('OCR returned more candidates than requested')
            previous=1.0
            for rank,candidate in enumerate(alternatives):
                if not isinstance(candidate,dict):
                    raise ValueError('Each OCR candidate must be an object')
                confidence=candidate.get('confidence')
                if (type(candidate.get('rank')) is not int or candidate['rank']!=rank
                        or not isinstance(candidate.get('text'),str)
                        or not candidate['text'].strip() or type(confidence) not in (int,float)
                        or not 0<=confidence<=1 or confidence>previous):
                    raise ValueError('OCR candidates need contiguous ranks and ordered finite confidence values')
                previous=confidence
            if (alternatives[0]['text']!=row.get('text') or
                    alternatives[0]['confidence']!=row.get('confidence')):
                raise ValueError('OCR candidate rank zero must match the compatibility text and confidence')
        if candidate_count>1 and any('candidates' not in row for row in rotation['text']):
            raise ValueError('Multi-candidate OCR output is missing alternatives')


def validate_max_edge(value):
    if type(value) is not int or not 256 <= value <= 8192:
        raise ValueError('OCR max_edge must be an integer from 256 to 8192.')
    return value


def max_edge_argument(value):
    try:
        if not re.fullmatch(r'[0-9]+',value):raise ValueError()
        return validate_max_edge(int(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError('OCR max_edge must be an integer from 256 to 8192.') from error


def validate_custom_words(value):
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError('OCR custom words must be a list of strings')
    words=[]
    seen=set()
    for word in value:
        if not isinstance(word,str) or not word.strip():
            raise ValueError('OCR custom words must be non-empty strings')
        word=word.strip()
        if word not in seen:
            words.append(word)
            seen.add(word)
    return words


def runtime_custom_words(context):
    """Build a generic Vision lexicon from canonical names and unique name/product aliases."""
    sponsors=context.get('sponsors',[])
    if not isinstance(sponsors,list) or any(not isinstance(row,dict) or not isinstance(row.get('name'),str)
                                             for row in sponsors):
        raise ValueError('Context sponsors must be objects with canonical names')
    canonical=[(normalized(row['name']),row['name']) for row in sponsors if normalized(row['name'])]
    words=[row['name'] for row in sponsors]
    alias_groups={}
    for field in ('name_equivalents','product_mappings'):
        mappings=context.get(field,{})
        if not isinstance(mappings,dict):
            raise ValueError(f'Context {field} must be an alias-to-owner object')
        for literal,owner in mappings.items():
            if not isinstance(literal,str) or not isinstance(owner,str):
                continue
            owners={name for key,name in canonical if key==normalized(owner)}
            if len(owners)==1:
                alias_groups.setdefault(normalized(literal),[]).append((literal,next(iter(owners))))
    for group in alias_groups.values():
        alias_owners={owner for _,owner in group}
        alias_key=normalized(group[0][0])
        canonical_owners={name for key,name in canonical if key==alias_key and key}
        if alias_key and len(alias_owners)==1 and (not canonical_owners or canonical_owners==alias_owners):
            words.extend(literal for literal,_ in group)
    return sorted(validate_custom_words(words),key=lambda word:(word.casefold(),word))


def ocr_settings(max_edge=2400, language_correction=False, custom_words=None, upright_first=False):
    if type(language_correction) is not bool:
        raise ValueError('OCR language_correction must be boolean')
    if type(upright_first) is not bool:
        raise ValueError('OCR upright_first must be boolean')
    words=validate_custom_words(custom_words)
    if custom_words is not None and not language_correction:
        raise ValueError('OCR custom words require language correction')
    settings=dict(SETTINGS,max_edge=validate_max_edge(max_edge))
    # Keep the historical default settings and cache identity unchanged.
    if upright_first:
        settings['upright_first']=True
    if language_correction:
        settings['language_correction']=True
        settings['custom_words']=words
        runtime=os.uname()
        settings['vision_runtime']={'os_version':platform.mac_ver()[0],
                                    'kernel_release':runtime.release,
                                    'kernel_version':runtime.version,
                                    'machine':runtime.machine}
    return settings


def validate_corrected_readings(readings, language_correction):
    if not language_correction:
        return
    revisions=[rotation.get('vision_request_revision') for rotation in readings]
    systems=[rotation.get('operating_system') for rotation in readings]
    if any(type(revision)is not int or revision<1 for revision in revisions):
        raise ValueError('Corrected OCR is missing its effective Vision request revision')
    if len(set(revisions))!=1:
        raise ValueError('Vision request revision changed across OCR rotations')
    if any(not isinstance(system,str) or not system for system in systems) or len(set(systems))!=1:
        raise ValueError('Corrected OCR is missing consistent operating-system metadata')


def validate_candidate_count(value):
    if type(value)is not int or not 1<=value<=10:
        raise ValueError('OCR candidate_count must be an integer from 1 to 10.')
    return value


def candidate_count_argument(value):
    try:
        if not re.fullmatch(r'[0-9]+',value):raise ValueError()
        return validate_candidate_count(int(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError('OCR candidate_count must be an integer from 1 to 10.') from error


def validate_ocr_settings(artifact, max_edge=2400, candidates=False, candidate_count=1,
                          language_correction=None, custom_words=None, upright_first=False):
    """Missing settings are compatible only with the historical 2400 default."""
    if language_correction is None:
        expected=ocr_settings(max_edge,upright_first=upright_first)
        if custom_words is not None:
            raise ValueError('custom_words requires an explicit language_correction policy')
    else:
        expected=ocr_settings(max_edge,language_correction,custom_words,upright_first)
    if validate_candidate_count(candidate_count)>1:
        expected['candidate_count']=candidate_count
    declarations=[]
    field='ocr_settings' if candidates else 'settings'
    if field in artifact:declarations.append(artifact[field])
    embedded=artifact.get('ocr_evidence') if candidates else None
    if isinstance(embedded,dict) and 'settings' in embedded:declarations.append(embedded['settings'])
    if len(declarations)>1 and any(settings!=declarations[0] for settings in declarations[1:]):
        raise ValueError('Outer and embedded OCR settings differ.')
    if not declarations:
        if upright_first or max_edge!=2400 or candidate_count>1 or language_correction is True or custom_words is not None:
            raise ValueError('Cached OCR needs explicit settings for this OCR policy.')
    else:
        for settings in declarations:
            if language_correction is None:
                fixed={k:v for k,v in settings.items() if k not in {'language_correction','custom_words','vision_runtime'}}
                expected_fixed={k:v for k,v in expected.items() if k!='language_correction'}
                if fixed!=expected_fixed:
                    raise ValueError('Cached OCR settings differ from the selected max_edge or OCR policy.')
                corrected=settings.get('language_correction',False)
                words=validate_custom_words(settings.get('custom_words'))
                runtime=settings.get('vision_runtime')
                if type(corrected)is not bool or (settings.get('custom_words') is not None and not corrected):
                    raise ValueError('Cached OCR custom words require language correction.')
                if corrected and (settings.get('custom_words') is None or not isinstance(runtime,dict)
                                  or not isinstance(runtime.get('os_version'),str)
                                  or not isinstance(runtime.get('kernel_release'),str)
                                  or not isinstance(runtime.get('kernel_version'),str)
                                  or not isinstance(runtime.get('machine'),str)):
                    raise ValueError('Corrected OCR settings are missing runtime and word bindings.')
                if corrected:
                    validate_custom_words(settings['custom_words'])
            elif settings!=expected:
                raise ValueError('Cached OCR settings differ from the selected max_edge or OCR policy.')
    readings_artifact=artifact.get('ocr_evidence') if candidates and isinstance(artifact.get('ocr_evidence'),dict) else artifact
    if declarations and isinstance(readings_artifact.get('images'),list):
        corrected=any(settings.get('language_correction') is True for settings in declarations)
        for image in readings_artifact['images']:
            if isinstance(image,dict) and isinstance(image.get('rotations'),list):
                validate_corrected_readings(image['rotations'],corrected)


def _ocr_command(binary, source, settings, candidate_count, language_correction):
    command=[str(binary),source]
    if source=='--daemon' or settings.get('upright_first'):
        command.extend(['--max-edge',str(settings['max_edge'])])
    if settings.get('upright_first'):
        command.append('--upright-first')
    if candidate_count>1:
        command.extend(['--candidate-count',str(candidate_count)])
    if language_correction:
        command.append('--language-correction')
        for word in settings['custom_words']:
            command.extend(['--custom-word',word])
    return command


def _start_ocr_daemon(binary, settings, candidate_count, language_correction):
    """Start persistent `ocr --daemon` process; return Popen or None if binary lacks daemon support."""
    command=_ocr_command(binary,'--daemon',settings,candidate_count,language_correction)
    try:
        proc=subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except OSError:
        return None
    try:
        ready_line=proc.stdout.readline() if proc.stdout else ''
        ready=json.loads(ready_line) if ready_line.strip() else {}
        if ready.get('daemon_ready') is True:
            return proc
    except Exception:
        pass
    try:
        if proc.stdin:
            proc.stdin.close()
        proc.terminate()
        proc.wait(timeout=2)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=2)
        except Exception:
            pass
    return None


def _close_ocr_daemon(proc):
    if proc is None:
        return
    try:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
    except Exception:
        pass
    try:
        if proc.stdout and not proc.stdout.closed:
            proc.stdout.close()
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=2)
        except Exception:
            pass


def _write_ocr_cache(cache_path, evidence):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f'.{cache_path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp')
    try:
        with tmp.open('w') as handle:
            json.dump(evidence, handle, indent=2)
        try:
            os.link(tmp, cache_path)
            tmp.unlink(missing_ok=True)
        except FileExistsError:
            tmp.unlink(missing_ok=True)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _run_daemon_request(daemon, path, settings, candidate_count, language_correction):
    req = json.dumps({'file': str(path), 'max_edge': settings['max_edge']})
    daemon.stdin.write(req + '\n')
    daemon.stdin.flush()
    resp_line = daemon.stdout.readline()
    if not resp_line:
        raise RuntimeError('OCR daemon exited unexpectedly')
    result = json.loads(resp_line)
    if result.get('error'):
        raise RuntimeError(result['error'])
    returned = result.get('file')
    canonical = str(Path(returned).resolve()) if isinstance(returned, str) and Path(returned).is_absolute() else None
    if canonical != str(path):
        raise ValueError('OCR daemon returned an unknown source file')
    original_size = result.get('original_exif_oriented_size')
    if not isinstance(original_size, list) or len(original_size) != 2:
        raise ValueError('OCR daemon missing original_exif_oriented_size')
    readings = result.get('rotations', [])
    validate_readings(readings, candidate_count, upright_first=settings.get('upright_first', False))
    validate_corrected_readings(readings, language_correction)
    return original_size, readings


def _ocr_image(source, path, cache_key, evidence, *, cache_hit):
    binding = evidence['binding']
    return dict(id=source['id'], file=str(path), source_sha256=binding['source_sha256'],
                **{key: evidence[key] for key in ('original_exif_oriented_size', 'rotations', 'seconds')},
                cache_hit=cache_hit, cache_key=cache_key,
                **({'decoder': binding['decoder']} if 'decoder' in binding else {}))


def run_ocr(inputs, cache=None, binary=None, max_edge=2400, candidate_count=1,
            language_correction=False, custom_words=None, observer=None, use_daemon=True,
            verify_source_hashes=True, workers=None, upright_first=False):
    """Read source files only; ignore all manifest fields except id and file."""
    settings=ocr_settings(max_edge,language_correction,custom_words,upright_first)
    candidate_count=validate_candidate_count(candidate_count)
    if candidate_count>1:
        settings['candidate_count']=candidate_count
    binary=Path(binary) if binary is not None else ROOT/'scripts/ocr'
    executable_sha256=digest(binary)
    if workers is None:
        resolved_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
    else:
        resolved_workers = max(1, int(workers))

    def cache_entry(binding, *, native):
        # Preserve the original key for Vision's native thumbnail decode. PIL
        # resizes and re-encodes the pixels before Vision sees them.
        if not native:
            binding = dict(binding, preprocessing_backend='pil-jpeg-v1')
        cache_key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        cache_path = Path(cache)/(cache_key+'.json') if cache is not None else None
        cached = json.loads(cache_path.read_text()) if cache_path and cache_path.exists() else None
        if cached is not None:
            if cached.get('binding') != binding:
                raise ValueError('OCR cache does not match source and settings')
            validate_readings(cached['rotations'], candidate_count, upright_first)
            validate_corrected_readings(cached['rotations'], language_correction)
        return binding, cache_key, cache_path, cached

    prefer_native = use_daemon and observer is None
    prepared = []
    rows = []
    uncached_indices = []
    for idx, source in enumerate(inputs['images']):
        path=Path(source['file']).resolve()
        if verify_source_hashes:
            source_sha256=digest(path)
            if source['id']!=source_sha256:
                raise ValueError('Original bytes differ from input ID')
        else:
            source_sha256=source['id']
        binding=dict(source_sha256=source_sha256,settings=settings,
                     executable_sha256=executable_sha256)
        decoder=decoder_identity(path)
        if decoder is not None:
            binding['decoder']=decoder
        binding, cache_key, cache_path, cached = cache_entry(binding, native=prefer_native)
        prepared.append((source, path, source_sha256, binding, cache_key, cache_path))
        if cached is None:
            uncached_indices.append(idx)
            rows.append(None)
        else:
            rows.append(_ocr_image(source, path, cache_key, cached, cache_hit=True))

    if not uncached_indices:
        return dict(settings=settings,executable_sha256=executable_sha256,images=rows)

    can_parallel = prefer_native and resolved_workers > 1 and len(uncached_indices) > 1
    if can_parallel:
        daemons = []
        pool_q = queue.Queue()
        try:
            first = _start_ocr_daemon(binary, settings, candidate_count, language_correction)
            if first is not None:
                daemons.append(first)
                pool_q.put(first)
                target_n = min(resolved_workers, len(uncached_indices))
                for _ in range(target_n - 1):
                    d = _start_ocr_daemon(binary, settings, candidate_count, language_correction)
                    if d is None:
                        break
                    daemons.append(d)
                    pool_q.put(d)

                def _process_one(idx):
                    source, path, source_sha256, binding, cache_key, cache_path = prepared[idx]
                    started = time.perf_counter()
                    d = pool_q.get()
                    try:
                        if d.poll() is not None:
                            raise RuntimeError('OCR daemon exited unexpectedly')
                        original_size, readings = _run_daemon_request(
                            d, path, settings, candidate_count, language_correction
                        )
                    finally:
                        pool_q.put(d)
                    if (verify_source_hashes and digest(path)!=source_sha256) or digest(binary)!=executable_sha256:
                        raise ValueError('Source or OCR executable changed during OCR')
                    evidence=dict(binding=binding,original_exif_oriented_size=original_size,
                                  rotations=sorted(readings,key=lambda r:r['rotation_clockwise']),
                                  seconds=time.perf_counter()-started)
                    if cache_path:
                        _write_ocr_cache(cache_path, evidence)
                    return idx, _ocr_image(source, path, cache_key, evidence, cache_hit=False)

                with ThreadPoolExecutor(max_workers=len(daemons)) as ex:
                    for idx, row in ex.map(_process_one, uncached_indices):
                        rows[idx] = row
                return dict(settings=settings,executable_sha256=executable_sha256,images=rows)
        finally:
            for d in daemons:
                _close_ocr_daemon(d)

    daemon=None
    daemon_checked=not prefer_native
    try:
        for idx in uncached_indices:
            source, path, source_sha256, binding, cache_key, cache_path = prepared[idx]
            started=time.perf_counter()
            if not daemon_checked:
                daemon=_start_ocr_daemon(binary,settings,candidate_count,language_correction)
                daemon_checked=True
            if daemon is not None and daemon.poll() is None:
                original_size, readings = _run_daemon_request(
                    daemon, path, settings, candidate_count, language_correction
                )
            else:
                # Startup can fail, or the daemon can exit between photos. Look
                # up the fallback key before decoding and use it for any write.
                if prefer_native:
                    binding, cache_key, cache_path, cached = cache_entry(binding, native=False)
                    if cached is not None:
                        rows[idx] = _ocr_image(source, path, cache_key, cached, cache_hit=True)
                        continue
                with open_rgb(path) as original:
                    image=original.copy()
                try:
                    original_size=list(image.size)
                    image.thumbnail((settings['max_edge'],settings['max_edge']),Image.Resampling.LANCZOS)
                    readings=[]
                    with tempfile.TemporaryDirectory(prefix='surge-ocr-rotations-') as temporary:
                        files={}
                        # In adaptive mode Swift owns the fallback, even without a daemon.
                        for angle in ([0] if upright_first else settings['rotations_clockwise']):
                            target=Path(temporary)/f'r{angle:03d}.jpg'
                            with image.rotate(-angle,expand=True) as rotated:
                                files[str(target.resolve())]=(angle,list(rotated.size))
                                rotated.save(target,quality=settings['jpeg_quality'],subsampling=settings['subsampling'])
                        command=_ocr_command(binary,temporary,settings,candidate_count,language_correction)
                        if observer:
                            observer('recognizer_started', dict(inputs=[dict(rotation=a, sha256=digest(p), bytes=Path(p).stat().st_size)
                                for p,(a,size) in sorted(files.items())]))
                        try:
                            raw=subprocess.check_output(command,text=True)
                        except BaseException:
                            if observer:observer('recognizer_failed', {})
                            raise
                        if observer:observer('recognizer_completed', {})
                        for line in raw.splitlines():
                            result=json.loads(line)
                            if result.get('error'):
                                raise RuntimeError(result['error'])
                            returned = result.get('file')
                            canonical = str(Path(returned).resolve()) if isinstance(returned,str) and Path(returned).is_absolute() else None
                            if canonical not in files:
                                raise ValueError('OCR returned an unknown source file')
                            if upright_first:
                                readings.extend(result['rotations'])
                                continue
                            angle,size=files[canonical]
                            reading=dict(rotation_clockwise=angle,size=size,seconds=result['seconds'],
                                         text=result.get('text',[]))
                            if 'vision_request_revision' in result:
                                reading['vision_request_revision']=result['vision_request_revision']
                            if 'operating_system' in result:
                                reading['operating_system']=result['operating_system']
                            readings.append(reading)
                        validate_readings(readings,candidate_count,upright_first)
                        validate_corrected_readings(readings,language_correction)
                finally:
                    image.close()
            if (verify_source_hashes and digest(path)!=source_sha256) or digest(binary)!=executable_sha256:
                raise ValueError('Source or OCR executable changed during OCR')
            evidence=dict(binding=binding,original_exif_oriented_size=original_size,
                          rotations=sorted(readings,key=lambda r:r['rotation_clockwise']),
                          seconds=time.perf_counter()-started)
            if cache_path:
                _write_ocr_cache(cache_path, evidence)
            rows[idx] = _ocr_image(source, path, cache_key, evidence, cache_hit=False)
    finally:
        _close_ocr_daemon(daemon)
    return dict(settings=settings,executable_sha256=executable_sha256,images=rows)


def tokens(text):
    return re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',text).casefold())


def normalized(text):
    return ''.join(tokens(text))


def alias_map(context):
    suffix_enabled=context.get('company_suffix_acronyms',False)
    if type(suffix_enabled)is not bool:
        raise ValueError('company_suffix_acronyms must be a boolean.')
    aliases = {}
    names = [r['name'] for r in context.get('sponsors',[])]
    def add(literal,name):
        aliases.setdefault(normalized(literal),set()).add(name)
    for name in names:
        add(name,name)
    for field in ('product_mappings','name_equivalents','project_mappings'):
        for literal,name in context.get(field,{}).items():
            matches=[n for n in names if normalized(n)==normalized(name)]
            for canonical in matches or [name]:
                add(literal,canonical)
    acronyms = {}
    for name in names:
        acronym=''.join(word[0] for word in tokens(name))
        if len(acronym)>=3:
            acronyms.setdefault(acronym,set()).add(name)
    for acronym,matches in acronyms.items():
        aliases.setdefault(acronym,set()).update(matches)
    if suffix_enabled:
        suffixes={}
        first_tokens={}
        for name in names:
            parts=tokens(name)
            if parts:first_tokens.setdefault(parts[0],set()).add(name)
            # Keep the original case but use the same word boundaries as tokens().
            words=re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',name))
            if (not name.isascii() or len(words)<4 or not words[0].isupper()
                    or not all(word.isalpha()for word in words)):
                continue
            acronym=normalized(''.join(word[0]for word in words[1:]))
            if len(acronym)>=3:suffixes.setdefault(acronym,set()).add(name)
        for acronym,matches in suffixes.items():
            # Preserve even ambiguous declared keys; never replace an existing alias.
            if (acronym not in aliases and len(matches)==1
                    and first_tokens.get(acronym,set())<=matches):
                aliases[acronym]=matches
    return {literal:next(iter(matches)) for literal,matches in aliases.items() if literal and len(matches)==1}


def _complete_token_span(parts, target):
    """Join adjacent whole tokens without matching inside the first or last one."""
    for first in range(len(parts)):
        span = ''
        for last in range(first, len(parts)):
            span += parts[last]
            if span == target:
                return True
            if not target.startswith(span):
                break
    return False


def complete_project_alias(text,literal):
    """Match a whole contiguous token span, permitting punctuation or token joins."""
    return _complete_token_span(tokens(text), normalized(literal))


def inverse_bbox(box,rotation):
    """Map rotated top-left normalized xywh to original EXIF-oriented xyxy."""
    if (not isinstance(box,list) or len(box)!=4 or any(type(v) not in (int,float) for v in box)
            or rotation not in (0,90,180,270)):
        return None
    x,y,w,h=box
    if not (0<=x<=1 and 0<=y<=1 and 0<=w<=1 and 0<=h<=1 and x+w<=1.000001 and y+h<=1.000001):
        return None
    if rotation==90:
        x,y,w,h=y,1-x-w,h,w
    elif rotation==180:
        x,y=1-x-w,1-y-h
    elif rotation==270:
        x,y,w,h=1-y-h,x,h,w
    return [max(0.,min(1.,v)) for v in (x,y,x+w,y+h)]


def company_ocr_options(context):
    """Validate optional candidate guards before examining OCR evidence."""
    minimum=context.get('company_ocr_min_chars',6)
    if type(minimum)is not int or minimum not in(5,6):
        raise ValueError('company_ocr_min_chars must be an integer of 5 or 6.')
    same_reading=context.get('short_company_same_reading_consensus',False)
    if type(same_reading)is not bool:
        raise ValueError('short_company_same_reading_consensus must be a boolean.')
    if same_reading and context.get('short_company_ocr_consensus',False)is not True:
        raise ValueError('short_company_same_reading_consensus requires short_company_ocr_consensus=true.')
    return minimum,same_reading


def company_one_edit_matches(image,context):
    """Yield possible canonical company corrections over complete OCR token spans."""
    minimum,_=company_ocr_options(context)
    canonical={}
    for row in context.get('sponsors',[]):
        literal=normalized(row['name'])
        if len(literal)>=minimum:canonical.setdefault(literal,set()).add(row['name'])
    if not canonical:return
    def distance(a,b):
        if abs(len(a)-len(b))>1:return 2
        if len(a)==len(b):return sum(x!=y for x,y in zip(a,b))
        if len(a)>len(b):a,b=b,a
        i=j=changes=0
        while i<len(a)and j<len(b):
            if a[i]==b[j]:i+=1;j+=1
            else:changes+=1;j+=1
            if changes>1:return 2
        return changes+(j<len(b))
    maximum=max(map(len,canonical))+1
    for rotation in image.get('rotations',[]):
        angle=rotation['rotation_clockwise']
        for row in rotation.get('text',[]):
            parts=tokens(row['text'])
            for first in range(len(parts)):
                span=''
                for last in range(first,len(parts)):
                    span+=parts[last]
                    if len(span)>maximum:break
                    matches={name:literal for literal,owners in canonical.items()if distance(span,literal)<=1 for name in owners}
                    # Exact supplied spelling takes precedence; otherwise retain
                    # all plausible owners for review instead of discarding a tie.
                    if any(span==literal for literal in matches.values()):continue
                    for name,literal in sorted(matches.items()):
                        box=row.get('box_in_region')
                        top=[box[0],1-box[1]-box[3],box[2],box[3]]if isinstance(box,list)and len(box)==4 and all(type(v)in(int,float)for v in box)else None
                        original=inverse_bbox(top,angle)if row.get('region_index',0)==0 else None
                        yield name,dict(basis='ocr_company_one_edit',alias_key=literal,text=row['text'],
                            normalized_span=span,token_span=[first,last+1],edit_distance=1,
                            possible_owners=sorted(matches),tier='possible_yes',
                            confidence=row.get('confidence'),uprighting_rotation_clockwise=angle,
                            rotated_box_in_region=box,region_index=row.get('region_index',0),bbox_xyxy=original,
                            source_sha256=image.get('source_sha256',image.get('id')))


def short_company_consensus(image,context):
    """Corroborate one trailing-character reading across rotations and the same region."""
    _,same_reading=company_ocr_options(context)
    aliases=alias_map(context);short={}
    for row in context.get('sponsors',[]):
        key=normalized(row['name'])
        if 3<=len(key)<=5:short.setdefault(key,set()).add(row['name'])
    observations=[]
    for rotation in image.get('rotations',[]):
        angle=rotation['rotation_clockwise']
        for row in rotation.get('text',[]):
            words=tokens(row['text']);confidence=row.get('confidence',0)
            if (len(words)!=1 or words[0]in aliases or type(confidence)not in(int,float)
                    or not .8<=confidence<=1 or row.get('region_index',0)!=0):continue
            token=words[0]
            owners={name for key,names in short.items()if len(token)==len(key)+1 and token.startswith(key)
                    for name in names if aliases.get(key)==name}
            if len(owners)!=1:continue
            box=row.get('box_in_region')
            if not isinstance(box,list)or len(box)!=4 or any(type(v)not in(int,float)for v in box):continue
            original=inverse_bbox([box[0],1-box[1]-box[3],box[2],box[3]],angle)
            if not original or original[2]<=original[0]or original[3]<=original[1]:continue
            observations.append(dict(name=next(iter(owners)),text=row['text'],normalized_span=token,
                token_span=[0,1],confidence=confidence,uprighting_rotation_clockwise=angle,
                rotated_box_in_region=copy.deepcopy(box),region_index=0,bbox_xyxy=original,
                source_sha256=image.get('source_sha256',image.get('id'))))
    for i,a in enumerate(observations):
        for b in observations[i+1:]:
            if (a['name']!=b['name']or (not same_reading and a['normalized_span']==b['normalized_span'])
                    or a['uprighting_rotation_clockwise']==b['uprighting_rotation_clockwise']):continue
            x,y=a['bbox_xyxy'],b['bbox_xyxy']
            area=max(0,min(x[2],y[2])-max(x[0],y[0]))*max(0,min(x[3],y[3])-max(x[1],y[1]))
            union=(x[2]-x[0])*(x[3]-x[1])+(y[2]-y[0])*(y[3]-y[1])-area
            overlap=area/union if union>0 else 0
            if overlap>=.5:
                yield a['name'],dict(basis='ocr_short_company_consensus',alias_key=normalized(a['name']),
                    readings=[copy.deepcopy(a),copy.deepcopy(b)],bbox_iou=overlap,
                    source_sha256=image.get('source_sha256',image.get('id')))


def multiline_company_matches(image,context):
    """Read complete runtime names across nearby lines; never repair their text."""
    names=[r['name'] for r in context.get('sponsors',[])]
    owners={};eligible=set()
    forms=[(name,name) for name in names]
    for literal,owner in context.get('name_equivalents',{}).items():
        canonical=[name for name in names if normalized(name)==normalized(owner)]
        if len(canonical)==1:forms.append((literal,canonical[0]))
    for literal,name in forms:
        alias=normalized(literal);owners.setdefault(alias,set()).add(name)
        if len(tokens(literal))>=2 and len(alias)>=8:eligible.add(alias)
    aliases={alias:next(iter(owners[alias])) for alias in eligible if len(owners[alias])==1}
    for rotation in image.get('rotations',[]):
        angle=rotation.get('rotation_clockwise')
        if angle not in (0,90,180,270):continue
        pieces=[]
        for index,row in enumerate(rotation.get('text',[])):
            box=row.get('box_in_region')
            if (row.get('region_index')!=0 or not isinstance(box,list) or len(box)!=4
                    or any(type(v)not in(int,float)or not math.isfinite(v) for v in box)):continue
            x,y,w,h=box
            if not(w>0 and h>0 and 0<=x<=1 and 0<=y<=1 and x+w<=1.000001 and y+h<=1.000001):continue
            pieces.append(dict(index=index,text=row['text'],confidence=row.get('confidence'),
                               box_in_region=copy.deepcopy(box),piece=normalized(row['text'])))
        def visit(chain,joined):
            if len(chain)>=2 and joined in aliases:
                x0=min(r['box_in_region'][0] for r in chain);y0=min(r['box_in_region'][1] for r in chain)
                x1=max(r['box_in_region'][0]+r['box_in_region'][2] for r in chain)
                y1=max(r['box_in_region'][1]+r['box_in_region'][3] for r in chain)
                yield aliases[joined],dict(basis='ocr_company_multiline_exact',alias_key=joined,
                    text=' '.join(r['text'] for r in chain),readings=[{k:v for k,v in r.items() if k!='piece'} for r in chain],
                    uprighting_rotation_clockwise=angle,region_index=0,
                    rotated_box_in_region=[x0,y0,x1-x0,y1-y0],
                    bbox_xyxy=inverse_bbox([x0,1-y1,x1-x0,y1-y0],angle),
                    source_sha256=image.get('source_sha256',image.get('id')),tier='possible_yes')
                return
            if len(chain)>=4:return
            px,py,pw,ph=chain[-1]['box_in_region']
            for row in pieces:
                candidate=joined+row['piece']
                if not row['piece'] or not any(alias.startswith(candidate) for alias in aliases):continue
                x,y,w,h=row['box_in_region'];delta=(py+ph/2)-(y+h/2)
                overlap=max(0,min(px+pw,x+w)-max(px,x))
                if (.4<=h/ph<=2.5 and delta>0 and .1*min(ph,h)<=delta<=2.5*max(ph,h)
                        and overlap/min(pw,w)>=.5):yield from visit(chain+[row],candidate)
        for row in pieces:
            if row['piece'] and any(alias.startswith(row['piece'])and alias!=row['piece'] for alias in aliases):
                yield from visit([row],row['piece'])


def proposals(image,context):
    consensus=context.get('short_company_ocr_consensus',False)
    if type(consensus)is not bool:raise ValueError('short_company_ocr_consensus must be a boolean.')
    multiline=context.get('multiline_company_ocr',False)
    if type(multiline)is not bool:raise ValueError('multiline_company_ocr must be a boolean.')
    company_ocr_options(context)
    max_edits=context.get('company_ocr_max_edits',0)
    if type(max_edits)is not int or max_edits not in(0,1):raise ValueError('company_ocr_max_edits must be 0 or 1.')
    prefix_enabled=context.get('project_prefix_candidates',False)
    if type(prefix_enabled)is not bool:raise ValueError('project_prefix_candidates must be a boolean.')
    combined=alias_map(context)
    canonical_sponsors={row['name'] for row in context.get('sponsors',[])}
    projects={normalized(literal):literal for literal in context.get('project_mappings',{})}
    project_aliases={key:combined[key]for key in projects if key in combined}
    aliases={key:name for key,name in combined.items()if key not in projects}
    found={}
    for rotation in image.get('rotations',[]):
        angle=rotation['rotation_clockwise']
        for row in rotation.get('text',[]):
            text=row['text']
            parts=tokens(text)
            line=''.join(parts)
            segments=[tokens(segment) for segment in non_url_segments(text)]
            def _literal_match(alias, segs, raw):
                is_handle = '@' in raw or '#' in raw
                for segment in segs:
                    if alias in segment:
                        return True
                    joined = ''.join(segment)
                    if len(alias) >= 6 and alias in joined:
                        return True
                    if len(alias) == 5 and alias in joined:
                        if is_handle or _complete_token_span(segment, alias):
                            return True
                        # Allow exact single-character duplicate OCR artifact (e.g., "Figmaa" -> "figma")
                        for tok in segment:
                            if len(tok) == len(alias) + 1:
                                for idx in range(len(tok) - 1):
                                    if tok[idx] == tok[idx + 1] and (tok[:idx] + tok[idx + 1:]) == alias:
                                        return True
                return False
            literal={a for a in aliases if _literal_match(a, segments, text)}
            selected={a:'ocr_literal' for a in literal}
            urls={a: url_evidence(text,a) for a in aliases}
            selected.update({a:'ocr_url_substring' for a,matches in urls.items()
                             if a not in selected and matches})
            if not selected:
                weak={word[:i]+word[i+1:] for segment in segments for word in {*segment,''.join(segment)}
                      for i in range(len(word)-1) if word[i]==word[i+1]}
                matched=weak & aliases.keys()
                if len(matched)==1:
                    selected[next(iter(matched))]='ocr_duplicate_glyph'
            selected.update({alias:'ocr_literal'for alias in project_aliases if complete_project_alias(text,alias)})
            prefix_spans={}
            if prefix_enabled:
                for first in range(len(parts)):
                    span=''
                    for last in range(first,len(parts)):
                        span+=parts[last]
                        if len(span)<10:continue
                        matches=[alias for alias in projects if alias.startswith(span)]
                        if len(matches)!=1:continue
                        alias=matches[0]
                        if alias==span or len(span)<.6*len(alias):continue
                        if alias not in project_aliases or alias in selected:continue
                        prefix_spans.setdefault(alias,[]).append((span,[first,last+1]))
                selected.update({alias:'ocr_project_prefix'for alias in prefix_spans})
            box=row.get('box_in_region')
            # Existing Swift output uses Vision's bottom-left normalized xywh.
            top=[box[0],1-box[1]-box[3],box[2],box[3]] if isinstance(box,list) and len(box)==4 and all(type(v) in (int,float) for v in box) else None
            original=inverse_bbox(top,angle) if row.get('region_index',0)==0 else None
            for alias,basis in selected.items():
                name=combined[alias]
                candidate=found.setdefault(name,dict(name=name,match='UNCERTAIN',basis=basis,
                    crop_match='UNCERTAIN',non_person_graphic=False,sources=[]))
                if basis=='ocr_literal':
                    candidate['basis']=basis
                source=dict(basis=basis,alias_key=alias,text=text,
                    confidence=row.get('confidence'),uprighting_rotation_clockwise=angle,
                    rotated_box_in_region=box,region_index=row.get('region_index',0),bbox_xyxy=original,
                    source_sha256=image.get('source_sha256',image.get('id')))
                if basis=='ocr_url_substring':
                    source['url_matches']=urls[alias]
                    source['tier']='possible_yes' if any(m['tier']=='possible_yes' for m in urls[alias]) else 'possible_no'
                if alias in project_aliases:
                    literal=projects[alias]
                    source['project_mapping_alias']=literal
                    supplied_sources=context.get('project_mapping_sources',{})
                    if literal in supplied_sources:
                        source['project_mapping_sources']=copy.deepcopy(supplied_sources[literal])
                    if 'project_mapping_provenance'in context:
                        source['project_mapping_provenance']=copy.deepcopy(context['project_mapping_provenance'])
                if basis=='ocr_project_prefix':
                    for span,indices in prefix_spans[alias]:
                        candidate['sources'].append(dict(source,normalized_span=span,token_span=indices))
                else:
                    candidate['sources'].append(source)
            # Lower-ranked Vision alternatives may add review proposals only when
            # they exactly match a unique runtime alias. They never repair text.
            alternatives=row.get('candidates',[])
            top_confidence=alternatives[0]['confidence'] if alternatives else row.get('confidence')
            for alternative in alternatives[1:]:
                alternative_text=alternative['text']
                matched={alias for alias in aliases if complete_project_alias(alternative_text,alias)}
                for alias in matched:
                    name=combined[alias]
                    if name not in canonical_sponsors:
                        continue
                    candidate=found.setdefault(name,dict(name=name,match='UNCERTAIN',basis='ocr_alternative_candidate',
                        crop_match='UNCERTAIN',non_person_graphic=False,sources=[]))
                    source=dict(basis='ocr_alternative_candidate',alias_key=alias,text=alternative_text,
                        candidate_rank=alternative['rank'],confidence=alternative['confidence'],
                        top1_confidence=top_confidence,confidence_gap=top_confidence-alternative['confidence'],
                        uprighting_rotation_clockwise=angle,rotated_box_in_region=box,
                        region_index=row.get('region_index',0),bbox_xyxy=original,
                        source_sha256=image.get('source_sha256',image.get('id')))
                    candidate['sources'].append(source)
                    # Preserve the existing priority rule when top-1 matched exactly.
                    if candidate['basis']!='ocr_literal' and len(candidate['sources'])==1:
                        candidate['basis']='ocr_alternative_candidate'
    if multiline:
        for name,source in multiline_company_matches(image,context):
            candidate=found.setdefault(name,dict(name=name,match='UNCERTAIN',basis='ocr_company_multiline_exact',
                crop_match='UNCERTAIN',non_person_graphic=False,sources=[]))
            candidate['sources'].append(source)
    if max_edits:
        exact_names=set(found)
        for name,source in company_one_edit_matches(image,context):
            if name in exact_names:continue
            candidate=found.setdefault(name,dict(name=name,match='UNCERTAIN',basis='ocr_company_one_edit',
                crop_match='UNCERTAIN',non_person_graphic=False,sources=[]))
            candidate['sources'].append(source)
    if consensus:
        existing=set(found)
        for name,source in short_company_consensus(image,context):
            if name in existing:continue
            candidate=found.setdefault(name,dict(name=name,match='UNCERTAIN',basis='ocr_short_company_consensus',
                crop_match='UNCERTAIN',non_person_graphic=False,sources=[]))
            candidate['sources'].append(source)
    for candidate in found.values():
        candidate['tier']='possible_yes' if any(s.get('tier','possible_yes')=='possible_yes'
                                               for s in candidate['sources']) else 'possible_no'
    return dict(id=image.get('id'),file=image.get('file'),source_sha256=image.get('source_sha256',image.get('id')),
                candidates=sorted(found.values(),key=lambda r:r['name']),memory_promotion=False,
                **({'decoder':copy.deepcopy(image['decoder'])} if image.get('decoder') is not None else {}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--ocr',type=Path)
    source.add_argument('--inputs',type=Path)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--ocr-max-edge',type=max_edge_argument,default=2400)
    parser.add_argument('--upright-first',action='store_true',
                        help='Only run extra rotations for weak or sideways upright OCR')
    parser.add_argument('--candidate-count',type=candidate_count_argument,default=1,
                        help='Apple Vision alternatives to retain (default: 1; maximum: 10)')
    parser.add_argument('--language-correction',action='store_true',
                        help='Enable Apple Vision language correction during fresh recognition')
    parser.add_argument('--custom-words-json',type=Path,metavar='WORDS.json',
                        help='JSON array of strings for Vision customWords; requires --language-correction')
    parser.add_argument('--binary',type=Path,
                        help='Compiled Swift OCR executable for fresh --inputs recognition')
    for name in ('context','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    if args.cache and not args.inputs:
        parser.error('--cache requires --inputs')
    raw=(args.inputs or args.ocr).read_bytes()
    custom_words=json.loads(args.custom_words_json.read_text()) if args.custom_words_json else None
    if args.custom_words_json and not args.language_correction:
        parser.error('--custom-words-json requires --language-correction')
    if args.binary and not args.inputs:
        parser.error('--binary requires --inputs')
    readings=run_ocr(json.loads(raw),args.cache,args.binary,max_edge=args.ocr_max_edge,
                     candidate_count=args.candidate_count,language_correction=args.language_correction,
                     custom_words=custom_words,upright_first=args.upright_first) if args.inputs else json.loads(raw)
    validate_ocr_settings(readings,args.ocr_max_edge,candidate_count=args.candidate_count,
                          language_correction=args.language_correction,custom_words=custom_words,
                          upright_first=args.upright_first)
    for image in readings.get('images',[]):
        validate_readings(image['rotations'],args.candidate_count,args.upright_first)
    context_raw=args.context.read_bytes()
    context=json.loads(context_raw)
    result=dict(policy='OCR literal, adjacent duplicate glyph deletion, and opt-in uniquely aliased Vision alternatives; optional canonical company one-edit, unique project-prefix, and short-company consensus candidates; human review only.',
        source_sha256=hashlib.sha256(raw).hexdigest(),context_sha256=hashlib.sha256(context_raw).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        url_helper_sha256=digest(Path(__file__).with_name('ocr_url_evidence.py')),aliases=alias_map(context),
        source_kind='inputs' if args.inputs else 'saved_ocr',
        images=[proposals(image,context) for image in readings['images']])
    if 'settings' in readings:result['ocr_settings']=readings['settings']
    if args.inputs:result['ocr_evidence']=readings
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(result,handle,indent=2)
        handle.write('\n')


if __name__=='__main__':
    main()
