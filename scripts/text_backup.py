"""Optional neutral text-ranked backup. Required budget, cached images only."""
import argparse
import fcntl
import gc
import importlib.metadata
import json
import os
import random
from pathlib import Path
import time

import numpy as np
from local_inference_processes import snapshot
from text_backup_features import MODEL,REVISION,PREPROCESS,backup,load_cache,queries,rank,read,sha,source_rows

HERE=Path(__file__).resolve().parent
ARTIFACTS=('binding.json','backup-manifest.json','queries.json','text-vectors.npz','tokens.json','text-cache.json','timing.json')


def save(path,value):
    with Path(path).open('x')as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def model_identity(model_path):
    hashes={};root=Path(importlib.metadata.distribution('transformers').locate_file('transformers'))
    for name in ('config.json','model.safetensors','preprocessor_config.json','special_tokens_map.json','tokenizer.json','tokenizer.model','tokenizer_config.json'):
        asset=model_path/name;metadata=model_path/'.cache/huggingface/download'/(name+'.metadata');revision=metadata.read_text().splitlines()
        if revision[0]!=REVISION:raise ValueError('Local checkpoint revision differs from cached features.')
        hashes[str(asset)]=sha(asset);hashes[str(metadata)]=sha(metadata)
        if len(revision[1])==64 and revision[1]!=hashes[str(asset)]:raise ValueError('Checkpoint payload differs from download metadata.')
    for name in ('models/siglip/modeling_siglip.py','models/siglip/configuration_siglip.py','models/gemma/tokenization_gemma.py','models/auto/modeling_auto.py','models/auto/tokenization_auto.py','tokenization_utils_base.py','tokenization_utils_tokenizers.py','modeling_utils.py','modeling_outputs.py'):
        hashes[str(root/name)]=sha(root/name)
    for name in ('text_backup.py','text_backup_features.py','reference_retrieval.py','image_decode.py','export_reference_candidates.py','local_inference_processes.py'):hashes[str(HERE/name)]=sha(HERE/name)
    return hashes


def token_record(tokens,batch):
    if tokens['input_ids'].shape!=(len(batch),64):raise ValueError('Native tokenizer shape differs.')
    if 'attention_mask'in tokens and tokens['attention_mask'].shape!=tokens['input_ids'].shape:raise ValueError('Native attention mask shape differs.')
    return dict(texts=batch,native_keys=sorted(tokens),input_ids=tokens['input_ids'].tolist(),attention_mask=tokens['attention_mask'].tolist()if 'attention_mask'in tokens else None)


def encode(texts,model_path,timing):
    tick=time.perf_counter()
    import torch
    from transformers import AutoModel,AutoTokenizer
    timing['imports_seconds']=time.perf_counter()-tick
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.set_num_threads(8)
    if torch.get_num_interop_threads() != 1:
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    tick=time.perf_counter();tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    timing['tokenizer_load_seconds']=time.perf_counter()-tick;tick=time.perf_counter()
    model=AutoModel.from_pretrained(model_path,local_files_only=True,trust_remote_code=False,dtype=torch.float32).eval().to('cpu')
    if any(p.device.type!='cpu'or p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('CPU float32 is required.')
    timing['model_load_seconds']=time.perf_counter()-tick;timing.update(tokenize_seconds=0.,text_encode_seconds=0.);vectors=[];records=[]
    with torch.inference_mode():
        for start in range(0,len(texts),65):
            tick=time.perf_counter();batch=texts[start:start+65];tokens=tokenizer(batch,padding='max_length',max_length=64,truncation=True,return_tensors='pt')
            records.append(token_record(tokens,batch))
            timing['tokenize_seconds']+=time.perf_counter()-tick;tick=time.perf_counter()
            pooled=model.get_text_features(**tokens,return_dict=True).pooler_output.float()
            if pooled.shape!=(len(batch),768)or not bool(torch.isfinite(pooled).all())or bool((pooled.norm(dim=-1)<=0).any()):raise ValueError('Invalid text projection.')
            vectors.append(torch.nn.functional.normalize(pooled,dim=-1).cpu().numpy().copy());timing['text_encode_seconds']+=time.perf_counter()-tick
    tick=time.perf_counter();del model,tokenizer,tokens,pooled;gc.collect();timing['model_free_seconds']=time.perf_counter()-tick
    return np.concatenate(vectors),records


def postprocess(review_manifest,features,context,model_path,output,*,budget_percent,resume=False):
    started=time.perf_counter();review_manifest,features,context,model_path,output=map(lambda p:Path(p).resolve(),(review_manifest,features,context,model_path,output))
    if output.exists()and not resume:raise FileExistsError('Output exists. Use explicit resume only for the same binding.')
    if resume and not(output/'binding.json').is_file():raise ValueError('Resume requires an existing bound output.')
    review,source=read(review_manifest),read(features);rows,by_id,extra=source_rows(review,source,review_manifest,features,context)
    backup(rows,[dict(score=None)for _ in rows],budget_percent);query_rows=queries(read(context));texts=sorted({q['text']for q in query_rows})
    hashes={str(p):sha(p)for p in (review_manifest,features,context)};hashes.update(extra);hashes.update(model_identity(model_path));cache=[]
    for row in rows:
        _,record=load_cache(by_id[row['id']],source,features.parent);cache.append(record);hashes.update(record['hashes'])
    runtime=cache[0]['runtime'];policy=cache[0]['crop_settings']
    if any(r['runtime']!=runtime or r['crop_settings']!=policy for r in cache):raise ValueError('Mixed cohort crop/runtime signatures are unsupported.')
    if {p:importlib.metadata.version(p)for p in runtime}!=runtime:raise ValueError('Installed model runtime differs from cached features.')
    binding=dict(schema=1,source_hashes=hashes,cache=cache,budget_percent=budget_percent,queries=query_rows,
        runtime={p:importlib.metadata.version(p)for p in (*runtime,'numpy','tokenizers','safetensors')},
        model=MODEL,revision=REVISION,preprocess=PREPROCESS,policy='names_plus_products/maxcrop/population-z-ddof0/std>1e-8/maxquery/ID/ceil',text_batch_size=65,CPU_threads=8,interop_threads=1,seed=0)
    output.mkdir(parents=True,exist_ok=True)
    with(output/'.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);bound=output/'binding.json';seal=output/'seal.json'
        if bound.exists():
            if read(bound)!=binding:raise ValueError('Resume binding differs. Use a new output.')
        else:save(bound,binding)
        if seal.exists():
            artifacts=read(seal)['artifacts']
            if set(artifacts)!=set(ARTIFACTS)or any(sha(output/name)!=digest for name,digest in artifacts.items()):raise ValueError('Sealed output differs.')
            return output/'backup-manifest.json'
        receipt=snapshot(owned_roots=[os.getpid()]);save(output/f'process-check-{time.time_ns()}.json',receipt)
        if not receipt['snapshot_complete']or receipt['known_blockers']:raise RuntimeError('Incomplete process snapshot or known foreign stage. Unknown processes do not certify idle.')
        timing=dict(preflight_seconds=time.perf_counter()-started);text_cache=output/'text-cache.json'
        if text_cache.exists():
            cached=read(text_cache)
            if cached['binding_sha256']!=sha(bound)or set(cached['artifacts'])!={'text-vectors.npz','tokens.json'}or any(sha(output/name)!=digest for name,digest in cached['artifacts'].items()):raise ValueError('Text cache changed.')
            with np.load(output/'text-vectors.npz',allow_pickle=False)as archive:vectors=archive['vectors']
        else:
            vectors,tokens=encode(texts,model_path,timing)
            with(output/'text-vectors.npz').open('xb')as stream:np.savez_compressed(stream,vectors=vectors)
            save(output/'tokens.json',tokens);save(text_cache,dict(binding_sha256=sha(bound),artifacts={name:sha(output/name)for name in ('text-vectors.npz','tokens.json')}))
        if vectors.shape!=(len(texts),768)or vectors.dtype!=np.float32 or not np.isfinite(vectors).all()or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-4,rtol=0):raise ValueError('Invalid normalized text cache.')
        tick=time.perf_counter();cosine=[]
        for row in rows:
            array,_=load_cache(by_id[row['id']],source,features.parent);cosine.append((array@vectors.T).max(0))
        scores,statistics=rank(cosine);selected,unassigned=backup(rows,scores,budget_percent);timing['cache_math_seconds']=time.perf_counter()-tick
        for p,digest in hashes.items():
            if sha(p)!=digest:raise ValueError('Bound input changed during processing.')
        tick=time.perf_counter();save(output/'queries.json',dict(texts=texts,queries=query_rows,statistics=statistics,query_count_bias='More product queries give more chances for a maximum. No company is proposed.'))
        save(output/'backup-manifest.json',dict(images=selected,text_backup=dict(source_manifest=str(review_manifest),source_sha256=hashes[str(review_manifest)],budget_percent=budget_percent,unassigned=unassigned,selected=len(selected),binding_sha256=sha(bound))))
        timing.update(serialization_seconds=time.perf_counter()-tick,wall_seconds=time.perf_counter()-started);save(output/'timing.json',timing)
        save(seal,dict(artifacts={name:sha(output/name)for name in ARTIFACTS}))
    return output/'backup-manifest.json'


def parser():
    result=argparse.ArgumentParser(description=__doc__)
    for name in ('review-manifest','features','context','model-path','output'):result.add_argument('--'+name,required=True,type=Path)
    result.add_argument('--budget-percent',required=True,type=float);result.add_argument('--resume',action='store_true');return result


if __name__=='__main__':postprocess(**vars(parser().parse_args()))
