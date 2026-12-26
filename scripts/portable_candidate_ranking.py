"""Event-independent frozen ranking math. No filesystem, labels, or model calls."""
import math
import numpy as np
from logo_score_ranker import make_features,score,additional_candidates,ENCODER
from text_owner_candidates import owner_scores


def percentile(a):
    a=np.asarray(a,dtype=float);out=np.zeros(len(a));finite=np.isfinite(a);values=a[finite];unique,inverse,counts=np.unique(values,return_inverse=True,return_counts=True);cum=np.cumsum(counts);ranks=(cum-counts+(counts-1)/2)/max(1,len(a)-1);out[finite]=ranks[inverse];return out


def evidence_features(ids,raw,margin,text_cosines,queries,ocr_ids):
    raw=np.asarray(raw,dtype=np.float64);margin=np.asarray(margin,dtype=np.float64);z=np.asarray(text_cosines,dtype=np.float32)
    assert raw.shape==margin.shape and len(raw)==len(ids) and z.shape==(len(ids),len(queries))
    assert np.isfinite(raw).all() and np.isfinite(margin).all() and np.isfinite(z).all()
    owners=sorted({q['owner'] for q in queries});v=np.column_stack([z[:,[j for j,q in enumerate(queries) if q['owner']==owner]].max(1) for owner in owners]);std=v.std(0);active=std>1e-8
    if not active.any():raise ValueError('No active text owner')
    text=((v[:,active]-v[:,active].mean(0))/std[active]).max(1)
    x=np.column_stack([percentile(raw.max(1)),percentile(margin.max(1)),percentile(text),[int(i in ocr_ids) for i in ids]])/2/np.sqrt(2)
    return x,text


def initial_order(ids,owners,raw,margin,text_cosines,queries,core,ocr_ids,logo_model,ridge):
    assert len(set(ids))==len(ids) and set(core)==set(ids) and set(ocr_ids)<=set(ids)
    raw=np.asarray(raw,dtype=np.float64);margin=np.asarray(margin,dtype=np.float64)
    crop_settings=logo_model.get('inference_crop_settings',logo_model['crop_settings'])
    learned=score(make_features(raw,margin,raw),logo_model,encoder=ENCODER,crop_settings=crop_settings)
    n=len(ids);add=additional_candidates(ids,owners,learned,core,set(),assignment_budget=int(.3*n+.5),new_photo_budget=int(87*n/349+.5))['observations']
    text_hints,_=owner_scores(text_cosines,queries);axis={i:j for j,i in enumerate(ids)}
    text_selected=sorted([i for i in ids if not add[i]['queued'] and not core[i]['queued']],key=lambda i:(-text_hints[axis[i]]['score'],i,text_hints[axis[i]]['owner']))[:math.floor(n*.172)]
    base={i:{'names':list(add[i]['names']),'queued':bool(add[i]['queued'])} for i in ids}
    for i in text_selected:base[i]={'names':[text_hints[axis[i]]['owner']],'queued':True}
    protected={i for i in ids if core[i]['queued']};queue={i for i in ids if base[i]['queued']};learned_pool={i for i in ids if add[i]['queued'] and i not in protected}
    x,text=evidence_features(ids,raw,margin,text_cosines,queries,ocr_ids);priority={i:0. for i in queue-protected}
    for pool,values in [(set(text_selected),text),(learned_pool,learned.max(1))]:
        ordered=sorted(pool & queue-protected,key=lambda i:(-float(values[axis[i]]),i))
        for rank,i in enumerate(ordered):priority[i]=max(priority[i],1-rank/max(1,len(ordered)))
    source=sorted(queue-protected,key=lambda i:(-priority[i],i));sr={i:j+1 for j,i in enumerate(source)};ridge_values=np.column_stack([x,np.ones(n)])@ridge;rr=sorted(set(ids)-protected,key=lambda i:(-float(ridge_values[axis[i]]),i));ranks={i:j+1 for j,i in enumerate(rr)}
    combined=sorted(rr,key=lambda i:(-((1/(60+sr[i]) if i in sr else 0)+1/(60+ranks[i])),i))
    return {'ids':list(ids),'protected':sorted(protected),'order':combined,'candidates':base,'source_order':source,'ridge_order':rr,'evidence':x,'text_scores':text,'learned_scores':learned}


def graph_order(ids,protected,order,pooled,ocr_ids):
    assert set(ocr_ids)<=set(protected) and set(ids)==set(protected)|set(order) and not set(protected)&set(order)
    if not ocr_ids:return None,{'status':'unavailable_no_OCR_anchors'}
    x=np.asarray(pooled,dtype=np.float64);assert x.shape==(len(ids),1536) and np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4)
    dist=np.maximum(0,2-2*x@x.T);np.fill_diagonal(dist,np.inf);edges=[(i,j) for i in range(len(ids)) for j in sorted(range(len(ids)),key=lambda j:(dist[i,j],ids[j]))[:min(10,len(ids)-1)]]
    if not edges:return None,{'status':'unavailable_no_neighbors'}
    rr,cc=np.array(edges).T;ds=dist[rr,cc];positive=ds[ds>1e-12]
    if not len(positive):return None,{'status':'unavailable_zero_distance_bandwidth'}
    bw=float(np.median(positive));w=np.zeros((len(ids),len(ids)));w[rr,cc]=np.exp(-ds/bw);w=np.maximum(w,w.T);degree=w.sum(1)
    if not (degree>0).all():return None,{'status':'unavailable_zero_degree'}
    normalized=w/np.sqrt(degree[:,None]*degree[None,:]);seed=np.array([1/len(ocr_ids) if i in ocr_ids else 0 for i in ids]);f=np.linalg.solve(np.eye(len(ids))-.8*normalized,.2*seed)/np.sqrt(degree);assert np.isfinite(f).all();value=dict(zip(ids,map(float,f)));ranked=sorted(order,key=lambda i:(-value[i],i));r1={i:j+1 for j,i in enumerate(ranked)};r0={i:j+1 for j,i in enumerate(order)}
    return sorted(order,key=lambda i:(-(1/(60+r0[i])+1/(60+r1[i])),i)),{'status':'available','scores':value,'bandwidth':bw,'anchors':len(ocr_ids)}


def queues(ids,protected,order):
    assert len(set(ids))==len(ids) and set(ids)==set(protected)|set(order) and not set(protected)&set(order)
    out={}
    for fraction in [.2,.25,.3,.35]:
        budget=math.floor(fraction*len(ids));feasible=len(protected)<=budget
        out[str(fraction)]={'budget':budget,'status':'feasible' if feasible else 'infeasible_protected_core_exceeds_budget','kept':sorted(set(protected)|set(order[:budget-len(protected)])) if feasible else None}
    return out
