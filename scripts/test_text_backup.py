"""Synthetic contracts only. No model imports, inference, or original images."""
import copy
import hashlib
import io
import importlib.metadata
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
with patch.dict('sys.modules',{'torch':None,'transformers':None}):
    import text_backup as tool
    import text_backup_features as contract


class TextBackupTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup);self.root=Path(temporary.name)
        self.review_path=self.root/'review.json';self.features_path=self.root/'features.json';self.context=self.root/'context.json'
        self.write(self.context,dict(sponsors=[dict(name='Arc’teryx')],product_mappings={}))
        self.runtime={p:importlib.metadata.version(p)for p in ('torch','transformers','Pillow','torchvision')}
        self.review=dict(images=[]);self.source=dict(model=contract.MODEL,model_revision=contract.REVISION,preprocess=contract.PREPROCESS,runtime=self.runtime,crop_settings=dict(scales=[.5,.25],overlap=.25),images=[])
        for index,key in enumerate(('a'*64,'b'*64,'c'*64)):
            final=dict(candidates=[],discoveries=[],shared_event_branding=None,unresolved_claims=[],possible_no_candidates=[dict(name='OLD',match='NO')])
            if index==2:final['candidates']=[dict(name='Existing',match='UNCERTAIN')]
            original=str(self.root/f'original-{index}.jpg')
            self.review['images'].append(dict(id=key,file=original,reviewed=False,final=final,review_destinations=contract.destinations(final)))
            metadata=dict(sha256=key,model=contract.MODEL,revision=contract.REVISION,preprocess=contract.PREPROCESS,runtime=self.runtime,
                boxes=[list(b)for b in contract.crop_boxes(32,32)],**({'decoder':{'policy':'synthetic-cache-decoder','version':'1'}}if index==0 else{}))
            stem=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest();side=self.root/(stem+'.json');npz=self.root/(stem+'.npz');self.write(side,metadata)
            array=np.zeros((len(metadata['boxes']),768),np.float32);array[:,index]=1.;np.savez_compressed(npz,features=array)
            self.source['images'].append(dict(id=key,file=original,embedding_file=str(npz),boxes=metadata['boxes'],width=32,height=32))
        self.persist()

    def write(self,path,value):path.write_text(json.dumps(value)+'\n')

    def persist(self):
        self.write(self.review_path,self.review)
        self.source.update(review_manifest_sha256=contract.sha(self.review_path),context_sha256=contract.sha(self.context));self.write(self.features_path,self.source)

    def rows(self):return contract.source_rows(self.review,self.source,self.review_path,self.features_path,self.context)

    def fake_encode(self,*args):
        vector=np.zeros((1,768),np.float32);vector[0,0]=1
        return vector,[dict(native_keys=['input_ids'],attention_mask=None,input_ids=[[0]*64])]

    def run_tool(self,output=None,**kwargs):
        return tool.postprocess(self.review_path,self.features_path,self.context,self.root/'no-model-load',output or self.root/'output',**kwargs)

    def test_required_budget_and_generic_cohort(self):
        with self.assertRaises(TypeError):self.run_tool()
        with patch('sys.stderr',new_callable=io.StringIO)as error:
            with self.assertRaises(SystemExit):tool.parser().parse_args(['--review-manifest','review','--features','features','--context','context','--model-path','model','--output','output'])
            self.assertIn('--budget-percent',error.getvalue())
        rows,_,_=self.rows();self.assertEqual(len(rows),3)
        for budget in (0,-1,float('nan'),float('inf'),True):
            with self.subTest(budget=budget),self.assertRaises(ValueError):contract.backup(rows,[dict(score=0)]*3,budget)

    def test_cohort_path_crop_runtime_and_missing_features_fail(self):
        bad=copy.deepcopy(self.source);bad['images'].pop()
        with self.assertRaisesRegex(ValueError,'Cohort'):contract.source_rows(self.review,bad,self.review_path,self.features_path,self.context)
        bad=copy.deepcopy(self.source);bad['images'][0]['file']='/different-original.jpg'
        with self.assertRaisesRegex(ValueError,'paths'):contract.source_rows(self.review,bad,self.review_path,self.features_path,self.context)
        row=self.source['images'][0]
        with self.assertRaisesRegex(ValueError,'adjacent sidecar'):contract.load_cache(dict(row,sidecar=str(Path(self.source['images'][1]['embedding_file']).with_suffix('.json'))),self.source,self.root)
        for change in ({'embedding_file':str(self.root/'missing.npz')},{'embedding_file':None}):
            with self.subTest(change=change),self.assertRaises((FileNotFoundError,ValueError)):contract.load_cache(dict(row,**change),self.source,self.root)
        for change in ({'crop_settings':dict(scales=[.5],overlap=.25)},{'runtime':{}},{'model_revision':'wrong'}):
            with self.subTest(change=change),self.assertRaises(ValueError):contract.load_cache(row,dict(self.source,**change),self.root)

    def test_decoder_metadata_is_bound_and_mismatch_fails(self):
        row=self.source['images'][0];_,record=contract.load_cache(row,self.source,self.root)
        self.assertEqual(record['decoder']['policy'],'synthetic-cache-decoder')
        with self.assertRaisesRegex(ValueError,'Decoder'):contract.load_cache(dict(row,decoder={'wrong':True}),self.source,self.root)

    def test_embedding_index_infers_only_exact_uniform_sidecar_policy(self):
        source={k:v for k,v in self.source.items()if k not in ('runtime','crop_settings')}
        _,record=contract.load_cache(source['images'][0],source,self.root)
        self.assertEqual(record['runtime'],self.runtime);self.assertEqual(record['crop_settings'],self.source['crop_settings'])

    def test_manual_review_rejected_and_context_binding_required(self):
        for review in (dict(self.review,local_review={}),dict(images=[dict(r,reviewed=True)for r in self.review['images']])):
            with self.assertRaises(ValueError):contract.source_rows(review,self.source,self.review_path,self.features_path,self.context)
        with self.assertRaisesRegex(ValueError,'binding'):contract.source_rows(self.review,dict(self.source,context_sha256='wrong'),self.review_path,self.features_path,self.context)
        binding=self.root/'binding.json';self.write(binding,dict(context_sha256=contract.sha(self.context)))
        review=dict(self.review,provenance=dict(binding_sha256=contract.sha(binding)))
        contract.source_rows(review,{k:v for k,v in self.source.items()if k not in ('context_sha256','review_manifest_sha256')},self.review_path,self.features_path,self.context)

    def test_ceiling_id_ties_neutral_route_and_source_no_are_not_company_labels(self):
        rows,_,_=self.rows();before=copy.deepcopy(self.review)
        selected,count=contract.backup(list(reversed(rows)),[dict(score=0)]*3,10)
        self.assertEqual(count,2);self.assertEqual([r['id']for r in selected],['a'*64])
        self.assertIsNone(selected[0]['final']['shared_event_branding'])
        self.assertEqual(selected[0]['review_destinations'],contract.destinations(selected[0]['final']))
        self.assertEqual(selected[0]['review_destinations'],['Review shared conflicts'])
        self.assertEqual(selected[0]['final']['candidates'],[]);self.assertEqual(selected[0]['final']['unresolved_claims'],[contract.CLAIM])
        self.assertNotIn('NO',json.dumps(selected));self.assertNotIn('Candidates/',json.dumps(selected));self.assertEqual(self.review,before)
        ranked=[dict(id=f'{i:064x}',file='/original',review_destinations=[],final={})for i in range(11)]
        self.assertEqual(len(contract.backup(ranked,[dict(score=0)]*11,10)[0]),2)

    def test_frozen_queries_population_z_and_native_input_ids_only(self):
        queries=contract.queries(dict(sponsors=[dict(name='Arc’teryx')],product_mappings={'Product':'Arc’teryx','product':'Arc’teryx'},host_names=['not queried']))
        self.assertEqual([q['text']for q in queries],['this is a photo of the arc’teryx logo.','this is a photo of product.'])
        scores,stats=contract.rank([[1],[0],[-1]]);self.assertAlmostEqual(scores[0]['score'],np.sqrt(1.5))
        record=tool.token_record({'input_ids':np.zeros((1,64),np.int64)},['text'])
        self.assertEqual(record['native_keys'],['input_ids']);self.assertIsNone(record['attention_mask'])

    def test_all_inactive_queries_fail_but_one_varying_query_is_supported(self):
        for cosine in ([[1],[1],[1]],[[.1,.2]],[[.1,.2],[.1,.2]]):
            with self.subTest(cosine=cosine),self.assertRaisesRegex(ValueError,'All text queries are inactive'):contract.rank(cosine)
        scores,stats=contract.rank([[1],[0],[-1]])
        self.assertEqual(stats['inactive_queries'],[]);self.assertTrue(all(s['score']is not None for s in scores))

    def test_postprocess_and_exact_resume_never_change_primary(self):
        before=self.review_path.read_bytes()
        with patch.object(tool,'model_identity',return_value={}),patch.object(tool,'snapshot',return_value={'snapshot_complete':True,'known_blockers':[]}),patch.object(tool,'encode',side_effect=self.fake_encode)as encode:
            result=self.run_tool(budget_percent=10);self.assertEqual(encode.call_count,1)
            output=contract.read(result);self.assertEqual(len(output['images']),1)
            self.assertAlmostEqual(output['images'][0]['text_backup']['score'],np.sqrt(2));self.assertEqual(output['text_backup']['unassigned'],2)
            self.assertEqual(self.run_tool(budget_percent=10,resume=True),result);self.assertEqual(encode.call_count,1)
            with self.assertRaisesRegex(ValueError,'binding differs'):self.run_tool(budget_percent=20,resume=True)
            with self.assertRaises(FileExistsError):self.run_tool(budget_percent=10)
        self.assertEqual(self.review_path.read_bytes(),before)

    def test_resume_requires_binding_and_seal_artifacts_cannot_be_silently_omitted(self):
        with self.assertRaisesRegex(ValueError,'existing bound'):self.run_tool(budget_percent=10,resume=True)
        with patch.object(tool,'model_identity',return_value={}),patch.object(tool,'snapshot',return_value={'snapshot_complete':True,'known_blockers':[]}),patch.object(tool,'encode',side_effect=self.fake_encode):
            self.run_tool(budget_percent=10)
            self.write(self.root/'output/seal.json',{'artifacts':{}})
            with self.assertRaisesRegex(ValueError,'Sealed output'):self.run_tool(budget_percent=10,resume=True)

    def test_checkpoint_metadata_payload_and_revision_are_checked_without_model_import(self):
        model=self.root/'synthetic-checkpoint';metadata=model/'.cache/huggingface/download';metadata.mkdir(parents=True)
        names=('config.json','model.safetensors','preprocessor_config.json','special_tokens_map.json','tokenizer.json','tokenizer.model','tokenizer_config.json')
        for name in names:
            asset=model/name;asset.write_bytes(b'synthetic metadata fixture, never loaded')
            (metadata/(name+'.metadata')).write_text(contract.REVISION+'\n'+contract.sha(asset)+'\n0\n')
        with patch.dict('sys.modules',{'torch':None,'transformers':None}):
            hashes=tool.model_identity(model);self.assertIn(str(model/'tokenizer.json'),hashes)
            (model/'model.safetensors').write_bytes(b'changed synthetic fixture')
            with self.assertRaisesRegex(ValueError,'payload'):tool.model_identity(model)
            (metadata/'config.json.metadata').write_text('wrong\n0\n0\n')
            with self.assertRaisesRegex(ValueError,'revision'):tool.model_identity(model)

    def test_missing_cache_fails_before_text_inference(self):
        self.source['images'][0]['embedding_file']=str(self.root/'missing.npz');self.persist()
        with patch.object(tool,'model_identity',return_value={}),patch.object(tool,'encode',side_effect=AssertionError('must not infer')):
            with self.assertRaises(FileNotFoundError):self.run_tool(budget_percent=10)


if __name__=='__main__':unittest.main()
