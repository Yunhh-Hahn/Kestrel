"""CPU-only contracts. Fake cached evidence never invokes encoder or OCR."""
import unittest
from fast_reference_sort import assemble


from local_inference_processes import inspect_snapshot


def process_receipt(rows='1 0 /usr/libexec/ordinary-system-process', owned_roots=()):
    return inspect_snapshot(rows, owned_roots=owned_roots, resolve=lambda pid: None)


class AssemblyTests(unittest.TestCase):
    def test_reference_mask_recomputes_scores_topk_and_preserves_ocr(self):
        import copy
        rows=[{'id':'one','file':'/original.jpg'}]
        def match(file,raw,adjusted):
            return dict(reference_file=file,score=raw,adjusted_score=adjusted,
                reference_source_id=None,target_crop=[0,0,1,1])
        ranking={'references':[{'file':f,'sha256':c*64}for f,c in [('/a','a'),('/b','b'),('/c','c')]],
            'images':[dict(rows[0],ranking=[
                dict(name='A',score=.95,adjusted_score=1.1,matches=[match('/a',.95,1.1),match('/b',.6,.65)]),
                dict(name='B',score=.8,adjusted_score=.85,matches=[match('/c',.8,.85)])])]}
        original=copy.deepcopy(ranking)
        context={'sponsors':[{'name':n}for n in ['A','B']]}
        ocr={'images':[dict(rows[0],candidates=[{'name':'A','sources':[]}])]}
        baseline=assemble(rows,ranking,ocr,context,top_k=1)
        self.assertEqual(baseline,assemble(rows,ranking,ocr,dict(context,disabled_reference_sha256=[]),top_k=1))
        masked=assemble(rows,ranking,ocr,dict(context,disabled_reference_sha256=['a'*64]),top_k=1)
        candidates=masked['images'][0]['final']['candidates']
        self.assertEqual([c['name']for c in candidates],['A','B'])
        self.assertEqual([x['kind']for x in candidates[0]['sources']],['ocr_proposal'])
        recomputed=assemble(rows,ranking,{'images':[]},dict(context,disabled_reference_sha256=['a'*64]),threshold=.5)
        source=recomputed['images'][0]['final']['candidates'][0]['sources'][0]
        self.assertEqual((source['similarity'],source['adjusted_similarity']),(.6,.65))
        self.assertEqual(source['reference_images'],['/b'])
        dropped=assemble(rows,ranking,{'images':[]},dict(context,disabled_reference_sha256=['a'*64,'b'*64]))
        self.assertEqual([c['name']for c in dropped['images'][0]['final']['candidates']],['B'])
        self.assertEqual(ranking,original)
        for bad in (None,'a'*64,['A'*64],['a'*64,'a'*64],['d'*64],['a'*64,'b'*64,'c'*64]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                assemble(rows,ranking,ocr,dict(context,disabled_reference_sha256=bad))
        for change in ('missing','ambiguous','unmapped'):
            broken=copy.deepcopy(ranking)
            if change=='missing':del broken['references'][0]['sha256']
            elif change=='ambiguous':broken['references'].append(broken['references'][0])
            else:broken['images'][0]['ranking'][0]['matches'][0]['reference_file']='/unknown'
            with self.subTest(change=change),self.assertRaises(ValueError):
                assemble(rows,broken,ocr,dict(context,disabled_reference_sha256=['a'*64]))

    def test_alias_dedup_unknown_shared_and_empty_is_unassigned(self):
        rows=[{'id':'one','file':'/original/one.jpg'},{'id':'two','file':'/original/two.jpg'}]
        match={'target_crop':[0,0,1,1],'reference_file':'/reference.jpg','reference_source_id':'reference'}
        ranking={'images':[dict(rows[0],ranking=[{'name':'Electronic Arts','score':.9,'matches':[match]},
                         {'name':'EA','score':.8,'matches':[match]}]),dict(rows[1],ranking=[])]}
        ocr={'images':[dict(rows[0],candidates=[{'name':'EA','match':'YES','sources':[]}])]}
        context={'sponsors':[{'name':'EA'}],'name_equivalents':{'Electronic Arts':'EA'}}
        result=assemble(rows,ranking,ocr,context)
        candidate=result['images'][0]['final']['candidates'][0]
        self.assertEqual(result['summary']['possible_named_assignments'],1)
        self.assertEqual(candidate['match'],'UNCERTAIN')
        self.assertEqual(len(candidate['sources']),2)
        self.assertIsNone(result['images'][0]['final']['shared_event_branding'])
        self.assertNotIn('food_indomie',result['images'][0]['final'])
        self.assertIn('Review shared conflicts',result['images'][0]['review_destinations'])
        self.assertIn('Candidates/EA',result['images'][0]['review_destinations'])
        self.assertEqual(result['images'][1]['status'],'unassigned')
        self.assertFalse(result['images'][1]['reviewed'])


if __name__=='__main__':unittest.main()


class CachedRunTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image
        from reference_retrieval import digest,MODEL,REVISION,PREPROCESS
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        # Keep the shared inference lock inside this fixture, including callers in other suites.
        self.enterContext(patch('fast_reference_sort.ROOT', self.root))
        image=self.root/'original.png';reference=self.root/'logo.png'
        Image.new('RGB',(3,3),'red').save(image);Image.new('RGB',(2,2),'blue').save(reference)
        self.row={'id':digest(image),'file':str(image)}
        self.inputs=self.write('inputs.json',{'images':[self.row]})
        self.context=self.write('context.json',{'sponsors':[{'name':'EA'}]})
        ref={'file':str(reference),'name':'EA','kind':'logo','sha256':digest(reference)}
        self.gallery=self.write('gallery.json',{'references':[ref]})
        self.ranked={'model':MODEL,'model_revision':REVISION,'preprocess':PREPROCESS,
            'gallery_sha256':digest(self.gallery),'target_manifest_sha256':digest(self.inputs),'references':[ref],
            'images':[dict(self.row,sha256=self.row['id'],ranking=[{'name':'EA','score':.9,'matches':[
                {'target_crop':[0,0,3,3],'reference_file':str(reference),'reference_source_id':None}]}])]}
        self.rankings=self.write('rankings.json',self.ranked)
        self.ocr=self.write('ocr.json',{'context_sha256':digest(self.context),'source_kind':'inputs',
            'source_sha256':digest(self.inputs),'images':[dict(self.row,source_sha256=self.row['id'],candidates=[])]})
        self.options=dict(inputs=self.inputs,gallery=self.gallery,context=self.context,
            output=self.root/'output',rankings=self.rankings,ocr_candidates=self.ocr)

    def write(self,name,value):
        import json
        path=self.root/name;path.write_text(json.dumps(value));return path

    def corrected_nbest_readings(self):
        from ocr_reference_candidates import ocr_settings
        text={'text':'unrelated','confidence':.9,'candidates':[
            {'rank':0,'text':'unrelated','confidence':.9},
            {'rank':1,'text':'EA','confidence':.8}]}
        return {'settings':dict(ocr_settings(language_correction=True),candidate_count=5),
            'images':[dict(self.row,source_sha256=self.row['id'],rotations=[
                {'rotation_clockwise':angle,'text':[text] if angle==0 else [],
                 'vision_request_revision':3,'operating_system':'synthetic test runtime'}
                for angle in (0,90,180,270)])]}

    def test_fresh_guard_rejects_incomplete_snapshot_before_work_and_keeps_attempts(self):
        import json,os
        from unittest.mock import patch
        from fast_reference_sort import run
        options=dict(self.options,rankings=None,ocr_candidates=None,skip_ocr=True)
        with patch('fast_reference_sort.ROOT',self.root), \
             patch('local_inference_processes.snapshot',side_effect=lambda **kwargs:process_receipt('')) as observe, \
             patch('reference_retrieval.Encoder',side_effect=AssertionError('must not load')), \
             patch('ocr_reference_candidates.run_ocr',side_effect=AssertionError('must not recognize')):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError,'snapshot is incomplete'):run(**options)
        self.assertEqual(observe.call_args.kwargs,{'owned_roots':[os.getpid()]})
        receipts=list((options['output']/'process-checks').glob('*.json'))
        self.assertEqual(len(receipts),2)
        self.assertTrue(all(json.loads(path.read_text())['snapshot_complete']is False for path in receipts))
        self.assertFalse((options['output']/'review-manifest.json').exists())

    def test_fresh_guard_rejects_foreign_sibling_and_preserves_redacted_receipt(self):
        import json,os
        from unittest.mock import patch
        from fast_reference_sort import run
        pid=os.getpid()
        rows=(f'{pid} 5 python fast_reference_sort.py\n'
              f'800001 {pid} /tmp/ocr\n800002 5 python ocr_native_crop_check.py --key SECRET')
        def observe(*,owned_roots):return process_receipt(rows,owned_roots)
        options=dict(self.options,rankings=None,ocr_candidates=None,skip_ocr=True)
        with patch('fast_reference_sort.ROOT',self.root), \
             patch('local_inference_processes.snapshot',side_effect=observe), \
             patch('reference_retrieval.Encoder',side_effect=AssertionError('must not load')), \
             patch('ocr_reference_candidates.run_ocr',side_effect=AssertionError('must not recognize')), \
             self.assertRaisesRegex(RuntimeError,'known foreign'):
            run(**options)
        path=next((options['output']/'process-checks').glob('*.json'))
        receipt=json.loads(path.read_text())
        self.assertEqual([p['pid']for p in receipt['known_blockers']],[800002])
        self.assertEqual(receipt['excluded_pids'],sorted([pid,800001]))
        self.assertNotIn('SECRET',path.read_text())

    def test_fresh_guard_reports_unknowns_without_blocking_and_cached_resume_skips_probe(self):
        import json,os
        from unittest.mock import patch
        from fast_reference_sort import run
        from reference_retrieval import digest
        receipt=process_receipt('1 0 /usr/libexec/normal-system-process --key SECRET')
        options=dict(self.options,ocr_candidates=None,ocr_candidate_count=5,ocr_language_correction=True)
        with patch('fast_reference_sort.ROOT',self.root), \
             patch('local_inference_processes.snapshot',return_value=receipt) as observe, \
             patch('ocr_reference_candidates.run_ocr',return_value=self.corrected_nbest_readings()):
            run(**options)
            self.assertTrue(run(**options)['artifact_reused'])
        observe.assert_called_once_with(owned_roots=[os.getpid()])
        report=json.loads((options['output']/'review-manifest.json').read_text())
        from pathlib import Path
        path=Path(report['provenance']['process_check']['file'])
        self.assertEqual(report['provenance']['process_check']['sha256'],digest(path))
        saved=json.loads(path.read_text())
        self.assertEqual(saved['unknown_observations'][0]['pid'],1)
        self.assertIn('do not certify an idle machine',saved['caller_policy'])
        self.assertNotIn('SECRET',path.read_text())
        binding=json.loads((options['output']/'binding.json').read_text())
        self.assertIn('local_inference_processes.py',binding['helpers'])

    def test_cached_only_run_skips_process_snapshot(self):
        from unittest.mock import patch
        from fast_reference_sort import run
        with patch('local_inference_processes.snapshot',side_effect=AssertionError('cached assembly needs no probe')):
            run(**self.options)

    def test_fresh_ocr_options_forward_and_bind(self):
        import json
        from pathlib import Path
        from unittest.mock import patch
        from fast_reference_sort import run
        readings=self.corrected_nbest_readings()
        options=dict(self.options,ocr_candidates=None,ocr_candidate_count=5,ocr_language_correction=True)
        with patch('fast_reference_sort.ROOT',self.root),patch('local_inference_processes.snapshot',return_value=process_receipt()),\
             patch('ocr_reference_candidates.run_ocr',return_value=readings) as recognize:
            run(**options)
            recognize.assert_called_once_with({'images':[dict(self.row,file=str(Path(self.row['file']).resolve()))]},self.options['output'].resolve()/'ocr-cache',
                max_edge=2400,candidate_count=5,language_correction=True)
            self.assertTrue(run(**options)['artifact_reused'])
            self.assertEqual(recognize.call_count,1)
            for change in ({'ocr_candidate_count':1},{'ocr_language_correction':False}):
                with self.subTest(change=change),self.assertRaisesRegex(ValueError,'binding changed'):
                    run(**dict(options,**change))
        binding=json.loads((self.options['output']/'binding.json').read_text())
        report=json.loads((self.options['output']/'review-manifest.json').read_text())
        self.assertEqual(binding['ocr_settings'],readings['settings'])
        self.assertEqual(report['provenance']['ocr_settings'],readings['settings'])
        self.assertEqual(json.loads((self.options['output']/'ocr-readings.json').read_text()),readings)
        sources=report['images'][0]['final']['candidates'][0]['sources']
        self.assertTrue(any(source.get('proposal',{}).get('basis')=='ocr_alternative_candidate'for source in sources))

    def test_saved_corrected_nbest_requires_matching_options(self):
        import json
        from unittest.mock import patch
        from fast_reference_sort import run
        readings=self.corrected_nbest_readings()
        candidates=json.loads(self.ocr.read_text())
        candidates.update(ocr_settings=readings['settings'],ocr_evidence=readings)
        artifacts={'ocr_readings':self.write('raw-nbest.json',readings),
                   'ocr_candidates':self.write('candidates-nbest.json',candidates)}
        with patch('ocr_reference_candidates.run_ocr',side_effect=AssertionError('Saved OCR must not invoke recognition')):
            for field,path in artifacts.items():
                for count,corrected,valid in ((5,True,True),(1,True,False),(5,False,False)):
                    with self.subTest(field=field,count=count,corrected=corrected):
                        options=dict(self.options,ocr_candidates=None,output=self.root/f'{field}-{count}-{corrected}',
                            ocr_candidate_count=count,ocr_language_correction=corrected)
                        options[field]=path
                        if valid:run(**options)
                        else:
                            with self.assertRaisesRegex(ValueError,'settings differ'):run(**options)
        # Even with matching declarations, raw readings must obey the requested count.
        readings['images'][0]['rotations'][0]['text'][0].pop('candidates')
        self.write('raw-nbest.json',readings)
        with self.assertRaisesRegex(ValueError,'missing alternatives'):
            run(**dict(self.options,ocr_candidates=None,ocr_readings=artifacts['ocr_readings'],
                output=self.root/'invalid-nbest',ocr_candidate_count=5,ocr_language_correction=True))

    def test_ocr_options_validate_before_output_creation(self):
        from fast_reference_sort import run
        for count in (True,0,11,5.0,'5'):
            with self.subTest(count=count),self.assertRaisesRegex(ValueError,'candidate_count'):
                run(**self.options,ocr_candidate_count=count)
        for corrected in (1,None,'true'):
            with self.subTest(corrected=corrected),self.assertRaisesRegex(ValueError,'language_correction'):
                run(**self.options,ocr_language_correction=corrected)
        self.assertFalse(self.options['output'].exists())

    def test_cli_ocr_options_and_defaults(self):
        from unittest.mock import patch
        from fast_reference_sort import main
        arguments=['fast_reference_sort.py','inputs.json','--gallery','gallery.json',
            '--context','context.json','--output','output']
        for flags,count,corrected in (([],1,False),(['--ocr-candidate-count','5'],5,False),
                (['--ocr-candidate-count','5','--ocr-language-correction'],5,True)):
            with self.subTest(flags=flags),patch('sys.argv',arguments+flags),\
                 patch('fast_reference_sort.run',return_value={}) as execute,patch('builtins.print'):
                main()
                self.assertEqual(execute.call_args.kwargs['ocr_candidate_count'],count)
                self.assertEqual(execute.call_args.kwargs['ocr_language_correction'],corrected)

    def test_ocr_resolution_settings_provenance_and_resume(self):
        import json
        from fast_reference_sort import run
        from ocr_reference_candidates import ocr_settings
        run(**self.options)
        self.assertEqual(json.loads((self.options['output']/'binding.json').read_text())['ocr_max_edge'],2400)
        self.assertEqual(json.loads((self.options['output']/'binding.json').read_text())['ocr_settings'],ocr_settings())
        with self.assertRaisesRegex(ValueError,'binding'):
            run(**self.options,ocr_max_edge=4800)
        for bad in (True,255,8193,'4800',4800.0):
            with self.subTest(bad=bad),self.assertRaises(ValueError):run(**self.options,ocr_max_edge=bad)
        def options(name,**extra):return dict(self.options,output=self.root/name,**extra)
        with self.assertRaisesRegex(ValueError,'explicit settings'):
            run(**options('unproven'),ocr_max_edge=4800)
        candidates=json.loads(self.ocr.read_text())
        candidates['ocr_settings']=ocr_settings(4800)
        self.write('ocr.json',candidates)
        run(**options('proven'),ocr_max_edge=4800)
        self.assertEqual(json.loads((self.root/'proven/review-manifest.json').read_text())['provenance']['ocr_max_edge'],4800)
        with self.assertRaisesRegex(ValueError,'settings differ'):
            run(**options('wrong-default'))
        candidates['ocr_evidence']={'settings':ocr_settings(2400)}
        self.write('ocr.json',candidates)
        with self.assertRaisesRegex(ValueError,'settings differ'):
            run(**options('contradiction'),ocr_max_edge=4800)
        raw={'settings':ocr_settings(4800),'images':[dict(self.row,source_sha256=self.row['id'],
            rotations=[{'rotation_clockwise':angle,'text':[]}for angle in (0,90,180,270)])]}
        raw_path=self.write('raw.json',raw)
        raw_options=options('raw-proven');raw_options.pop('ocr_candidates');raw_options['ocr_readings']=raw_path
        run(**raw_options,ocr_max_edge=4800)
        with self.assertRaisesRegex(ValueError,'settings differ'):
            run(**dict(raw_options,output=self.root/'raw-mismatch'))
        del raw['settings'];self.write('raw.json',raw)
        run(**dict(raw_options,output=self.root/'raw-legacy'))
        with self.assertRaisesRegex(ValueError,'explicit settings'):
            run(**dict(raw_options,output=self.root/'raw-unproven'),ocr_max_edge=4800)

    def test_crop_policy_cache_binding_and_validation(self):
        import json
        from fast_reference_sort import run
        run(**self.options)  # Legacy settings absent is full-only compatibility.
        binding=json.loads((self.options['output']/'binding.json').read_text())
        self.assertEqual(binding['crop_policy'],'full')
        self.assertEqual(binding['crop_settings'],{'scales':[.5,.25],'overlap':.25})
        for policy in ('coarse','invalid',None):
            with self.subTest(policy=policy),self.assertRaises(ValueError):
                run(**self.options,crop_policy=policy)
        self.ranked['crop_settings']={'scales':[.5],'overlap':.25}
        self.write('rankings.json',self.ranked)
        with self.assertRaisesRegex(ValueError,'crop settings'):
            run(**dict(self.options,output=self.root/'mismatch'))
        run(**dict(self.options,output=self.root/'coarse'),crop_policy='coarse')
        # Explicitly different policy cannot reuse an existing output binding.
        with self.assertRaisesRegex(ValueError,'binding'):
            run(**self.options,crop_policy='coarse')

    def test_decoder_policy_is_bound_without_changing_ordinary_asset_identity(self):
        import json
        from unittest.mock import patch
        from fast_reference_sort import run
        run(**self.options)
        binding=json.loads((self.options['output']/'binding.json').read_text())
        self.assertEqual(binding['image_decoders'],{})
        self.assertIn('image_decode.py',binding['helpers'])
        self.assertIn('ocr_tier_routing.py',binding['helpers'])
        self.assertEqual(binding['inputs'][0]['id'],self.row['id'])
        # A decoder policy/version change cannot reuse a completed output.
        with patch('fast_reference_sort.decoder_identity',return_value={'policy':'changed','version':'next'}):
            with self.assertRaisesRegex(ValueError,'binding'):
                run(**self.options)

    def test_changed_tier_helper_rejects_completed_output(self):
        from pathlib import Path
        from unittest.mock import patch
        import fast_reference_sort as fast
        fast.run(**self.options)
        original=fast.digest
        with patch('fast_reference_sort.digest',side_effect=lambda p:
                'changed'if Path(p).name=='ocr_tier_routing.py'else original(p)):
            with self.assertRaisesRegex(ValueError,'binding'):
                fast.run(**self.options)

    def test_malformed_preserved_ocr_fails_before_output_creation(self):
        from fast_reference_sort import run
        malformed=[dict(kind='preserved_candidate',prior_decision='broken'),
                   dict(kind='ocr_proposal'),
                   dict(kind='preserved_candidate',prior_decision=dict(match='UNCERTAIN',sources=[
                       dict(kind='ocr_proposal',proposal=dict(tier='unknown'))]))]
        for index,source in enumerate(malformed):
            prior=self.write(f'prior{index}.json',dict(images=[dict(self.row,final=dict(candidates=[
                dict(name='EA',match='UNCERTAIN',sources=[source])]))]))
            output=self.root/f'bad-prior-{index}'
            with self.subTest(source=source),self.assertRaises(ValueError):
                run(**dict(self.options,output=output,preserve_candidates=prior))
            self.assertFalse(output.exists())

    def test_cached_evidence_requires_matching_decoder(self):
        from pathlib import Path
        from unittest.mock import patch
        from fast_reference_sort import check_evidence_rows
        source=dict(self.row,file=str(Path(self.row['file']).resolve()))
        evidence={'images':[dict(source,sha256=self.row['id'])]}
        identity={'policy':'heif-oriented-rgb','version':'one'}
        with patch('fast_reference_sort.decoder_identity',return_value=identity):
            with self.assertRaisesRegex(ValueError,'decoder'):
                check_evidence_rows(evidence,[source],'sha256')
            evidence['images'][0]['decoder']=dict(identity)
            check_evidence_rows(evidence,[source],'sha256')
            evidence['images'][0]['decoder']['version']='old'
            with self.assertRaisesRegex(ValueError,'decoder'):
                check_evidence_rows(evidence,[source],'sha256')

    def test_fresh_crop_policy_propagation_and_calibration_preflight(self):
        import copy
        from unittest.mock import MagicMock,patch
        from fast_reference_sort import run
        from reference_background_calibration import fit
        for policy,scales in [('full',(.5,.25)),('coarse',(.5,))]:
            encoder=MagicMock();encoder.cache_signature={};encoder.device='cpu'
            ranked=copy.deepcopy(self.ranked);ranked['crop_settings']={'scales':list(scales),'overlap':.25}
            options=dict(self.options,output=self.root/('fresh-'+policy),rankings=None,
                ocr_candidates=None,skip_ocr=True,device='cpu')
            with patch('reference_retrieval.Encoder',return_value=encoder), \
                 patch('reference_retrieval.retrieve',return_value=ranked)as retrieve, \
                 patch('local_inference_processes.snapshot',return_value=process_receipt()):
                run(**options,crop_policy=policy)
            self.assertEqual(retrieve.call_args.kwargs,{'scales':scales,'overlap':.25})
        raw=copy.deepcopy(self.ranked);raw['references'][0]['kind']='booth'
        raw['images'][0]['ranking'][0]['matches'][0].update(kind='booth',score=.9)
        raw['crop_settings']={'scales':[.5,.25],'overlap':.25}
        cal=self.write('full-calibration.json',fit(raw))
        with patch('reference_retrieval.Encoder',side_effect=AssertionError('must not load')), \
             self.assertRaisesRegex(ValueError,'Calibration.*crop settings'):
            run(**dict(self.options,rankings=None),crop_policy='coarse',background_calibration=cal)

    def test_fresh_calibration_runtime_matches_feature_sidecar_signature(self):
        import copy,json
        from unittest.mock import MagicMock,patch
        from fast_reference_sort import run
        from reference_background_calibration import fit
        from reference_retrieval import digest
        gallery=json.loads(self.gallery.read_text());gallery['references'][0]['kind']='booth'
        self.write('gallery.json',gallery)
        raw=copy.deepcopy(self.ranked);raw['references'][0]['kind']='booth'
        raw['gallery_sha256']=digest(self.gallery)
        raw['images'][0]['ranking'][0]['matches'][0].update(kind='booth',score=.9)
        raw['crop_settings']={'scales':[.5,.25],'overlap':.25};raw['runtime']={'torch':'test-version'}
        cal=self.write('runtime-calibration.json',fit(raw))
        for version,valid in [('test-version',True),('different',False)]:
            encoder=MagicMock();encoder.cache_signature={'torch':version};encoder.device='cpu'
            options=dict(self.options,output=self.root/('runtime-'+version),rankings=None,
                ocr_candidates=None,skip_ocr=True,device='cpu',background_calibration=cal)
            with patch('reference_retrieval.Encoder',return_value=encoder), \
                 patch('reference_retrieval.retrieve',return_value=copy.deepcopy(raw)), \
                 patch('local_inference_processes.snapshot',return_value=process_receipt()):
                if valid:
                    run(**options)
                    saved=json.loads((options['output']/'rankings.json').read_text())
                    self.assertEqual(saved['runtime'],encoder.cache_signature)
                    report=json.loads((options['output']/'review-manifest.json').read_text())
                    self.assertEqual(report['provenance']['retrieval_runtime']['device'],'cpu')
                else:
                    with self.assertRaisesRegex(ValueError,'runtime differs'):run(**options)

    def test_cached_run_reuses_artifact_without_encoder_ocr_or_image_copies(self):
        import json
        from unittest.mock import patch
        from fast_reference_sort import run
        with patch('reference_retrieval.Encoder',side_effect=AssertionError('encoder must stay lazy')), \
             patch('ocr_reference_candidates.run_ocr',side_effect=AssertionError('OCR must not run')):
            summary=run(**self.options);resumed=run(**self.options)
        self.assertEqual(summary['possible_named_assignments'],1)
        self.assertTrue(resumed['artifact_reused'])
        self.assertFalse(list(self.options['output'].rglob('*.png')))
        report=json.loads((self.options['output']/'review-manifest.json').read_text())
        self.assertEqual(report['images'][0]['file'],str(__import__('pathlib').Path(self.row['file']).resolve()))
        self.assertIsNone(report['images'][0]['final']['shared_event_branding'])

    def test_incompatible_binding_and_cached_evidence_rejected(self):
        from fast_reference_sort import run
        run(**self.options)
        with self.assertRaisesRegex(ValueError,'binding'):
            run(**self.options,top_k=2)
        self.ranked['gallery_sha256']='changed'
        self.write('rankings.json',self.ranked)
        other=dict(self.options,output=self.root/'other')
        with self.assertRaisesRegex(ValueError,'Cached rankings'):
            run(**other)

    def test_user_gallery_provenance_is_preserved_without_promotion(self):
        import json
        from reference_retrieval import digest
        from fast_reference_sort import run
        gallery=json.loads(self.gallery.read_text())
        gallery['references'][0].update(learned=True,provisional=True,provenance='Supplied historical reference')
        self.write('gallery.json',gallery)
        self.ranked['gallery_sha256']=digest(self.gallery)
        self.write('rankings.json',self.ranked)
        run(**self.options)
        saved=json.loads((self.options['output']/'gallery.json').read_text())
        self.assertEqual(saved['references'][0]['provenance'],'Supplied historical reference')
        self.assertTrue(saved['references'][0]['provisional'])

    def test_calibration_change_rejects_existing_output_binding(self):
        import json
        from reference_retrieval import digest
        from reference_background_calibration import fit
        from fast_reference_sort import run
        gallery=json.loads(self.gallery.read_text());gallery['references'][0]['kind']='booth'
        self.write('gallery.json',gallery)
        self.ranked['references'][0]['kind']='booth'
        self.ranked['images'][0]['ranking'][0]['matches'][0].update(kind='booth',score=.9)
        self.ranked['crop_settings']={'scales':[.5,.25],'overlap':.25}
        self.ranked['gallery_sha256']=digest(self.gallery)
        self.write('rankings.json',self.ranked)
        calibration=fit(self.ranked);path=self.write('calibration.json',calibration)
        run(**self.options,background_calibration=path)
        calibration['source_rankings_sha256']='a'*64
        self.write('calibration.json',calibration)
        with self.assertRaisesRegex(ValueError,'binding'):
            run(**self.options,background_calibration=path)

    def test_cached_shared_advisory_keeps_company_and_binds_target_vectors(self):
        import json
        import numpy as np
        from unittest.mock import patch
        from reference_retrieval import digest,MODEL,REVISION,PREPROCESS
        from fast_reference_sort import run
        vector=np.zeros((1,768),dtype=np.float32);vector[0,0]=1
        runtime={'torch':'bound','transformers':'bound','Pillow':'bound','torchvision':'bound'}
        def cache(name,sha,edge):
            path=self.root/(name+'.npz');np.savez(path,features=vector)
            path.with_suffix('.json').write_text(json.dumps({'sha256':sha,'model':MODEL,'revision':REVISION,
                'preprocess':PREPROCESS,'runtime':runtime,'boxes':[[0,0,edge,edge]]}))
            return path
        target=cache('target-feature',self.row['id'],3)
        self.ranked['images'][0].update(embedding_file=str(target),width=3,height=3,boxes=[[0,0,3,3]])
        self.write('rankings.json',self.ranked)
        crop=self.root/'logo.png';reference=cache('shared-feature',digest(crop),2)
        shared=self.write('shared-gallery.json',{'references':[{'file':str(crop),'source_id':'a'*64,
            'embedding_file':str(reference),'embedding_sha256':digest(reference),
            'embedding_metadata_sha256':digest(reference.with_suffix('.json'))}]})
        with patch('reference_retrieval.Encoder',side_effect=AssertionError('No encoding')):
            summary=run(**self.options,shared_gallery=shared)
        report=json.loads((self.options['output']/'review-manifest.json').read_text())
        self.assertEqual(summary['possible_named_assignments'],1)
        self.assertEqual(summary['possible_shared_assignments'],1)
        self.assertEqual(summary['candidate_review_photos'],1)
        self.assertIsNone(report['images'][0]['final']['shared_event_branding'])
        self.assertEqual(report['images'][0]['final']['candidates'][0]['name'],'EA')
        self.assertIn('Review possible Every sponsor',report['images'][0]['review_destinations'])
        vector[0,0]=0;vector[0,1]=1;np.savez(target,features=vector)
        with self.assertRaisesRegex(ValueError,'binding'):
            run(**self.options,shared_gallery=shared)

    def test_changed_reference_bytes_cannot_reuse_cached_features(self):
        from PIL import Image
        from fast_reference_sort import run
        Image.new('RGB',(2,2),'green').save(self.root/'logo.png')
        with self.assertRaisesRegex(ValueError,'reference assets'):
            run(**self.options)
