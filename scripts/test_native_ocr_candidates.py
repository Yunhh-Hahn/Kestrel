"""Synthetic pixels and mocked recognizer only; no original-photo access."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
import native_ocr_candidates as native
import ocr_reference_candidates as ocr
from export_reference_candidates import destinations

CONTEXT = dict(sponsors=[dict(name='AMD'), dict(name='Beta')], host_names=['StormHacks'],
    company_ocr_max_edits=1, short_company_ocr_consensus=True, short_company_same_reading_consensus=True)


def line(text):
    return dict(text=text, confidence=.99, region_index=0, box_in_region=[.1,.5,.2,.2])


def raw(digest, size, text='AMD'):
    return dict(settings=ocr.ocr_settings(), executable_sha256='binary', images=[dict(id=digest, source_sha256=digest,
        original_exif_oriented_size=size, cache_hit=False, seconds=.01,
        rotations=[dict(rotation_clockwise=a, size=size, seconds=.001, text=[line(text)] if a==0 and text else []) for a in (0,90,180,270)])])


def view(name='tile0', text='AMD'):
    return dict(id=name, pixel_box=[0,0,60,60], raw_ocr=raw('x',[60,60],text))


def row(identity='x', file='/not-read', candidates=None, shared=None):
    parsed=dict(candidates=candidates or [], discoveries=[], unresolved_claims=[], shared_event_branding=shared)
    return dict(id=identity,file=file,reviewed=False,first_pass=copy.deepcopy(parsed),final=copy.deepcopy(parsed),
        review_destinations=destinations(parsed),status='unassigned')


def report(rows):
    return dict(images=rows,summary={})


class Native(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.image=self.root/'original.png';Image.new('RGB',(17,13),'white').save(self.image)
        self.digest=native.sha(self.image)
        self.config=dict(policy=native.POLICY,settings=ocr.ocr_settings(),candidate_count=1,png_compress_level=native.PNG_COMPRESSION,recognizer=dict(path='unused',sha256='binary'),runtime={'Pillow':'synthetic'},sources={})
        self.calls=[]

    def fake(self,manifest,**kwargs):
        path=Path(manifest['images'][0]['file']);self.calls.append(path)
        with Image.open(path) as image:size=list(image.size);self.assertNotIn('exif', image.info)
        callback=kwargs['observer'];callback('recognizer_started',dict(inputs=[dict(rotation=a,sha256='a'*64,bytes=1) for a in (0,90,180,270)]));callback('recognizer_completed',{})
        return raw(native.sha(path),size)

    def run_stage(self,report,output=None,**kwargs):
        with patch.object(native,'configuration',return_value=self.config),patch.object(ocr,'run_ocr',side_effect=self.fake):
            return native.run_stage(report,CONTEXT,output or self.root/'out',config=self.config,**kwargs)

    def test_tiles_and_original_affine(self):
        self.assertEqual(native.tile_boxes(7,11),[[0,0,5,7],[2,0,7,7],[0,4,5,11],[2,4,7,11]])
        self.assertEqual(native.map_bbox([0,0,1,1],[4,0,10,6],[10,10]),[.4,0,1,.6])
        with self.assertRaises(ValueError):native.tile_boxes(0,5)

    def test_four_native_calls_temp_cleanup_counts_and_exact_paths(self):
        before=self.image.read_bytes();baseline=report([row(self.digest,str(self.image))]);first=copy.deepcopy(baseline['images'][0]['first_pass']);result=self.run_stage(baseline)
        self.assertEqual(baseline['images'][0]['first_pass'],first)
        self.assertEqual(len(self.calls),4);self.assertTrue(all(not p.exists() for p in self.calls))
        self.assertEqual(self.image.read_bytes(),before);self.assertEqual(baseline['images'][0]['file'],str(self.image))
        self.assertEqual(result['counts']['subprocesses'],4);self.assertEqual(result['counts']['Vision_successful_requests'],16)
        saved = native.verify_saved(self.root/'out')
        self.assertTrue(all(v['png_compress_level']==0 for p in saved['photos'] for v in p['views']))
        self.assertEqual(baseline['images'][0]['final']['candidates'][0]['match'],'UNCERTAIN')
        self.assertIn('Review shared conflicts',baseline['images'][0]['review_destinations'])
        self.assertEqual(native.verify_saved(self.root/'out')['status'],'complete')

    def test_queued_and_every_skip_without_opening_original(self):
        a=row('one',candidates=[dict(name='AMD',match='UNCERTAIN')]);b=row('two',shared=True);before=copy.deepcopy([a,b])
        with patch.object(native,'open_rgb') as opened:
            result=self.run_stage(report([a,b]))
        self.assertEqual([a,b],before);self.assertEqual(result['selected_ids'],[]);opened.assert_not_called();self.assertEqual(self.calls,[])

    def test_final_stage_reuse_zero_helper_and_tamper_rejected(self):
        source=report([row(self.digest,str(self.image))]);self.run_stage(copy.deepcopy(source));self.calls=[]
        result=self.run_stage(copy.deepcopy(source));self.assertEqual(result['current_helper_calls'],0);self.assertEqual(self.calls,[])
        (self.root/'out/raw-and-mapping.json').write_text('{}')
        with self.assertRaises(ValueError):self.run_stage(copy.deepcopy(source))

    def test_source_context_selection_change_requires_new_output(self):
        source=report([row(self.digest,str(self.image))]);self.run_stage(copy.deepcopy(source))
        changed=copy.deepcopy(self.config);changed['sources']['new']='version'
        with patch.object(native,'configuration',return_value=changed),self.assertRaises(ValueError):
            native.run_stage(source,CONTEXT,self.root/'out',config=changed)
        changed=copy.deepcopy(self.config);changed['png_compress_level']=6
        with patch.object(native,'configuration',return_value=changed),self.assertRaisesRegex(ValueError, 'use a new output'):
            native.run_stage(source,CONTEXT,self.root/'out',config=changed)
        with patch.object(native,'configuration',return_value=self.config),self.assertRaises(ValueError):
            native.run_stage(source,dict(CONTEXT,host_names=[]),self.root/'out')

    def test_failure_cleanup_unresolved_no_implicit_retry(self):
        source=report([row(self.digest,str(self.image))]);seen=[]
        def fail(manifest,**kwargs):
            seen.append(Path(manifest['images'][0]['file']));kwargs['observer']('recognizer_started',{'inputs':[]});kwargs['observer']('recognizer_failed',{});raise RuntimeError('synthetic engine error')
        with patch.object(native,'configuration',return_value=self.config),patch.object(ocr,'run_ocr',side_effect=fail):
            with self.assertRaises(RuntimeError):native.run_stage(copy.deepcopy(source),CONTEXT,self.root/'out')
        self.assertTrue(all(not p.exists() for p in seen));partial=json.loads((self.root/'out/partial.json').read_text())
        self.assertEqual(partial['counts']['failed_subprocesses'],1);self.assertEqual(partial['errors'][0]['outcome'],'unresolved_not_negative')
        with self.assertRaises(ValueError):self.run_stage(copy.deepcopy(source))
        self.assertEqual(self.calls,[])

    def test_raw_mapping_two_contexts_no_recognition_per_view_consensus(self):
        photo=dict(id='x',photo_sha256='x',file='/no-read',oriented_dimensions=[100,100],views=[view('full2400'),view('tile0')])
        before=copy.deepcopy(photo)
        with patch.object(ocr,'run_ocr') as called:
            result=native.map_contexts([photo],{'cold':CONTEXT,'rich':CONTEXT},{'rich':{'x'}})
        called.assert_not_called();self.assertEqual(photo,before)
        self.assertEqual(result['contexts']['cold']['photos'][0]['arms']['full_plus_tiles']['yes_names'],['AMD'])
        rich=result['contexts']['rich']['photos'][0]['arms']['full_plus_tiles'];self.assertEqual(rich['uncertain_company_hints'],[]);self.assertTrue(rich['queued'])
        a=view('tile0','AMDX');b=view('tile1','AMDY')
        b['raw_ocr']['images'][0]['rotations'][0]['text']=[];b['raw_ocr']['images'][0]['rotations'][1]['text']=[line('AMDY')]
        self.assertEqual(native.map_views(photo,[a,b],CONTEXT)['arms']['full_plus_tiles']['yes_names'],[])

    def test_fresh_evidence_old_machine_no_is_conflict_not_silent_veto(self):
        current=row(candidates=[dict(name='AMD',match='NO')]);photo=dict(id='x',file='/no-read',oriented_dimensions=[100,100])
        prediction=native.map_views(photo,[view()],CONTEXT);native.merge_photo(current,prediction,'source')
        self.assertEqual(current['final']['candidates'][0]['match'],'UNCERTAIN');self.assertEqual(current['native_ocr_evidence']['prior_NO_conflicts'],['AMD'])
        shared=row(shared=True);native.merge_photo(shared,prediction,'source')
        self.assertEqual(shared['final']['candidates'],[]);self.assertEqual(shared['review_destinations'],['Every sponsor'])

    def test_cli_off_default_and_conflicting_policy_fails_before_sources(self):
        import fast_reference_sort as fast
        args=fast.parser().parse_args(['neutral.json','--gallery','g','--context','c','--output','o'])
        self.assertFalse(args.native_ocr)
        with self.assertRaises(ValueError):fast.run('none','none','none','none',native_ocr=True,skip_ocr=True)

    def import_fixture(self):
        directory=self.root/'historical';directory.mkdir(exist_ok=True)
        producer=directory/'producer.py';producer.write_text('historical exact source')
        photo=dict(id=self.digest,photo_sha256=self.digest,file=str(self.image),oriented_dimensions=[17,13])
        protocol=dict(runtime=self.config['runtime'],settings=self.config['settings'],candidate_count=1,
            recognizer=self.config['recognizer'],source_sha256={str(producer):native.sha(producer)},photos=[photo])
        protocol_path=directory/'protocol.json';native.save(protocol_path,protocol);protocol_sha=native.sha(protocol_path)
        views=[]
        for index,box in enumerate([[0,0,17,13]]+native.tile_boxes(17,13)):
            source=self.digest if index==0 else str(index)*64
            views.append(dict(id='full2400' if index==0 else 'tile'+str(index-1),status='complete',photo_sha256=self.digest,
                protocol_sha256=protocol_sha,pixel_box=box,derived_png_sha256=source,
                raw_ocr=raw(source,[box[2]-box[0],box[3]-box[1]])))
        raw_path=directory/'raw-before-scoring.json';native.save(raw_path,dict(status='complete',private_scorer_read=False,
            protocol_sha256=protocol_sha,photos=[dict(photo,views=views)]))
        seal=directory/'prediction-seal.json';native.save(seal,dict(status='ALL88_NATIVE_SCENE_RAW_DUAL_CONTEXT_PROPOSALS_SEALED_BEFORE_PRIVATE_SCORER',
            protocol_sha256=protocol_sha,photos=1,logical_views=5,artifacts={raw_path.name:native.sha(raw_path)}))
        equivalent=directory/'equivalent.json';native.save(equivalent,dict(status='APPROVED',producer_protocol_sha256=protocol_sha,
            consumer_configuration_sha256=native.identity(self.config),producer_seal_sha256=native.sha(seal),policy=native.POLICY))
        receipt=directory/'receipt.json';native.save(receipt,dict(schema='surge-native-ocr-import-v1',
            **{key:dict(path=str(path),sha256=native.sha(path)) for key,path in [('protocol',protocol_path),('seal',seal),('raw',raw_path),('equivalence',equivalent)]}))
        return receipt,producer

    def test_explicit_sealed_import_zero_recognition_and_exact_source_archive(self):
        receipt,producer=self.import_fixture()
        with patch.object(ocr,'run_ocr') as recognize:
            imported=native.load_bound_import(receipt,self.config)
        recognize.assert_not_called();self.assertEqual(len(imported[self.digest]['views']),5)
        archived=self.root/'exact.py';archived.write_bytes(producer.read_bytes());producer.write_text('drift')
        with self.assertRaises(ValueError):native.load_bound_import(receipt,self.config)
        record=json.loads(receipt.read_text());record['historical_sources']={str(producer):dict(path=str(archived),sha256=native.sha(archived))};native.save(receipt,record)
        native.load_bound_import(receipt,self.config)
        source=report([row(self.digest,str(self.image))]);result=self.run_stage(source,import_receipts=[receipt])
        self.assertEqual(result['counts']['imported_views'],4);self.assertEqual(self.calls,[])
        archived.write_text('wrong snapshot')
        with self.assertRaises(ValueError):native.load_bound_import(receipt,self.config)

    def test_import_rejects_unbound_runtime_or_raw(self):
        receipt,_=self.import_fixture();other=copy.deepcopy(self.config);other['runtime']['Pillow']='changed'
        with self.assertRaises(ValueError):native.load_bound_import(receipt,other)
        record=json.loads(receipt.read_text());Path(record['raw']['path']).write_text('{}')
        with self.assertRaises(ValueError):native.load_bound_import(receipt,self.config)

    def test_default_ocr_observer_receipts_and_context_independent_cache(self):
        binary=self.root/'ocr';binary.write_bytes(b'synthetic executable identity');events=[]
        def recognize(command,text,timeout=None):
            self.assertGreater(timeout,0)
            return '\n'.join(json.dumps(dict(file=str(p.resolve()),seconds=.001,text=[])) for p in sorted(Path(command[1]).glob('*.jpg')))
        manifest=dict(images=[dict(id=self.digest,file=str(self.image))])
        with patch.object(ocr.subprocess,'check_output',side_effect=recognize) as call:
            first=ocr.run_ocr(manifest,cache=self.root/'cache',binary=binary,observer=lambda event,value:events.append((event,value)))
            second=ocr.run_ocr(manifest,cache=self.root/'cache',binary=binary)
        self.assertEqual(call.call_count,1);self.assertEqual([e[0] for e in events],['recognizer_started','recognizer_completed'])
        self.assertEqual([v['rotation'] for v in events[0][1]['inputs']],[0,90,180,270])
        self.assertTrue(all(len(v['sha256'])==64 for v in events[0][1]['inputs']))
        self.assertFalse(first['images'][0]['cache_hit']);self.assertTrue(second['images'][0]['cache_hit'])

    def test_pipeline_native_hook_runs_after_text_owner_queue(self):
        import fast_reference_sort as fast
        from test_fast_reference_sort import CachedRunTests,process_receipt
        fixture=CachedRunTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        fixture.ranked['images'][0]['ranking'][0]['score']=.1
        fixture.write('rankings.json',fixture.ranked)
        def text_hints(saved,*args):
            parsed=saved['images'][0]['final'];parsed['candidates'].append(dict(name='EA',match='UNCERTAIN',sources=[]))
            saved['images'][0]['review_destinations']=destinations(parsed)
            return dict(policy='synthetic')
        with patch.object(native,'configuration',return_value=self.config),patch.object(ocr,'run_ocr') as recognize,             patch('local_inference_processes.snapshot',return_value=process_receipt()),             patch('text_owner_candidates.run',side_effect=text_hints):
            fast.run(**fixture.options,text_owner_budget_percent=40,native_ocr=True,model_path=fixture.root)
        recognize.assert_not_called()
        result=json.loads((fixture.options['output']/'review-manifest.json').read_text())
        self.assertEqual(result['provenance']['native_ocr']['selected_ids'],[])
        self.assertEqual(result['images'][0]['final']['candidates'][0]['name'],'EA')


if __name__=='__main__':unittest.main()
