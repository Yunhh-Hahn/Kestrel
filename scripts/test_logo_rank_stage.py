"""Check that optional ranking preserves decisions and binds cache inputs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import logo_rank_stage as S
from logo_score_ranker import ENCODER, CROP_SETTINGS
from fast_reference_sort import assemble
from reference_retrieval import crop_boxes


class StageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.model=Path(__file__).resolve().parents[1]/'Sponsors/models/logo-score-v1.json'
        self.context={'sponsors':[{'name':'Alpha'},{'name':'Beta'}]}
        self.ids=['a','b','c','d'];self.rows=[dict(id=i,file='/unused/'+i)for i in self.ids]
        self.refs=[];self.arrays={}
        for n,vector in [('Alpha',[1.,0.]),('Beta',[0.,1.])]:
            p=self.root/(n+'.npz');np.savez(p,features=np.array([vector],dtype=np.float32));p.with_suffix('.json').write_text('{}')
            self.refs.append(dict(name=n,kind='logo',file='/unused/'+n,embedding_file=str(p),sha256=n,boxes=[[0,0,8,8]],width=8,height=8))
            self.arrays[str(p)]=np.array([vector],dtype=np.float32)
        boxes=[list(b)for b in crop_boxes(8,8,scales=(.5,.25),overlap=.25)]
        images=[]
        for j,row in enumerate(self.rows):
            p=self.root/(row['id']+'.npz');x=np.tile(np.array([.2+j*.1,.7-j*.1],dtype=np.float32),(len(boxes),1))
            np.savez(p,features=x);p.with_suffix('.json').write_text('{}');self.arrays[str(p)]=x
            images.append(dict(row,sha256=row['id'],embedding_file=str(p),width=8,height=8,boxes=boxes,ranking=[]))
        self.ranked=dict(ENCODER,crop_settings=CROP_SETTINGS,references=self.refs,images=images)
        self.report=assemble(self.rows,self.ranked,{'images':[]},self.context)
        self.bank=self.root/'bank.json';self.bank.write_text(json.dumps({'ids':['a','b']}))

    def config(self):return S.configuration(self.model,20,4,self.bank)
    def execute(self,report,config=None,folder=None):
        with patch('shared_reference_advisory.features',side_effect=lambda row,runtime=None,reference=False:(self.arrays[row['embedding_file']],{'test':'runtime'})):
            return S.run_stage(report,self.ranked,self.context,folder or self.root/'stage',config or self.config())

    def test_preserves_no_reviewed_and_shared_routes_including_bank_photos(self):
        a,b,c,d=self.report['images']
        a['final']['candidates']=[dict(name='Alpha',match='NO',sources=[{'human':'saved'}])]
        b.update(reviewed=True)
        c['review_destinations']=['Every sponsor'];c['final']['shared_event_branding']=True
        before=copy.deepcopy(self.report)
        self.execute(self.report)
        self.assertEqual(len(self.report['images']),4)
        self.assertEqual(a['final']['candidates'][0],before['images'][0]['final']['candidates'][0])
        self.assertEqual([x['name']for x in a['final']['candidates']],['Alpha','Beta'])
        self.assertEqual(b,before['images'][1]);self.assertEqual(c,before['images'][2])
        self.assertTrue(d['final']['candidates']);self.assertEqual(a['first_pass'],before['images'][0]['first_pass'])
        self.assertTrue(all(x['match']=='UNCERTAIN'for row in (a,d)for x in row['final']['candidates']if x['name']!='Alpha' or row is d))
        self.assertEqual(self.report['summary']['logo_score_added_assignments'],3)

    def test_sealed_resume_and_tamper_rejection(self):
        config=self.config();first=copy.deepcopy(self.report);self.execute(first,config)
        second=copy.deepcopy(self.report);receipt=self.execute(second,config)
        self.assertTrue(receipt['artifact_reused']);self.assertEqual(first,second)
        with self.assertRaises(ValueError):self.execute(copy.deepcopy(self.report),dict(config,assignment_budget=19))
        (self.root/'stage/selected-hints.json').write_text('{}')
        with self.assertRaises(ValueError):S.validate_saved(self.root/'stage')

    def test_constant_bank_preserves_baseline_and_reports_skip(self):
        self.arrays[self.ranked['images'][1]['embedding_file']]=self.arrays[self.ranked['images'][0]['embedding_file']]
        original=copy.deepcopy(self.report['images']);old_summary=copy.deepcopy(self.report['summary']);receipt=self.execute(self.report)
        self.assertEqual(receipt['status'],'skipped');self.assertEqual(self.report['images'],original)
        self.assertEqual(receipt['selected'],0)
        self.assertEqual({k:v for k,v in self.report['summary'].items()if not k.startswith('logo_score_')},old_summary)

    def test_promoted_owner_keeps_backup_evidence_without_duplicate_entry(self):
        row=self.report['images'][0]
        row['final']['possible_no_candidates']=[dict(name='Beta',match='POSSIBLE_NO',sources=[{'weak':'original OCR'}])]
        S.apply_hints(self.report,[dict(id='a',owner='beta',score=.4)],{'beta':'Beta'},'binding')
        self.assertEqual(row['final']['possible_no_candidates'],[])
        self.assertIn({'weak':'original OCR'},row['final']['candidates'][0]['sources'])
        self.assertEqual(self.report['backup_summary']['possible_no_assignments'],0)

    def test_disabled_options_and_invalid_contract_fail(self):
        self.assertIsNone(S.configuration(None,0,0))
        with self.assertRaises(ValueError):S.configuration(None,1,0)
        with self.assertRaises(ValueError):S.configuration(self.model,True,0)
        self.ranked['crop_settings']={'scales':[.5],'overlap':.25}
        with self.assertRaises(ValueError):self.execute(self.report)


if __name__=='__main__':unittest.main()
