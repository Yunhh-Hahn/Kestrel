"""Shared item advisory contracts over tiny temporary metadata and cached vectors."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from reference_retrieval import MODEL,REVISION,PREPROCESS,digest
from shared_reference_advisory import gallery,prepare,match,features
from export_reference_candidates import destinations


class AdvisoryTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);crop=self.root/'crop.png';Image.new('RGB',(2,2)).save(crop)
        self.vector=np.zeros((1,768),dtype=np.float32);self.vector[0,0]=1
        self.runtime={'torch':'bound','transformers':'bound','Pillow':'bound','torchvision':'bound'}
        self.source_id='a'*64
        self.reference=self.cache('reference',digest(crop),self.vector)
        self.reference.update(file=str(crop),source_id=self.source_id)
        item={k:self.reference[k]for k in ('file','sha256','source_id','embedding_file')}
        item.update(embedding_sha256=digest(item['embedding_file']),embedding_metadata_sha256=digest(Path(item['embedding_file']).with_suffix('.json')))
        self.gallery=self.root/'shared.json';self.gallery.write_text(json.dumps({'references':[item]}))
        target=self.cache('target','b'*64,self.vector)
        self.target=dict(target,id='b'*64,file='/unopened-original')
        self.rankings={'model':MODEL,'model_revision':REVISION,'preprocess':PREPROCESS,'images':[self.target]}

    def cache(self,name,sha,values):
        path=self.root/(name+'.npz');np.savez(path,features=values)
        boxes=[[0,0,2,2]]
        path.with_suffix('.json').write_text(json.dumps({'model':MODEL,'revision':REVISION,'preprocess':PREPROCESS,
                                                       'sha256':sha,'boxes':boxes,'runtime':self.runtime}))
        return {'sha256':sha,'embedding_file':str(path),'boxes':boxes,'width':2,'height':2}

    def test_cached_reference_no_encoder_target_reencoding_or_self_match(self):
        from unittest.mock import patch
        with patch('reference_retrieval.Encoder',side_effect=AssertionError('No encoding')):
            refs,counts=prepare(gallery(self.gallery),self.root/'cache')
        result=match(self.rankings,refs)
        self.assertTrue(result['b'*64]['possible'])
        self.assertEqual(counts['encoded_target_images'],0)
        self.assertEqual(counts['encoded_shared_reference_images'],0)
        self.target.update(id=self.source_id)
        result=match(self.rankings,refs)
        self.assertFalse(result[self.source_id]['possible'])
        self.assertEqual(result[self.source_id]['self_excluded_references'],1)

    def test_stale_runtime_source_boxes_or_shape_rejected(self):
        refs,_=prepare(gallery(self.gallery),self.root/'cache')
        meta_path=Path(self.target['embedding_file']).with_suffix('.json');original=json.loads(meta_path.read_text())
        for field,value in [('runtime',{'torch':'changed'}),('sha256','changed'),('boxes',[[0,0,1,1]])]:
            changed=dict(original);changed[field]=value;meta_path.write_text(json.dumps(changed))
            with self.assertRaises(ValueError):match(self.rankings,refs)
        meta_path.write_text(json.dumps(original))
        np.savez(self.target['embedding_file'],features=np.ones((1,2),dtype=np.float32))
        with self.assertRaisesRegex(ValueError,'array'):match(self.rankings,refs)

    def test_reference_vector_hash_and_export_advisory(self):
        np.savez(self.reference['embedding_file'],features=np.zeros((1,768),dtype=np.float32))
        with self.assertRaisesRegex(ValueError,'hash'):gallery(self.gallery)
        parsed={'candidates':[{'name':'EA','match':'UNCERTAIN'}],'shared_event_branding':None,
                'possible_shared_event_branding':True}
        self.assertEqual(destinations(parsed),['Candidates/EA','Review shared conflicts','Review possible Every sponsor'])
        parsed['candidates']=[]
        self.assertEqual(destinations(parsed),['Review possible Every sponsor'])
        parsed['shared_event_branding']=True
        self.assertEqual(destinations(parsed),['Every sponsor'])


if __name__=='__main__':unittest.main()
