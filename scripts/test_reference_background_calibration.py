"""CPU-only calibration contracts over synthetic unlabeled rankings."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from reference_retrieval import digest
from reference_background_calibration import fit,apply,extend,validate_calibration,content_sha256,EXTENSION_SCHEMA


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name);refs=[]
        for name,kind,label in [('A','booth','one'),('A','logo','two'),('B','booth','three')]:
            path=self.root/(label+'.bin');path.write_bytes(label.encode())
            refs.append({'name':name,'kind':kind,'file':str(path),'sha256':digest(path)})
        def row(id_,scores):
            groups={}
            for ref,value in zip(refs,scores):
                groups.setdefault(ref['name'],[]).append({'score':value,'kind':ref['kind'],
                    'reference_file':ref['file'],'reference_source_id':None,'target_crop':[0,0,1,1]})
            ranking=[]
            for name,matches in groups.items():
                matches.sort(key=lambda m:(-m['score'],m['reference_file']))
                ranking.append({'name':name,'score':max(m['score']for m in matches),'matches':matches})
            return {'id':id_,'file':'/unopened-original','ranking':sorted(ranking,key=lambda b:(-b['score'],b['name']))}
        self.data={'model':'encoder','model_revision':'pin','preprocess':'prep',
            'crop_settings':{'scales':[.5,.25],'overlap':.25},'references':refs,
            'images':[row('one',[.9,.8,.5]),row('two',[.8,.7,.6])]}

    def test_logo_unchanged_raw_retained_brand_max_recomputed(self):
        original=copy.deepcopy(self.data);calibration=fit(self.data);adjusted=apply(self.data,calibration)
        self.assertEqual(self.data,original)
        brand=adjusted['images'][0]['ranking'][0]
        self.assertEqual(brand['score'],.9)
        self.assertEqual(brand['adjusted_score'],.8)
        self.assertEqual(brand['matches'][0]['kind'],'logo')
        self.assertEqual(brand['matches'][0]['score'],brand['matches'][0]['adjusted_score'])
        self.assertEqual(brand['matches'][0]['background_offset'],0)

    def test_zero_offset_identity(self):
        calibration=fit(self.data)
        for row in calibration['booth_medians']:row['median']=calibration['anchor']
        result=apply(self.data,calibration)
        for before,after in zip(self.data['images'],result['images']):
            self.assertEqual([(b['name'],b['score'])for b in before['ranking']],[(b['name'],b['adjusted_score'])for b in after['ranking']])
            self.assertTrue(all(m['score']==m['adjusted_score']for b in after['ranking']for m in b['matches']))

    def test_stale_reference_or_runtime_rejected(self):
        calibration=fit(self.data);changed=copy.deepcopy(self.data)
        path=Path(changed['references'][0]['file']);path.write_bytes(b'new reference')
        changed['references'][0]['sha256']=digest(path)
        with self.assertRaisesRegex(ValueError,'identities'):apply(changed,calibration)
        path.write_bytes(b'one')
        self.data['runtime']={'libraries':{'torch':'one'}};calibration=fit(self.data)
        self.data['runtime']['libraries']['torch']='two'
        with self.assertRaisesRegex(ValueError,'runtime'):apply(self.data,calibration)

    def test_scorer_schema_and_invalid_raw_values_rejected(self):
        labeled=copy.deepcopy(self.data);labeled['positives']=[]
        with self.assertRaisesRegex(ValueError,'unlabeled'):fit(labeled)
        for bad in (True,float('nan'),1.1):
            data=copy.deepcopy(self.data);data['images'][0]['ranking'][0]['matches'][0]['score']=bad
            with self.assertRaises(ValueError):fit(data)
        labeled=copy.deepcopy(self.data);labeled['images'][0]['expected']=['A']
        with self.assertRaisesRegex(ValueError,'metadata only'):fit(labeled)

    def test_adjusted_scores_are_not_clamped_or_validated_as_cosines(self):
        from fast_reference_sort import assemble
        calibration=fit(self.data)
        for row in calibration['booth_medians']:
            row['median']=-1 if row['name']=='A'else 1
        calibration['anchor']=0
        adjusted=apply(self.data,calibration)
        context={'sponsors':[{'name':'A'},{'name':'B'}]}
        report=assemble([{'id':r['id'],'file':r['file']}for r in adjusted['images']],adjusted,{'images':[]},context,threshold=1.5)
        candidate=report['images'][0]['final']['candidates'][0]
        self.assertEqual(candidate['name'],'A')
        self.assertEqual(candidate['sources'][0]['similarity'],.9)
        self.assertEqual(candidate['sources'][0]['adjusted_similarity'],1.9)

    def expanded(self,data,label='new',scores=(.2,.4)):
        result=copy.deepcopy(data);path=self.root/(label+'.bin');path.write_bytes(label.encode())
        ref={'name':label,'kind':'booth','file':str(path),'sha256':digest(path)}
        result['references'].append(ref)
        for row,value in zip(result['images'],scores):
            row['ranking'].append({'name':label,'score':value,'matches':[{'score':value,'kind':'booth',
                'reference_file':str(path),'reference_source_id':None,'target_crop':[0,0,1,1]}]})
            row['ranking'].sort(key=lambda b:(-b['score'],b['name']))
        return result

    def test_extension_preserves_anchor_old_scores_and_fits_only_new_ref(self):
        parent=fit(self.data);expanded=self.expanded(self.data);grown=extend(expanded,parent)
        self.assertEqual(grown['schema'],EXTENSION_SCHEMA)
        self.assertEqual(grown['anchor'],parent['anchor'])
        self.assertNotEqual(fit(expanded)['anchor'],parent['anchor'])
        self.assertEqual(grown['booth_medians'][:2],parent['booth_medians'])
        self.assertAlmostEqual(grown['booth_medians'][-1]['median'],.3)
        before=apply(self.data,parent);after=apply(expanded,grown)
        for old,new in zip(before['images'],after['images']):
            values={m['reference_file']:m['adjusted_score']for b in new['ranking']for m in b['matches']}
            self.assertTrue(all(m['adjusted_score']==values[m['reference_file']]for b in old['ranking']for m in b['matches']))
        self.assertEqual(validate_calibration(grown)['anchor'],parent['anchor'])

    def test_chained_growth_with_and_without_supplied_parent_rankings(self):
        parent=fit(self.data);first_data=self.expanded(self.data);first=extend(first_data,parent)
        second_data=self.expanded(first_data,'later',(.95,.99))
        for kwargs in ({},{'parent_rankings':first_data}):
            second=extend(second_data,first,**kwargs)
            self.assertEqual(second['anchor'],parent['anchor'])
            self.assertEqual(second['booth_medians'][:3],first['booth_medians'])
            self.assertFalse(second['parent_cohort_verification']['parent_rankings_fit_validated'])
            apply(second_data,second)
        changed=copy.deepcopy(second_data);changed['images'][0]['id']='different-cohort'
        with self.assertRaisesRegex(ValueError,'cohort'):extend(changed,first)

    def test_legacy_parent_requires_verified_original_rankings_and_hash(self):
        parent=fit(self.data);del parent['background_cohort_ids'];expanded=self.expanded(self.data)
        with self.assertRaisesRegex(ValueError,'parent_rankings'):extend(expanded,parent)
        grown=extend(expanded,parent,parent_rankings=self.data)
        self.assertTrue(grown['parent_cohort_verification']['parent_rankings_fit_validated'])
        parent['source_rankings_sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'source hash'):
            extend(expanded,parent,parent_rankings=self.data,parent_rankings_sha256='b'*64)
        tampered=copy.deepcopy(self.data);tampered['images'][0]['ranking'][0]['matches'][0]['score']=.1
        with self.assertRaisesRegex(ValueError,'parent fit|medians'):
            extend(expanded,parent,parent_rankings=tampered)

    def test_invalid_lineage_old_mutation_duplicates_and_labeled_growth_reject(self):
        parent=fit(self.data);expanded=self.expanded(self.data);grown=extend(expanded,parent)
        cases=[]
        changed=copy.deepcopy(grown);changed['anchor']+=.01;cases.append(changed)
        changed=copy.deepcopy(grown);changed['booth_medians'][0]['median']+=.01;cases.append(changed)
        changed=copy.deepcopy(grown);changed['reference_identities'].append(changed['reference_identities'][0]);cases.append(changed)
        changed=copy.deepcopy(grown);changed['parent_calibration']['anchor']+=.01;cases.append(changed)
        changed=copy.deepcopy(grown);changed['parent_calibration']['anchor']+=.01
        changed['parent_content_sha256']=content_sha256(changed['parent_calibration']);cases.append(changed)
        for changed in cases:
            with self.assertRaises(ValueError):validate_calibration(changed)
        for field,value in [('model','wrong'),('runtime',{'torch':'wrong'}),('positives',[])]:
            changed=copy.deepcopy(expanded);changed[field]=value
            with self.assertRaises(ValueError):extend(changed,parent)
        changed=copy.deepcopy(parent);changed['anchor']+=.01
        with self.assertRaisesRegex(ValueError,'anchor'):apply(self.data,changed)
        with self.assertRaisesRegex(ValueError,'grow'):extend(self.data,parent)

    def test_portable_reference_paths(self):
        calibration=fit(self.data);moved=copy.deepcopy(self.data)
        old=moved['references'][0]['file'];path=self.root/'moved.bin';path.write_bytes(Path(old).read_bytes())
        moved['references'][0]['file']=str(path)
        for row in moved['images']:
            for brand in row['ranking']:
                for match in brand['matches']:
                    if match['reference_file']==old:match['reference_file']=str(path)
        self.assertEqual(apply(moved,calibration)['images'][0]['ranking'][0]['adjusted_score'],.8)


if __name__=='__main__':unittest.main()
