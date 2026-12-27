"""OCR candidate tests use raw synthetic observations only, never score labels."""
import json
from argparse import ArgumentTypeError
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

import ocr_reference_candidates as ocr
from ocr_reference_candidates import alias_map, inverse_bbox, proposals, run_ocr, digest, main, validate_readings


class OcrProposalTests(unittest.TestCase):
    def context(self,*names,**extra):
        return dict(sponsors=[{'name':n} for n in names],**extra)

    def image(self,text,rotation=0):
        return dict(id='source',file='/original.jpg',source_sha256='hash',rotations=[dict(
            rotation_clockwise=rotation,text=[dict(text=text,confidence=.3,region_index=0,
                                                   box_in_region=[.2,.5,.4,.2])])])

    def consensus_image(self,first='Zetax',second='Zetay'):
        image=self.image(first)
        image['rotations'][0]['text'][0].update(confidence=.9,box_in_region=[.3,.3,.4,.4])
        import copy
        other=copy.deepcopy(image['rotations'][0]);other['rotation_clockwise']=180
        other['text'][0]['text']=second;image['rotations'].append(other)
        return image

    def multiline_image(self):
        image=self.image('Northbridge')
        image['rotations'][0]['text']=[
            dict(text='Northbridge',confidence=.9,region_index=0,box_in_region=[.2,.6,.3,.05]),
            dict(text='Labs',confidence=.8,region_index=0,box_in_region=[.21,.5,.29,.05])]
        return image

    def test_multiline_runtime_name_is_opt_in_uncertain_with_original_evidence(self):
        image=self.multiline_image();context=self.context('Northbridge Labs')
        self.assertEqual(proposals(image,context)['candidates'],[])
        context['multiline_company_ocr']=True;result=proposals(image,context)
        candidate=result['candidates'][0];self.assertEqual(candidate['name'],'Northbridge Labs')
        self.assertEqual(candidate['match'],'UNCERTAIN');self.assertFalse(result['memory_promotion'])
        self.assertFalse(candidate['non_person_graphic']);source=candidate['sources'][0]
        self.assertEqual(source['basis'],'ocr_company_multiline_exact')
        self.assertEqual([r['text']for r in source['readings']],['Northbridge','Labs'])
        self.assertEqual([r['confidence']for r in source['readings']],[.9,.8])
        self.assertEqual(source['source_sha256'],'hash')
        for actual,expected in zip(source['bbox_xyxy'],[.2,.35,.5,.5]):self.assertAlmostEqual(actual,expected)

    def test_multiline_rejects_other_columns_gaps_regions_and_alias_ambiguity(self):
        context=self.context('Northbridge Labs',multiline_company_ocr=True)
        for field,value in (('box_in_region',[.7,.5,.2,.05]),
                            ('box_in_region',[.2,.1,.3,.05]),('region_index',1),
                            ('box_in_region',[.2,.5,.3,float('nan')])):
            with self.subTest(field=field,value=value):
                image=self.multiline_image();image['rotations'][0]['text'][1][field]=value
                self.assertEqual(proposals(image,context)['candidates'],[])
        image=self.multiline_image();second=image['rotations'][0]['text'].pop()
        image['rotations'].append(dict(rotation_clockwise=180,text=[second]))
        self.assertEqual(proposals(image,context)['candidates'],[])
        ambiguous=self.context('Northbridge Labs','Other Systems',multiline_company_ocr=True,
                               name_equivalents={'Northbridge Labs':'Other Systems'})
        self.assertEqual(proposals(self.multiline_image(),ambiguous)['candidates'],[])
        for value in ('true',1,None):
            with self.assertRaisesRegex(ValueError,'multiline_company_ocr'):
                proposals(self.multiline_image(),self.context('Northbridge Labs',multiline_company_ocr=value))

    def test_multiline_exact_rules_do_not_change_single_line_or_repair_text(self):
        context=self.context('Northbridge Labs');image=self.image('Northbridge Labs')
        before=proposals(image,context)
        context['multiline_company_ocr']=False;self.assertEqual(proposals(image,context),before)
        context['multiline_company_ocr']=True;self.assertEqual(proposals(image,context),before)
        split=self.multiline_image();split['rotations'][0]['text'][1]['text']='Lubs'
        self.assertEqual(proposals(split,context)['candidates'],[])
        alias=self.context('Robotics',multiline_company_ocr=True,name_equivalents={'Northbridge Labs':'Robotics'})
        self.assertEqual(proposals(self.multiline_image(),alias)['candidates'][0]['name'],'Robotics')

    def test_short_company_consensus_opt_in_evidence_and_exact_priority(self):
        context=self.context('Zeta');image=self.consensus_image()
        self.assertEqual(proposals(image,context)['candidates'],[])
        context['short_company_ocr_consensus']=True
        result=proposals(image,context);candidate=result['candidates'][0]
        self.assertEqual(candidate['name'],'Zeta');self.assertEqual(candidate['match'],'UNCERTAIN')
        self.assertFalse(result['memory_promotion'])
        source=candidate['sources'][0];self.assertEqual(source['basis'],'ocr_short_company_consensus')
        self.assertAlmostEqual(source['bbox_iou'],1)
        self.assertEqual([r['text']for r in source['readings']],['Zetax','Zetay'])
        self.assertEqual([r['uprighting_rotation_clockwise']for r in source['readings']],[0,180])
        for reading in source['readings']:
            self.assertEqual(reading['confidence'],.9);self.assertEqual(reading['source_sha256'],'hash')
            self.assertEqual(reading['rotated_box_in_region'],[.3,.3,.4,.4])
            self.assertEqual(reading['token_span'],[0,1]);self.assertEqual(len(reading['bbox_xyxy']),4)
        exact=self.image('Zeta');image['rotations'][0]['text']+=exact['rotations'][0]['text']
        candidate=proposals(image,context)['candidates'][0]
        self.assertEqual(candidate['basis'],'ocr_literal')
        self.assertFalse(any(s['basis']=='ocr_short_company_consensus'for s in candidate['sources']))

    def test_lower_rank_vision_alias_adds_only_uncertain_evidence(self):
        image=self.image('noise')
        row=image['rotations'][0]['text'][0]
        row.update(confidence=.8,candidates=[
            dict(rank=0,text='noise',confidence=.8),
            dict(rank=1,text='AMD',confidence=.42),
        ])
        result=proposals(image,self.context('AMD'))
        self.assertEqual(len(result['candidates']),1)
        candidate=result['candidates'][0]
        self.assertEqual((candidate['name'],candidate['match'],candidate['basis']),
                         ('AMD','UNCERTAIN','ocr_alternative_candidate'))
        self.assertFalse(result['memory_promotion'])
        source=candidate['sources'][0]
        self.assertEqual(source['candidate_rank'],1)
        self.assertEqual(source['confidence'],.42)
        self.assertEqual(source['top1_confidence'],.8)
        self.assertAlmostEqual(source['confidence_gap'],.38)

    def test_alternative_mapper_does_not_fuzzy_repair_or_resolve_alias_collisions(self):
        image=self.image('noise');row=image['rotations'][0]['text'][0]
        row['candidates']=[dict(rank=0,text='noise',confidence=.8),
                           dict(rank=1,text='Nvidi',confidence=.4)]
        self.assertEqual(proposals(image,self.context('Nvidia'))['candidates'],[])
        row['candidates'][1]['text']='AMD'
        self.assertEqual(proposals(image,self.context('AMD','A M D'))['candidates'],[])

    def test_alternative_owner_must_be_a_canonical_runtime_sponsor(self):
        image=self.image('noise');row=image['rotations'][0]['text'][0]
        row['candidates']=[dict(rank=0,text='noise',confidence=.8),
                           dict(rank=1,text='Unlisted brand',confidence=.4)]
        context=self.context('AMD',name_equivalents={'Unlisted brand':'Outside catalog'})
        self.assertEqual(proposals(image,context)['candidates'],[])

    def test_short_company_consensus_rejects_uncorroborated_or_ambiguous(self):
        context=self.context('Zeta',short_company_ocr_consensus=True)
        variants=[]
        one=self.consensus_image();one['rotations'].pop();variants.append(one)
        same_rotation=self.consensus_image();same_rotation['rotations'][1]['rotation_clockwise']=0;variants.append(same_rotation)
        variants.append(self.consensus_image('Zetax','Zetax'))
        disjoint=self.consensus_image();disjoint['rotations'][1]['text'][0]['box_in_region']=[0,0,.1,.1];variants.append(disjoint)
        variants.append(self.consensus_image('Zetax prize','Zetay prize'))
        variants.append(self.consensus_image('Zetaxy','Zetaxyz'))
        for field,value in [('confidence',.79),('confidence',float('nan')),('region_index',1),('box_in_region',[0,0,0,.4])]:
            image=self.consensus_image();image['rotations'][1]['text'][0][field]=value;variants.append(image)
        for image in variants:
            self.assertEqual(proposals(image,context)['candidates'],[])
        self.assertEqual(proposals(self.consensus_image('EAx','EAy'),self.context('EA',short_company_ocr_consensus=True))['candidates'],[])
        collision=dict(context,name_equivalents={'Zetax':'Other'})
        self.assertFalse(any(c['basis']=='ocr_short_company_consensus'for c in proposals(self.consensus_image(),collision)['candidates']))
        ambiguous=self.context('Zeta','ZETA',short_company_ocr_consensus=True)
        self.assertEqual(proposals(self.consensus_image(),ambiguous)['candidates'],[])
        for flag in (0,1,None,'true',[]):
            with self.subTest(flag=flag),self.assertRaises(ValueError):
                proposals(self.consensus_image(),dict(context,short_company_ocr_consensus=flag))

    def test_company_min_chars_five_is_opt_in_and_requires_one_edit_enabled(self):
        image=self.image('Figmb')
        context=self.context('Figma',company_ocr_max_edits=1)
        baseline=proposals(image,context)
        self.assertEqual(baseline['candidates'],[])
        self.assertEqual(proposals(image,dict(context,company_ocr_min_chars=6)),baseline)
        result=proposals(image,dict(context,company_ocr_min_chars=5))
        self.assertEqual(len(result['candidates']),1)
        candidate=result['candidates'][0]
        self.assertEqual((candidate['name'],candidate['match'],candidate['basis']),
                         ('Figma','UNCERTAIN','ocr_company_one_edit'))
        self.assertFalse(candidate['non_person_graphic'])
        self.assertFalse(result['memory_promotion'])
        source=candidate['sources'][0]
        self.assertEqual(source['alias_key'],'figma')
        self.assertEqual(source['normalized_span'],'figmb')
        self.assertEqual(source['edit_distance'],1)
        self.assertEqual(source['text'],'Figmb')
        self.assertEqual(source['source_sha256'],'hash')
        self.assertEqual(proposals(image,self.context('Figma',company_ocr_min_chars=5))['candidates'],[])

    def test_company_min_chars_five_keeps_ownership_length_and_span_guards(self):
        for names,text in [ (('Zeta',),'Zetb'),(('Figma',),'XFigmbExtra')]:
            with self.subTest(names=names,text=text):
                context=self.context(*names,company_ocr_max_edits=1,company_ocr_min_chars=5)
                self.assertEqual(proposals(self.image(text),context)['candidates'],[])
        for names in [('Figma','Figmo'),('Figma','FIGMA')]:
            context=self.context(*names,company_ocr_max_edits=1,company_ocr_min_chars=5)
            rows=proposals(self.image('Figmb'),context)['candidates']
            self.assertEqual({r['name'] for r in rows},set(names))
            self.assertTrue(all(r['match']=='UNCERTAIN' for r in rows))
        context=self.context('Huawei',company_ocr_max_edits=1)
        image=self.image('HUA1 EI')
        self.assertEqual(proposals(image,context),proposals(image,dict(context,company_ocr_min_chars=5)))

    def test_same_reading_short_company_consensus_is_opt_in_with_raw_evidence(self):
        context=self.context('Zeta',short_company_ocr_consensus=True)
        image=self.consensus_image('Zetax','ZETAX')
        self.assertEqual(proposals(image,context)['candidates'],[])
        self.assertEqual(proposals(image,dict(context,short_company_same_reading_consensus=False))['candidates'],[])
        result=proposals(image,dict(context,short_company_same_reading_consensus=True))
        self.assertEqual(len(result['candidates']),1)
        candidate=result['candidates'][0]
        self.assertEqual((candidate['name'],candidate['match'],candidate['basis']),
                         ('Zeta','UNCERTAIN','ocr_short_company_consensus'))
        self.assertFalse(result['memory_promotion'])
        self.assertFalse(candidate['non_person_graphic'])
        source=candidate['sources'][0]
        self.assertEqual([r['text']for r in source['readings']],['Zetax','ZETAX'])
        self.assertEqual([r['normalized_span']for r in source['readings']],['zetax','zetax'])
        self.assertEqual([r['uprighting_rotation_clockwise']for r in source['readings']],[0,180])
        self.assertAlmostEqual(source['bbox_iou'],1)
        self.assertTrue(all(r['source_sha256']=='hash'for r in source['readings']))

    def test_same_reading_consensus_keeps_rotation_bbox_and_confidence_guards(self):
        context=self.context('Zeta',short_company_ocr_consensus=True,short_company_same_reading_consensus=True)
        variants=[]
        single=self.consensus_image('Zetax','Zetax');single['rotations'].pop();variants.append(single)
        repeated=self.consensus_image('Zetax','Zetax');repeated['rotations'][1]['rotation_clockwise']=0;variants.append(repeated)
        for field,value in [('box_in_region',[0,0,.1,.1]),('box_in_region',[0,0,0,.4]),
                            ('region_index',1),('confidence',.79),('confidence',True),
                            ('confidence',float('nan')),('confidence',1.01)]:
            for index in (0,1):
                image=self.consensus_image('Zetax','Zetax')
                image['rotations'][index]['text'][0][field]=value;variants.append(image)
        for image in variants:
            with self.subTest(image=image):
                self.assertEqual(proposals(image,context)['candidates'],[])
        threshold=self.consensus_image('Zetax','Zetax')
        for rotation in threshold['rotations']:rotation['text'][0]['confidence']=.8
        self.assertEqual(proposals(threshold,context)['candidates'][0]['name'],'Zeta')

    def test_same_reading_consensus_keeps_exact_alias_ownership_and_length_guards(self):
        flags=dict(short_company_ocr_consensus=True,short_company_same_reading_consensus=True)
        ambiguous=self.context('Zeta','ZETA',**flags)
        self.assertEqual(proposals(self.consensus_image('Zetax','Zetax'),ambiguous)['candidates'],[])
        alias=self.context('Zeta','Other',name_equivalents={'Zetax':'Other'},**flags)
        result=proposals(self.consensus_image('Zetax','Zetax'),alias)
        self.assertEqual([c['name']for c in result['candidates']],['Other'])
        for name,text in [('EA','EAx'),('Zeta','Zetaxy'),('Zeta','Zetax prize')]:
            with self.subTest(name=name,text=text):
                self.assertEqual(proposals(self.consensus_image(text,text),self.context(name,**flags))['candidates'],[])
        image=self.consensus_image('Zetax','Zetax')
        image['rotations'][0]['text']+=self.image('Zeta')['rotations'][0]['text']
        candidate=proposals(image,self.context('Zeta',**flags))['candidates'][0]
        self.assertEqual(candidate['basis'],'ocr_literal')
        self.assertFalse(any(s['basis']=='ocr_short_company_consensus'for s in candidate['sources']))

    def test_same_reading_consensus_retains_bbox_iou_threshold(self):
        context=self.context('Zeta',short_company_ocr_consensus=True,short_company_same_reading_consensus=True)
        image=self.consensus_image('Zetax','Zetax')
        image['rotations'][0]['text'][0]['box_in_region']=[.25,.25,.375,.375]
        image['rotations'][1]['text'][0]['box_in_region']=[.25,.375,.375,.375]
        source=proposals(image,context)['candidates'][0]['sources'][0]
        self.assertEqual(source['bbox_iou'],.5)
        image['rotations'][1]['text'][0]['box_in_region'][0]=.24
        self.assertEqual(proposals(image,context)['candidates'],[])

    def test_optional_company_guard_settings_reject_invalid_types_and_dependencies_early(self):
        invalid=[dict(company_ocr_min_chars=value)for value in(True,False,5.0,6.0,4,7,None,'5',[],{})]
        invalid += [dict(short_company_same_reading_consensus=value)for value in(0,1,None,'true',[],{})]
        invalid += [dict(short_company_same_reading_consensus=True),
                    dict(short_company_same_reading_consensus=True,short_company_ocr_consensus=False)]
        # Invalid settings must fail before the malformed observation can be examined.
        image=dict(rotations=[{}])
        for settings in invalid:
            with self.subTest(settings=settings),self.assertRaises(ValueError):
                proposals(image,self.context('Figma',**settings))

    def test_explicit_new_defaults_preserve_existing_candidate_bytes(self):
        examples=[(self.image('HUA1 EI'),self.context('Huawei',company_ocr_max_edits=1)),
                  (self.image('Figmb'),self.context('Figma',company_ocr_max_edits=1)),
                  (self.consensus_image(),self.context('Zeta',short_company_ocr_consensus=True)),
                  (self.consensus_image('Zetax','Zetax'),self.context('Zeta',short_company_ocr_consensus=True))]
        for image,context in examples:
            defaults=dict(context,company_ocr_min_chars=6,short_company_same_reading_consensus=False)
            self.assertEqual(json.dumps(proposals(image,context)),json.dumps(proposals(image,defaults)))

    def test_project_prefix_opt_in_and_evidence(self):
        context=self.context('Huawei',project_mappings={'Fetching Reality':'Huawei'},
            project_mapping_sources={'Fetching Reality':[{'sha256':'mapping'}]},
            project_mapping_provenance={'source':'organizer'})
        image=self.image('Award: Fetching Re',270)
        self.assertEqual(proposals(image,context)['candidates'],[])
        context['project_prefix_candidates']=True
        result=proposals(image,context)
        candidate=result['candidates'][0];source=candidate['sources'][0]
        self.assertEqual(candidate['match'],'UNCERTAIN')
        self.assertFalse(result['memory_promotion'])
        self.assertEqual(source['basis'],'ocr_project_prefix')
        self.assertEqual(source['project_mapping_alias'],'Fetching Reality')
        self.assertEqual(source['normalized_span'],'fetchingre')
        self.assertEqual(source['token_span'],[1,3])
        self.assertEqual(source['text'],'Award: Fetching Re')
        self.assertEqual(source['confidence'],.3)
        self.assertEqual(source['uprighting_rotation_clockwise'],270)
        self.assertEqual(source['rotated_box_in_region'],[.2,.5,.4,.2])
        self.assertIsNotNone(source['bbox_xyxy'])
        self.assertEqual(source['source_sha256'],'hash')
        self.assertEqual(source['project_mapping_sources'],[{'sha256':'mapping'}])
        self.assertEqual(source['project_mapping_provenance'],{'source':'organizer'})
        for text in ('Chess without','Fetching Rea'):
            context['project_mappings']={'Chess without Borders':'Huawei','Fetching Reality':'Huawei'}
            self.assertEqual(len(proposals(self.image(text),context)['candidates']),1)

    def test_project_prefix_boundaries_exact_and_ambiguity(self):
        context=self.context('Huawei','Other',project_prefix_candidates=True,
            project_mappings={'Fetching Reality':'Huawei','WhatDaDogDoing':'Huawei'})
        for text in ('Fetching','Reality','myFetchingRe','FetchingRealityExtra','WhatDaDogDoir'):
            with self.subTest(text=text):
                self.assertEqual(proposals(self.image(text),context)['candidates'],[])
        image=self.image('Fetching')
        image['rotations'][0]['text'].append(dict(text='Re',confidence=.3))
        self.assertEqual(proposals(image,context)['candidates'],[])
        exact=proposals(self.image('Fetching Reality'),context)['candidates'][0]
        self.assertEqual([x['basis']for x in exact['sources']],['ocr_literal'])
        for owner in ('Huawei','Other'):
            ambiguous=dict(context,project_mappings={'Fetching Reality':'Huawei','Fetching Really':owner})
            self.assertEqual(proposals(self.image('Fetching Re'),ambiguous)['candidates'],[])
        # Uniqueness precedes coverage, and includes aliases equal to the span.
        for mappings in (
            {'Fetching Reality':'Huawei','Fetching Remarkably Long Project Title':'Huawei'},
            {'Fetching Re':'Other','Fetching Reality':'Huawei'},
        ):
            result=proposals(self.image('Fetching Re'),dict(context,project_mappings=mappings))
            self.assertFalse(any(source['basis']=='ocr_project_prefix'
                for candidate in result['candidates']for source in candidate['sources']))
        conflicting=dict(context,project_mappings={'Fetching Reality':'Huawei','Fetching-Reality':'Other'})
        self.assertEqual(proposals(self.image('Fetching Re'),conflicting)['candidates'],[])
        for value in (0,1,None,'true',[],{}):
            with self.subTest(value=value),self.assertRaises(ValueError):
                proposals(self.image('Fetching Re'),dict(context,project_prefix_candidates=value))

    def test_adjacent_duplicate_only_and_exact_name_precedence(self):
        context=self.context('AMD','Safety','Figma')
        result=proposals(self.image('AMDD',270),context)
        candidate=result['candidates'][0]
        self.assertEqual(candidate['name'],'AMD')
        self.assertEqual(candidate['match'],'UNCERTAIN')
        self.assertEqual(candidate['basis'],'ocr_duplicate_glyph')
        self.assertFalse(candidate['non_person_graphic'])
        self.assertEqual(candidate['sources'][0]['text'],'AMDD')
        self.assertEqual(candidate['sources'][0]['confidence'],.3)
        self.assertEqual(candidate['sources'][0]['uprighting_rotation_clockwise'],270)
        self.assertEqual(candidate['sources'][0]['source_sha256'],'hash')
        self.assertNotIn('amdd',alias_map(context))
        exact=proposals(self.image('AMDD'),self.context('AMD','AMDD'))
        self.assertEqual([r['name'] for r in exact['candidates']],['AMDD'])
        self.assertEqual(exact['candidates'][0]['basis'],'ocr_literal')
        self.assertEqual(proposals(self.image('Safely'),context)['candidates'],[])
        figma=proposals(self.image('Figmaa'),context)['candidates'][0]
        self.assertEqual((figma['name'],figma['match'],figma['basis']),('Figma','UNCERTAIN','ocr_literal'))

    def test_aliases_canonical_products_acronyms_and_ambiguity(self):
        context=self.context('AMD','Indomie','Major League Hacking','EA',
            product_mappings={'Chitato':'Indomie'},name_equivalents={'Electronic Arts':'EA'})
        self.assertEqual(proposals(self.image('@myChitato'),context)['candidates'][0]['name'],'Indomie')
        self.assertEqual(proposals(self.image('Electronic Arts'),context)['candidates'][0]['name'],'EA')
        self.assertEqual(proposals(self.image('MLH'),context)['candidates'][0]['name'],'Major League Hacking')
        self.assertEqual(proposals(self.image('TEAM'),self.context('EA'))['candidates'],[])
        self.assertEqual(proposals(self.image('ABCC'),self.context('ABC','AB-C'))['candidates'],[])
        self.assertEqual(proposals(self.image('AABB'),self.context('AAB','ABB'))['candidates'],[])
        ambiguous=context.copy()
        ambiguous['sponsors']=context['sponsors']+[{'name':'Mountain Lake House'}]
        self.assertEqual(proposals(self.image('MLH'),ambiguous)['candidates'],[])

    def test_project_complete_compounds_joined_tokens_and_provenance(self):
        context=self.context('Organization',project_mappings={'ATLAS-NVP':'Organization','Chess without Borders':'Organization'},
            project_mapping_sources={'ATLAS-NVP':{'file':'source','sha256':'bound'}},
            project_mapping_provenance={'scope':'caller supplied'})
        for literal in ('ATLAS-NVP','ATLAS NVP','ATLASNVP','Award: ATLAS / NVP!', 'ChesswithoutBorders'):
            with self.subTest(literal=literal):
                candidate=proposals(self.image(literal),context)['candidates'][0]
                self.assertEqual((candidate['name'],candidate['match']),('Organization','UNCERTAIN'))
        source=proposals(self.image('ATLAS-NVP'),context)['candidates'][0]['sources'][0]
        self.assertEqual(source['project_mapping_sources'],{'file':'source','sha256':'bound'})
        self.assertEqual(source['project_mapping_provenance'],{'scope':'caller supplied'})
        for partial in ('ATLAS','Borders','ATLAS-NVPP','myATLASNVP','ATLASNVPfestival','Chess without'):
            self.assertEqual(proposals(self.image(partial),context)['candidates'],[])
        image=self.image('ATLAS');image['rotations'][0]['text'].append({'text':'NVP'})
        self.assertEqual(proposals(image,context)['candidates'],[])

    def test_project_ambiguity_drops_and_company_repair_stays(self):
        context=self.context('Organization','Other','AMD',project_mappings={'ATLAS-NVP':'Organization','ATLAS NVP':'Other'})
        self.assertNotIn('atlasnvp',alias_map(context))
        self.assertEqual(proposals(self.image('ATLAS-NVP'),context)['candidates'],[])
        candidate=proposals(self.image('AMDD'),context)['candidates'][0]
        self.assertEqual((candidate['name'],candidate['basis']),('AMD','ocr_duplicate_glyph'))
        context=self.context('Organization','Other',project_mappings={'ATLAS-NVP':'Organization'},
                             name_equivalents={'Atlas NVP':'Other'})
        self.assertEqual(proposals(self.image('ATLAS-NVP'),context)['candidates'],[])

    def test_url_substring_supplied_company_is_uncertain(self):
        result=proposals(self.image('https://getamd.com/students'),self.context('AMD'))
        self.assertEqual(result['candidates'][0]['name'],'AMD')
        self.assertEqual(result['candidates'][0]['match'],'UNCERTAIN')
        self.assertEqual(result['candidates'][0]['basis'],'ocr_url_substring')
        self.assertEqual(result['candidates'][0]['sources'][0]['text'],'https://getamd.com/students')
        self.assertEqual(proposals(self.image('DEV'),self.context('AMD'))['candidates'],[])
        self.assertEqual(proposals(self.image('team.com'),self.context('EA'))['candidates'][0]['tier'],'possible_no')

    def test_optional_company_one_edit_matches_canonical_complete_spans(self):
        context=self.context('Huawei',company_ocr_max_edits=1)
        for text in ('HUA1 EI','HUAXWEI','HUAEI','Huawe!'):
            with self.subTest(text=text):
                candidate=proposals(self.image(text),context)['candidates'][0]
                self.assertEqual((candidate['name'],candidate['match'],candidate['basis']),('Huawei','UNCERTAIN','ocr_company_one_edit'))
                source=candidate['sources'][0]
                self.assertEqual(source['text'],text)
                self.assertEqual(source['edit_distance'],1)
                self.assertIn('token_span',source)
        self.assertEqual(proposals(self.image('HUA1 EI'),self.context('Huawei'))['candidates'],[])
        for bad in ('XHUA1EI','HUA1EIMORE'):
            self.assertEqual(proposals(self.image(bad),context)['candidates'],[])
        image=self.image('HUA1');image['rotations'][0]['text'].append({'text':'EI'})
        self.assertEqual(proposals(image,context)['candidates'],[])

    def test_candidate_payload_validation_rejects_malformed_entries_and_noninteger_ranks(self):
        readings=[dict(rotation_clockwise=angle,text=[dict(text='noise',confidence=.8,candidates=[
            dict(rank=0,text='noise',confidence=.8),dict(rank=1,text='AMD',confidence=.4)])])
                  for angle in (0,90,180,270)]
        validate_readings(readings,2)
        malformed=[]
        for replacement in (None,[],42):
            variant=json.loads(json.dumps(readings));variant[0]['text'][0]['candidates'][1]=replacement
            malformed.append(variant)
        for rank in (True,1.0,'1'):
            variant=json.loads(json.dumps(readings));variant[0]['text'][0]['candidates'][1]['rank']=rank
            malformed.append(variant)
        for variant in malformed:
            with self.subTest(variant=variant[0]['text'][0]['candidates']),self.assertRaises(ValueError):
                validate_readings(variant,2)
        with self.assertRaisesRegex(ValueError,'more candidates than requested'):
            validate_readings(readings,1)

    def test_company_edit_short_alias_ambiguity_and_invalid_flag(self):
        context=self.context('Figma','AMD','Owner',company_ocr_max_edits=1,
            project_mappings={'Project Title':'Owner'},product_mappings={'Product Label':'Owner'})
        for text in ('Figmb','AMX','Project Titlf','Product Labem'):
            self.assertEqual(proposals(self.image(text),context)['candidates'],[])
        ambiguous=self.context('Planet','Planes',company_ocr_max_edits=1)
        rows=proposals(self.image('PlaneX'),ambiguous)['candidates']
        self.assertEqual({row['name'] for row in rows},{'Planet','Planes'})
        self.assertTrue(all(row['match']=='UNCERTAIN' for row in rows))
        self.assertTrue(all(row['sources'][0]['tier']=='possible_yes' for row in rows))
        exact=proposals(self.image('Planet'),ambiguous)['candidates']
        self.assertEqual([row['name'] for row in exact],['Planet'])
        for bad in (True,2,-1,'1'):
            with self.assertRaisesRegex(ValueError,'0 or 1'):
                proposals(self.image('Huawei'),self.context('Huawei',company_ocr_max_edits=bad))

    def test_inverse_rotation_boxes_and_vision_bottom_left_schema(self):
        boxes={0:[.2,.3,.4,.2],90:[.5,.2,.2,.4],180:[.4,.5,.4,.2],270:[.3,.4,.2,.4]}
        for angle,box in boxes.items():
            with self.subTest(angle=angle):
                result=inverse_bbox(box,angle)
                for actual,expected in zip(result,[.2,.3,.6,.5]):
                    self.assertAlmostEqual(actual,expected)
                image=self.image('AMD',angle)
                image['rotations'][0]['text'][0]['box_in_region']=[box[0],1-box[1]-box[3],box[2],box[3]]
                source=proposals(image,self.context('AMD'))['candidates'][0]['sources'][0]
                for actual,expected in zip(source['bbox_xyxy'],[.2,.3,.6,.5]):
                    self.assertAlmostEqual(actual,expected)

    def test_no_cross_line_concatenation_or_gold_field_use_and_cli(self):
        image=self.image('Major')
        image['rotations'][0]['text'].append({'text':'League Hacking','confidence':1})
        image.update(expected_names=['GOLD_SENTINEL'],stratum='GOLD_SENTINEL')
        context=self.context('Major League Hacking')
        self.assertEqual(proposals(image,context)['candidates'],[])
        image['rotations']=[dict(rotation_clockwise=angle,text=image['rotations'][0]['text'])
                            for angle in (0,90,180,270)]
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            ocr=root/'ocr.json'
            context_path=root/'context.json'
            output=root/'output.json'
            ocr.write_text(json.dumps({'images':[image],'score':{'GOLD_SENTINEL':999}}))
            context_path.write_text(json.dumps(context))
            subprocess.run([sys.executable,str(Path(__file__).with_name('ocr_reference_candidates.py')),
                '--ocr',str(ocr),'--context',str(context_path),'--output',str(output)],check=True)
            result=json.loads(output.read_text())
            self.assertEqual(result['images'][0]['candidates'],[])
            self.assertEqual(result['url_helper_sha256'],digest(Path(__file__).with_name('ocr_url_evidence.py')))
            self.assertNotIn('GOLD_SENTINEL',output.read_text())

    def test_cli_rejects_unbound_lower_ranked_rows_under_default_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);ocr=root/'ocr.json';context_path=root/'context.json';output=root/'output.json'
            row=dict(text='noise',confidence=.8,candidates=[
                dict(rank=0,text='noise',confidence=.8),dict(rank=1,text='AMD',confidence=.4)])
            image=dict(id='source',file='/original.jpg',source_sha256='hash',rotations=[
                dict(rotation_clockwise=angle,text=[row]) for angle in (0,90,180,270)])
            ocr.write_text(json.dumps({'images':[image]}))
            context_path.write_text(json.dumps(self.context('AMD')))
            result=subprocess.run([sys.executable,str(Path(__file__).with_name('ocr_reference_candidates.py')),
                '--ocr',str(ocr),'--context',str(context_path),'--output',str(output)],capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('more candidates than requested',result.stderr)
            self.assertFalse(output.exists())


class SourceOcrTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.photo=self.root/'synthetic.png'
        Image.new('RGB',(24,12),'white').save(self.photo)
        self.binary=self.root/'ocr'
        self.binary.write_bytes(b'fake OCR executable')
        self.inputs={'images':[dict(id=digest(self.photo),file=str(self.photo),
                                    expected_names=['GOLD_SENTINEL'],stratum='GOLD_SENTINEL')]}
        self.directories=[]

    def process(self,command,**kwargs):
        self.assertEqual(command[0],str(self.binary))
        directory=Path(command[1])
        self.directories.append(directory)
        files=sorted(directory.glob('*.jpg'))
        self.assertEqual([p.name for p in files],['r000.jpg','r090.jpg','r180.jpg','r270.jpg'])
        for index,path in enumerate(files):
            with Image.open(path) as image:
                self.assertEqual(image.size,(24,12) if index%2==0 else (12,24))
        return '\n'.join(json.dumps(dict(file=str(path),seconds=.1,text=[dict(text='AMD',confidence=.6)]))
                         for path in files)

    def test_cache_reuse_binding_invalidation_and_no_label_consumption(self):
        cache=self.root/'cache'
        with patch('ocr_reference_candidates.subprocess.check_output',side_effect=self.process) as process:
            first=run_ocr(self.inputs,cache,self.binary)
            second=run_ocr(self.inputs,cache,self.binary)
            self.assertEqual(process.call_count,1)
            self.assertFalse(first['images'][0]['cache_hit'])
            self.assertTrue(second['images'][0]['cache_hit'])
            self.assertEqual(first['images'][0]['rotations'],second['images'][0]['rotations'])
            self.binary.write_bytes(b'changed executable')
            third=run_ocr(self.inputs,cache,self.binary)
            self.assertEqual(process.call_count,2)
            self.assertNotEqual(first['images'][0]['cache_key'],third['images'][0]['cache_key'])
            with patch('ocr_reference_candidates.SETTINGS',dict(third['settings'],jpeg_quality=94)):
                fourth=run_ocr(self.inputs,cache,self.binary)
            self.assertEqual(process.call_count,3)
            self.assertNotEqual(third['images'][0]['cache_key'],fourth['images'][0]['cache_key'])
            Image.new('RGB',(24,12),'black').save(self.photo)
            self.inputs['images'][0]['id']=digest(self.photo)
            changed=run_ocr(self.inputs,cache,self.binary)
            self.assertEqual(process.call_count,4)
            self.assertNotEqual(third['images'][0]['cache_key'],changed['images'][0]['cache_key'])
        self.assertNotIn('GOLD_SENTINEL',json.dumps(first))
        self.assertTrue(all(not p.exists() for p in self.directories))
        self.inputs['images'][0]['id']='wrong hash'
        with self.assertRaisesRegex(ValueError,'input ID'):
            run_ocr(self.inputs,cache,self.binary)

    def test_candidate_count_is_opt_in_and_bound_to_cache(self):
        from ocr_reference_candidates import candidate_count_argument, validate_candidate_count
        for value in (0,11,True,1.0):
            with self.subTest(value=value),self.assertRaises(ValueError):validate_candidate_count(value)
        for value in ('+5','5.0','11','0'):
            with self.subTest(value=value),self.assertRaises(ArgumentTypeError):candidate_count_argument(value)
        self.assertEqual(candidate_count_argument('5'),5)
        cache=self.root/'cache'
        def process(command,**kwargs):
            self.assertEqual(command[-2:],['--candidate-count','5'])
            rows=[]
            for path in sorted(Path(command[1]).glob('*.jpg')):
                rows.append(json.dumps(dict(file=str(path),seconds=.1,text=[dict(
                    text='AMD',confidence=.8,candidates=[
                        dict(rank=0,text='AMD',confidence=.8),
                        dict(rank=1,text='Nvidia',confidence=.4)])])))
            return '\n'.join(rows)
        with patch('ocr_reference_candidates.subprocess.check_output',side_effect=process) as call:
            first=run_ocr(self.inputs,cache,self.binary,candidate_count=5)
            second=run_ocr(self.inputs,cache,self.binary,candidate_count=5)
        self.assertEqual(call.call_count,1)
        self.assertFalse(first['images'][0]['cache_hit'])
        self.assertTrue(second['images'][0]['cache_hit'])
        self.assertEqual(first['settings']['candidate_count'],5)
        self.assertEqual(first['images'][0]['rotations'][0]['text'][0]['candidates'][1]['rank'],1)
        with patch('ocr_reference_candidates.subprocess.check_output',side_effect=self.process):
            top1=run_ocr(self.inputs,self.root/'top1-cache',self.binary)
        self.assertNotIn('candidate_count',top1['settings'])
        self.assertNotEqual(first['images'][0]['cache_key'],top1['images'][0]['cache_key'])

    def test_language_correction_custom_words_are_opt_in_and_cache_bound(self):
        from ocr_reference_candidates import SETTINGS, ocr_settings, validate_ocr_settings
        self.assertEqual(ocr_settings(),dict(SETTINGS,max_edge=2400))
        with self.assertRaisesRegex(ValueError,'require language correction'):
            ocr_settings(custom_words=[])
        with self.assertRaisesRegex(ValueError,'require language correction'):
            run_ocr(self.inputs,language_correction=False,custom_words=[])
        cache=self.root/'corrected-cache'
        words=['AMD Labs','Example Works','AMD Labs']
        def corrected_process(command, **_kwargs):
            self.assertIn('--language-correction',command)
            if 'AMD Labs' in command:
                self.assertIn('Example Works',command)
            return '\n'.join(json.dumps(dict(file=str(path),seconds=.1,
                vision_request_revision=4,operating_system='Version 15.0',
                text=[dict(text='AMD',confidence=.8,candidates=[
                    dict(rank=0,text='AMD',confidence=.8)])]))
                for path in sorted(Path(command[1]).glob('*.jpg')))
        with patch('ocr_reference_candidates.subprocess.check_output',side_effect=corrected_process) as call:
            corrected=run_ocr(self.inputs,cache,self.binary,candidate_count=5,
                language_correction=True,custom_words=words)
            reused=run_ocr(self.inputs,cache,self.binary,candidate_count=5,
                language_correction=True,custom_words=['AMD Labs','Example Works'])
            empty=run_ocr(self.inputs,cache,self.binary,candidate_count=5,
                language_correction=True,custom_words=[])
        self.assertEqual(call.call_count,2)
        self.assertTrue(reused['images'][0]['cache_hit'])
        self.assertNotEqual(corrected['images'][0]['cache_key'],empty['images'][0]['cache_key'])
        self.assertEqual(corrected['settings']['custom_words'],['AMD Labs','Example Works'])
        self.assertEqual(corrected['images'][0]['rotations'][0]['vision_request_revision'],4)
        self.assertIn('os_version',corrected['settings']['vision_runtime'])
        self.assertIn('kernel_release',corrected['settings']['vision_runtime'])
        validate_ocr_settings(corrected,candidate_count=5,language_correction=True,
                               custom_words=['AMD Labs','Example Works'])
        validate_ocr_settings(corrected,candidate_count=5)

    def test_runtime_lexicon_uses_names_and_only_unique_canonical_name_product_aliases(self):
        from ocr_reference_candidates import runtime_custom_words
        context=dict(sponsors=[dict(name='A-B'),dict(name='AB'),dict(name='Example Co'),dict(name='Other Co'),
                               dict(name='Shared Name')],
            name_equivalents={'Example Company':'Example Co','Bad alias':'Unknown Co','Clash Alias':'Example Co'},
            product_mappings={'Sample Device':'Example Co','Ambiguous owner':'AB','clash-alias':'Other Co',
                              'shared-name':'Other Co'},
            project_mappings={'ProjectOnly':'Example Co'})
        words=runtime_custom_words(context)
        self.assertEqual(words,['A-B','AB','Example Co','Example Company','Other Co','Sample Device','Shared Name'])
        self.assertNotIn('Clash Alias',words)
        self.assertNotIn('clash-alias',words)
        self.assertNotIn('shared-name',words)

    def test_nested_ocr_settings_must_match_outer_settings(self):
        from ocr_reference_candidates import SETTINGS, ocr_settings, validate_ocr_settings
        settings=ocr_settings(language_correction=True,custom_words=['Lexicon A'])
        artifact=dict(ocr_settings=dict(settings),ocr_evidence=dict(settings=dict(settings),images=[]))
        validate_ocr_settings(artifact,candidates=True,language_correction=None)

        lexicon_conflict=dict(artifact)
        lexicon_conflict['ocr_evidence']=dict(artifact['ocr_evidence'],
            settings=dict(settings,custom_words=['Lexicon B']))
        with self.assertRaisesRegex(ValueError,'Outer and embedded OCR settings differ'):
            validate_ocr_settings(lexicon_conflict,candidates=True,language_correction=None)

        correction_conflict=dict(artifact)
        correction_conflict['ocr_evidence']=dict(artifact['ocr_evidence'],
            settings=dict(SETTINGS,max_edge=2400))
        with self.assertRaisesRegex(ValueError,'Outer and embedded OCR settings differ'):
            validate_ocr_settings(correction_conflict,candidates=True,language_correction=None)

    def test_resolution_validation_cache_isolation_and_no_upsampling(self):
        from ocr_reference_candidates import validate_max_edge, max_edge_argument, SETTINGS
        import argparse
        for bad in (True,False,0,-1,255,8193,2400.0,'2400',None):
            with self.subTest(bad=bad),self.assertRaises(ValueError):validate_max_edge(bad)
        for bad in ('+2400','2400.0','0','8193','x'):
            with self.subTest(bad=bad),self.assertRaises(argparse.ArgumentTypeError):max_edge_argument(bad)
        self.assertEqual(max_edge_argument('4800'),4800)
        with patch('ocr_reference_candidates.subprocess.check_output',side_effect=self.process) as process:
            low=run_ocr(self.inputs,self.root/'cache',self.binary)
            high=run_ocr(self.inputs,self.root/'cache',self.binary,max_edge=4800)
            again=run_ocr(self.inputs,self.root/'cache',self.binary,max_edge=4800)
        self.assertEqual(process.call_count,2)
        self.assertTrue(again['images'][0]['cache_hit'])
        self.assertNotEqual(low['images'][0]['cache_key'],high['images'][0]['cache_key'])
        self.assertEqual(SETTINGS['max_edge'],2400)
        self.assertEqual(high['settings']['max_edge'],4800)
        self.assertEqual(high['images'][0]['rotations'][0]['size'],[24,12])

    def test_resolution_caps_each_rotated_image(self):
        Image.new('RGB',(1200,600),'white').save(self.photo)
        self.inputs['images'][0]['id']=digest(self.photo)
        def process(command,**kwargs):
            files=sorted(Path(command[1]).glob('*.jpg'))
            for index,path in enumerate(files):
                with Image.open(path) as image:
                    self.assertEqual(image.size,(512,256) if index%2==0 else (256,512))
            return '\n'.join(json.dumps(dict(file=str(path),seconds=.1,text=[])) for path in files)
        with patch('ocr_reference_candidates.subprocess.check_output',side_effect=process):
            result=run_ocr(self.inputs,binary=self.binary,max_edge=512)
        self.assertEqual(result['images'][0]['original_exif_oriented_size'],[1200,600])

    def test_native_canonical_temporary_paths_are_accepted(self):
        def native(command,**kwargs):
            rows=[json.loads(line) for line in self.process(command,**kwargs).splitlines()]
            for row in rows:
                row['file']=str(Path(row['file']).resolve())
            return '\n'.join(json.dumps(row) for row in rows)
        with patch('ocr_reference_candidates.subprocess.check_output',side_effect=native):
            result=run_ocr(self.inputs,binary=self.binary)
        self.assertEqual(len(result['images'][0]['rotations']),4)
        self.assertTrue(all(not p.exists() for p in self.directories))

    def test_rejects_missing_duplicate_and_foreign_results_and_cleans_up(self):
        for mode in ('missing','duplicate','foreign','failure'):
            with self.subTest(mode=mode):
                def invalid(command,**kwargs):
                    lines=self.process(command,**kwargs).splitlines()
                    if mode=='failure':
                        raise subprocess.CalledProcessError(1,command)
                    if mode=='missing':
                        return '\n'.join(lines[:-1])
                    if mode=='duplicate':
                        return '\n'.join(lines[:-1]+[lines[0]])
                    row=json.loads(lines[0])
                    row['file']=str(self.photo)
                    return json.dumps(row)
                with patch('ocr_reference_candidates.subprocess.check_output',side_effect=invalid):
                    with self.assertRaises((ValueError,subprocess.CalledProcessError)):
                        run_ocr(self.inputs,self.root/'cache',self.binary)
                self.assertFalse(self.directories[-1].exists())
                self.assertFalse((self.root/'cache').exists())

    def test_cache_cannot_be_rebound_to_another_source(self):
        cache=self.root/'cache'
        with patch('ocr_reference_candidates.subprocess.check_output',side_effect=self.process):
            run_ocr(self.inputs,cache,self.binary)
        cached=next(cache.glob('*.json'))
        data=json.loads(cached.read_text())
        data['binding']['source_sha256']='another source'
        cached.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'does not match'):
            run_ocr(self.inputs,cache,self.binary)

    def test_inputs_cli_keeps_raw_evidence_and_ignores_scorer_fields(self):
        inputs_path=self.root/'inputs.json'
        context_path=self.root/'context.json'
        output=self.root/'candidates.json'
        inputs_path.write_text(json.dumps(dict(self.inputs,score={'GOLD_SENTINEL':1})))
        context_path.write_text(json.dumps({'sponsors':[{'name':'AMD'}]}))
        (self.root/'scripts').mkdir()
        self.binary=self.root/'scripts'/'ocr'
        self.binary.write_bytes(b'fake OCR executable')
        with patch('ocr_reference_candidates.ROOT',self.root), patch(
                'ocr_reference_candidates.subprocess.check_output',side_effect=self.process), patch(
                'sys.argv',['ocr_reference_candidates.py','--inputs',str(inputs_path),
                            '--context',str(context_path),'--output',str(output),'--ocr-max-edge','4800']):
            main()
        result=json.loads(output.read_text())
        self.assertEqual(result['source_kind'],'inputs')
        self.assertEqual(result['ocr_settings']['max_edge'],4800)
        self.assertEqual(result['ocr_evidence']['settings']['max_edge'],4800)
        self.assertEqual(result['images'][0]['candidates'][0]['name'],'AMD')
        self.assertEqual(len(result['ocr_evidence']['images'][0]['rotations']),4)
        self.assertNotIn('GOLD_SENTINEL',output.read_text())

    def test_source_changed_during_ocr_does_not_write_cache(self):
        def changed(command,**kwargs):
            raw=self.process(command,**kwargs)
            self.photo.write_bytes(b'changed source bytes')
            return raw
        with patch('ocr_reference_candidates.subprocess.check_output',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'changed during OCR'):
                run_ocr(self.inputs,self.root/'cache',self.binary)
        self.assertFalse((self.root/'cache').exists())
        self.assertFalse(self.directories[-1].exists())

    def test_failed_and_malformed_observations_cannot_enter_cache(self):
        cache = self.root / 'cache'
        for observation in [{}, dict(text='  '), dict(text='a', confidence=True),
                            dict(text='a', confidence=float('nan')), dict(text='a', confidence=-1),
                            dict(text='a', error='failed'), dict(text='a', status='error')]:
            def malformed(command, **options):
                rows = [json.loads(line) for line in self.process(command, **options).splitlines()]
                rows[0]['text'] = [observation]
                return '\n'.join(json.dumps(row) for row in rows)
            with (self.subTest(observation=observation), patch.object(subprocess, 'check_output', side_effect=malformed),
                  self.assertRaises(ValueError)):
                run_ocr(self.inputs, cache, self.binary, use_daemon=False)
            self.assertFalse(cache.exists())
        for marker in [dict(status='failed'), dict(error='failure')]:
            with self.assertRaises(ValueError):
                validate_readings([dict(rotation_clockwise=0, text=[], **marker)], upright_first=True)

    def test_startup_and_request_timeouts_reap_workers(self):
        for startup in (True, False):
            proc = Mock()
            proc.poll.return_value = None
            proc.wait.side_effect = [subprocess.TimeoutExpired('ocr', 2), 0]
            timeout = subprocess.TimeoutExpired('ocr', 1)
            lines = [timeout] if startup else ['{"daemon_ready":true}', timeout]
            with (self.subTest(startup=startup), patch.object(subprocess, 'Popen', return_value=proc),
                  patch.object(ocr, '_daemon_line', side_effect=lines),
                  patch.object(subprocess, 'check_output', side_effect=timeout) as directory,
                  self.assertRaises(subprocess.TimeoutExpired)):
                run_ocr(self.inputs, self.root / 'cache', self.binary)
            self.assertGreater(directory.call_args.kwargs['timeout'], 0)
            proc.kill.assert_called_once()
            self.assertEqual(proc.wait.call_count, 2)
            self.assertFalse((self.root / 'cache').exists())

    def test_dead_daemons_fall_back_to_pil_in_serial_and_parallel(self):
        second = self.root / 'second.png'
        Image.new('RGB', (24,12), 'black').save(second)
        inputs = dict(images=self.inputs['images'] + [dict(id=digest(second), file=str(second))])
        for workers in (1, 2):
            cache = self.root / f'cache-{workers}'
            daemons = [Mock() for _ in range(workers)]
            for daemon in daemons:
                daemon.poll.return_value = None
            with (self.subTest(workers=workers), patch.object(ocr, '_start_ocr_daemon', side_effect=daemons),
                  patch.object(ocr, '_run_daemon_request', side_effect=EOFError) as request,
                  patch.object(subprocess, 'check_output', side_effect=self.process)):
                result = run_ocr(inputs, cache, self.binary, workers=workers)
            self.assertEqual(request.call_count, workers)
            self.assertEqual([r['id'] for r in result['images']], [r['id'] for r in inputs['images']])
            for daemon in daemons:
                daemon.wait.assert_called_once()
            for row in result['images']:
                payload = json.loads((cache / (row['cache_key']+'.json')).read_text())
                self.assertEqual(payload['binding']['preprocessing_backend'], 'pil-jpeg-v1')

    def test_parallel_daemons_preserve_order_and_write_caches(self):
        import io, threading
        photos = []
        for idx in range(4):
            p = self.root / f'p{idx}.jpg'
            Image.new('RGB', (40, 20), color=(idx * 40, 10, 20)).save(p)
            photos.append({'id': digest(p), 'file': str(p)})
        lock = threading.Lock()
        started = []

        class FakeDaemon:
            def __init__(self):
                self.closed = False

                class _In(io.StringIO):
                    def write(inner, s):
                        inner.path = json.loads(s)['file']
                        return len(s)
                    def flush(inner):
                        p = inner.path
                        rots = [
                            dict(rotation_clockwise=a, size=[40, 20], seconds=0.01,
                                 text=[dict(text=Path(p).stem, confidence=0.9, region_index=0, box_in_region=[0,0,1,1])])
                            for a in (0, 90, 180, 270)
                        ]
                        self.stdout = io.StringIO(json.dumps(dict(
                            file=p, original_exif_oriented_size=[40, 20], rotations=rots, seconds=0.01
                        )) + '\n')
                self.stdin = _In()
            def poll(self):
                return None if not self.closed else 0
            def wait(self, **_kwargs):
                self.closed = True
                return 0
            def kill(self):
                self.closed = True

        def fake_start(*_args):
            with lock:
                d = FakeDaemon()
                started.append(d)
                return d

        cache_dir = self.root / 'parallel-cache'
        with patch('ocr_reference_candidates._start_ocr_daemon', side_effect=fake_start):
            res = run_ocr({'images': photos}, cache_dir, self.binary, workers=2)
        self.assertEqual(len(started), 2)
        self.assertTrue(all(d.closed and d.stdin.closed and d.stdout.closed for d in started))
        self.assertEqual([r['id'] for r in res['images']], [p['id'] for p in photos])
        self.assertEqual([r['rotations'][0]['text'][0]['text'] for r in res['images']],
                         ['p0', 'p1', 'p2', 'p3'])
        self.assertEqual(len(list(cache_dir.glob('*.json'))), 4)
        # Re-run hits cache without starting any daemons
        with patch('ocr_reference_candidates._start_ocr_daemon', side_effect=AssertionError('should not start')):
            res2 = run_ocr({'images': photos}, cache_dir, self.binary, workers=2)
        self.assertTrue(all(r['cache_hit'] for r in res2['images']))


if __name__=='__main__':
    unittest.main()
